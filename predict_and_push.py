import argparse
import json
import os
import warnings
from datetime import datetime, time as dt_time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    HAS_LGBM = True
except (ImportError, OSError):
    HAS_LGBM = False


def is_premarket_run_valid() -> tuple[bool, str]:
    """检查当前是否为美股交易日及美东盘前窗口（手动触发时跳过时间限制）"""
    import pandas_market_calendars as mcal
    event_name = os.getenv("GITHUB_EVENT_NAME", "")
    ny_now = datetime.now(ZoneInfo("America/New_York"))

    nyse = mcal.get_calendar("XNYS")
    today_str = ny_now.strftime("%Y-%m-%d")
    schedule = nyse.schedule(start_date=today_str, end_date=today_str)
    if schedule.empty and event_name == "schedule":
        return False, f"今日 ({today_str}) 为美股休市日，跳过推送。"

    # 2. 定时任务模式下：只卡最早开始时间 (美东 06:45) + 按美东日期去重（不再设截止时间，防止 GitHub 队列延迟漏发）
    if event_name == "schedule":
        if ny_now.time() < dt_time(6, 45):
            return False, f"当前美东时间 {ny_now.strftime('%H:%M')} 早于盘前窗口，跳过。"
        if os.path.exists("docs/data.json"):
            try:
                with open("docs/data.json", "r", encoding="utf-8") as f:
                    prev = json.load(f)
                if prev.get("last_pushed_date_ny") == today_str:
                    return False, f"今日 ({today_str}) 已推送过，跳过重复发送。"
            except Exception:
                pass

    return True, f"美东时间 {ny_now.strftime('%Y-%m-%d %H:%M')}"


def make_model():
    if HAS_LGBM:
        return lgb.LGBMClassifier(
            objective="binary",
            learning_rate=0.03,
            n_estimators=150,
            max_depth=3,
            num_leaves=7,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42,
            verbose=-1,
        )
    return GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.03,
        max_depth=3,
        min_samples_leaf=30,
        subsample=0.8,
        max_features=0.8,
        random_state=42,
    )


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    return 100 - (100 / (1 + gain / (loss + 1e-8)))


def fetch_and_build_features() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    tickers = ["QQQ", "^VXN", "^VIX", "^TNX", "DX-Y.NYB", "SOXX", "^SOX", "SPY", "VIXY"]
    raw = yf.download(tickers, period="11y", auto_adjust=True, progress=False, threads=False)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)

    df = pd.DataFrame(index=raw.index)
    df["qqq_open"] = raw["Open"]["QQQ"]
    df["qqq_high"] = raw["High"]["QQQ"]
    df["qqq_low"] = raw["Low"]["QQQ"]
    df["qqq_close"] = raw["Close"]["QQQ"]
    df["qqq_vol"] = raw["Volume"]["QQQ"]
    df["vixy_close"] = raw["Close"]["VIXY"]
    df["vixy_vol"] = raw["Volume"]["VIXY"]

    for col, alias in [
        ("^VXN", "vxn"),
        ("^VIX", "vix"),
        ("^TNX", "tnx"),
        ("DX-Y.NYB", "dxy"),
        ("SOXX", "soxx"),
        ("^SOX", "sox"),
        ("SPY", "spy"),
    ]:
        df[alias] = raw["Close"][col].ffill(limit=3)

    df = df.dropna(subset=["qqq_close", "vxn", "vix", "tnx", "dxy", "soxx", "sox", "spy", "vixy_close"])

    feat = pd.DataFrame(index=df.index)
    for w in [1, 2, 5, 10, 20]:
        feat[f"qqq_ret_{w}d"] = df["qqq_close"].pct_change(w)
    for w in [5, 20, 60]:
        feat[f"qqq_ma_ratio_{w}"] = df["qqq_close"] / df["qqq_close"].rolling(w).mean() - 1

    feat["qqq_rsi_14"] = compute_rsi(df["qqq_close"], 14)
    tr = pd.concat([
        df["qqq_high"] - df["qqq_low"],
        (df["qqq_high"] - df["qqq_close"].shift(1)).abs(),
        (df["qqq_low"] - df["qqq_close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    feat["qqq_atr_pct_14"] = tr.rolling(14).mean() / df["qqq_close"]
    feat["qqq_intraday_pos"] = (df["qqq_close"] - df["qqq_low"]) / (df["qqq_high"] - df["qqq_low"] + 1e-8)
    feat["qqq_gap_1d"] = df["qqq_open"] / df["qqq_close"].shift(1) - 1
    feat["qqq_vol_ratio_20"] = df["qqq_vol"] / (df["qqq_vol"].rolling(20).mean() + 1e-8)

    feat["vxn_level"] = df["vxn"]
    feat["vxn_chg_1d"] = df["vxn"].diff(1)
    feat["vxn_chg_5d"] = df["vxn"].diff(5)
    feat["vxn_pct_60"] = df["vxn"].rolling(60).rank(pct=True)
    feat["vxn_vix_spread"] = df["vxn"] - df["vix"]

    feat["tnx_chg_1d"] = df["tnx"].diff(1)
    feat["tnx_chg_5d"] = df["tnx"].diff(5)
    feat["dxy_ret_1d"] = df["dxy"].pct_change(1)
    feat["dxy_ret_5d"] = df["dxy"].pct_change(5)

    feat["sox_ret_1d"] = df["sox"].pct_change(1)
    feat["sox_ret_5d"] = df["sox"].pct_change(5)
    feat["sox_rel_1d"] = feat["sox_ret_1d"] - feat["qqq_ret_1d"]
    feat["sox_rel_5d"] = feat["sox_ret_5d"] - feat["qqq_ret_5d"]
    feat["soxx_rel_1d"] = df["soxx"].pct_change(1) - feat["qqq_ret_1d"]
    feat["soxx_rel_5d"] = df["soxx"].pct_change(5) - feat["qqq_ret_5d"]
    feat["qqq_spy_rel_5d"] = feat["qqq_ret_5d"] - df["spy"].pct_change(5)
    feat["qqq_spy_rel_20d"] = feat["qqq_ret_20d"] - df["spy"].pct_change(20)

    feat["day_of_week"] = df.index.dayofweek
    feat["day_of_month"] = df.index.day

    vixy_ret_1d = df["vixy_close"].pct_change(1)
    vixy_ret_5d = df["vixy_close"].pct_change(5)
    feat["vixy_ret_1d"] = vixy_ret_1d
    feat["vixy_ret_5d"] = vixy_ret_5d
    feat["vixy_vol_ratio_20"] = df["vixy_vol"] / (df["vixy_vol"].rolling(20).mean() + 1e-8)
    feat["vixy_vix_div_1d"] = vixy_ret_1d - df["vix"].pct_change(1)
    feat["vixy_vix_div_5d"] = vixy_ret_5d - df["vix"].pct_change(5)
    feat["vixy_ma_ratio_20"] = df["vixy_close"] / df["vixy_close"].rolling(20).mean() - 1

    cols = list(feat.columns)
    feat["next_ret"] = df["qqq_close"].shift(-1) / df["qqq_close"] - 1
    feat["target"] = (feat["next_ret"] > 0).astype(int)
    return df, feat, cols


def get_premarket_nq_futures() -> str:
    try:
        daily = yf.Ticker("NQ=F").history(period="5d", interval="1d")
        intraday = yf.Ticker("NQ=F").history(period="2d", interval="15m")
        if len(daily) >= 2 and not intraday.empty:
            prev_close = daily["Close"].iloc[-2]
            last_price = intraday["Close"].iloc[-1]
            chg_pct = (last_price / prev_close - 1) * 100
            if chg_pct >= 0.5:
                mood = "盘前明显偏暖"
            elif chg_pct <= -0.5:
                mood = "盘前明显承压"
            else:
                mood = "盘前小幅震荡"
            return f"{chg_pct:+.2f}%（{mood}，最新点位 {last_price:,.0f}）"
    except Exception:
        pass
    return "暂未获取到实时报价"


def signal_label(prob_up: float) -> tuple[str, str, str]:
    if prob_up <= 0.35:
        return "偏空避险", "空仓避险（0% 仓位）", "red"
    if prob_up <= 0.40:
        return "偏弱防守", "半仓防守（50% 仓位）", "amber"
    if prob_up >= 0.55:
        return "偏强看多", "积极做多（100% 仓位）", "green"
    return "中性正常", "正常持有（100% 仓位）", "blue"


def push_to_wechat(title: str, content: str):
    token = os.getenv("PUSHPLUS_TOKEN", "").strip()
    if not token:
        raise ValueError("未检测到 PUSHPLUS_TOKEN 环境变量，请在 GitHub Secrets 中配置。")

    resp = requests.post(
        "https://www.pushplus.plus/send",
        json={"token": token, "title": title, "content": content, "template": "markdown"},
        timeout=15,
    )
    res_json = resp.json()
    if res_json.get("code") != 200:
        raise RuntimeError(f"PushPlus 推送失败: {res_json}")
    print("PushPlus 微信推送成功！")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-only", action="store_true", help="仅生成看板数据 JSON，不推送微信")
    args = parser.parse_args()

    if not args.json_only:
        ok, msg = is_premarket_run_valid()
        print(msg)
        if not ok:
            return

    raw_df, feat_df, cols = fetch_and_build_features()
    valid_feat = feat_df.dropna(subset=cols)

    # 1. 最新交易日预测（使用最近 756 天完整样本训练）
    train_df = feat_df.dropna(subset=cols + ["target"]).iloc[-756:]
    latest_row = valid_feat.iloc[[-1]]
    latest_date = latest_row.index[0]

    model = make_model()
    model.fit(train_df[cols], train_df["target"])
    prob_up = float(model.predict_proba(latest_row[cols])[:, 1][0])

    # 2. 最近 19 个已验证交易日 + 今日（共 20 天）样本外复盘数据
    hist_window = valid_feat.iloc[-20:-1]
    hist_train_end = len(feat_df.dropna(subset=cols + ["target"])) - 20
    hist_train_df = feat_df.dropna(subset=cols + ["target"]).iloc[max(0, hist_train_end - 756) : hist_train_end]
    hist_model = make_model()
    hist_model.fit(hist_train_df[cols], hist_train_df["target"])
    hist_probs = hist_model.predict_proba(hist_window[cols])[:, 1]

    recent_history = []
    hits = 0
    evaluated = 0
    for idx, p in zip(hist_window.index, hist_probs):
        p_val = float(p)
        nxt = float(feat_df.loc[idx, "next_ret"])
        _, sig_txt, _ = signal_label(p_val)
        # 方向评估：预测 >=50% 且次日涨，或预测 <50% 且次日跌
        is_hit = bool((p_val >= 0.5 and nxt > 0) or (p_val < 0.5 and nxt <= 0))
        hits += int(is_hit)
        evaluated += 1
        recent_history.append({
            "date": idx.strftime("%Y-%m-%d"),
            "close": round(float(raw_df.loc[idx, "qqq_close"]), 2),
            "prob_up": round(p_val, 4),
            "signal_text": sig_txt,
            "next_ret": round(nxt, 5),
            "hit": is_hit,
        })

    # 把最新一天放在最前面展示
    short_tag, action_short, theme_color = signal_label(prob_up)
    recent_history.append({
        "date": latest_date.strftime("%Y-%m-%d"),
        "close": round(float(raw_df.loc[latest_date, "qqq_close"]), 2),
        "prob_up": round(prob_up, 4),
        "signal_text": action_short,
        "next_ret": None,
        "hit": None,
    })
    recent_history.reverse()

    # 3. 指标提取与白话翻译
    qqq_close = float(raw_df.loc[latest_date, "qqq_close"])
    qqq_last_chg = float(raw_df["qqq_close"].pct_change(1).loc[latest_date]) * 100
    sma_200 = float(raw_df["qqq_close"].rolling(200).mean().loc[latest_date])
    vxn_pct = float(latest_row["vxn_pct_60"].iloc[0])
    vixy_vol_ratio = float(latest_row["vixy_vol_ratio_20"].iloc[0])

    sox_close = float(raw_df.loc[latest_date, "sox"])
    sox_last_chg = float(latest_row["sox_ret_1d"].iloc[0]) * 100
    sox_rel_1d = float(latest_row["sox_rel_1d"].iloc[0]) * 100
    nq_futures_str = get_premarket_nq_futures()

    if prob_up <= 0.35:
        action_text = "建议空仓或大幅减仓（风险信号明显）"
        action_desc = "模型检测到短期下跌风险显著升高，建议优先保住本金，空仓观望。"
    elif prob_up <= 0.40:
        action_text = "建议降至半仓（50% 仓位防守）"
        action_desc = "模型认为短期胜率偏低，建议先减半仓锁定部分利润、降低回撤。"
    elif prob_up >= 0.55:
        action_text = "可积极持有或做多（100% 仓位）"
        action_desc = "多维因子偏向多头，胜率占优，可安心满仓持有 QQQ。"
    else:
        action_text = "正常持有即可（无明显避险信号）"
        action_desc = "市场处于正常震荡区间，没有触发极端避险阈值，按原定计划持有即可。"

    if qqq_close >= sma_200:
        trend_val = f"${qqq_close:.2f}（牛熊线上方）"
        trend_desc = f"处于长期上升通道（站稳 200 日牛熊线 ${sma_200:.0f} 上方）"
        trend_color = "green"
    else:
        trend_val = f"${qqq_close:.2f}（跌破牛熊线）"
        trend_desc = f"处于偏弱下跌通道（已跌破 200 日牛熊线 ${sma_200:.0f}）"
        trend_color = "red"

    if sox_rel_1d >= 0.5:
        sox_mood = "明显跑赢纳指，芯片板块领涨"
        sox_color = "green"
    elif sox_rel_1d <= -0.5:
        sox_mood = "明显跑输纳指，芯片板块在拖累大盘"
        sox_color = "red"
    else:
        sox_mood = "与纳指走势基本同步"
        sox_color = "blue"

    if vxn_pct >= 0.80:
        panic_desc = f"高度恐慌（比近 3 个月 {vxn_pct:.0%} 的日子都更紧张，波动极大）"
        panic_color = "red"
    elif vxn_pct >= 0.60:
        panic_desc = f"情绪偏紧张（高于近 3 个月 {vxn_pct:.0%} 的交易日）"
        panic_color = "amber"
    else:
        panic_desc = f"情绪平稳正常（处于近 3 个月较低水平 {vxn_pct:.0%}）"
        panic_color = "green"

    if vixy_vol_ratio >= 1.5:
        hedge_desc = f"大资金正在集中买保险避险（恐慌基金成交量放大到平时的 {vixy_vol_ratio:.1f} 倍）"
        hedge_color = "red"
    elif vixy_vol_ratio >= 1.1:
        hedge_desc = f"避险买盘略有升温（成交量为平时的 {vixy_vol_ratio:.1f} 倍）"
        hedge_color = "amber"
    else:
        hedge_desc = f"资金避险意愿不高（成交量为平时的 {vixy_vol_ratio:.1f} 倍）"
        hedge_color = "green"

    # 4. 提取近 10 年（约 2520 个交易日）全指标历史走势
    sma_200_series = raw_df["qqq_close"].rolling(200).mean()
    sox_sma60_series = raw_df["sox"].rolling(60).mean()
    vixy_vr_series = feat_df["vixy_vol_ratio_20"]

    slice_10y = raw_df.iloc[-2520:]
    idx_10y = slice_10y.index
    history_10y = {
        "dates": [d.strftime("%Y-%m-%d") for d in idx_10y],
        "qqq": [round(float(x), 2) for x in slice_10y["qqq_close"]],
        "sma200": [round(float(x), 2) if pd.notna(x) else None for x in sma_200_series.loc[idx_10y]],
        "sox": [round(float(x), 2) for x in slice_10y["sox"]],
        "sox_sma60": [round(float(x), 2) if pd.notna(x) else None for x in sox_sma60_series.loc[idx_10y]],
        "vxn": [round(float(x), 2) for x in slice_10y["vxn"]],
        "vix": [round(float(x), 2) for x in slice_10y["vix"]],
        "vixy_vr": [round(float(x), 2) if pd.notna(x) else 1.0 for x in vixy_vr_series.loc[idx_10y]],
        "vixy_close": [round(float(x), 2) for x in slice_10y["vixy_close"]],
    }

    # 5. 保存看板数据到 docs/data.json
    os.makedirs("docs", exist_ok=True)
    bj_now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")
    ny_today = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    dashboard_data = {
        "updated_at_bj": bj_now,
        "last_pushed_date_ny": ny_today if not args.json_only else "",
        "base_date": latest_date.strftime("%Y-%m-%d"),
        "prob_up": round(prob_up, 4),
        "short_tag": short_tag,
        "theme_color": theme_color,
        "action_title": action_text,
        "action_desc": action_desc,
        "nq_futures": nq_futures_str,
        "cards": [
            {
                "title": "大趋势状态 (QQQ)",
                "value": f"${qqq_close:.2f} ({qqq_last_chg:+.2f}%)",
                "explain": trend_desc,
                "color": trend_color,
                "action_hint": "点击查看 10 年历史走势 →",
                "modal": "trend",
            },
            {
                "title": "费城半导体风向 (^SOX)",
                "value": f"{sox_close:,.0f} ({sox_last_chg:+.2f}%)",
                "explain": sox_mood,
                "color": sox_color,
                "action_hint": "点击查看 10 年历史走势 →",
                "modal": "sox",
            },
            {
                "title": "市场恐慌程度 (VXN)",
                "value": f"近3月 {vxn_pct:.0%} 分位",
                "explain": panic_desc,
                "color": panic_color,
                "action_hint": "点击查看 10 年历史走势 →",
                "modal": "fear",
            },
            {
                "title": "机构避险动作 (VIXY)",
                "value": f"量比 {vixy_vol_ratio:.2f}x",
                "explain": hedge_desc,
                "color": hedge_color,
                "action_hint": "点击查看 10 年历史走势 →",
                "modal": "hedge",
            },
        ],
        "history_10y": history_10y,
        "recent_summary": f"近 {evaluated} 个已收盘交易日方向命中 {hits}/{evaluated} ({hits / evaluated:.1%})",
        "recent_history": recent_history,
    }
    with open("docs/data.json", "w", encoding="utf-8") as f:
        json.dump(dashboard_data, f, ensure_ascii=False, indent=2)
    print("已更新 docs/data.json")

    if args.json_only:
        return

    title = f"纳指今日风向：{short_tag}（上涨概率 {prob_up:.1%}）"
    content = f"""### 一句话结论
- **今日建议**：**{action_text}**
- **预测今晚纳指(QQQ)上涨概率**：**{prob_up:.1%}**
- **盘前纳指期货实时表现**：{nq_futures_str}

---
### 为什么这样判断？
1. **大趋势状态**：QQQ 昨夜收于 **${qqq_close:.2f}**（{qqq_last_chg:+.2f}%），目前**{trend_desc}**。
2. **半导体风向**：费城半导体指数昨夜收于 **{sox_close:,.0f}**（{sox_last_chg:+.2f}%），**{sox_mood}**。
3. **市场恐慌程度**：**{panic_desc}**。
4. **机构避险动作**：**{hedge_desc}**。

---
> **怎么看这个概率？**
> - **55% 以上**：胜率占优，安心持有/做多
> - **40% – 55%**：正常震荡，默认持有不动
> - **40% 以下**：风险升温，建议先减半仓
> - **35% 以下**：高危预警，建议空仓躲大跌
> *（数据基准：{latest_date.strftime('%Y-%m-%d')} 美股收盘 | 仅供辅助决策）*"""

    push_to_wechat(title, content)


if __name__ == "__main__":
    main()
