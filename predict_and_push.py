import os
import warnings
from datetime import datetime, time as dt_time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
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
    event_name = os.getenv("GITHUB_EVENT_NAME", "")
    ny_now = datetime.now(ZoneInfo("America/New_York"))

    nyse = mcal.get_calendar("XNYS")
    today_str = ny_now.strftime("%Y-%m-%d")
    schedule = nyse.schedule(start_date=today_str, end_date=today_str)
    if schedule.empty and event_name == "schedule":
        return False, f"今日 ({today_str}) 为美股休市日，跳过推送。"

    if event_name == "schedule":
        now_t = ny_now.time()
        if not (dt_time(8, 30) <= now_t <= dt_time(9, 29)):
            return False, f"当前美东时间 {ny_now.strftime('%H:%M')} 不在盘前窗口内，跳过。"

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
    raw = yf.download(tickers, period="4y", auto_adjust=True, progress=False, threads=False)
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

    # 费城半导体指数 (^SOX) 与半导体 ETF (SOXX) 强弱特征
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

    # VIXY 短期恐慌特征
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
    """获取盘前纳指期货 (NQ=F) 实时涨跌幅并翻译成大白话"""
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
    ok, msg = is_premarket_run_valid()
    print(msg)
    if not ok:
        return

    raw_df, feat_df, cols = fetch_and_build_features()
    train_df = feat_df.dropna(subset=cols + ["target"]).iloc[-756:]
    latest_row = feat_df.dropna(subset=cols).iloc[[-1]]
    latest_date = latest_row.index[0]

    model = make_model()
    model.fit(train_df[cols], train_df["target"])
    prob_up = float(model.predict_proba(latest_row[cols])[:, 1][0])

    # 关键指标提取与白话翻译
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
        short_tag = "偏空避险"
        action_text = "建议空仓或大幅减仓（风险信号明显）"
    elif prob_up <= 0.40:
        short_tag = "偏弱防守"
        action_text = "建议降至半仓（50% 仓位防守）"
    elif prob_up >= 0.55:
        short_tag = "偏强看多"
        action_text = "可积极持有或做多（100% 仓位）"
    else:
        short_tag = "中性正常"
        action_text = "正常持有即可（无明显避险信号）"

    if qqq_close >= sma_200:
        trend_desc = f"处于长期上升通道（站稳 200 日牛熊线 ${sma_200:.0f} 上方）"
    else:
        trend_desc = f"处于偏弱下跌通道（已跌破 200 日牛熊线 ${sma_200:.0f}）"

    if sox_rel_1d >= 0.5:
        sox_mood = "明显跑赢纳指，芯片板块领涨"
    elif sox_rel_1d <= -0.5:
        sox_mood = "明显跑输纳指，芯片板块在拖累大盘"
    else:
        sox_mood = "与纳指走势基本同步"

    if vxn_pct >= 0.80:
        panic_desc = f"高度恐慌（比近 3 个月 {vxn_pct:.0%} 的日子都更紧张，波动极大）"
    elif vxn_pct >= 0.60:
        panic_desc = f"情绪偏紧张（高于近 3 个月 {vxn_pct:.0%} 的交易日）"
    else:
        panic_desc = f"情绪平稳正常（处于近 3 个月较低水平 {vxn_pct:.0%}）"

    if vixy_vol_ratio >= 1.5:
        hedge_desc = f"大资金正在集中买保险避险（恐慌基金成交量放大到平时的 {vixy_vol_ratio:.1f} 倍）"
    elif vixy_vol_ratio >= 1.1:
        hedge_desc = f"避险买盘略有升温（成交量为平时的 {vixy_vol_ratio:.1f} 倍）"
    else:
        hedge_desc = f"资金避险意愿不高（成交量为平时的 {vixy_vol_ratio:.1f} 倍）"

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
