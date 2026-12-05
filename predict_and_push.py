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
    tickers = ["QQQ", "^VXN", "^VIX", "^TNX", "DX-Y.NYB", "SOXX", "SPY", "VIXY"]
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

    for col, alias in [("^VXN", "vxn"), ("^VIX", "vix"), ("^TNX", "tnx"), ("DX-Y.NYB", "dxy"), ("SOXX", "soxx"), ("SPY", "spy")]:
        df[alias] = raw["Close"][col].ffill(limit=3)

    df = df.dropna(subset=["qqq_close", "vxn", "vix", "tnx", "dxy", "soxx", "spy", "vixy_close"])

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
    """获取盘前纳指期货 (NQ=F) 实时涨跌幅参考"""
    try:
        daily = yf.Ticker("NQ=F").history(period="5d", interval="1d")
        intraday = yf.Ticker("NQ=F").history(period="2d", interval="15m")
        if len(daily) >= 2 and not intraday.empty:
            prev_close = daily["Close"].iloc[-2]
            last_price = intraday["Close"].iloc[-1]
            chg_pct = (last_price / prev_close - 1) * 100
            return f"{last_price:,.2f} ({chg_pct:+.2f}%)"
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

    qqq_close = float(raw_df.loc[latest_date, "qqq_close"])
    sma_200 = float(raw_df["qqq_close"].rolling(200).mean().loc[latest_date])
    above_200 = "上方（偏强）" if qqq_close >= sma_200 else "下方（偏弱）"
    vxn_pct = float(latest_row["vxn_pct_60"].iloc[0])
    vixy_vol_ratio = float(latest_row["vixy_vol_ratio_20"].iloc[0])
    nq_futures_str = get_premarket_nq_futures()

    if prob_up <= 0.35:
        action = "空仓避险（0% 仓位）"
    elif prob_up <= 0.40:
        action = "半仓防守（50% 仓位）"
    elif prob_up >= 0.55:
        action = "积极做多（100% 仓位）"
    else:
        action = "正常持有（100% 仓位）"

    title = f"纳指(QQQ)盘前预测：上涨概率 {prob_up:.1%} | {action.split('（')[0]}"
    content = f"""### 纳斯达克 100 (QQQ) 每日盘前简报
- **数据基准日**：{latest_date.strftime('%Y-%m-%d')} 收盘
- **模型预测上涨概率**：**{prob_up:.2%}**
- **建议策略仓位**：**{action}**
- **盘前纳指期货 (NQ=F)**：{nq_futures_str}

---
#### 核心风控指标
- **QQQ 昨晚收盘**：${qqq_close:.2f}（位于 200 日均线 **{above_200}**）
- **纳指恐慌 (VXN) 60日分位**：{vxn_pct:.1%}
- **短期恐慌 ETF (VIXY) 量比**：{vixy_vol_ratio:.2f} 倍

> *注：策略基于近 3 年滚动训练的 LightGBM + VIXY 风控模型，仅作量化辅助参考。*"""

    push_to_wechat(title, content)


if __name__ == "__main__":
    main()
