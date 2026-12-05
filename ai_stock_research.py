import json
import os
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
import yfinance as yf

DEFAULT_STOCKS = "NVDA,MU,SNDK,AAPL,MSFT,GOOGL,AMZN,TSLA"
OUTPUT_PATH = os.path.join("docs", "ai_stocks.json")


def compute_rsi(series: pd.Series, period: int = 14) -> float | None:
    if len(series) < period + 1:
        return None
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    return round(float(val), 1) if pd.notna(val) else None


def fetch_stock_context(symbol: str) -> dict | None:
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1y", auto_adjust=True)
        if hist.empty or len(hist) < 20:
            print(f"[WARN] {symbol}: insufficient history")
            return None

        close = hist["Close"]
        vol = hist["Volume"]
        latest_close = float(close.iloc[-1])
        prev_close = float(close.iloc[-2])
        chg_1d = ((latest_close / prev_close) - 1) * 100

        chg_5d = ((latest_close / float(close.iloc[-6])) - 1) * 100 if len(close) >= 6 else 0.0
        chg_20d = ((latest_close / float(close.iloc[-21])) - 1) * 100 if len(close) >= 21 else 0.0

        high_52w = float(hist["High"].max())
        drawdown_52w = ((latest_close / high_52w) - 1) * 100

        ma20 = float(close.rolling(20).mean().iloc[-1])
        ma60 = float(close.rolling(60).mean().iloc[-1]) if len(close) >= 60 else ma20
        ma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None
        rsi14 = compute_rsi(close, 14)

        avg_vol20 = float(vol.rolling(20).mean().iloc[-1])
        vol_ratio = float(vol.iloc[-1]) / avg_vol20 if avg_vol20 > 0 else 1.0

        info = {}
        try:
            info = ticker.info or {}
        except Exception:
            pass

        news_items = []
        try:
            raw_news = ticker.news or []
            for item in raw_news[:5]:
                content = item.get("content", {}) if isinstance(item, dict) else {}
                title = item.get("title") or content.get("title")
                pub = (
                    item.get("publisher")
                    or (content.get("provider") or {}).get("displayName")
                    or ""
                )
                if title:
                    news_items.append(f"{title} ({pub})" if pub else title)
        except Exception:
            pass

        return {
            "symbol": symbol,
            "name": info.get("shortName") or info.get("longName") or symbol,
            "sector": info.get("sector") or "US Equity",
            "market_date": hist.index[-1].strftime("%Y-%m-%d"),
            "price": round(latest_close, 2),
            "change_1d_pct": round(chg_1d, 2),
            "change_5d_pct": round(chg_5d, 2),
            "change_20d_pct": round(chg_20d, 2),
            "high_52w": round(high_52w, 2),
            "drawdown_52w_pct": round(drawdown_52w, 2),
            "ma20": round(ma20, 2),
            "ma60": round(ma60, 2),
            "ma200": round(ma200, 2) if ma200 else None,
            "rsi14": rsi14,
            "vol_ratio": round(vol_ratio, 2),
            "forward_pe": round(float(info["forwardPE"]), 1) if info.get("forwardPE") else None,
            "news": news_items,
        }
    except Exception as e:
        print(f"[ERROR] {symbol}: {e}")
        return None


def call_gemini(api_key: str, contexts: list[dict]) -> tuple[dict, str]:
    prompt = (
        "你是一位资深美股投研分析师。请根据以下每只美股的最新收盘行情、技术指标（均线、52周回撤、RSI14、量比）与近期新闻，"
        "生成结构化中文每日投研看板数据。\n"
        "严格输出合法 JSON（不要包含 Markdown 代码块之外的多余文字），格式如下：\n"
        "{\n"
        '  "market_summary": "2-3句话总结今日美股自选池整体表现、板块强弱与资金风险偏好",\n'
        '  "stocks": [\n'
        "    {\n"
        '      "symbol": "代码",\n'
        '      "signal": "积极关注" | "逢低布局" | "持有观望" | "谨慎减仓",\n'
        '      "signal_color": "green" | "blue" | "amber" | "red",\n'
        '      "score": 0到100之间的整数,\n'
        '      "summary": "1-2句话核心结论，直击逻辑",\n'
        '      "technical_view": "1句话点评均线位置、52周高点回撤及RSI强弱",\n'
        '      "catalysts": ["催化因素1", "催化因素2"],\n'
        '      "risks": ["核心风险1"]\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "其中 signal_color 规则：积极关注=green，逢低布局=blue，持有观望=amber，谨慎减仓=red。\n\n"
        f"标的实时数据：\n{json.dumps(contexts, ensure_ascii=False, indent=2)}"
    )

    models = ["gemini-2.5-flash", "gemini-2.5-pro"]
    endpoints = []
    if api_key.startswith("AQ."):
        for m in models:
            endpoints.append((
                f"vertex:{m}",
                f"https://aiplatform.googleapis.com/v1/publishers/google/models/{m}:generateContent?key={api_key}",
                {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.3, "responseMimeType": "application/json"}},
            ))
    for m in models:
        endpoints.append((
            f"aistudio:{m}",
            f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key}",
            {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.3, "responseMimeType": "application/json"}},
        ))

    last_err = None
    for label, url, payload in endpoints:
        try:
            resp = requests.post(url, json=payload, timeout=90)
            if resp.status_code == 200:
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(text)
                return parsed, label
            last_err = f"{label} HTTP {resp.status_code}: {resp.text[:300]}"
            print(f"[WARN] {last_err}")
        except Exception as e:
            last_err = f"{label} exception: {e}"
            print(f"[WARN] {last_err}")
        time.sleep(1)

    raise RuntimeError(f"All Gemini models failed: {last_err}")


def fallback_analysis(contexts: list[dict], reason: str) -> dict:
    stocks = []
    for c in contexts:
        dd = c["drawdown_52w_pct"]
        rsi = c["rsi14"] or 50.0
        if dd <= -15 and rsi < 42:
            sig, col, sc = "逢低布局", "blue", 74
        elif c["price"] > c["ma20"] and c["ma20"] > c["ma60"]:
            sig, col, sc = "积极关注", "green", 78
        elif rsi > 75:
            sig, col, sc = "谨慎减仓", "red", 48
        else:
            sig, col, sc = "持有观望", "amber", 62

        stocks.append({
            "symbol": c["symbol"],
            "signal": sig,
            "signal_color": col,
            "score": sc,
            "summary": f"最新收盘 ${c['price']}（日涨跌 {c['change_1d_pct']:+.2f}%），较52周高点回撤 {dd:.1f}%。",
            "technical_view": f"RSI14={c['rsi14']}，MA20=${c['ma20']}，MA60=${c['ma60']}，量比 {c['vol_ratio']}x。",
            "catalysts": c["news"][:2] if c["news"] else ["暂无最新新闻摘要"],
            "risks": [f"AI 服务暂不可用（{reason[:60]}），当前为规则引擎兜底评估"],
        })
    return {
        "market_summary": f"今日已完成 {len(contexts)} 只美股标的量化指标扫描（Gemini 暂未响应，已切换规则引擎兜底）。",
        "stocks": stocks,
    }


def main():
    raw_list = (os.environ.get("STOCK_LIST") or "").strip() or DEFAULT_STOCKS
    symbols = [s.strip().upper() for s in raw_list.split(",") if s.strip()]
    print(f"Fetching market data for: {symbols}")

    contexts = []
    for sym in symbols:
        ctx = fetch_stock_context(sym)
        if ctx:
            contexts.append(ctx)

    if not contexts:
        raise RuntimeError("No valid stock data fetched.")

    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    model_used = "rule-fallback"
    if api_key:
        try:
            ai_res, model_used = call_gemini(api_key, contexts)
        except Exception as e:
            print(f"[WARN] Gemini failed, using fallback: {e}")
            ai_res = fallback_analysis(contexts, str(e))
    else:
        print("[WARN] GEMINI_API_KEY not set, using fallback")
        ai_res = fallback_analysis(contexts, "未配置 GEMINI_API_KEY")

    ai_map = {item["symbol"].upper(): item for item in ai_res.get("stocks", []) if item.get("symbol")}

    merged_stocks = []
    for c in contexts:
        sym = c["symbol"]
        ai = ai_map.get(sym, {})
        merged_stocks.append({
            "symbol": sym,
            "name": c["name"],
            "sector": c["sector"],
            "price": c["price"],
            "change_1d_pct": c["change_1d_pct"],
            "change_5d_pct": c["change_5d_pct"],
            "change_20d_pct": c["change_20d_pct"],
            "drawdown_52w_pct": c["drawdown_52w_pct"],
            "rsi14": c["rsi14"],
            "ma20": c["ma20"],
            "ma60": c["ma60"],
            "vol_ratio": c["vol_ratio"],
            "forward_pe": c["forward_pe"],
            "signal": ai.get("signal", "持有观望"),
            "signal_color": ai.get("signal_color", "amber"),
            "score": ai.get("score", 60),
            "summary": ai.get("summary", ""),
            "technical_view": ai.get("technical_view", ""),
            "catalysts": ai.get("catalysts", c["news"][:2]),
            "risks": ai.get("risks", []),
        })

    bj_tz = timezone(timedelta(hours=8))
    now_bj = datetime.now(bj_tz).strftime("%Y-%m-%d %H:%M")
    output = {
        "updated_at_bj": now_bj,
        "market_date": contexts[0]["market_date"],
        "model_used": model_used,
        "market_summary": ai_res.get("market_summary", ""),
        "stocks": merged_stocks,
    }

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(merged_stocks)} stocks to {OUTPUT_PATH} using {model_used}")


if __name__ == "__main__":
    main()
