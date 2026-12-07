"""
台股盤中起漲訊號掃描器（GitHub Actions 全自動雲端版）
支援雙策略候選股：
1. 【VCP 量縮突破型】（類 8271 宇瞻 / 8110 華東 / 2451 創見）：多頭回檔量縮後二次突破
2. 【昨日轉強續攻型】（類 6245 立端 / 8272 全景軟體）：前一日帶量站上全均線且創 20 日新高，盤中續強追擊
"""

from __future__ import annotations

import os
import re
import time as time_mod
from datetime import datetime, time, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf


# ==========================================
# 參數設定
# ==========================================
ONLY_WARRANT_STOCKS = True      # True: 只抓有發行權證的標的股；False: 全市場活躍股 (若要抓像 8272 較小型股可改 False)
SCAN_INTERVAL_SEC = 30          # 盤中每幾秒掃描一次
MIN_YESTERDAY_VOL = 500         # 昨日成交量至少幾張
MIN_RETURN_PCT = 0.030          # 盤中漲幅門檻 (3.0%)
MIN_CLOSE_POS = 0.75            # 收盤/現價位於當日高低區間 75% 以上
MIN_VOL_SURGE = 1.30            # 預估全天量 >= 過去 5 日均量 * 1.3 倍

DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
TW_TZ = timezone(timedelta(hours=8))


def now_tw() -> datetime:
    return datetime.now(TW_TZ)


def send_discord_notify(text: str) -> None:
    if not DISCORD_WEBHOOK_URL:
        print("[提示] 未設定 DISCORD_WEBHOOK_URL，僅於終端機顯示。", flush=True)
        return
    try:
        r = requests.post(DISCORD_WEBHOOK_URL, json={"content": text}, timeout=10)
        if r.status_code not in (200, 204):
            print(f"[警告] Discord 推播失敗 (HTTP {r.status_code}): {r.text}", flush=True)
    except Exception as e:
        print(f"[警告] Discord 推播錯誤: {e}", flush=True)


def fetch_warrant_underlying_codes() -> set[str]:
    codes: set[str] = set()
    try:
        r = requests.get(
            "https://api.finmindtrade.com/api/v4/data",
            params={"dataset": "TaiwanStockInfoWithWarrant"},
            timeout=15,
        )
        for row in r.json().get("data", []):
            sid = str(row.get("stock_id", "")).strip()
            if len(sid) == 4 and sid.isdigit() and not sid.startswith("00"):
                codes.add(sid)
        if codes:
            print(f"已取得權證標的清單：共 {len(codes)} 檔個股。", flush=True)
            return codes
    except Exception as e:
        print(f"[提示] FinMind 權證清單暫時無法存取，改用證交所/櫃買中心 OpenAPI: {e}", flush=True)

    for url in (
        "https://openapi.twse.com.tw/v1/opendata/t187ap37_L",
        "https://www.tpex.org.tw/openapi/v1/tpex_warrant_issue",
    ):
        try:
            r = requests.get(url, timeout=20)
            for row in r.json():
                for k, v in row.items():
                    if any(key in k for key in ("標的", "Underlying", "underlying")):
                        m = re.search(r"\b(\d{4})\b", str(v))
                        if m and not m.group(1).startswith("00"):
                            codes.add(m.group(1))
        except Exception as e:
            print(f"[警告] 讀取權證資料失敗 ({url}): {e}", flush=True)

    print(f"已取得權證標的清單：共 {len(codes)} 檔個股。", flush=True)
    return codes


def fetch_tw_stock_universe(min_vol: int = MIN_YESTERDAY_VOL) -> List[dict]:
    universe: List[dict] = []

    try:
        r = requests.get(
            "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL",
            timeout=15,
        )
        for row in r.json():
            code = str(row.get("Code", "")).strip()
            vol_shares = str(row.get("TradeVolume", "0")).replace(",", "")
            if len(code) == 4 and code.isdigit() and not code.startswith("00"):
                vol_lots = int(vol_shares) // 1000 if vol_shares.isdigit() else 0
                if vol_lots >= min_vol:
                    universe.append({
                        "code": code,
                        "name": row.get("Name", code),
                        "market": "tse",
                        "yf_ticker": f"{code}.TW",
                    })
    except Exception as e:
        print(f"[警告] 取得上市清單失敗: {e}", flush=True)

    try:
        r = requests.get(
            "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes",
            timeout=15,
        )
        for row in r.json():
            code = str(row.get("SecuritiesCompanyCode", "")).strip()
            vol_shares = str(row.get("TradingShares", "0")).replace(",", "")
            if len(code) == 4 and code.isdigit() and not code.startswith("00"):
                vol_lots = int(vol_shares) // 1000 if vol_shares.isdigit() else 0
                if vol_lots >= min_vol:
                    universe.append({
                        "code": code,
                        "name": row.get("CompanyName", code),
                        "market": "otc",
                        "yf_ticker": f"{code}.TWO",
                    })
    except Exception as e:
        print(f"[警告] 取得上櫃清單失敗: {e}", flush=True)

    if ONLY_WARRANT_STOCKS:
        warrant_codes = fetch_warrant_underlying_codes()
        if warrant_codes:
            universe = [s for s in universe if s["code"] in warrant_codes]

    return universe


def prepare_premarket_candidates(universe: List[dict]) -> Dict[str, dict]:
    candidates: Dict[str, dict] = {}
    batch_size = 80
    total = len(universe)
    print(f"正在計算 {total} 檔股票的盤前技術面底座...", flush=True)

    for i in range(0, total, batch_size):
        batch = universe[i : i + batch_size]
        tickers = [s["yf_ticker"] for s in batch]
        try:
            df_all = yf.download(
                tickers,
                period="4mo",
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
        except Exception as e:
            print(f"[警告] 批次下載失敗: {e}", flush=True)
            continue

        for info in batch:
            tk = info["yf_ticker"]
            try:
                hist = df_all if len(tickers) == 1 else df_all[tk]
                hist = hist.dropna(subset=["Close", "Volume"])
                if len(hist) < 65:
                    continue

                closes = hist["Close"].values
                highs = hist["High"].values
                lows = hist["Low"].values
                vols = hist["Volume"].values / 1000.0

                prev_close = float(closes[-1])
                prev_high = float(highs[-1])
                prev_low = float(lows[-1])
                prev_vol = float(vols[-1])

                ma5_prev = float(closes[-5:].mean())
                ma10_prev = float(closes[-10:].mean())
                ma20_prev
