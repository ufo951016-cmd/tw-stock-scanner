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
                ma20_prev = float(closes[-20:].mean())
                ma60_prev = float(closes[-60:].mean())
                ma60_5d_ago = float(closes[-65:-5].mean())

                high_60 = float(highs[-60:].max())
                low_60 = float(lows[-60:].min())
                prior_gain = (high_60 - low_60) / low_60 if low_60 > 0 else 0
                pullback_pct = (high_60 - prev_close) / high_60 if high_60 > 0 else 1

                vol_ma5 = float(vols[-5:].mean())
                vol_ma20 = float(vols[-20:].mean())
                vol_contraction = float(vols[-10:].mean()) / vol_ma20 if vol_ma20 > 0 else 999

                if vol_ma20 < MIN_YESTERDAY_VOL:
                    continue

                # --- 策略 A：VCP 量縮蓄勢型 (類 8271/8110/2451) ---
                is_vcp_setup = (
                    (ma60_prev > ma60_5d_ago)
                    and (prior_gain >= 0.25)
                    and (pullback_pct <= 0.25)
                    and (vol_contraction <= 0.90)
                )

                # --- 策略 B：昨日已點火轉強型 (類 6245 立端 / 8272 全景軟體) ---
                is_ma_aligned = (prev_close > ma5_prev > ma10_prev > ma20_prev) and (prev_close > ma60_prev)
                recent_rets = pd.Series(closes[-4:]).pct_change().dropna()
                has_recent_surge = bool((recent_rets >= 0.04).any())
                prev_range = prev_high - prev_low
                prev_close_pos = (prev_close - prev_low) / prev_range if prev_range > 0 else 1.0
                is_20d_high = prev_close >= float(closes[-20:].max()) * 0.99
                is_vol_active = prev_vol >= vol_ma20 * 1.15

                is_momentum_continuation = (
                    is_ma_aligned
                    and has_recent_surge
                    and (prev_close_pos >= 0.70)
                    and is_20d_high
                    and is_vol_active
                )

                if not (is_vcp_setup or is_momentum_continuation):
                    continue

                setup_type = "類6245/8272續強" if is_momentum_continuation else "VCP量縮蓄勢"
                key = f"{info['market']}_{info['code']}.tw"
                candidates[key] = {
                    "code": info["code"],
                    "name": info["name"],
                    "market": info["market"],
                    "setup_type": setup_type,
                    "is_momentum": is_momentum_continuation,
                    "prev_close": prev_close,
                    "sum_4d": float(closes[-4:].sum()),
                    "sum_9d": float(closes[-9:].sum()),
                    "sum_19d": float(closes[-19:].sum()),
                    "prev_ma5": ma5_prev,
                    "prev_ma10": ma10_prev,
                    "prev_ma20": ma20_prev,
                    "box_high": float(highs[-10:].max()),
                    "vol_ma5": vol_ma5,
                }
            except Exception:
                continue

    print(f"盤前篩選完成：共 {len(candidates)} 檔進入盤中即時監控名單。", flush=True)
    return candidates


def create_twse_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
    })
    try:
        session.get("https://mis.twse.com.tw/stock/fibest.jsp", timeout=10)
    except Exception:
        pass
    return session


def estimate_full_day_volume(cum_vol_lots: float, now_dt: datetime) -> float:
    market_open = datetime.combine(now_dt.date(), time(9, 0), tzinfo=TW_TZ)
    elapsed_mins = (now_dt - market_open).total_seconds() / 60.0
    if elapsed_mins < 5 or elapsed_mins >= 270:
        return cum_vol_lots
    factor = 270.0 / elapsed_mins
    if elapsed_mins < 30:
        factor *= 0.85
    return cum_vol_lots * factor


def parse_float(val: str) -> Optional[float]:
    if not val or val == "-":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def scan_intraday_once(
    session: requests.Session,
    candidates: Dict[str, dict],
    alerted_today: set,
) -> float:
    keys = list(candidates.keys())
    batch_size = 50
    now_dt = now_tw()
    total_vol_seen = 0.0

    for i in range(0, len(keys), batch_size):
        batch_keys = keys[i : i + batch_size]
        url = f"https://mis.twse.com.tw/stock/api/getStockInfo.jsp?ex_ch={'|'.join(batch_keys)}&json=1&delay=0"
        try:
            data = session.get(url, timeout=10).json()
        except Exception as e:
            print(f"[警告] 讀取即時報價失敗: {e}", flush=True)
            continue

        for msg in data.get("msgArray", []):
            code = msg.get("c", "")
            market = "tse" if msg.get("ex") == "tse" else "otc"
            key = f"{market}_{code}.tw"
            base = candidates.get(key)
            if not base:
                continue

            cum_vol = parse_float(msg.get("v"))
            if cum_vol:
                total_vol_seen += cum_vol

            if code in alerted_today:
                continue

            price = parse_float(msg.get("z"))
            if price is None and msg.get("b"):
                price = parse_float(msg["b"].split("_")[0])
            day_high = parse_float(msg.get("h"))
            day_low = parse_float(msg.get("l"))
            prev_close = parse_float(msg.get("y")) or base["prev_close"]

            if None in (price, day_high, day_low, cum_vol) or prev_close <= 0:
                continue

            ret = (price - prev_close) / prev_close
            if ret < MIN_RETURN_PCT:
                continue

            day_range = day_high - day_low
            close_pos = (price - day_low) / day_range if day_range > 0 else 1.0
            if close_pos < MIN_CLOSE_POS:
                continue

            est_vol = estimate_full_day_volume(cum_vol, now_dt)
            vol_surge = est_vol / base["vol_ma5"] if base["vol_ma5"] > 0 else 0
            if vol_surge < MIN_VOL_SURGE:
                continue

            live_ma5 = (base["sum_4d"] + price) / 5.0
            live_ma10 = (base["sum_9d"] + price) / 10.0
            live_ma20 = (base["sum_19d"] + price) / 20.0

            is_box_breakout = price > base["box_high"]
            was_below = prev_close < max(base["prev_ma5"], base["prev_ma10"], base["prev_ma20"])
            is_ma_reclaim = was_below and (price > live_ma5) and (price > live_ma10) and (price > live_ma20)
            is_continuation_fire = base["is_momentum"] and (price >= prev_close * 1.03)

            if not (is_box_breakout or is_ma_reclaim or is_continuation_fire):
                continue

            alerted_today.add(code)
            if is_continuation_fire:
                pattern = "昨日轉強續攻 (類6245/8272)"
            elif is_box_breakout:
                pattern = "創整理新高"
            else:
                pattern = "站回多均線"

            is_limit_up = (msg.get("a", "").startswith("-")) and ret >= 0.09
            tag = " [漲停鎖死]" if is_limit_up else ""

            alert_msg = (
                f"🚀 [{now_dt.strftime('%H:%M:%S')}] {base['name']} ({code}){tag}\n"
                f"   現價: {price:.2f} (+{ret*100:.2f}%) | 型態: {pattern}\n"
                f"   預估量比: {vol_surge:.2f}x | 累積量: {int(cum_vol)} 張 | K棒位置: {close_pos:.2f}"
            )
            print(alert_msg, flush=True)
            send_discord_notify(alert_msg)

        time_mod.sleep(0.5)

    return total_vol_seen


def main() -> None:
    universe = fetch_tw_stock_universe()
    if not universe:
        print("無法取得股票清單，結束執行。", flush=True)
        return

    candidates = prepare_premarket_candidates(universe)
    if not candidates:
        send_discord_notify("ℹ️ 今日無符合條件的候選股。")
        return

    print("\n📋 今日盤中監控名單：", flush=True)
    stock_lines = []
    for base in sorted(candidates.values(), key=lambda x: x["code"]):
        line = f"• {base['code']} {base['name']} [{base['setup_type']}] | 昨收: {base['prev_close']:.2f} | 5日均量: {int(base['vol_ma5'])} 張"
        print("  " + line, flush=True)
        stock_lines.append(f"{base['code']} {base['name']}({base['setup_type'][:4]})")

    start_msg = (
        f"✅ [GitHub Actions 全自動掃描] 今日監控 {len(candidates)} 檔候選股：\n"
        + "、".join(stock_lines)
    )
    if len(start_msg) > 1900:
        start_msg = start_msg[:1900] + "..."
    send_discord_notify(start_msg)

    session = create_twse_session()
    alerted_today: set = set()

    while True:
        now_t = now_tw().time()
        if now_t < time(8, 45) or now_t > time(13, 35):
            print(f"[{now_tw().strftime('%H:%M:%S')}] 非盤中時段，執行單次測試掃描後結束。", flush=True)
            scan_intraday_once(session, candidates, alerted_today)
            break

        if now_t < time(9, 0):
            time_mod.sleep(15)
            continue

        total_vol = scan_intraday_once(session, candidates, alerted_today)

        if now_t >= time(9, 20) and total_vol == 0:
            msg = "📅 今日台股休市（無成交量），掃描器自動結束。"
            print(msg, flush=True)
            send_discord_notify(msg)
            break

        time_mod.sleep(SCAN_INTERVAL_SEC)

    end_msg = f"🏁 [{now_tw().strftime('%H:%M:%S')}] 今日盤中掃描結束，共觸發 {len(alerted_today)} 檔訊號。"
    print(end_msg, flush=True)
    send_discord_notify(end_msg)


if __name__ == "__main__":
    main()
