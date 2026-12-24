import json
import os
import urllib.request
from datetime import datetime
import numpy as np
import pandas as pd
import pytz
import yfinance as yf

ROBOTICS_STOCKS = [
    ("09880.HK", "優必選", "機械人本體"),
    ("02432.HK", "越疆", "機械人本體"),
    ("02590.HK", "極智嘉-W", "機械人本體"),
    ("03275.HK", "微億智造", "機械人本體"),
    ("06600.HK", "臥安機械人", "機械人本體"),
    ("02563.HK", "樂動機器人", "機械人本體"),
    ("02252.HK", "微創機器人-B", "機械人本體"),
    ("02675.HK", "精鋒醫療-B", "機械人本體"),
    ("03952.HK", "來福諧波", "核心零部件"),
    ("02050.HK", "三花智控", "核心零部件"),
    ("02692.HK", "兆威機電", "核心零部件"),
    ("00179.HK", "德昌電機控股", "核心零部件"),
    ("00425.HK", "敏實集團", "核心零部件"),
    ("00558.HK", "力勁科技", "核心零部件"),
    ("01316.HK", "耐世特", "核心零部件"),
    ("01286.HK", "鷹普精密", "核心零部件"),
    ("02498.HK", "速騰聚創", "感測器與視覺"),
    ("02525.HK", "禾賽-W", "感測器與視覺"),
    ("02382.HK", "舜宇光學科技", "感測器與視覺"),
    ("02018.HK", "瑞聲科技", "感測器與視覺"),
    ("01478.HK", "丘鈦科技", "感測器與視覺"),
    ("01415.HK", "高偉電子", "感測器與視覺"),
    ("06088.HK", "鴻騰精密", "感測器與視覺"),
    ("09660.HK", "地平線機器人-W", "AI晶片與算法"),
    ("02533.HK", "黑芝麻智能", "AI晶片與算法"),
    ("00020.HK", "商湯-W", "AI晶片與算法"),
    ("00068.HK", "群核科技", "AI晶片與算法"),
    ("02121.HK", "創新奇智", "AI晶片與算法"),
    ("06682.HK", "第四範式", "AI晶片與算法"),
    ("06810.HK", "商米科技-W", "AI晶片與算法"),
    ("01392.HK", "海清智元", "AI晶片與算法"),
    ("01651.HK", "津上機床中國", "工業自動化"),
    ("01882.HK", "海天國際", "工業自動化"),
    ("01157.HK", "中聯重科", "工業自動化"),
    ("00631.HK", "三一國際", "工業自動化"),
    ("00285.HK", "比亞迪電子", "工業自動化"),
    ("09868.HK", "小鵬汽車-W", "跨界生態與巨頭"),
    ("01810.HK", "小米集團-W", "跨界生態與巨頭"),
    ("02015.HK", "理想汽車-W", "跨界生態與巨頭"),
    ("00175.HK", "吉利汽車", "跨界生態與巨頭"),
    ("01211.HK", "比亞迪股份", "跨界生態與巨頭"),
    ("00697.HK", "首程控股", "跨界生態與巨頭"),
    ("00992.HK", "聯想集團", "跨界生態與巨頭"),
]

CCASS_FLOW_URL = "https://gtong814.github.io/hk-ccass-dashboard2/data/latest.json"


def _norm_code4(val) -> str:
    digits = "".join(ch for ch in str(val or "") if ch.isdigit())
    return digits[-4:].zfill(4) if digits else ""


def _to_float_or_none(val):
    if val is None or val == "":
        return None
    try:
        num = float(val)
        return None if (np.isnan(num) or np.isinf(num)) else round(num, 2)
    except Exception:
        return None


def _extract_flow_pair(item: dict):
    f5 = item.get("flow5", item.get("flow_5", item.get("net_flow_5d", item.get("ccass_flow5"))))
    f20 = item.get("flow20", item.get("flow_20", item.get("net_flow_20d", item.get("ccass_flow20"))))
    return _to_float_or_none(f5), _to_float_or_none(f20)


def fetch_ccass_flow_map() -> dict:
    flow_map = {}
    try:
        req = urllib.request.Request(CCASS_FLOW_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"[FLOW SKIP] {CCASS_FLOW_URL}: {e}")
        return flow_map

    records = []
    if isinstance(data, dict):
        for key in ("stocks", "rows", "data"):
            if isinstance(data.get(key), list):
                records = data[key]
                break
        else:
            for k, v in data.items():
                code4 = _norm_code4(k)
                if code4 and isinstance(v, dict):
                    f5, f20 = _extract_flow_pair(v)
                    records.append({"code_4": code4, "flow5": f5, "flow20": f20})
    elif isinstance(data, list):
        records = data

    for rec in records:
        if not isinstance(rec, dict):
            continue
        code4 = _norm_code4(rec.get("code_4") or rec.get("code_5") or rec.get("code") or rec.get("ticker"))
        if not code4:
            continue
        f5, f20 = _extract_flow_pair(rec)
        prev = flow_map.get(code4, {"flow5": None, "flow20": None})
        flow_map[code4] = {
            "flow5": f5 if f5 is not None else prev["flow5"],
            "flow20": f20 if f20 is not None else prev["flow20"],
        }
    return flow_map


def to_yf_ticker(code: str) -> str:
    num = code.replace(".HK", "")
    if len(num) == 5 and num.startswith("0"):
        num = num[1:]
    return f"{num}.HK"


def safe_float(val, digits=2):
    try:
        if val is None or pd.isna(val) or np.isinf(val):
            return None
        return round(float(val), digits)
    except Exception:
        return None


def analyze_stock(code: str, name: str, sector: str):
    yf_code = to_yf_ticker(code)
    try:
        df = yf.download(yf_code, period="18mo", interval="1d", auto_adjust=True, progress=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(subset=["Close", "Volume"]).copy()
        if len(df) < 5:
            return None

        close = df["Close"].astype(float)
        vol = df["Volume"].astype(float)

        last_close = float(close.iloc[-1])
        prev_close = float(close.iloc[-2]) if len(close) >= 2 else last_close
        chg_1d = ((last_close / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0
        chg_5d = ((last_close / float(close.iloc[-6])) - 1.0) * 100.0 if len(close) >= 6 else None
        chg_20d = ((last_close / float(close.iloc[-21])) - 1.0) * 100.0 if len(close) >= 21 else None

        ema10 = float(close.ewm(span=10, adjust=False).mean().iloc[-1])
        ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
        sma150 = float(close.rolling(150).mean().iloc[-1]) if len(close) >= 150 else None
        sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None
        sma250 = float(close.rolling(250).mean().iloc[-1]) if len(close) >= 250 else None

        vol_last = float(vol.iloc[-1])
        vol_ma20 = float(vol.rolling(20).mean().iloc[-1]) if len(vol) >= 20 else vol_last
        vol_ratio = (vol_last / vol_ma20) if vol_ma20 > 0 else 1.0
        turnover_m = (last_close * vol_last) / 1_000_000.0

        above_e10 = last_close > ema10
        above_e20 = last_close > ema20
        above_s150 = (last_close > sma150) if sma150 is not None else False
        above_s200 = (last_close > sma200) if sma200 is not None else False

        if above_e10 and above_e20 and above_s150 and above_s200 and vol_ratio >= 1.4:
            signal = "放量強勢"
        elif above_e10 and above_e20 and above_s150:
            signal = "多頭排列"
        elif above_e10 and above_e20:
            signal = "短線轉強"
        elif not above_e10 and not above_e20 and sma150 is not None and not above_s150:
            signal = "弱勢整理"
        else:
            signal = "震盪觀察"

        return {
            "code": code,
            "yf_code": yf_code,
            "name": name,
            "sector": sector,
            "price": safe_float(last_close, 3),
            "chg_1d": safe_float(chg_1d, 2),
            "chg_5d": safe_float(chg_5d, 2),
            "chg_20d": safe_float(chg_20d, 2),
            "vol_ratio": safe_float(vol_ratio, 2),
            "turnover_m": safe_float(turnover_m, 1),
            "ema10": safe_float(ema10, 3),
            "ema20": safe_float(ema20, 3),
            "sma150": safe_float(sma150, 3),
            "sma200": safe_float(sma200, 3),
            "sma250": safe_float(sma250, 3),
            "flow5": None,
            "flow20": None,
            "signal": signal,
            "date": df.index[-1].strftime("%Y-%m-%d"),
        }
    except Exception as e:
        print(f"[SKIP] {code} ({name}): {e}")
        return None


def main():
    os.makedirs("data", exist_ok=True)
    rows = []
    for code, name, sector in ROBOTICS_STOCKS:
        item = analyze_stock(code, name, sector)
        if item:
            rows.append(item)

    flow_map = fetch_ccass_flow_map()
    matched = 0
    for r in rows:
        code4 = _norm_code4(r.get("code"))
        pair = flow_map.get(code4)
        if pair:
            r["flow5"] = pair["flow5"]
            r["flow20"] = pair["flow20"]
            if pair["flow5"] is not None or pair["flow20"] is not None:
                matched += 1

    rows.sort(key=lambda x: (x["chg_1d"] if x["chg_1d"] is not None else -999), reverse=True)

    hkt = pytz.timezone("Asia/Hong_Kong")
    payload = {
        "updated_at": datetime.now(hkt).strftime("%Y-%m-%d %H:%M:%S HKT"),
        "flows_loaded": matched > 0,
        "count": len(rows),
        "stocks": rows,
    }

    with open("data/latest.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Done! Saved {len(rows)} stocks (flows matched: {matched})")


if __name__ == "__main__":
    main()
