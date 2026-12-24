import json
import os
import urllib.request
from datetime import datetime
import numpy as np
import pandas as pd
import pytz
import yfinance as yf

CONSTITUENTS = [
    ("9880", "優必選", "本體", 6.0),
    ("2432", "越疆", "本體", 3.5),
    ("2590", "極智嘉-W", "本體", 3.5),
    ("3275", "微億智造", "本體", 2.0),
    ("6600", "臥安機械人", "本體", 2.0),
    ("2563", "樂動機器人", "本體", 1.5),
    ("2252", "微創機器人-B", "本體", 2.5),
    ("2675", "精鋒醫療-B", "本體", 1.5),
    ("3952", "來福諧波", "零部件", 3.5),
    ("2050", "三花智控", "零部件", 4.5),
    ("2692", "兆威機電", "零部件", 2.0),
    ("0179", "德昌電機控股", "零部件", 3.0),
    ("0425", "敏實集團", "零部件", 3.0),
    ("0558", "力勁科技", "零部件", 2.0),
    ("1316", "耐世特", "零部件", 1.5),
    ("1286", "鷹普精密", "零部件", 1.5),
    ("2498", "速騰聚創", "感測器", 4.0),
    ("2525", "禾賽-W", "感測器", 3.5),
    ("2382", "舜宇光學科技", "感測器", 4.5),
    ("2018", "瑞聲科技", "感測器", 3.5),
    ("1478", "丘鈦科技", "感測器", 1.5),
    ("1415", "高偉電子", "感測器", 1.5),
    ("6088", "鴻騰精密", "感測器", 1.5),
    ("9660", "地平線機器人-W", "AI晶片", 5.0),
    ("2533", "黑芝麻智能", "AI晶片", 2.5),
    ("0020", "商湯-W", "AI晶片", 3.0),
    ("0068", "群核科技", "AI晶片", 1.5),
    ("2121", "創新奇智", "AI晶片", 1.5),
    ("6682", "第四範式", "AI晶片", 1.5),
    ("1651", "津上機床中國", "自動化", 2.5),
    ("1882", "海天國際", "自動化", 2.5),
    ("1157", "中聯重科", "自動化", 2.5),
    ("0631", "三一國際", "自動化", 2.0),
    ("0285", "比亞迪電子", "自動化", 3.0),
    ("9868", "小鵬汽車-W", "跨界生態", 4.0),
    ("1810", "小米集團-W", "跨界生態", 5.0),
    ("2015", "理想汽車-W", "跨界生態", 3.5),
    ("0175", "吉利汽車", "跨界生態", 2.5),
    ("1211", "比亞迪股份", "跨界生態", 3.5),
    ("0697", "首程控股", "跨界生態", 3.5),
    ("0992", "聯想集團", "跨界生態", 2.5),
]

FLOW_SOURCES = [
    "https://gtong814.github.io/hk-breakout-resonance-dashboard/data/radar_flows.json",
    "https://gtong814.github.io/hk-ccass-dashboard2/data/latest.json",
]


def _norm4(val) -> str:
    digits = "".join(ch for ch in str(val or "") if ch.isdigit())
    return digits[-4:].zfill(4) if digits else ""


def _to_float(val):
    if val is None or val == "":
        return None
    try:
        n = float(val)
        return None if (np.isnan(n) or np.isinf(n)) else round(n, 2)
    except Exception:
        return None


def _extract_flow(item: dict):
    f5 = item.get("flow5", item.get("flow_5", item.get("net_flow_5d", item.get("ccass_flow5"))))
    f20 = item.get("flow20", item.get("flow_20", item.get("net_flow_20d", item.get("ccass_flow20"))))
    return _to_float(f5), _to_float(f20)


def fetch_flow_map() -> dict:
    flow_map = {}
    for url in FLOW_SOURCES:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"[FLOW SKIP] {url}: {e}")
            continue

        records = []
        if isinstance(data, dict):
            for key in ("stocks", "rows", "data"):
                if isinstance(data.get(key), list):
                    records = data[key]
                    break
            else:
                for k, v in data.items():
                    c4 = _norm4(k)
                    if c4 and isinstance(v, dict):
                        f5, f20 = _extract_flow(v)
                        records.append({"code_4": c4, "flow5": f5, "flow20": f20})
        elif isinstance(data, list):
            records = data

        for rec in records:
            if not isinstance(rec, dict):
                continue
            c4 = _norm4(rec.get("code_4") or rec.get("code_5") or rec.get("code") or rec.get("ticker"))
            if not c4:
                continue
            f5, f20 = _extract_flow(rec)
            prev = flow_map.get(c4, {"flow5": None, "flow20": None})
            flow_map[c4] = {
                "flow5": f5 if f5 is not None else prev["flow5"],
                "flow20": f20 if f20 is not None else prev["flow20"],
            }
    return flow_map


def calc_sata(close: pd.Series, vol: pd.Series):
    last = float(close.iloc[-1])
    ma20 = float(close.rolling(20).mean().iloc[-1]) if len(close) >= 20 else last
    ma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else ma20
    ma150 = float(close.rolling(150).mean().iloc[-1]) if len(close) >= 150 else ma50
    ma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else ma150

    score = 0.0
    if last > ma20:
        score += 20
    if last > ma50:
        score += 20
    if last > ma150:
        score += 25
    if last > ma200:
        score += 20

    chg_20d = ((last / float(close.iloc[-21])) - 1.0) * 100.0 if len(close) >= 21 else 0.0
    vol_ma20 = float(vol.rolling(20).mean().iloc[-1]) if len(vol) >= 20 else float(vol.iloc[-1])
    vol_ratio = (float(vol.iloc[-1]) / vol_ma20) if vol_ma20 > 0 else 1.0

    if chg_20d > 0:
        score += 10
    if vol_ratio >= 1.2:
        score += 5

    ma20_bias = ((last / ma20) - 1.0) * 100.0 if ma20 > 0 else 0.0
    high_20d = float(close.iloc[-21:-1].max()) if len(close) >= 22 else last
    breakout_20d = bool(last > high_20d)

    if breakout_20d and vol_ratio >= 1.3:
        signal = "STRONG_BREAKOUT"
    elif last > ma20 and chg_20d > 0 and vol_ratio >= 1.0:
        signal = "RESONANCE_BUY"
    elif last > ma20:
        signal = "WATCH"
    else:
        signal = "WEAK"

    return round(min(score, 100.0), 1), round(ma20_bias, 2), round(vol_ratio, 2), breakout_20d, signal


def main():
    os.makedirs("data", exist_ok=True)
    hkt = pytz.timezone("Asia/Hong_Kong")
    now_hkt = datetime.now(hkt)

    flow_map = fetch_flow_map()
    rows = []
    matched = 0

    for code_4, name, sector, weight in CONSTITUENTS:
        yf_ticker = f"{int(code_4)}.HK"
        try:
            df = yf.download(yf_ticker, period="18mo", interval="1d", auto_adjust=True, progress=False)
            if df is None or df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna(subset=["Close", "Volume"])
            if len(df) < 5:
                continue

            close = df["Close"].astype(float)
            vol = df["Volume"].astype(float)
            last_c = float(close.iloc[-1])
            prev_c = float(close.iloc[-2]) if len(close) >= 2 else last_c
            chg_1d = ((last_c / prev_c) - 1.0) * 100.0 if prev_c > 0 else 0.0
            chg_5d = ((last_c / float(close.iloc[-6])) - 1.0) * 100.0 if len(close) >= 6 else None
            chg_20d = ((last_c / float(close.iloc[-21])) - 1.0) * 100.0 if len(close) >= 21 else None

            sata, bias20, vratio, bo20, signal = calc_sata(close, vol)
            pair = flow_map.get(_norm4(code_4), {"flow5": None, "flow20": None})
            if pair["flow5"] is not None or pair["flow20"] is not None:
                matched += 1

            rows.append({
                "code_4": code_4,
                "code_5": code_4.zfill(5),
                "name": name,
                "sector": sector,
                "weight_pct": weight,
                "close": round(last_c, 3),
                "chg_1d": round(chg_1d, 2),
                "chg_5d": round(chg_5d, 2) if chg_5d is not None else None,
                "chg_20d": round(chg_20d, 2) if chg_20d is not None else None,
                "ma20_bias": bias20,
                "vol_ratio": vratio,
                "sata_score": sata,
                "flow5": pair["flow5"],
                "flow20": pair["flow20"],
                "breakout_20d": bo20,
                "signal": signal,
            })
        except Exception as e:
            print(f"[SKIP] {code_4}: {e}")

    valid = len(rows)
    above_ma20 = sum(1 for r in rows if (r["ma20_bias"] or 0) > 0)
    bo_cnt = sum(1 for r in rows if r["breakout_20d"])
    avg_sata = float(np.mean([r["sata_score"] for r in rows])) if valid else 0.0

    def w_avg(key):
        pairs = [(r[key], r["weight_pct"]) for r in rows if r[key] is not None]
        if not pairs:
            return None
        w_sum = sum(w for _, w in pairs)
        return round(sum(v * w for v, w in pairs) / w_sum, 2) if w_sum else None

    payload = {
        "as_of_constituents": now_hkt.strftime("%Y-%m-%d"),
        "updated_at_hkt": now_hkt.strftime("%Y-%m-%d %H:%M:%S HKT"),
        "flows_loaded": matched > 0,
        "summary": {
            "above_ma20_count": above_ma20,
            "valid_stocks": valid,
            "breadth_ma20_pct": round((above_ma20 / valid) * 100, 1) if valid else 0.0,
            "breakout_20d_count": bo_cnt,
            "avg_sata_score": round(avg_sata, 1),
            "weighted_chg_1d": w_avg("chg_1d"),
            "weighted_chg_5d": w_avg("chg_5d"),
            "weighted_chg_20d": w_avg("chg_20d"),
            "weighted_flow5": w_avg("flow5"),
            "weighted_flow20": w_avg("flow20"),
        },
        "rows": rows,
    }

    with open("data/robotics_dashboard.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Saved {valid} rows to data/robotics_dashboard.json (flows matched: {matched})")


if __name__ == "__main__":
    main()
