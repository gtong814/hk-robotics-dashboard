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
    ("6810", "商米科技-W", "AI晶片", 1.5),
    ("1392", "海清智元", "AI晶片", 1.5),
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

FALLBACK_JSON_SOURCES = [
    "https://gtong814.github.io/hk-robotics-dashboard/data/latest.json",
]


def _norm4(val) -> str:
    s = str(val or "").strip().upper()
    if s.endswith(".HK"):
        s = s[:-3]
    digits = "".join(ch for ch in s if ch.isdigit())
    return digits[-4:].zfill(4) if digits else ""


def _to_float(val):
    if val is None or val == "":
        return None
    try:
        n = float(val)
        return None if (np.isnan(n) or np.isinf(n)) else round(n, 2)
    except Exception:
        return None


def _to_millions(val):
    if val is None or val == "":
        return None
    try:
        n = float(val)
        if np.isnan(n) or np.isinf(n):
            return None
        return round(n / 1_000_000.0, 2)
    except Exception:
        return None


def _extract_flow(item: dict):
    f5 = None
    f20 = None

    for k in ("north_flow_5d", "southNet", "south_net", "northbound_net", "flow5", "flow_5"):
        if k in item and item[k] is not None:
            f5 = _to_millions(item[k]) if k in ("southNet", "south_net", "northbound_net") else _to_float(item[k])
            break

    for k in ("foreign_flow_5d", "instNet", "inst_net", "institution_net", "flow20", "flow_20"):
        if k in item and item[k] is not None:
            f20 = _to_millions(item[k]) if k in ("instNet", "inst_net", "institution_net") else _to_float(item[k])
            break

    return f5, f20


def _collect_records(data):
    records = []
    if isinstance(data, dict):
        for key in ("stocks", "rows", "data", "items", "constituents"):
            val = data.get(key)
            if isinstance(val, list):
                records.extend(val)
            elif isinstance(val, dict):
                for k, v in val.items():
                    if isinstance(v, dict):
                        records.append({"code": k, **v})
        if isinstance(data.get("flows"), dict):
            for k, v in data["flows"].items():
                if isinstance(v, dict):
                    records.append({"code": k, **v})
        for k, v in data.items():
            c4 = _norm4(k)
            if c4 and isinstance(v, dict):
                records.append({"code": k, **v})
    elif isinstance(data, list):
        records.extend(data)
    return records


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

        for rec in _collect_records(data):
            if not isinstance(rec, dict):
                continue
            c4 = _norm4(rec.get("code_4") or rec.get("code_5") or rec.get("code") or rec.get("ticker") or rec.get("symbol"))
            if not c4:
                continue
            f5, f20 = _extract_flow(rec)
            prev = flow_map.get(c4, {"flow5": None, "flow20": None})
            flow_map[c4] = {
                "flow5": prev["flow5"] if prev["flow5"] is not None else f5,
                "flow20": prev["flow20"] if prev["flow20"] is not None else f20,
            }
    return flow_map


def fetch_fallback_stock_map() -> dict:
    fallback = {}
    for url in FALLBACK_JSON_SOURCES:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for rec in _collect_records(data):
                if not isinstance(rec, dict):
                    continue
                c4 = _norm4(rec.get("code_4") or rec.get("code_5") or rec.get("code"))
                if c4:
                    fallback[c4] = rec
        except Exception as e:
            print(f"[FALLBACK SKIP] {url}: {e}")
    return fallback


def download_hk_history(c4: str):
    num_s = str(int(c4)) if c4.isdigit() else c4
    candidates = [f"{num_s}.HK", f"{c4.zfill(5)}.HK", f"{c4}.HK"]
    seen = []
    for t in candidates:
        if t not in seen:
            seen.append(t)
    for ticker in seen:
        try:
            df = yf.download(
                ticker,
                period="18mo",
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
                group_by="column",
            )
            if df is None or df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna(subset=["Close", "Volume"])
            if len(df) >= 5:
                return df, ticker
        except Exception:
            continue
    return None, seen[0]


def download_benchmark_close(ticker="^HSI"):
    try:
        df = yf.download(
            ticker,
            period="18mo",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
            group_by="column",
        )
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df["Close"].dropna().astype(float)
    except Exception:
        return None


def calc_rs_50d(close: pd.Series, bench_close: pd.Series, period: int = 50):
    if bench_close is None or len(close) <= period or len(bench_close) <= period:
        return None
    aligned = pd.concat([close.rename("base"), bench_close.rename("bench")], axis=1).dropna()
    if len(aligned) <= period:
        return None
    base_ret = aligned["base"].iloc[-1] / aligned["base"].iloc[-1 - period]
    bench_ret = aligned["bench"].iloc[-1] / aligned["bench"].iloc[-1 - period]
    if bench_ret == 0:
        return None
    return round(((base_ret / bench_ret) - 1.0) * 100.0, 2)


def calc_stage2_vcp(close: pd.Series, high: pd.Series, low: pd.Series, vol: pd.Series):
    last = float(close.iloc[-1])
    ma20 = float(close.rolling(20).mean().iloc[-1]) if len(close) >= 20 else last
    ma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else ma20
    ma150 = float(close.rolling(150).mean().iloc[-1]) if len(close) >= 150 else None
    ma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None

    ma150_up = bool(
        ma150 is not None
        and len(close) >= 170
        and close.rolling(150).mean().iloc[-1] > close.rolling(150).mean().iloc[-20]
    )
    ma200_up = bool(
        ma200 is not None
        and len(close) >= 220
        and close.rolling(200).mean().iloc[-1] > close.rolling(200).mean().iloc[-20]
    )

    win_52 = min(len(close), 252)
    low_52 = float(low.iloc[-win_52:].min())
    high_52 = float(high.iloc[-win_52:].max())
    above_low_pct = ((last / low_52) - 1.0) * 100.0 if low_52 > 0 else 0.0
    below_high_pct = ((high_52 / last) - 1.0) * 100.0 if last > 0 else 999.0

    stage2 = bool(
        ma150 is not None
        and ma200 is not None
        and last > ma50
        and last > ma150
        and last > ma200
        and ma50 > ma150
        and ma150_up
        and (ma200_up or last > ma20)
        and above_low_pct >= 25.0
        and below_high_pct <= 25.0
    )

    vcp = False
    vcp_contraction_pct = None
    if len(close) >= 60:
        r_early = ((high.iloc[-60:-30].max() - low.iloc[-60:-30].min()) / close.iloc[-60:-30].mean()) * 100.0
        r_late = ((high.iloc[-30:].max() - low.iloc[-30:].min()) / close.iloc[-30:].mean()) * 100.0
        vol_ma20 = float(vol.rolling(20).mean().iloc[-1]) if len(vol) >= 20 else float(vol.mean())
        vol_5d = float(vol.iloc[-5:].mean()) if len(vol) >= 5 else float(vol.iloc[-1])
        if r_early > 0:
            vcp_contraction_pct = round(((r_early - r_late) / r_early) * 100.0, 1)
        vcp = bool(r_early > r_late * 1.25 and r_late <= 22.0 and vol_ma20 > 0 and vol_5d <= vol_ma20 * 1.05)

    return stage2, vcp, vcp_contraction_pct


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
    fallback_map = fetch_fallback_stock_map()
    bench_close = download_benchmark_close("^HSI")
    rows = []
    matched = 0
    yf_ok = 0

    for code_4, name, sector, weight in CONSTITUENTS:
        c4 = _norm4(code_4)
        pair = flow_map.get(c4, {"flow5": None, "flow20": None})
        fb = fallback_map.get(c4, {})

        f5 = pair["flow5"] if pair["flow5"] is not None else _to_float(fb.get("flow5"))
        f20 = pair["flow20"] if pair["flow20"] is not None else _to_float(fb.get("flow20"))
        if f5 is not None or f20 is not None:
            matched += 1

        df, used_ticker = download_hk_history(c4)
        if df is not None:
            yf_ok += 1
            close = df["Close"].astype(float)
            high = df["High"].astype(float) if "High" in df else close
            low = df["Low"].astype(float) if "Low" in df else close
            vol = df["Volume"].astype(float)

            last_c = float(close.iloc[-1])
            prev_c = float(close.iloc[-2]) if len(close) >= 2 else last_c
            chg_1d = ((last_c / prev_c) - 1.0) * 100.0 if prev_c > 0 else 0.0
            chg_5d = ((last_c / float(close.iloc[-6])) - 1.0) * 100.0 if len(close) >= 6 else None
            chg_20d = ((last_c / float(close.iloc[-21])) - 1.0) * 100.0 if len(close) >= 21 else None

            sata, bias20, vratio, bo20, signal = calc_sata(close, vol)
            stage2, vcp, vcp_pct = calc_stage2_vcp(close, high, low, vol)
            rs_50d = calc_rs_50d(close, bench_close, 50)

            rows.append({
                "code_4": c4,
                "code_5": c4.zfill(5),
                "yf_ticker": used_ticker,
                "name": name,
                "sector": sector,
                "weight_pct": weight,
                "close": round(last_c, 3),
                "chg_1d": round(chg_1d, 2),
                "chg_5d": round(chg_5d, 2) if chg_5d is not None else None,
                "chg_20d": round(chg_20d, 2) if chg_20d is not None else None,
                "ma20_bias": bias20,
                "vol_ratio": vratio,
                "rs_50d": rs_50d,
                "sata_score": sata,
                "flow5": f5,
                "flow20": f20,
                "breakout_20d": bo20,
                "stage2": stage2,
                "vcp": vcp,
                "vcp_contraction_pct": vcp_pct,
                "signal": signal,
            })
        else:
            print(f"[FALLBACK] {c4} ({name}): yfinance empty")
            close_fb = fb.get("close") if fb.get("close") is not None else fb.get("price")
            rows.append({
                "code_4": c4,
                "code_5": c4.zfill(5),
                "yf_ticker": f"{c4.zfill(5)}.HK",
                "name": name,
                "sector": sector,
                "weight_pct": weight,
                "close": _to_float(close_fb),
                "chg_1d": _to_float(fb.get("chg_1d")),
                "chg_5d": _to_float(fb.get("chg_5d")),
                "chg_20d": _to_float(fb.get("chg_20d")),
                "ma20_bias": _to_float(fb.get("ma20_bias")),
                "vol_ratio": _to_float(fb.get("vol_ratio")),
                "rs_50d": _to_float(fb.get("rs_50d")),
                "sata_score": _to_float(fb.get("sata_score")) or 0.0,
                "flow5": f5,
                "flow20": f20,
                "breakout_20d": bool(fb.get("breakout_20d", False)),
                "stage2": bool(fb.get("stage2", False)),
                "vcp": bool(fb.get("vcp", False)),
                "vcp_contraction_pct": _to_float(fb.get("vcp_contraction_pct")),
                "signal": fb.get("signal") or "WEAK",
            })

    valid_rows = [r for r in rows if r["close"] is not None]
    valid = len(valid_rows)
    above_ma20 = sum(1 for r in valid_rows if (r["ma20_bias"] or 0) > 0)
    bo_cnt = sum(1 for r in valid_rows if r["breakout_20d"])
    stage2_cnt = sum(1 for r in valid_rows if r["stage2"])
    vcp_cnt = sum(1 for r in valid_rows if r["vcp"])
    avg_sata = float(np.mean([r["sata_score"] for r in valid_rows])) if valid else 0.0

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
            "stage2_count": stage2_cnt,
            "vcp_count": vcp_cnt,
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
    print(f"Saved {len(rows)} rows (yf_ok={yf_ok}/43, valid={valid}, Stage2={stage2_cnt}, VCP={vcp_cnt}, flows matched={matched})")


if __name__ == "__main__":
    main()
