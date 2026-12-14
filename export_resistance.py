"""모든 방전 사이클의 초기 구간을 방전량(Ah) 격자로 뽑아 CSV 한 개로 저장. 모델 개발용.

격자점마다 전압 V, 셀 온도 T를 기록하고 휴지 전압, 전류, 정전류 비율을 함께 남긴다.
저항 (V_rest - V) / I 와 아레니우스 보정은 모델 쪽에서 계산한다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from soh_agent.data import find_kaggle_root

GRID = np.round(np.arange(0.02, 0.801, 0.02), 2)
CC_TOL = 0.05


def cycle_row(path):
    d = pd.read_csv(path).dropna(subset=["Time", "Voltage_measured", "Current_measured",
                                         "Temperature_measured"])
    if len(d) < 10:
        return None
    t = d["Time"].to_numpy(float)
    cur = np.abs(d["Current_measured"].to_numpy(float))
    v = d["Voltage_measured"].to_numpy(float)
    temp = d["Temperature_measured"].to_numpy(float)
    load = np.where(cur > 0.5 * np.percentile(cur, 95))[0]
    if len(load) < 5:
        return None
    a, b = load[0], load[-1]
    med = float(np.median(cur[load]))
    seg = slice(a, b + 1)
    ts, cs = t[seg] - t[a], cur[seg]
    q = np.concatenate([[0.0], np.cumsum(0.5 * (cs[1:] + cs[:-1]) * np.diff(ts))]) / 3600.0
    row = {
        "전류": med,
        "정전류비율": float(np.mean(np.abs(cs - med) <= CC_TOL * med)),
        "휴지전압": float(v[:a].mean()) if a > 0 else np.nan,
        "휴지샘플수": int(a),
        "시작온도": float(temp[a]),
        "부하시간": float(ts[-1]),
        "총방전량": float(q[-1]),
        "샘플간격": float(np.median(np.diff(t))),
    }
    inside = GRID <= q[-1]
    vq = np.where(inside, np.interp(GRID, q, v[seg]), np.nan)
    tq = np.where(inside, np.interp(GRID, q, temp[seg]), np.nan)
    for g, x, y in zip(GRID, vq, tq):
        row[f"V{g:.2f}"], row[f"T{g:.2f}"] = x, y
    return row


def export(src, out):
    root = find_kaggle_root(src)
    meta = pd.read_csv(root / "metadata.csv")
    meta = meta[meta["type"] == "discharge"].copy()
    meta["Capacity"] = pd.to_numeric(meta["Capacity"], errors="coerce")
    rows = []
    for battery_id, grp in meta.groupby("battery_id", sort=True):
        for n, m in enumerate(grp.itertuples(), 1):
            r = cycle_row(root / "data" / m.filename)
            if r:
                rows.append({"배터리": battery_id, "사이클": n, "주변온도": m.ambient_temperature,
                             "용량": m.Capacity, **r})
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False, encoding="utf-8-sig", float_format="%.5f")
    print(f"{len(df)}행, 셀 {df['배터리'].nunique()}개 저장: {out}")


if __name__ == "__main__":
    export(sys.argv[1] if len(sys.argv) > 1 else "data", "data/resistance_curves.csv")
