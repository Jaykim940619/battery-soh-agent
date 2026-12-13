"""방전 초기 600초의 전압·온도 곡선을 10초 간격으로 뽑아 CSV 한 개로 저장. 특성 탐색용."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from soh_agent.data import BATTERIES, find_kaggle_root

GRID = np.arange(0, 601, 10.0)


def export(src, out):
    root = find_kaggle_root(src)
    meta = pd.read_csv(root / "metadata.csv")
    meta = meta[(meta["type"] == "discharge") & meta["battery_id"].isin(BATTERIES)].copy()
    meta["Capacity"] = pd.to_numeric(meta["Capacity"], errors="coerce")
    meta = meta.dropna(subset=["Capacity"])
    rows = []
    for battery_id, grp in meta.groupby("battery_id", sort=True):
        for n, m in enumerate(grp.itertuples(), 1):
            d = pd.read_csv(root / "data" / m.filename).dropna(
                subset=["Time", "Voltage_measured", "Temperature_measured"])
            t = d["Time"].to_numpy(float)
            t = t - t[0]
            row = {"배터리": battery_id, "사이클": n, "용량": float(m.Capacity),
                   "방전시간": float(t[-1]), "샘플수": len(d)}
            v = np.interp(GRID, t, d["Voltage_measured"].to_numpy(float))
            temp = np.interp(GRID, t, d["Temperature_measured"].to_numpy(float))
            cur = np.interp(GRID, t, d["Current_measured"].to_numpy(float)) if "Current_measured" in d else GRID * np.nan
            for g, a, b, c in zip(GRID.astype(int), v, temp, cur):
                row[f"V{g}"], row[f"T{g}"], row[f"I{g}"] = a, b, c
            rows.append(row)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{len(rows)}행 저장: {out}")


if __name__ == "__main__":
    export(sys.argv[1] if len(sys.argv) > 1 else "data", "data/early_curves.csv")
