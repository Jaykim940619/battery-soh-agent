"""전체 셀의 방전 조건을 조사한다. 사이클마다 전류가 일정했는지(정전류) 판정해 셀 단위로 요약."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from soh_agent.data import find_kaggle_root

CC_TOL = 0.05


def cycle_stats(path):
    d = pd.read_csv(path).dropna(subset=["Time", "Voltage_measured", "Current_measured"])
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
    span = cur[a:b + 1]
    return {
        "전류": med,
        "정전류비율": float(np.mean(np.abs(span - med) <= CC_TOL * med)),
        "부하시간": float(t[b] - t[a]),
        "시작전압": float(v[:a].mean()) if a > 0 else float(v[0]),
        "종료전압": float(v[b]),
        "평균온도": float(temp[a:b + 1].mean()),
        "샘플간격": float(np.median(np.diff(t))),
    }


def survey(src, out):
    root = find_kaggle_root(src)
    meta = pd.read_csv(root / "metadata.csv")
    meta = meta[meta["type"] == "discharge"].copy()
    meta["Capacity"] = pd.to_numeric(meta["Capacity"], errors="coerce")
    rows = []
    for m in meta.itertuples():
        s = cycle_stats(root / "data" / m.filename)
        if s:
            rows.append({"배터리": m.battery_id, "주변온도": m.ambient_temperature, "용량": m.Capacity, **s})
    cyc = pd.DataFrame(rows)
    cyc["정전류"] = cyc["정전류비율"] >= 0.95
    g = cyc.groupby("배터리")
    summary = pd.DataFrame({
        "사이클수": g.size(),
        "주변온도": g["주변온도"].median(),
        "전류중앙": g["전류"].median().round(2),
        "전류종류": g["전류"].agg(lambda x: " ".join(f"{c:g}" for c in sorted(set(x.round(0))))),
        "정전류사이클비율": g["정전류"].mean().round(2),
        "용량결측": g["용량"].agg(lambda x: int(x.isna().sum())),
        "용량처음": g["용량"].first().round(3),
        "용량최소": g["용량"].min().round(3),
        "용량최대": g["용량"].max().round(3),
        "종료전압": g["종료전압"].median().round(2),
        "셀온도": g["평균온도"].median().round(1),
        "샘플간격": g["샘플간격"].median().round(1),
    })
    summary.to_csv(out, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(summary.to_string())
    print(f"\n저장: {out}")


if __name__ == "__main__":
    survey(sys.argv[1] if len(sys.argv) > 1 else "data", "data/cell_survey.csv")
