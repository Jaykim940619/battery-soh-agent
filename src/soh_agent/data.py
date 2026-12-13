"""NASA PCoE 배터리 노화 데이터를 사이클 단위 테이블로 변환해 DuckDB에 적재.

원본 .mat과 Kaggle 가공본(metadata.csv + data/*.csv) 두 형식을 지원."""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.io import loadmat

RATED_CAPACITY = 2.0
EARLY_WINDOW = 300.0
DROP_WINDOW = (300.0, 600.0)
TABLE = "cycles"
BATTERIES = ["B0005", "B0006", "B0007", "B0018"]


def cycle_row(battery_id, n, cap, t, v, temp, ambient):
    t = t - t[0]
    early = t <= EARLY_WINDOW
    if early.sum() < 2 or t[-1] < DROP_WINDOW[1]:
        return None
    v_a, v_b = np.interp(DROP_WINDOW, t, v)
    return {
        "배터리": battery_id,
        "사이클": n,
        "용량": cap,
        "SOH": cap / RATED_CAPACITY,
        "방전시간": float(t[-1]),
        "최고온도": float(temp.max()),
        "구간전압강하": float(v_a - v_b),
        "초기전압강하": float(v[early][0] - v[early][-1]),
        "초기평균전압": float(v[early].mean()),
        "초기온도상승": float(temp[early][-1] - temp[early][0]),
        "주변온도": float(ambient),
    }


def load_battery(mat_path):
    battery_id = Path(mat_path).stem
    raw = loadmat(mat_path, squeeze_me=True, struct_as_record=False)[battery_id]
    rows = []
    for cyc in np.atleast_1d(raw.cycle):
        if cyc.type != "discharge":
            continue
        d = cyc.data
        cap = np.atleast_1d(d.Capacity)
        if cap.size == 0 or not np.isfinite(cap[0]):
            continue
        row = cycle_row(battery_id, len(rows) + 1, float(cap[0]),
                        np.atleast_1d(d.Time).astype(float),
                        np.atleast_1d(d.Voltage_measured).astype(float),
                        np.atleast_1d(d.Temperature_measured).astype(float),
                        cyc.ambient_temperature)
        if row:
            rows.append(row)
    return pd.DataFrame(rows)


def load_kaggle(root, batteries=BATTERIES):
    """metadata.csv의 행 순서가 시험 순서라고 보고 방전 사이클 번호를 매긴다."""
    root = Path(root)
    meta = pd.read_csv(root / "metadata.csv")
    need = {"type", "battery_id", "filename", "Capacity", "ambient_temperature"}
    if not need <= set(meta.columns):
        raise ValueError(f"metadata.csv 컬럼이 예상과 다름: {list(meta.columns)}")
    meta = meta[(meta["type"] == "discharge") & meta["battery_id"].isin(batteries)].copy()
    meta["Capacity"] = pd.to_numeric(meta["Capacity"], errors="coerce")
    meta = meta.dropna(subset=["Capacity"])
    rows = []
    for battery_id, grp in meta.groupby("battery_id", sort=True):
        n = 0
        for m in grp.itertuples():
            d = pd.read_csv(root / "data" / m.filename)
            cols = {"Time", "Voltage_measured", "Temperature_measured"}
            if not cols <= set(d.columns):
                raise ValueError(f"{m.filename} 컬럼이 예상과 다름: {list(d.columns)}")
            d = d.dropna(subset=list(cols))
            if len(d) < 2:
                continue
            row = cycle_row(battery_id, n + 1, float(m.Capacity), d["Time"].to_numpy(float),
                            d["Voltage_measured"].to_numpy(float),
                            d["Temperature_measured"].to_numpy(float), m.ambient_temperature)
            if row:
                rows.append(row)
                n += 1
    return pd.DataFrame(rows)


def find_kaggle_root(src):
    for cand in [Path(src), Path(src) / "cleaned_dataset"]:
        if (cand / "metadata.csv").exists():
            return cand
    return None


def build_db(src_dir, db_path):
    kaggle = find_kaggle_root(src_dir)
    if kaggle:
        df = load_kaggle(kaggle)
    else:
        files = sorted(Path(src_dir).glob("*.mat"))
        if not files:
            raise FileNotFoundError(f"{src_dir}에 metadata.csv도 .mat 파일도 없음")
        df = pd.concat([load_battery(f) for f in files], ignore_index=True)
    if df.empty:
        raise ValueError("적재된 방전 사이클이 없음")
    con = duckdb.connect(str(db_path))
    con.execute(f"CREATE OR REPLACE TABLE {TABLE} AS SELECT * FROM df")
    con.close()
    return df


def read_cycles(db_path):
    con = duckdb.connect(str(db_path), read_only=True)
    df = con.execute(f"SELECT * FROM {TABLE} ORDER BY 배터리, 사이클").df()
    con.close()
    return df


if __name__ == "__main__":
    import sys
    out = build_db(sys.argv[1], sys.argv[2])
    print(out.groupby("배터리").agg(사이클수=("사이클", "max"), 첫용량=("용량", "first"), 끝용량=("용량", "last")))
