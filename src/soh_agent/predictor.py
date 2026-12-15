"""SOH 예측의 경계. Agent는 (배터리, 사이클) → (예측, 95% 구간) 이라는 계약만 안다.

구현을 바꿔도 Agent 쪽 코드는 그대로다.
- local : 저장소에 포함된 공개 GP 모델을 그 자리에서 학습해 예측
- table : 미리 계산해 둔 예측표 조회. 모델 코드와 입력 특성이 실행 환경에 없어도 된다
- remote: 별도 모델 서비스 호출. 모델은 서비스 쪽에만 존재한다
"""
import json
import logging
import os
import sys
import urllib.request

import pandas as pd

log = logging.getLogger("soh_agent.predictor")
COLUMNS = ["예측SOH", "하한95", "상한95"]


class LocalGPPredictor:
    def __init__(self, cycles):
        self.cycles = cycles
        self.models = {}

    def predict(self, battery_id, cycle):
        from .model import SOHModel
        row = self.cycles[(self.cycles["배터리"] == battery_id) & (self.cycles["사이클"] == cycle)]
        if row.empty:
            return None
        if battery_id not in self.models:
            self.models[battery_id] = SOHModel().fit(self.cycles[self.cycles["배터리"] != battery_id])
        mean, std = self.models[battery_id].predict(row)
        m, s = float(mean[0]), float(std[0])
        return {"예측SOH": m, "하한95": m - 1.96 * s, "상한95": m + 1.96 * s}


class TablePredictor:
    def __init__(self, path):
        df = pd.read_csv(path, encoding="utf-8-sig")
        self.table = df.set_index(["배터리", "사이클"])[COLUMNS]

    def predict(self, battery_id, cycle):
        key = (battery_id, int(cycle))
        if key not in self.table.index:
            return None
        return {c: float(v) for c, v in self.table.loc[key].items()}


class RemotePredictor:
    """요청 {"battery_id", "cycle"} → 응답 {"soh", "lower95", "upper95"}."""

    def __init__(self, url, token=None, timeout=10):
        self.url, self.token, self.timeout = url, token, timeout

    def predict(self, battery_id, cycle):
        body = json.dumps({"battery_id": battery_id, "cycle": int(cycle)}).encode()
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout) as res:
                out = json.loads(res.read())
            return {"예측SOH": float(out["soh"]), "하한95": float(out["lower95"]),
                    "상한95": float(out["upper95"])}
        except Exception as e:
            log.warning("모델 서비스 호출 실패: %s", type(e).__name__)
            return None


def make_predictor(cycles):
    kind = os.environ.get("SOH_PREDICTOR", "local").lower()
    if kind == "local":
        return LocalGPPredictor(cycles)
    if kind == "table":
        return TablePredictor(os.environ.get("SOH_PREDICTION_TABLE", "data/predictions.csv"))
    if kind == "remote":
        return RemotePredictor(os.environ["SOH_MODEL_URL"], os.environ.get("SOH_MODEL_TOKEN"))
    raise ValueError(f"지원하지 않는 SOH_PREDICTOR: {kind}")


def build_table(cycles):
    """모든 사이클을 '해당 셀 제외 학습' 방식으로 예측해 표로 만든다."""
    local = LocalGPPredictor(cycles)
    rows = [{"배터리": r.배터리, "사이클": int(r.사이클), **local.predict(r.배터리, r.사이클)}
            for r in cycles.itertuples()]
    return pd.DataFrame(rows).round({c: 5 for c in COLUMNS})


if __name__ == "__main__":
    import warnings

    from .data import ensure_db, read_cycles
    warnings.filterwarnings("ignore")
    db = sys.argv[1] if len(sys.argv) > 1 else "data/cycles.duckdb"
    out = sys.argv[2] if len(sys.argv) > 2 else "data/predictions.csv"
    table = build_table(read_cycles(ensure_db(db)))
    table.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{len(table)}행 저장: {out}")
