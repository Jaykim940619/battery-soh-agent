"""Agent가 호출하는 도구 3종: SQL 조회, SOH 예측, 문서 검색."""
import json
import re

import duckdb
from langchain_core.tools import tool

from .data import TABLE, read_cycles
from .model import SOHModel

MAX_ROWS = 50
SCHEMA = ("cycles(배터리 VARCHAR, 사이클 INT, 용량 DOUBLE[Ah], SOH DOUBLE[0~1], "
          "방전시간 DOUBLE[s], 최고온도 DOUBLE[C], 구간전압강하 DOUBLE[V], 초기전압강하 DOUBLE[V], "
          "초기평균전압 DOUBLE[V], 초기온도상승 DOUBLE[C], 주변온도 DOUBLE[C]). "
          "구간 = 방전 시작 후 300~600초, 초기 = 방전 시작 후 300초")


def make_tools(db_path, retriever):
    cycles = read_cycles(db_path)
    models = {}

    @tool
    def query_cycles(sql: str) -> str:
        """사이클 테이블을 DuckDB SQL로 조회한다. SELECT 문만 허용하며 최대 50행을 반환한다.
        행을 나열해 훑지 말고 WHERE, MIN, MAX, COUNT, ORDER BY ... LIMIT으로 원하는 값을 직접 구한다.
        스키마: cycles(배터리, 사이클, 용량, SOH, 방전시간, 최고온도, 구간전압강하, 초기전압강하, 초기평균전압, 초기온도상승, 주변온도)"""
        if not re.match(r"^\s*(select|with)\b", sql, re.I) or ";" in sql.strip().rstrip(";"):
            return "오류: 단일 SELECT 문만 실행할 수 있음"
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            df = con.execute(sql).df()
        except Exception as e:
            return f"오류: {e}"
        finally:
            con.close()
        if len(df) > MAX_ROWS:
            return (f"결과가 {len(df)}행이라 반환하지 않음. 이 결과로 결론을 내리지 말고 "
                    "WHERE 조건이나 집계 함수로 범위를 좁혀 다시 조회할 것")
        return df.to_json(orient="records", force_ascii=False)

    @tool
    def predict_soh(battery_id: str, cycle: int) -> str:
        """방전 시작 후 300~600초 구간의 전압 강하만으로 지정 사이클의 SOH를 예측한다. 해당 배터리는 학습에서 제외하며 95% 구간과 실측값을 함께 반환한다.
        수명 종료 판정처럼 예측 구간이 필요한 질문에는 반드시 이 도구를 쓴다."""
        row = cycles[(cycles["배터리"] == battery_id) & (cycles["사이클"] == cycle)]
        if row.empty:
            return f"오류: {battery_id}의 {cycle}번 사이클이 없음"
        if battery_id not in models:
            models[battery_id] = SOHModel().fit(cycles[cycles["배터리"] != battery_id])
        mean, std = models[battery_id].predict(row)
        return json.dumps({
            "배터리": battery_id, "사이클": cycle,
            "예측SOH": round(float(mean[0]), 4),
            "하한95": round(float(mean[0] - 1.96 * std[0]), 4),
            "상한95": round(float(mean[0] + 1.96 * std[0]), 4),
            "실측SOH": round(float(row["SOH"].iloc[0]), 4),
        }, ensure_ascii=False)

    @tool
    def search_docs(query: str) -> str:
        """진단 기준, 용어 정의, 실험 조건(충전 방식, 방전 종료 전압 등), 데이터셋 설명 문서를 검색한다.
        판정 기준, 절차, 테이블에 없는 항목을 묻는 질문에 사용."""
        hits = retriever.search(query)
        return json.dumps([{"출처": h["source"], "제목": h["title"], "내용": h["text"]} for h in hits],
                          ensure_ascii=False)

    return [query_cycles, predict_soh, search_docs]
