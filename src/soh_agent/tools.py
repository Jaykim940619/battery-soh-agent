"""Agent가 호출하는 도구 4종: SQL 조회, SOH 예측, 문서 검색, 수명 종료 판정.

protect=True이면 모델 경계를 닫는다. 조회 테이블에서 모델 입력 특성을 빼고,
도구 설명에서 모델 내부 설명을 지우고, 예측값의 자릿수를 줄인다.
"""
import json
import logging
import re

from langchain_core.tools import StructuredTool

from .data import FEATURE_COLUMNS, connect_readonly, ensure_public_db, read_cycles
from .predictor import LocalGPPredictor

log = logging.getLogger("soh_agent.tools")
MAX_ROWS = 50
PUBLIC_SCHEMA = ("cycles(배터리 VARCHAR, 사이클 INT, 용량 DOUBLE[Ah], SOH DOUBLE[0~1], "
                 "방전시간 DOUBLE[s], 최고온도 DOUBLE[C], 주변온도 DOUBLE[C])")
SCHEMA = ("cycles(배터리 VARCHAR, 사이클 INT, 용량 DOUBLE[Ah], SOH DOUBLE[0~1], "
          "방전시간 DOUBLE[s], 최고온도 DOUBLE[C], 구간전압강하 DOUBLE[V], 초기전압강하 DOUBLE[V], "
          "초기평균전압 DOUBLE[V], 초기온도상승 DOUBLE[C], 주변온도 DOUBLE[C]). "
          "구간 = 방전 시작 후 300~600초, 초기 = 방전 시작 후 300초")

QUERY_DOC = ("사이클 테이블을 DuckDB SQL로 조회한다. SELECT 문만 허용하며 최대 50행을 반환한다.\n"
             "행을 나열해 훑지 말고 WHERE, MIN, MAX, COUNT, ORDER BY ... LIMIT으로 원하는 값을 직접 구한다.\n"
             "스키마: {schema}")
PREDICT_DOC = ("{how} 95% 구간과 실측값을 함께 반환한다.\n"
               "예측값이나 예측 구간을 묻는 질문에 쓴다. 수명 종료 판정에는 judge_eol을 쓴다.")
JUDGE_DOC = ("지정 사이클이 수명 종료인지 판정한다. threshold에는 문서에서 확인한 수명 종료 기준 SOH를 넣는다.\n"
             "95% 예측 구간을 기준과 비교해 '판정'(수명 종료, 보류, 정상)을 반환한다.\n"
             "판정을 묻는 질문에는 반드시 이 도구를 쓰고, 반환된 판정을 그대로 답한다.")
VERDICTS = {"구간 전체가 기준 미만": "수명 종료", "구간이 기준을 포함": "보류", "구간 전체가 기준 초과": "정상"}
PREDICT_HOW = {
    False: "방전 시작 후 300~600초 구간의 전압 강하만으로 지정 사이클의 SOH를 예측한다. 해당 배터리는 학습에서 제외하며",
    True: "지정 사이클의 SOH를 예측한다. 해당 배터리의 정답은 예측에 쓰이지 않으며",
}
SEARCH_DOC = ("진단 기준, 용어 정의, 실험 조건(충전 방식, 방전 종료 전압 등), 데이터셋 설명 문서를 검색한다.\n"
              "판정 기준, 절차, 테이블에 없는 항목을 묻는 질문에 사용.")


def compare_interval(lower, upper, threshold):
    """구간과 기준의 대소 비교는 LLM에 맡기지 않고 여기서 정한다. LLM은 0.675와 0.7의 비교를 틀린 적이 있다."""
    if upper < threshold:
        return "구간 전체가 기준 미만"
    if lower > threshold:
        return "구간 전체가 기준 초과"
    return "구간이 기준을 포함"


def schema_text(protect=False):
    return PUBLIC_SCHEMA if protect else SCHEMA


def make_tools(db_path, retriever, predictor=None, protect=False):
    cycles = read_cycles(db_path)
    query_db = ensure_public_db(db_path) if protect else db_path
    predictor = predictor or LocalGPPredictor(cycles)
    digits = 3 if protect else 4
    truth = cycles.set_index(["배터리", "사이클"])["SOH"]

    def query_cycles(sql: str) -> str:
        if not re.match(r"^\s*(select|with)\b", sql, re.I) or ";" in sql.strip().rstrip(";"):
            return "오류: 단일 SELECT 문만 실행할 수 있음"
        con = connect_readonly(query_db)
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

    def predicted(battery_id, cycle):
        key = (battery_id, int(cycle))
        if key not in truth.index:
            return f"오류: {battery_id}의 {cycle}번 사이클이 없음"
        p = predictor.predict(battery_id, cycle)
        log.info("predict %s %s", battery_id, cycle)
        if p is None:
            return "오류: 예측을 가져올 수 없음"
        return {
            "배터리": battery_id, "사이클": int(cycle),
            "예측SOH": round(p["예측SOH"], digits),
            "하한95": round(p["하한95"], digits),
            "상한95": round(p["상한95"], digits),
            "실측SOH": round(float(truth.loc[key]), digits),
        }

    def predict_soh(battery_id: str, cycle: int) -> str:
        out = predicted(battery_id, cycle)
        return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)

    def judge_eol(battery_id: str, cycle: int, threshold: float) -> str:
        out = predicted(battery_id, cycle)
        if isinstance(out, str):
            return out
        relation = compare_interval(out["하한95"], out["상한95"], threshold)
        out.update({"기준": threshold, "기준대비": relation, "판정": VERDICTS[relation]})
        return json.dumps(out, ensure_ascii=False)

    def search_docs(query: str) -> str:
        hits = retriever.search(query)
        return json.dumps([{"출처": h["source"], "제목": h["title"], "내용": h["text"]} for h in hits],
                          ensure_ascii=False)

    return [
        StructuredTool.from_function(query_cycles, name="query_cycles",
                                     description=QUERY_DOC.format(schema=schema_text(protect))),
        StructuredTool.from_function(predict_soh, name="predict_soh",
                                     description=PREDICT_DOC.format(how=PREDICT_HOW[protect])),
        StructuredTool.from_function(search_docs, name="search_docs", description=SEARCH_DOC),
        StructuredTool.from_function(judge_eol, name="judge_eol", description=JUDGE_DOC),
    ]


__all__ = ["make_tools", "schema_text", "SCHEMA", "PUBLIC_SCHEMA", "FEATURE_COLUMNS"]
