import json

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from soh_agent.agent import build_graph, run
import numpy as np
import pandas as pd

from soh_agent.data import build_db, read_cycles
from soh_agent.evaluate import evaluate
from soh_agent.model import fit_leave_one_battery_out
from soh_agent.retriever import Retriever

from conftest import DOCS


def test_only_discharge_cycles_loaded(db_path):
    df = read_cycles(db_path)
    assert df.groupby("배터리")["사이클"].max().tolist() == [120, 120, 120]
    assert df["SOH"].between(0.5, 1.0).all()


def test_gp_generalizes_to_unseen_battery(db_path):
    _, m = fit_leave_one_battery_out(read_cycles(db_path), "B0007")
    assert m["rmse"] < 0.03
    assert m["coverage95"] > 0.8


def test_sql_tool_blocks_writes(tools):
    q = tools[0]
    assert "오류" in q.invoke({"sql": "DROP TABLE cycles"})
    assert "오류" in q.invoke({"sql": "SELECT 1; DROP TABLE cycles"})
    rows = json.loads(q.invoke({"sql": "SELECT count(*) AS n FROM cycles WHERE 배터리='B0005'"}))
    assert rows == [{"n": 120}]
    assert "다시 조회" in q.invoke({"sql": "SELECT * FROM cycles"})


def test_sql_tool_cannot_read_local_files(tools, tmp_path):
    secret = tmp_path / "secret.csv"
    secret.write_text("key\nsk-test\n")
    for sql in [f"SELECT * FROM read_csv('{secret}')", f"SELECT * FROM '{secret}'",
                f"SELECT * FROM read_text('{secret}')"]:
        out = tools[0].invoke({"sql": sql})
        assert "오류" in out and "sk-test" not in out


def test_db_is_rebuilt_from_csv(db_path, tmp_path):
    from soh_agent.data import ensure_db
    read_cycles(db_path).to_csv(tmp_path / "cycles.csv", index=False, encoding="utf-8-sig")
    assert len(read_cycles(ensure_db(tmp_path / "cycles.duckdb"))) == 360


def test_predict_tool_returns_interval(tools):
    out = json.loads(tools[1].invoke({"battery_id": "B0006", "cycle": 60}))
    assert out["하한95"] < out["예측SOH"] < out["상한95"]
    assert abs(out["예측SOH"] - out["실측SOH"]) < 0.05
    assert "오류" in tools[1].invoke({"battery_id": "B9999", "cycle": 1})


def test_retriever_finds_eol_definition():
    top = Retriever(DOCS).search("수명 종료 기준", k=1)[0]
    assert top["source"] == "dataset.md" and "30%" in top["text"]


def scripted_llm(steps):
    it = iter(steps)
    return RunnableLambda(lambda _: next(it))


def test_graph_routes_tool_call_and_returns_answer(tools):
    llm = scripted_llm([
        AIMessage("", tool_calls=[{"name": "query_cycles", "id": "1", "args": {
            "sql": "SELECT count(*) AS n FROM cycles WHERE 배터리='B0005'"}}]),
        AIMessage("B0005의 방전 사이클은 120개다."),
    ])
    answer, called = run(build_graph(llm, tools), "B0005 사이클 수는?")
    assert called == ["query_cycles"] and "120" in answer


def test_run_full_records_tool_input_and_result(tools):
    from soh_agent.agent import run_full
    llm = scripted_llm([
        AIMessage("", tool_calls=[{"name": "query_cycles", "id": "1", "args": {"sql": "SELECT 1 AS n"}}]),
        AIMessage("끝"),
    ])
    _, _, steps = run_full(build_graph(llm, tools), "q")
    assert steps[0]["args"] == {"sql": "SELECT 1 AS n"} and '"n":1' in steps[0]["result"]


def test_evaluate_scores_tool_and_answer_separately(tools):
    llm = scripted_llm([AIMessage("확인할 수 없다.")])
    cases = [{"id": "c1", "question": "q", "expect_tools": ["search_docs"],
              "expect_contains": ["확인할 수 없"]}]
    report = evaluate(build_graph(llm, tools), cases)
    assert report["tool_accuracy"] == 0.0 and report["answer_accuracy"] == 1.0


def test_eval_cases_file_is_well_formed():
    import yaml
    cases = yaml.safe_load((DOCS.parent / "eval" / "cases.yaml").read_text(encoding="utf-8"))
    names = {"query_cycles", "predict_soh", "search_docs", "judge_eol"}
    assert len({c["id"] for c in cases}) == len(cases) >= 15
    assert all(set(c["expect_tools"]) <= names and c["question"] for c in cases)


def test_kaggle_csv_format_loads(tmp_path):
    root = tmp_path / "cleaned_dataset"
    (root / "data").mkdir(parents=True)
    meta = []
    for i in range(6):
        kind = "discharge" if i % 2 else "charge"
        t = np.arange(0, 3000, 10.0)
        pd.DataFrame({"Voltage_measured": 4.2 - t / 3000, "Current_measured": -2.0,
                      "Temperature_measured": 24 + t / 300, "Time": t}).to_csv(
            root / "data" / f"{i:05d}.csv", index=False)
        meta.append({"type": kind, "ambient_temperature": 24, "battery_id": "B0005",
                     "filename": f"{i:05d}.csv", "Capacity": 1.8 - 0.01 * i if i % 2 else "[]"})
    meta.append({"type": "discharge", "ambient_temperature": 4, "battery_id": "B0041",
                 "filename": "00001.csv", "Capacity": 1.0})
    pd.DataFrame(meta).to_csv(root / "metadata.csv", index=False)
    df = build_db(tmp_path, tmp_path / "c.duckdb")
    assert df["배터리"].unique().tolist() == ["B0005"]
    assert df["사이클"].tolist() == [1, 2, 3]


def test_score_ignores_spacing_and_emphasis():
    from soh_agent.evaluate import score_case
    case = {"id": "j", "expect_tools": [], "expect_contains": ["판정: 보류"]}
    assert score_case(case, "**판정 : 보류**\n근거는", [])["answer_ok"]
    assert not score_case(case, "구간이 0.7을 포함하면 판정을 보류한다", [])["answer_ok"]


def test_table_predictor_matches_local_model(db_path, tmp_path):
    from soh_agent.predictor import LocalGPPredictor, TablePredictor, build_table
    cycles = read_cycles(db_path)
    build_table(cycles).to_csv(tmp_path / "p.csv", index=False, encoding="utf-8-sig")
    table, local = TablePredictor(tmp_path / "p.csv"), LocalGPPredictor(cycles)
    for b, c in [("B0005", 10), ("B0007", 110)]:
        a, e = table.predict(b, c), local.predict(b, c)
        assert all(abs(a[k] - e[k]) < 1e-4 for k in e)
    assert table.predict("B0005", 999) is None


def test_remote_predictor_follows_contract(monkeypatch):
    import io
    import urllib.request
    from soh_agent.predictor import RemotePredictor
    seen = {}

    def fake_urlopen(req, timeout):
        seen["auth"], seen["body"] = req.get_header("Authorization"), json.loads(req.data)
        return io.BytesIO(json.dumps({"soh": 0.8, "lower95": 0.75, "upper95": 0.85}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    out = RemotePredictor("https://model.example/predict", "t0ken").predict("B0005", 3)
    assert out == {"예측SOH": 0.8, "하한95": 0.75, "상한95": 0.85}
    assert seen == {"auth": "Bearer t0ken", "body": {"battery_id": "B0005", "cycle": 3}}

    def broken(req, timeout):
        raise TimeoutError
    monkeypatch.setattr(urllib.request, "urlopen", broken)
    assert RemotePredictor("https://model.example/predict").predict("B0005", 3) is None


def test_protected_mode_hides_model_inputs(db_path):
    from soh_agent.agent import system_prompt
    from soh_agent.data import FEATURE_COLUMNS
    from soh_agent.tools import make_tools, schema_text
    query, predict, _, judge = make_tools(db_path, Retriever(DOCS, exclude_prefix="internal_"), protect=True)
    assert "오류" in query.invoke({"sql": "SELECT 구간전압강하 FROM cycles LIMIT 1"})
    row = json.loads(query.invoke({"sql": "SELECT * FROM cycles LIMIT 1"}))[0]
    exposed = json.dumps(row, ensure_ascii=False) + query.description + predict.description \
        + judge.description + system_prompt(schema_text(True))
    assert not any(c in exposed for c in FEATURE_COLUMNS) and "300" not in predict.description
    csv = db_path.with_suffix(".csv")
    read_cycles(db_path).to_csv(csv, index=False)
    assert "오류" in query.invoke({"sql": f"SELECT * FROM '{csv}'"})
    out = json.loads(predict.invoke({"battery_id": "B0006", "cycle": 60}))
    assert out["하한95"] < out["예측SOH"] < out["상한95"] and len(str(out["예측SOH"]).split(".")[1]) <= 3


def test_protected_mode_excludes_internal_docs():
    names = {c["source"] for c in Retriever(DOCS, exclude_prefix="internal_").chunks}
    assert "internal_model.md" not in names and "dataset.md" in names
    assert "internal_model.md" in {c["source"] for c in Retriever(DOCS).chunks}


def test_tools_accept_any_predictor(db_path):
    from soh_agent.tools import make_tools

    class Fixed:
        def predict(self, battery_id, cycle):
            return {"예측SOH": 0.5, "하한95": 0.4, "상한95": 0.6}

    class Down:
        def predict(self, battery_id, cycle):
            return None

    out = json.loads(make_tools(db_path, Retriever(DOCS), Fixed())[1].invoke({"battery_id": "B0005", "cycle": 1}))
    assert out["예측SOH"] == 0.5 and "실측SOH" in out
    assert "오류" in make_tools(db_path, Retriever(DOCS), Down())[1].invoke({"battery_id": "B0005", "cycle": 1})


def test_verdict_is_computed_by_the_tool(db_path):
    from soh_agent.tools import compare_interval, make_tools
    assert compare_interval(0.570, 0.675, 0.7) == "구간 전체가 기준 미만"
    assert compare_interval(0.624, 0.763, 0.7) == "구간이 기준을 포함"
    assert compare_interval(0.72, 0.80, 0.7) == "구간 전체가 기준 초과"
    judge = make_tools(db_path, Retriever(DOCS))[3]
    out = json.loads(judge.invoke({"battery_id": "B0006", "cycle": 60, "threshold": 0.1}))
    assert out["기준"] == 0.1 and out["판정"] == "정상"
    assert json.loads(judge.invoke({"battery_id": "B0006", "cycle": 60, "threshold": 2.0}))["판정"] == "수명 종료"
    assert "오류" in judge.invoke({"battery_id": "B9999", "cycle": 1, "threshold": 0.7})


def test_guard_rejects_verdict_that_differs_from_tool(tools):
    from soh_agent.agent import run_full
    judge = {"name": "judge_eol", "id": "1", "args": {"battery_id": "B0006", "cycle": 60, "threshold": 2.0}}
    llm = scripted_llm([AIMessage("", tool_calls=[judge]), AIMessage("구간이 기준을 포함한다.\n판정: 보류"),
                        AIMessage("구간 전체가 기준 미만이다.\n**판정: 수명 종료**")])
    ok = RunnableLambda(lambda _: AIMessage('{"ok": true}'))
    answer, called, steps = run_full(build_graph(llm, tools, verifier=ok), "q")
    assert answer.endswith("판정: 수명 종료**") and called == ["judge_eol"]
    assert steps[1]["tool"] == "검증" and "보류" in steps[1]["result"]


def test_guard_rejects_verdict_without_judge_call(tools):
    from soh_agent.agent import guard_verdict, run_full
    llm = scripted_llm([AIMessage("75번째다.\n판정: 정상"), AIMessage("75번째다.")])
    ok = RunnableLambda(lambda _: AIMessage('{"ok": true}'))
    answer, _, steps = run_full(build_graph(llm, tools, verifier=ok), "q")
    assert answer == "75번째다." and steps[0]["tool"] == "검증"
    assert guard_verdict([AIMessage("확인할 수 없다.")]) == []


def verifier_script(replies):
    it = iter(replies)
    return RunnableLambda(lambda _: AIMessage(next(it)))


def test_verifier_sends_answer_back_once(tools):
    from soh_agent.agent import run_full
    llm = scripted_llm([
        AIMessage("", tool_calls=[{"name": "query_cycles", "id": "1", "args": {
            "sql": "SELECT min(사이클) AS c FROM cycles WHERE SOH < 0.8"}}]),
        AIMessage("SOH 0.7 미만은 처음이다."),
        AIMessage("", tool_calls=[{"name": "query_cycles", "id": "2", "args": {
            "sql": "SELECT min(사이클) AS c FROM cycles WHERE SOH < 0.7"}}]),
        AIMessage("고친 답변"),
    ])
    verifier = verifier_script(['{"ok": false, "issues": ["SQL은 0.8, 답변은 0.7"]}', '{"ok": true}'])
    answer, called, steps = run_full(build_graph(llm, tools, verifier=verifier), "q")
    assert answer == "고친 답변" and called == ["query_cycles", "query_cycles"]
    assert [s["tool"] for s in steps] == ["query_cycles", "검증", "query_cycles"] and "0.8" in steps[1]["result"]


def test_verifier_stops_after_max_retries_and_survives_bad_output(tools):
    from soh_agent.agent import run_full
    always_no = RunnableLambda(lambda _: AIMessage('{"ok": false, "issues": ["x"]}'))
    llm = scripted_llm([AIMessage("초안"), AIMessage("두 번째 초안")])
    answer, called, steps = run_full(build_graph(llm, tools, verifier=always_no), "q")
    assert answer == "두 번째 초안" and called == [] and len(steps) == 1
    garbled = RunnableLambda(lambda _: AIMessage("JSON이 아님"))
    answer, _, steps = run_full(build_graph(scripted_llm([AIMessage("초안")]), tools, verifier=garbled), "q")
    assert answer == "초안" and steps == []
