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
    names = {"query_cycles", "predict_soh", "search_docs"}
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
