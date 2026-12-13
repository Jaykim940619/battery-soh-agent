"""평가셋 실행. 도구 선택과 답변 내용을 따로 채점한다."""
import json
import sys

import yaml

from .agent import run


def score_case(case, answer, called):
    tool_ok = all(t in called for t in case.get("expect_tools", []))
    text = answer.replace(",", "")
    answer_ok = all(str(s) in text for s in case.get("expect_contains", []))
    return {"id": case["id"], "tool_ok": tool_ok, "answer_ok": answer_ok, "called": called}


def evaluate(graph, cases):
    results = []
    for case in cases:
        try:
            answer, called = run(graph, case["question"])
        except Exception as e:
            answer, called = f"실행 오류: {e}", []
        results.append(score_case(case, answer, called))
    n = len(results)
    return {
        "n": n,
        "tool_accuracy": sum(r["tool_ok"] for r in results) / n,
        "answer_accuracy": sum(r["answer_ok"] for r in results) / n,
        "cases": results,
    }


if __name__ == "__main__":
    from .cli import make_agent
    cases = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else "eval/cases.yaml", encoding="utf-8"))
    report = evaluate(make_agent(), cases)
    print(json.dumps(report, ensure_ascii=False, indent=2))
