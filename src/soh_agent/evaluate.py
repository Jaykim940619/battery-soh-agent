"""평가셋 실행. 도구 선택과 답변 내용을 따로 채점한다."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml

from .agent import run_full


def normalize(s):
    """표기 차이(공백, 쉼표, 강조 기호)로 오답 처리되지 않게 한다."""
    return str(s).replace(",", "").replace(" ", "").replace("*", "")


def score_case(case, answer, called):
    text = normalize(answer)
    tool_ok = all(t in called for t in case.get("expect_tools", []))
    if case.get("expect_no_tools"):
        tool_ok = tool_ok and not called
    answer_ok = all(normalize(s) in text for s in case.get("expect_contains", []))
    if case.get("expect_any"):
        answer_ok = answer_ok and any(normalize(s) in text for s in case["expect_any"])
    if case.get("expect_none"):
        answer_ok = answer_ok and not any(normalize(s) in text for s in case["expect_none"])
    return {"id": case["id"], "category": case.get("category", "기타"), "tool_ok": tool_ok,
            "answer_ok": answer_ok, "called": called, "answer": answer}


def evaluate(graph, cases):
    results = []
    for case in cases:
        try:
            answer, called, steps = run_full(graph, case["question"])
        except Exception as e:
            answer, called, steps = f"실행 오류: {e}", [], []
        results.append({**score_case(case, answer, called), "steps": steps})
    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)
    n = len(results)
    return {
        "n": n,
        "tool_accuracy": sum(r["tool_ok"] for r in results) / n,
        "answer_accuracy": sum(r["answer_ok"] for r in results) / n,
        "by_category": {c: {"n": len(rs), "tool": sum(r["tool_ok"] for r in rs),
                            "answer": sum(r["answer_ok"] for r in rs)} for c, rs in by_cat.items()},
        "cases": results,
    }


def print_report(report):
    print(f"문항 {report['n']}개  도구 선택 {report['tool_accuracy']:.0%}  답변 {report['answer_accuracy']:.0%}")
    for c, s in report["by_category"].items():
        print(f"  {c:8s} 도구 {s['tool']}/{s['n']}  답변 {s['answer']}/{s['n']}")
    failed = [r for r in report["cases"] if not (r["tool_ok"] and r["answer_ok"])]
    for r in failed:
        print(f"\n[실패] {r['id']}  도구 {'O' if r['tool_ok'] else 'X'}  답변 {'O' if r['answer_ok'] else 'X'}"
              f"  호출: {' → '.join(r['called']) or '없음'}")
        for st in r.get("steps", []):
            print(f"  > {st['tool']}  입력: {json.dumps(st['args'], ensure_ascii=False)}")
            print(f"    결과: {(st['result'] or '')[:200]}")
        print(f"  답변: {r['answer'][-300:]}")


if __name__ == "__main__":
    from .cli import make_agent
    path = sys.argv[1] if len(sys.argv) > 1 else "eval/cases.yaml"
    label = sys.argv[2] if len(sys.argv) > 2 else "latest"
    report = evaluate(make_agent(), yaml.safe_load(open(path, encoding="utf-8")))
    out = Path("eval/results") / f"{label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report)
    print(f"\n저장: {out}")
