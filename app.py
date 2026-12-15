"""Streamlit 대화 화면. 답변과 함께 Agent가 호출한 도구의 입력과 결과를 보여준다.

공개 배포용 보호 장치: 세션당·하루 질문 수 제한, 질문 길이 제한, DEMO_OPEN으로 실시간 질문 차단.
"""
import datetime
import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

try:
    for key, value in st.secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key, value)
except Exception:
    pass

from soh_agent.agent import run_full  # noqa: E402
from soh_agent.cli import make_agent  # noqa: E402

SESSION_LIMIT = int(os.environ.get("DEMO_SESSION_LIMIT", 10))
DAILY_LIMIT = int(os.environ.get("DEMO_DAILY_LIMIT", 200))
MAX_CHARS = 300
RECORDED = ROOT / "eval" / "results" / "v8a.json"
CASES = ROOT / "eval" / "cases.yaml"
EXAMPLES = [
    "B0006의 SOH가 처음으로 0.7 아래로 내려간 사이클 번호는?",
    "B0005의 160번 사이클은 수명 종료로 판정할 수 있는가? 예측 구간과 판정 기준을 근거로 답해줘.",
    "사이클이 진행됐는데 SOH가 오히려 올라간 구간은 측정 오류인가?",
]

st.set_page_config(page_title="배터리 진단 Agent", layout="centered")
st.title("배터리 진단 Agent")
st.caption("NASA PCoE 배터리 노화 데이터 · SQL 조회, SOH 예측, 문서 검색, 수명 종료 판정")


@st.cache_resource
def get_agent():
    return make_agent()


@st.cache_resource
def usage():
    return {"day": None, "count": 0}


def demo_open():
    return os.environ.get("DEMO_OPEN", "true").lower() == "true"


def daily_count():
    u = usage()
    today = datetime.date.today().isoformat()
    if u["day"] != today:
        u["day"], u["count"] = today, 0
    return u


def show_steps(steps):
    label = " → ".join(s["tool"] for s in steps) if steps else "도구 호출 없음"
    with st.expander(f"실행 과정: {label}"):
        for s in steps:
            if s.get("internal"):
                st.markdown("**검증 단계의 수정 요청**")
                st.text(s["result"] or "")
                continue
            st.markdown(f"**{s['tool']}**")
            st.code(s["args"].get("sql") or json.dumps(s["args"], ensure_ascii=False),
                    language="sql" if "sql" in s["args"] else "json")
            st.text(s["result"] or "")


def recorded_tab():
    if not RECORDED.exists():
        st.info("저장된 실행 기록이 없습니다.")
        return
    import yaml
    questions = {c["id"]: c["question"] for c in yaml.safe_load(CASES.read_text(encoding="utf-8"))}
    cases = [c for c in json.loads(RECORDED.read_text(encoding="utf-8"))["cases"] if c["id"] in questions]
    st.caption("평가셋 21문항을 실제로 실행해 저장한 기록입니다. API를 호출하지 않습니다.")
    picked = st.selectbox("문항", cases, format_func=lambda c: f"[{c['category']}] {questions[c['id']]}")
    st.chat_message("user").write(questions[picked["id"]])
    with st.chat_message("assistant"):
        st.write(picked["answer"])
        show_steps(picked.get("steps", []))


def live_tab():
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("asked", 0)
    if not demo_open():
        st.warning("실시간 질문은 현재 닫혀 있습니다. '저장된 실행 기록' 탭에서 동작을 확인할 수 있습니다.")
        return
    left = SESSION_LIMIT - st.session_state.asked
    st.caption(f"남은 질문 {max(left, 0)}회 · 질문은 {MAX_CHARS}자까지")
    picked = None
    cols = st.columns(len(EXAMPLES))
    for col, q in zip(cols, EXAMPLES):
        if col.button(q[:22] + "…", help=q, use_container_width=True):
            picked = q
    for turn in st.session_state.history:
        st.chat_message("user").write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])
            show_steps(turn["steps"])
    question = st.chat_input("질문을 입력하세요") or picked
    if not question:
        return
    if left <= 0:
        st.error("이 세션의 질문 횟수를 모두 사용했습니다.")
        return
    if daily_count()["count"] >= DAILY_LIMIT:
        st.error("오늘의 데모 사용량이 소진되었습니다. '저장된 실행 기록' 탭을 이용해 주세요.")
        return
    question = question[:MAX_CHARS]
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        with st.spinner("도구를 실행하는 중"):
            try:
                answer, _, steps = run_full(get_agent(), question)
            except Exception:
                answer, steps = "실행 중 오류가 발생했습니다. 잠시 뒤 다시 시도해 주세요.", []
        st.write(answer)
        show_steps(steps)
    st.session_state.asked += 1
    daily_count()["count"] += 1
    st.session_state.history.append({"question": question, "answer": answer, "steps": steps})
    st.rerun()


tab_live, tab_recorded = st.tabs(["실시간 질문", "저장된 실행 기록"])
with tab_live:
    live_tab()
with tab_recorded:
    recorded_tab()
