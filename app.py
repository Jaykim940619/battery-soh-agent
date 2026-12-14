"""Streamlit 대화 화면. 답변과 함께 Agent가 호출한 도구의 입력과 결과를 보여준다."""
import json

import streamlit as st

from soh_agent.agent import run_full
from soh_agent.cli import make_agent

EXAMPLES = [
    "B0006의 SOH가 처음으로 0.7 아래로 내려간 사이클 번호는?",
    "B0005의 160번 사이클은 수명 종료로 판정할 수 있는가? 예측 구간과 판정 기준을 근거로 답해줘.",
    "사이클이 진행됐는데 SOH가 오히려 올라간 구간은 측정 오류인가?",
]

st.set_page_config(page_title="배터리 진단 Agent", layout="centered")
st.title("배터리 진단 Agent")
st.caption("NASA PCoE 배터리 노화 데이터 · SQL 조회, SOH 예측, 문서 검색")


@st.cache_resource
def get_agent():
    return make_agent()


def show_steps(steps):
    label = " → ".join(s["tool"] for s in steps) if steps else "도구 호출 없음"
    with st.expander(f"실행 과정: {label}"):
        for s in steps:
            st.markdown(f"**{s['tool']}**")
            st.code(s["args"].get("sql") or json.dumps(s["args"], ensure_ascii=False),
                    language="sql" if "sql" in s["args"] else "json")
            st.text(s["result"] or "")


if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.subheader("예시 질문")
    picked = next((q for q in EXAMPLES if st.button(q)), None)
    if st.button("대화 지우기"):
        st.session_state.history = []

for turn in st.session_state.history:
    st.chat_message("user").write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        show_steps(turn["steps"])

question = st.chat_input("질문을 입력하세요") or picked
if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        with st.spinner("도구를 실행하는 중"):
            try:
                answer, _, steps = run_full(get_agent(), question)
            except Exception as e:
                answer, steps = f"실행 오류: {e}", []
        st.write(answer)
        show_steps(steps)
    st.session_state.history.append({"question": question, "answer": answer, "steps": steps})
