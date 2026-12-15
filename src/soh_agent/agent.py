"""LangGraph 기반 단일 Agent. LLM 노드와 도구 노드를 오가며 답을 만들고, 답변을 내기 전에 검증한다."""
import json
import logging
import os
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .tools import schema_text

RULES = """배터리 진단 데이터를 분석하는 보조 Agent다.
- 수치는 반드시 도구 결과에서 가져온다. 추정으로 답하지 않는다.
- 판정 기준과 용어는 search_docs로 확인하고 출처 파일명을 밝힌다.
- 예측값은 95% 구간과 함께 제시한다.
- 수명 종료 판정은 search_docs로 기준값을 확인한 뒤 그 값을 judge_eol의 threshold로 넘겨 받은 '판정'을 그대로 쓴다.
  구간과 기준의 대소를 직접 따져 판정하지 않는다. 실측값만으로 판정하지 않는다.
- 판정을 묻는 질문에만 근거를 먼저 쓰고 답변 마지막 줄에 아래 셋 중 하나를 쓴다. 판정을 묻지 않은 질문에는 판정 줄을 쓰지 않는다.
  "판정: 수명 종료" (95% 구간 전체가 기준 미만), "판정: 보류" (구간이 기준을 포함), "판정: 정상" (구간 전체가 기준 초과)
- 실험 조건처럼 테이블 컬럼에 없는 항목은 search_docs로 먼저 확인한다.
- 조회 결과가 잘렸으면 쿼리를 고쳐 다시 조회한다.
- 기준값은 문서에서 확인한 값을 쿼리에 그대로 쓴다. 업계 통념의 값(예: SOH 0.8)으로 바꾸지 않는다.
- 답변에 쓰는 조건과 수치는 실제로 실행한 쿼리의 조건, 결과와 일치해야 한다. 다르면 쿼리를 고쳐 다시 조회한다.
- 다시 조회해야 하면 사용자에게 되묻지 않고 같은 답변 안에서 바로 다시 조회한다. 조회를 제안하는 것으로 답을 끝내지 않는다.
- 도구로 확인할 수 없는 내용은 확인할 수 없다고 답한다.
- 질문이 요구한 항목이 테이블과 문서에 없으면 다른 컬럼이나 비슷한 값으로 대신 계산하지 않는다. 그 항목은 확인할 수 없다고 답한다."""


def system_prompt(schema=None):
    return f"{RULES}\n테이블 스키마: {schema or schema_text()}"


VERIFY = """너는 배터리 진단 Agent의 답변을 내보내기 전에 점검하는 검증자다.
질문, 실행된 도구의 입력과 결과, 답변 초안이 주어진다. 아래 항목만 점검한다.
1. 답변에 쓴 조건과 기준값이 실제로 실행된 SQL의 조건과 같은가. (예: 답변은 0.7이라 쓰고 SQL은 0.8로 조회)
2. 답변의 수치가 도구 결과에 실제로 있는가.
3. 수치의 대소 비교가 도구 결과와 맞는가. judge_eol의 threshold가 문서에서 확인된 기준값과 같은가.
4. 질문에 답했는가. 다시 조회하겠다고 제안만 하고 끝내지 않았는가.
5. 판정을 묻지 않은 질문에 '판정:' 줄을 쓰지 않았는가.
6. 질문이 요구한 항목과 실제로 조회한 컬럼이 같은가. 없는 항목을 다른 컬럼의 값으로 대신 답하지 않았는가. (예: 내부 저항을 물었는데 방전시간의 평균을 답함)
도구 없이 거절한 답변, 문서 내용을 옮긴 설명은 문제 삼지 않는다. 표현이나 문체는 점검하지 않는다.
JSON 한 개만 출력한다: {"ok": true} 또는 {"ok": false, "issues": ["무엇이 어떻게 틀렸는지"]}"""

FEEDBACK = "검증에서 아래 문제가 발견되었다. 필요하면 도구를 다시 호출해 고친 뒤 최종 답변을 다시 작성하라.\n- {issues}"
log = logging.getLogger("soh_agent.agent")


class AgentState(MessagesState):
    retries: int


def trace_steps(messages):
    steps, by_id = [], {}
    for m in messages:
        for c in getattr(m, "tool_calls", None) or []:
            by_id[c["id"]] = {"tool": c["name"], "args": c["args"], "result": None}
            steps.append(by_id[c["id"]])
        if getattr(m, "tool_call_id", None) in by_id:
            by_id[m.tool_call_id]["result"] = str(m.content)[:500]
        if isinstance(m, HumanMessage) and m.additional_kwargs.get("verify"):
            steps.append({"tool": "검증", "args": {}, "result": str(m.content)[:500], "internal": True})
    return steps


def guard_verdict(messages):
    """판정은 judge_eol이 낸 값과 같아야 한다. 코드로 확인할 수 있는 것은 LLM 검증에 맡기지 않는다."""
    answer = str(messages[-1].content)
    lines = re.findall(r"판정\s*:\s*([^\n]*)", answer)
    stated = lines[-1].replace("*", "").strip() if lines else None
    verdicts = []
    for s in trace_steps(messages):
        if s["tool"] == "judge_eol" and s["result"] and s["result"].startswith("{"):
            verdicts.append(json.loads(s["result"])["판정"])
    if stated is None and not verdicts:
        return []
    if stated is not None and not verdicts:
        return ["judge_eol을 호출하지 않고 판정을 적었다. 판정을 묻는 질문이면 문서의 기준값으로 judge_eol을 호출하고, "
                "판정을 묻지 않은 질문이면 판정 줄을 지운다."]
    if stated is None:
        return [f"judge_eol의 판정({verdicts[-1]})을 답변 마지막 줄에 '판정: {verdicts[-1]}'로 적어야 한다."]
    if not stated.startswith(verdicts[-1]):
        return [f"답변의 판정({stated})이 judge_eol의 판정({verdicts[-1]})과 다르다. judge_eol의 판정을 그대로 쓴다."]
    return []


def check_answer(verifier, messages):
    """검증자가 찾은 문제 목록. 검증자 응답을 읽지 못하면 통과시킨다."""
    steps = [s for s in trace_steps(messages) if not s.get("internal")]
    payload = json.dumps({"질문": str(messages[0].content), "도구실행": steps,
                          "답변초안": str(messages[-1].content)}, ensure_ascii=False)
    try:
        text = str(verifier.invoke([SystemMessage(VERIFY), HumanMessage(payload)]).content)
        out = json.loads(text[text.index("{"):text.rindex("}") + 1])
        return [] if out.get("ok", True) else [str(i) for i in out.get("issues", [])] or ["검증 실패"]
    except Exception as e:
        log.warning("검증 응답을 읽지 못함: %s", type(e).__name__)
        return []


def build_graph(llm, tools, schema=None, verifier=None, max_retries=1):
    """llm은 bind_tools가 끝난 Runnable. verifier는 도구를 묶지 않은 모델이며 None이면 검증 단계를 두지 않는다."""
    system = system_prompt(schema)

    def call_model(state: AgentState):
        return {"messages": [llm.invoke([SystemMessage(system)] + state["messages"])]}

    def verify(state: AgentState):
        if state.get("retries", 0) >= max_retries:
            return {}
        issues = guard_verdict(state["messages"]) or check_answer(verifier, state["messages"])
        if not issues:
            return {}
        note = HumanMessage(FEEDBACK.format(issues="\n- ".join(issues)), additional_kwargs={"verify": True})
        return {"messages": [note], "retries": state.get("retries", 0) + 1}

    g = StateGraph(AgentState)
    g.add_node("llm", call_model)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "llm")
    g.add_edge("tools", "llm")
    if verifier is None:
        g.add_conditional_edges("llm", tools_condition, {"tools": "tools", END: END})
    else:
        g.add_node("verify", verify)
        g.add_conditional_edges("llm", tools_condition, {"tools": "tools", END: "verify"})
        g.add_conditional_edges("verify", lambda s: "llm" if isinstance(s["messages"][-1], HumanMessage) else END,
                                {"llm": "llm", END: END})
    return g.compile()


PROVIDER_PACKAGES = {"openai": "langchain-openai", "anthropic": "langchain-anthropic",
                     "google_genai": "langchain-google-genai", "ollama": "langchain-ollama"}


def make_chat_model():
    """LLM_PROVIDER로 공급자를 고른다. 기본값은 azure."""
    provider = os.environ.get("LLM_PROVIDER", "azure").lower()
    if provider == "azure":
        from langchain_openai import AzureChatOpenAI
        return AzureChatOpenAI(azure_deployment=os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"], temperature=0)
    if provider in PROVIDER_PACKAGES:
        from langchain.chat_models import init_chat_model
        return init_chat_model(os.environ["LLM_MODEL"], model_provider=provider, temperature=0)
    raise ValueError(f"지원하지 않는 LLM_PROVIDER: {provider}")


def make_llm(tools):
    return make_chat_model().bind_tools(tools)


def make_embeddings():
    """임베딩 설정이 없으면 None을 반환하고 검색은 TF-IDF로 동작한다."""
    provider = os.environ.get("LLM_PROVIDER", "azure").lower()
    if provider == "azure" and os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"):
        from langchain_openai import AzureOpenAIEmbeddings
        return AzureOpenAIEmbeddings(azure_deployment=os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"])
    if provider == "openai" and os.environ.get("EMBEDDING_MODEL"):
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=os.environ["EMBEDDING_MODEL"])
    return None


def run_full(graph, question, recursion_limit=16):
    """답변, 호출한 도구 이름, 단계별 기록(도구 입력과 결과, 검증의 수정 요청)을 함께 반환."""
    out = graph.invoke({"messages": [("user", question)]}, {"recursion_limit": recursion_limit})
    steps = trace_steps(out["messages"])
    answer = next(m.content for m in reversed(out["messages"]) if isinstance(m, AIMessage))
    return answer, [s["tool"] for s in steps if not s.get("internal")], steps


def run(graph, question, recursion_limit=16):
    answer, called, _ = run_full(graph, question, recursion_limit)
    return answer, called
