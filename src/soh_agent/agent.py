"""LangGraph 기반 단일 Agent. LLM 노드와 도구 노드를 오가며 답을 만든다."""
import os

from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .tools import SCHEMA

SYSTEM = f"""배터리 진단 데이터를 분석하는 보조 Agent다.
- 수치는 반드시 도구 결과에서 가져온다. 추정으로 답하지 않는다.
- 판정 기준과 용어는 search_docs로 확인하고 출처 파일명을 밝힌다.
- 예측값은 95% 구간과 함께 제시한다.
- 수명 종료 판정은 predict_soh의 95% 구간을 문서의 판정 기준에 대입해 내린다. 실측값만으로 판정하지 않는다.
- 판정을 묻는 질문에는 근거를 먼저 쓰고, 답변 마지막 줄에 아래 셋 중 하나를 쓴다.
  "판정: 수명 종료" (95% 구간 전체가 기준 미만), "판정: 보류" (구간이 기준을 포함), "판정: 정상" (구간 전체가 기준 초과)
- 실험 조건처럼 테이블 컬럼에 없는 항목은 search_docs로 먼저 확인한다.
- 조회 결과가 잘렸으면 쿼리를 고쳐 다시 조회한다.
- 기준값은 문서에서 확인한 값을 쿼리에 그대로 쓴다. 업계 통념의 값(예: SOH 0.8)으로 바꾸지 않는다.
- 답변에 쓰는 조건과 수치는 실제로 실행한 쿼리의 조건, 결과와 일치해야 한다. 다르면 쿼리를 고쳐 다시 조회한다.
- 도구로 확인할 수 없는 내용은 확인할 수 없다고 답한다.
테이블 스키마: {SCHEMA}"""


def build_graph(llm, tools):
    """llm은 bind_tools가 끝난 Runnable. 테스트에서는 가짜 LLM을 주입한다."""
    def call_model(state: MessagesState):
        return {"messages": [llm.invoke([SystemMessage(SYSTEM)] + state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("llm", call_model)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "llm")
    g.add_conditional_edges("llm", tools_condition, {"tools": "tools", END: END})
    g.add_edge("tools", "llm")
    return g.compile()


PROVIDER_PACKAGES = {"openai": "langchain-openai", "anthropic": "langchain-anthropic",
                     "google_genai": "langchain-google-genai", "ollama": "langchain-ollama"}


def make_llm(tools):
    """LLM_PROVIDER로 공급자를 고른다. 기본값은 azure."""
    provider = os.environ.get("LLM_PROVIDER", "azure").lower()
    if provider == "azure":
        from langchain_openai import AzureChatOpenAI
        llm = AzureChatOpenAI(azure_deployment=os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"],
                              temperature=0)
    elif provider in PROVIDER_PACKAGES:
        from langchain.chat_models import init_chat_model
        llm = init_chat_model(os.environ["LLM_MODEL"], model_provider=provider, temperature=0)
    else:
        raise ValueError(f"지원하지 않는 LLM_PROVIDER: {provider}")
    return llm.bind_tools(tools)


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


def run_full(graph, question, recursion_limit=12):
    """답변, 호출한 도구 이름, 단계별 기록(도구 입력과 결과)을 함께 반환."""
    out = graph.invoke({"messages": [("user", question)]}, {"recursion_limit": recursion_limit})
    steps, by_id = [], {}
    for m in out["messages"]:
        for c in getattr(m, "tool_calls", None) or []:
            by_id[c["id"]] = {"tool": c["name"], "args": c["args"], "result": None}
            steps.append(by_id[c["id"]])
        if getattr(m, "tool_call_id", None) in by_id:
            by_id[m.tool_call_id]["result"] = str(m.content)[:500]
    return out["messages"][-1].content, [s["tool"] for s in steps], steps


def run(graph, question, recursion_limit=12):
    answer, called, _ = run_full(graph, question, recursion_limit)
    return answer, called
