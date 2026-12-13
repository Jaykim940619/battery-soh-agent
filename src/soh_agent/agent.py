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


def azure_llm(tools):
    from langchain_openai import AzureChatOpenAI
    return AzureChatOpenAI(azure_deployment=os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"],
                           temperature=0).bind_tools(tools)


def azure_embeddings():
    from langchain_openai import AzureOpenAIEmbeddings
    name = os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
    return AzureOpenAIEmbeddings(azure_deployment=name) if name else None


def run(graph, question, recursion_limit=12):
    out = graph.invoke({"messages": [("user", question)]}, {"recursion_limit": recursion_limit})
    called = [c["name"] for m in out["messages"] for c in getattr(m, "tool_calls", None) or []]
    return out["messages"][-1].content, called
