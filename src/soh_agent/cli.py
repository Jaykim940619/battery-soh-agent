import sys

from dotenv import load_dotenv

from .agent import build_graph, make_embeddings, make_llm, run
from .data import ensure_db
from .retriever import Retriever
from .tools import make_tools


def make_agent(db_path="data/cycles.duckdb", doc_dir="docs"):
    load_dotenv()
    ensure_db(db_path)
    tools = make_tools(db_path, Retriever(doc_dir, make_embeddings()))
    return build_graph(make_llm(tools), tools)


if __name__ == "__main__":
    answer, called = run(make_agent(), " ".join(sys.argv[1:]))
    print(answer)
    print("\n[호출 도구]", " → ".join(called) or "없음")
