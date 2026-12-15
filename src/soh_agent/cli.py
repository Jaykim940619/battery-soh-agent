import os
import sys

from dotenv import load_dotenv

from .agent import build_graph, make_chat_model, make_embeddings, run
from .data import ensure_db, read_cycles
from .predictor import make_predictor
from .retriever import Retriever
from .tools import make_tools, schema_text


def make_agent(db_path="data/cycles.duckdb", doc_dir="docs"):
    load_dotenv()
    ensure_db(db_path)
    protect = os.environ.get("SOH_PROTECT_MODEL", "false").lower() == "true"
    retriever = Retriever(doc_dir, make_embeddings(), exclude_prefix="internal_" if protect else None)
    tools = make_tools(db_path, retriever, make_predictor(read_cycles(db_path)), protect)
    model = make_chat_model()
    verifier = model if os.environ.get("SOH_VERIFY", "true").lower() == "true" else None
    return build_graph(model.bind_tools(tools), tools, schema_text(protect), verifier)


if __name__ == "__main__":
    answer, called = run(make_agent(), " ".join(sys.argv[1:]))
    print(answer)
    print("\n[호출 도구]", " → ".join(called) or "없음")
