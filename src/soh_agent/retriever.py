"""docs/ 마크다운 문서 검색. 임베딩 함수가 없으면 TF-IDF로 대체."""
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def chunk_markdown(doc_dir, exclude_prefix=None):
    chunks = []
    for path in sorted(Path(doc_dir).glob("*.md")):
        if exclude_prefix and path.name.startswith(exclude_prefix):
            continue
        title, buf = path.stem, []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("#") and buf:
                chunks.append({"source": path.name, "title": title, "text": "\n".join(buf).strip()})
                buf = []
            if line.startswith("#"):
                title = line.lstrip("# ").strip()
            buf.append(line)
        if buf:
            chunks.append({"source": path.name, "title": title, "text": "\n".join(buf).strip()})
    return [c for c in chunks if c["text"]]


class Retriever:
    def __init__(self, doc_dir, embed=None, exclude_prefix=None):
        self.chunks = chunk_markdown(doc_dir, exclude_prefix)
        texts = [c["text"] for c in self.chunks]
        self.embed = embed
        if embed is None:
            self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3)).fit(texts)
            self.matrix = self.tfidf.transform(texts).toarray()
        else:
            self.matrix = np.asarray(embed.embed_documents(texts))
        self.matrix = self._normalize(self.matrix)

    @staticmethod
    def _normalize(m):
        return m / np.clip(np.linalg.norm(m, axis=-1, keepdims=True), 1e-12, None)

    def search(self, query, k=3):
        if self.embed is None:
            q = self.tfidf.transform([query]).toarray()[0]
        else:
            q = np.asarray(self.embed.embed_query(query))
        scores = self.matrix @ self._normalize(q)
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]
