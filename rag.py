import re
from pathlib import Path
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

FAQ_PATH = Path(__file__).parent / "data" / "faq.md"

with open(FAQ_PATH, "r", encoding="utf-8") as f:
    faq_text = f.read()

# Split markdown by '# ' headers (replaces MarkdownHeaderTextSplitter)
documents: list[Document] = []
for section in re.split(r"(?m)(?=^#\s+)", faq_text):
    section = section.strip()
    if not section:
        continue
    first_line = section.splitlines()[0].lstrip("#").strip()
    documents.append(Document(page_content=section, metadata={"topic": first_line}))


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    """Minimal LangChain-compatible retriever using BM25."""

    def __init__(self, docs: list[Document], k: int = 2):
        self.docs = docs
        self.k = k
        corpus = [_tokenize(doc.page_content) for doc in docs]
        self._bm25 = BM25Okapi(corpus)

    def invoke(self, query: str) -> list[Document]:
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.docs[i] for i in ranked[: self.k]]


retriever = BM25Retriever(documents, k=2)