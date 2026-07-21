"""PDF extraction, chunking, retrieval, and grounded answer generation."""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from io import BytesIO
from math import log, sqrt
import re
from typing import BinaryIO, Sequence


@dataclass(frozen=True)
class Chunk:
    text: str
    page: int
    index: int


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


def normalize_text(text: str) -> str:
    return " ".join(text.replace("\x00", " ").split())


def chunk_text(text: str, page: int, chunk_size: int = 900, overlap: int = 150) -> list[Chunk]:
    """Split text into overlapping word-boundary chunks."""
    clean = normalize_text(text)
    if not clean:
        return []
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    chunks: list[Chunk] = []
    start = 0
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        if end < len(clean):
            boundary = clean.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        part = clean[start:end].strip()
        if part:
            chunks.append(Chunk(text=part, page=page, index=len(chunks)))
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return chunks


def extract_pdf(file: BinaryIO | bytes) -> tuple[list[Chunk], int]:
    """Extract page-aware text chunks from a PDF file."""
    from pypdf import PdfReader

    source = BytesIO(file) if isinstance(file, bytes) else file
    reader = PdfReader(source)
    if reader.is_encrypted:
        raise ValueError("Password-protected PDFs are not supported.")

    chunks: list[Chunk] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        chunks.extend(chunk_text(text, page_number))
    return chunks, len(reader.pages)


class DocumentIndex:
    """Small in-memory TF-IDF index suitable for a portfolio prototype."""

    def __init__(self, chunks: Sequence[Chunk]):
        if not chunks:
            raise ValueError("No readable text was found in the PDF.")
        self.chunks = list(chunks)
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            self.matrix = self.vectorizer.fit_transform(chunk.text for chunk in self.chunks)
            self._backend = "sklearn"
        except ImportError:
            self._backend = "stdlib"
            self._documents = [_tokens(chunk.text) for chunk in self.chunks]
            document_frequency = Counter(token for doc in self._documents for token in set(doc))
            total = len(self._documents)
            self._idf = {
                token: log((1 + total) / (1 + count)) + 1
                for token, count in document_frequency.items()
            }
            self._vectors = [_tfidf_vector(doc, self._idf) for doc in self._documents]

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        clean_query = normalize_text(query)
        if not clean_query:
            return []
        if self._backend == "sklearn":
            from sklearn.metrics.pairwise import cosine_similarity

            query_vector = self.vectorizer.transform([clean_query])
            scores = cosine_similarity(query_vector, self.matrix).ravel().tolist()
        else:
            query_vector = _tfidf_vector(_tokens(clean_query), self._idf)
            scores = [_cosine(query_vector, vector) for vector in self._vectors]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: max(1, top_k)]
        return [
            SearchResult(chunk=self.chunks[i], score=float(scores[i]))
            for i in ranked
            if scores[i] > 0
        ]


def _tokens(text: str) -> list[str]:
    return re.findall(r"\b\w\w+\b", text.lower(), flags=re.UNICODE)


def _tfidf_vector(tokens: Sequence[str], idf: dict[str, float]) -> dict[str, float]:
    counts = Counter(token for token in tokens if token in idf)
    if not counts:
        return {}
    vector = {token: (1 + log(count)) * idf[token] for token, count in counts.items()}
    norm = sqrt(sum(value * value for value in vector.values())) or 1.0
    return {token: value / norm for token, value in vector.items()}


def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
    return sum(value * right.get(token, 0.0) for token, value in left.items())


def build_context(results: Sequence[SearchResult]) -> str:
    return "\n\n".join(
        f"[Page {result.chunk.page}]\n{result.chunk.text}" for result in results
    )


def answer_question(
    question: str,
    results: Sequence[SearchResult],
    api_key: str,
    model: str = "gpt-4.1-mini",
) -> str:
    """Generate a concise answer that is grounded only in retrieved PDF text."""
    if not results:
        return "I could not find relevant information in the document."

    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    context = build_context(results)
    response = client.responses.create(
        model=model,
        instructions=(
            "You are a careful PDF reading assistant. Answer only from the supplied document "
            "context. If the context is insufficient, say so clearly. Cite every factual claim "
            "with the relevant page marker in square brackets, for example [Page 3]. Do not use "
            "outside knowledge. Keep the answer concise and easy to understand."
        ),
        input=f"Question:\n{question}\n\nDocument context:\n{context}",
    )
    return response.output_text.strip()
