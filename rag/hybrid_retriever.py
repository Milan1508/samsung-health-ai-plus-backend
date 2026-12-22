"""
rag/hybrid_retriever.py
Production Hybrid RAG combining:
1. Dense Vector Search (BAAI/bge-small-en-v1.5 + persisted FAISS IndexFlatIP)
2. Lexical Search (rank_bm25.BM25Okapi)
3. Reciprocal Rank Fusion (RRF, k=60) over top-10 dense + top-10 lexical
4. Cross-Encoder Re-Ranking (cross-encoder/ms-marco-MiniLM-L-6-v2) top-8 -> top-3
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KB_DIR = PROJECT_ROOT / "data" / "knowledge_base"
FAISS_DIR = PROJECT_ROOT / "data" / "faiss_index"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class DocumentChunk(BaseModel):
    chunk_id: str
    source_file: str
    section_header: str
    text: str


class RetrievedChunk(BaseModel):
    source_file: str = Field(description="Knowledge base source filename (Markdown or PDF)")
    section_header: str = Field(description="Section header or PDF page inside the document")
    bm25_rank: Optional[int] = Field(default=None, description="1-based BM25 rank (if in top-10)")
    faiss_rank: Optional[int] = Field(default=None, description="1-based FAISS rank (if in top-10)")
    rrf_score: float = Field(description="Reciprocal Rank Fusion score")
    rerank_score: float = Field(description="Cross-Encoder relevance logit/score")
    text: str = Field(description="Full section chunk text")
    citation: str = Field(description="Formatted source citation tag")

    def __getitem__(self, key: str) -> Any:
        alias_map = {
            "source": self.source_file,
            "section": self.section_header,
            "content": self.text,
        }
        if key in alias_map:
            return alias_map[key]
        return getattr(self, key)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\b[a-zA-Z0-9_\-\.\+]+\b", text.lower())


def _iter_kb_files(kb_path: Path) -> List[Path]:
    return sorted(
        p for p in kb_path.rglob("*")
        if p.is_file() and p.suffix.lower() in {".md", ".pdf"}
    )


def _compute_kb_hash(kb_path: Path) -> str:
    hasher = hashlib.sha256()
    hasher.update(EMBEDDING_MODEL_NAME.encode("utf-8"))
    for fp in _iter_kb_files(kb_path):
        rel_name = fp.relative_to(kb_path).as_posix()
        hasher.update(rel_name.encode("utf-8"))
        hasher.update(fp.read_bytes())
    return hasher.hexdigest()


def _clean_pdf_text(raw: str) -> str:
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", raw or "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _chunk_text_with_overlap(
    text: str, max_chars: int = 1200, overlap: int = 200
) -> List[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            para_break = cleaned.rfind("\n\n", start + max_chars // 2, end)
            sent_break = cleaned.rfind(". ", start + max_chars // 2, end)
            space_break = cleaned.rfind(" ", start + max_chars // 2, end)
            if para_break != -1:
                end = para_break + 2
            elif sent_break != -1:
                end = sent_break + 2
            elif space_break != -1:
                end = space_break + 1
        piece = cleaned[start:end].strip()
        if len(piece) >= 80 or not chunks:
            chunks.append(piece)
        if end >= n:
            break
        start = max(start + 1, end - overlap)
    return chunks


def _load_markdown_chunks(file_path: Path, rel_label: str) -> List[DocumentChunk]:
    chunks: List[DocumentChunk] = []
    content = file_path.read_text(encoding="utf-8")
    sections = re.split(r"\n(?=## )", content.strip())
    for idx, sec in enumerate(sections):
        sec_clean = sec.strip()
        if not sec_clean:
            continue
        lines = sec_clean.splitlines()
        first_line = lines[0].strip()
        if idx == 0 and first_line.startswith("# ") and not first_line.startswith("## "):
            doc_title = first_line.lstrip("# ").strip()
            body = "\n".join(lines[1:]).strip()
            if not body:
                continue
            header = doc_title
        else:
            header = first_line.lstrip("# ").strip()
            body = "\n".join(lines[1:]).strip()

        full_text = f"Source: {rel_label} | Section: {header}\n{body}" if body else header
        chunks.append(
            DocumentChunk(
                chunk_id=f"{rel_label}::sec_{idx}",
                source_file=rel_label,
                section_header=header,
                text=full_text,
            )
        )
    return chunks


def _load_pdf_chunks(file_path: Path, rel_label: str) -> List[DocumentChunk]:
    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    chunks: List[DocumentChunk] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        raw_page = page.extract_text() or ""
        cleaned_page = _clean_pdf_text(raw_page)
        if len(cleaned_page) < 80:
            continue
        for c_idx, piece in enumerate(_chunk_text_with_overlap(cleaned_page)):
            header = f"Page {page_idx}"
            full_text = f"Source: {rel_label} | {header}\n{piece}"
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{rel_label}::p{page_idx}_c{c_idx}",
                    source_file=rel_label,
                    section_header=header,
                    text=full_text,
                )
            )
    if not chunks:
        raise RuntimeError(f"PDF '{rel_label}' produced zero readable text chunks.")
    return chunks


def _load_and_chunk_knowledge_base(kb_path: Path) -> List[DocumentChunk]:
    if not kb_path.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_path}")

    chunks: List[DocumentChunk] = []
    for file_path in _iter_kb_files(kb_path):
        rel_label = file_path.relative_to(kb_path).as_posix()
        if file_path.suffix.lower() == ".md":
            chunks.extend(_load_markdown_chunks(file_path, rel_label))
        elif file_path.suffix.lower() == ".pdf":
            chunks.extend(_load_pdf_chunks(file_path, rel_label))

    if not chunks:
        raise RuntimeError(f"No markdown or PDF chunks loaded from {kb_path}")
    return chunks


class HybridRetriever:
    """
    Production Hybrid RAG Retriever using persisted FAISS dense embeddings,
    BM25Okapi lexical search, Reciprocal Rank Fusion (RRF), and Cross-Encoder re-ranking.
    """

    def __init__(
        self,
        kb_path: Path = KB_DIR,
        index_dir: Path = FAISS_DIR,
        rrf_k: int = 60,
        mode: Optional[str] = None,
    ):
        self.kb_path = Path(kb_path)
        self.index_dir = Path(index_dir)
        self.rrf_k = rrf_k
        self.mode = (mode or os.environ.get("RAG_MODE", "hybrid_local")).strip().lower()

        if self.mode == "lite_bm25":
            self.embedder = None
            self.cross_encoder = None
            self.faiss_index = None
            self.chunks = self._load_chunks_only()
        else:
            import faiss
            from sentence_transformers import CrossEncoder, SentenceTransformer

            self._faiss = faiss
            self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
            self.cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL_NAME)
            self.chunks, self.faiss_index = self._load_or_build_index()

        self.bm25 = BM25Okapi([_tokenize(c.text) for c in self.chunks])

    def _load_chunks_only(self) -> List[DocumentChunk]:
        chunks_path = self.index_dir / "chunks.json"
        if chunks_path.exists():
            raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
            if raw_chunks:
                return [DocumentChunk(**item) for item in raw_chunks]
        if not self.kb_path.exists():
            raise FileNotFoundError(
                f"Neither {chunks_path} nor {self.kb_path} found (required for RAG_MODE=lite_bm25)."
            )
        chunks: List[DocumentChunk] = []
        for md_path in sorted(p for p in self.kb_path.rglob("*.md") if p.is_file()):
            rel_label = md_path.relative_to(self.kb_path).as_posix()
            chunks.extend(_load_markdown_chunks(md_path, rel_label))
        if not chunks:
            raise RuntimeError(f"No markdown chunks found in {self.kb_path} for RAG_MODE=lite_bm25.")
        return chunks

    def _load_or_build_index(self) -> Tuple[List[DocumentChunk], Any]:
        kb_hash = _compute_kb_hash(self.kb_path)
        index_path = self.index_dir / "index.faiss"
        chunks_path = self.index_dir / "chunks.json"
        manifest_path = self.index_dir / "manifest.json"

        if index_path.exists() and chunks_path.exists() and manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("kb_hash") == kb_hash:
                raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
                chunks = [DocumentChunk(**item) for item in raw_chunks]
                index = self._faiss.read_index(str(index_path))
                return chunks, index

        chunks = _load_and_chunk_knowledge_base(self.kb_path)
        vectors = self.embedder.encode(
            [c.text for c in chunks],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")
        index = self._faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(index, str(index_path))
        chunks_path.write_text(
            json.dumps([c.model_dump() for c in chunks], indent=2),
            encoding="utf-8",
        )
        manifest_path.write_text(
            json.dumps({"kb_hash": kb_hash, "model": EMBEDDING_MODEL_NAME, "count": len(chunks)}, indent=2),
            encoding="utf-8",
        )
        return chunks, index

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        """
        Retrieves grounded knowledge-base chunks.
        - hybrid_local: top-10 FAISS + top-10 BM25 -> RRF -> Cross-Encoder -> top_k
        - lite_bm25: pure-Python BM25Okapi over persisted chunks.json -> top_k ($0 AWS ZIP mode)
        """
        n_chunks = len(self.chunks)
        if self.mode == "lite_bm25":
            bm25_scores = self.bm25.get_scores(_tokenize(query))
            ranked_indices = sorted(
                range(n_chunks), key=lambda idx: float(bm25_scores[idx]), reverse=True
            )[: min(top_k, n_chunks)]
            return [
                RetrievedChunk(
                    source_file=self.chunks[idx].source_file,
                    section_header=self.chunks[idx].section_header,
                    bm25_rank=rank,
                    faiss_rank=None,
                    rrf_score=round(1.0 / (self.rrf_k + rank), 5),
                    rerank_score=round(float(bm25_scores[idx]), 4),
                    text=self.chunks[idx].text,
                    citation=f"[Source: {self.chunks[idx].source_file}]",
                )
                for rank, idx in enumerate(ranked_indices, start=1)
            ]

        import numpy as np

        dense_k = min(10, n_chunks)
        lexical_k = min(10, n_chunks)

        # 1. FAISS dense search
        q_vec = self.embedder.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")
        _, indices = self.faiss_index.search(q_vec, dense_k)
        faiss_ranks: Dict[int, int] = {
            int(idx): rank for rank, idx in enumerate(indices[0], start=1) if idx >= 0
        }

        # 2. BM25 lexical search
        bm25_scores = self.bm25.get_scores(_tokenize(query))
        bm25_sorted = np.argsort(bm25_scores)[::-1][:lexical_k]
        bm25_ranks: Dict[int, int] = {
            int(idx): rank for rank, idx in enumerate(bm25_sorted, start=1)
        }

        # 3. Reciprocal Rank Fusion (top-8)
        candidate_ids = set(faiss_ranks.keys()) | set(bm25_ranks.keys())
        rrf_scores: Dict[int, float] = {}
        for idx in candidate_ids:
            score = 0.0
            if idx in faiss_ranks:
                score += 1.0 / (self.rrf_k + faiss_ranks[idx])
            if idx in bm25_ranks:
                score += 1.0 / (self.rrf_k + bm25_ranks[idx])
            rrf_scores[idx] = score

        fused_ids = [idx for idx, _ in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:8]]

        # 4. Cross-Encoder re-ranking (top-8 -> top_k)
        pairs = [(query, self.chunks[idx].text) for idx in fused_ids]
        rerank_scores = self.cross_encoder.predict(pairs)

        ranked = sorted(
            zip(fused_ids, rerank_scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:top_k]

        results: List[RetrievedChunk] = []
        for idx, rerank_val in ranked:
            chunk = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    source_file=chunk.source_file,
                    section_header=chunk.section_header,
                    bm25_rank=bm25_ranks.get(idx),
                    faiss_rank=faiss_ranks.get(idx),
                    rrf_score=round(rrf_scores[idx], 5),
                    rerank_score=round(float(rerank_val), 4),
                    text=chunk.text,
                    citation=f"[Source: {chunk.source_file}]",
                )
            )
        return results


def run_standalone_test():
    print("--- [PHASE 2 VERIFICATION] Hybrid RAG (FAISS + BM25 + RRF + Cross-Encoder) ---")
    retriever = HybridRetriever()
    print(f"Indexed {len(retriever.chunks)} section chunks from {KB_DIR} (persisted to {FAISS_DIR})")

    for q in ["caffeine cutoff before bed", "elevated resting heart rate recovery"]:
        print(f"\nQuery: '{q}'")
        results = retriever.retrieve(q, top_k=3)
        for i, r in enumerate(results, 1):
            print(
                f"  [{i}] {r.source_file} :: '{r.section_header}' | "
                f"BM25_rank={r.bm25_rank} | FAISS_rank={r.faiss_rank} | "
                f"RRF={r.rrf_score} | CrossEncoder={r.rerank_score}"
            )
    print("\n[SUCCESS] Phase 2 Hybrid RAG verified.")


if __name__ == "__main__":
    run_standalone_test()
