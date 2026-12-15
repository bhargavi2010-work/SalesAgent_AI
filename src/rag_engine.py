"""Production Hybrid RAG Engine & Persistent SQLite Vector Store.

Implements:
- Document ingestion (.md, .txt, .pdf) with page & section metadata extraction
- SHA-256 duplicate document detection & automatic document versioning
- Product-isolated SQLite persistence (chunks + Gemini dense embeddings)
- Hybrid retrieval: Dense semantic cosine + Okapi BM25 lexical scoring
- Metadata-aware reranking & calibrated relevance thresholding with explicit abstention
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src import database as db
from src.config import (
    ALLOWED_UPLOAD_EXTENSIONS,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_TOP_K,
    GEMINI_API_KEY,
    GEMINI_EMBEDDING_MODEL,
    KNOWLEDGE_BASE_DIR,
    MAX_UPLOAD_SIZE_MB,
    RAG_RELEVANCE_THRESHOLD,
    can_reach_gemini,
    get_logger,
    has_valid_gemini_key,
)

logger = get_logger("salesagent.rag")

STOPWORDS = {
    "the", "a", "an", "and", "or", "is", "are", "was", "were", "be", "to",
    "of", "in", "for", "on", "with", "at", "by", "from", "as", "it", "this",
    "that", "can", "will", "your", "our", "we", "you", "their", "they", "what",
    "how", "does", "do", "any", "have", "has", "about", "there",
}


@dataclass
class DocumentChunk:
    """Single indexed chunk with full provenance metadata."""

    chunk_id: str
    source: str
    section: str
    text: str
    product_id: str = ""
    document_id: int = 0
    page_number: int | None = 1
    version: str = "1.0"


@dataclass
class RetrievedChunk:
    """Search result returned by Hybrid Retrieval + Reranking."""

    chunk: DocumentChunk
    score: float  # Calibrated rerank score (NOT a percentage confidence)
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rerank_score: float = 0.0
    relevance_label: str = "Medium"


@dataclass
class RetrievalResult:
    """Complete retrieval bundle including evidence-sufficiency verdict."""

    query: str
    product_id: str
    embedding_mode: str
    chunks: list[RetrievedChunk]
    has_relevant_evidence: bool
    best_score: float


def _tokenize_unigrams(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


def _tokenize(text: str) -> list[str]:
    """Unigrams + bigrams for BM25 and TF-IDF."""
    filtered = _tokenize_unigrams(text)
    bigrams = [f"{filtered[i]}_{filtered[i + 1]}" for i in range(len(filtered) - 1)]
    return filtered + bigrams


def _bump_version(current_version: str) -> str:
    try:
        major = int(str(current_version).split(".")[0])
        return f"{major + 1}.0"
    except Exception:
        return "2.0"


def _classify_relevance(score: float) -> str:
    if score >= 0.52:
        return "High"
    if score >= RAG_RELEVANCE_THRESHOLD:
        return "Medium"
    return "Low"


class KnowledgeBaseRAG:
    """Product-isolated Hybrid RAG Engine backed by SQLite."""

    def __init__(
        self,
        kb_dir: Path = KNOWLEDGE_BASE_DIR,
        api_key: str | None = None,
        index_path: Path | None = None,
        product_id: str | None = None,
    ) -> None:
        self.kb_dir = Path(kb_dir)
        self.product_id = product_id or self.kb_dir.name
        self.api_key = (api_key if api_key is not None else GEMINI_API_KEY).strip()
        self.index_path = index_path  # retained for signature compatibility

        self.chunks: list[DocumentChunk] = []
        self.embedding_mode: str = "bm25+tfidf"
        self.dense_matrix: np.ndarray | None = None

        # Lexical / TF-IDF + Okapi BM25 structures
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.tfidf_matrix: np.ndarray | None = None
        self.bm25_doc_tokens: list[Counter[str]] = []
        self.bm25_doc_lens: list[int] = []
        self.bm25_avgdl: float = 1.0
        self.bm25_idf: dict[str, float] = {}

        db.init_db()
        self.build_index()

    # ------------------------------------------------------------------
    # 1. Page-Aware Document Parsing & Metadata Chunking
    # ------------------------------------------------------------------
    def _extract_pages(self, path: Path) -> list[tuple[int | None, str]]:
        suffix = path.suffix.lower()
        if suffix in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if not text:
                raise ValueError(f"Document '{path.name}' is empty.")
            return [(1, text)]
        if suffix == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pages: list[tuple[int | None, str]] = []
            for p_idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    pages.append((p_idx, txt))
            if not pages:
                raise ValueError(f"PDF '{path.name}' contains no extractable text.")
            return pages
        raise ValueError(f"Unsupported file type '{suffix}'.")

    def _chunk_pages(
        self,
        pages: list[tuple[int | None, str]],
        document_id: int,
        source_name: str,
        version: str,
    ) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        idx = 0

        for page_num, page_text in pages:
            sections: list[tuple[str, str]] = []
            current_heading = f"Page {page_num}" if page_num and len(pages) > 1 else "Overview"
            buffer: list[str] = []

            for line in page_text.splitlines():
                heading_match = re.match(r"^(#{1,3})\s+(.*)", line.strip())
                if heading_match:
                    if buffer:
                        sections.append((current_heading, "\n".join(buffer).strip()))
                        buffer = []
                    current_heading = heading_match.group(2).strip()
                else:
                    buffer.append(line)

            if buffer:
                sections.append((current_heading, "\n".join(buffer).strip()))

            for heading, body in sections:
                if not body:
                    continue
                if len(body) <= CHUNK_SIZE:
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{self.product_id}::{source_name}::v{version}::c{idx}",
                            product_id=self.product_id,
                            document_id=document_id,
                            source=source_name,
                            section=heading,
                            page_number=page_num,
                            version=version,
                            text=f"{heading}\n{body}",
                        )
                    )
                    idx += 1
                else:
                    start = 0
                    while start < len(body):
                        end = min(len(body), start + CHUNK_SIZE)
                        piece = body[start:end].strip()
                        if piece:
                            chunks.append(
                                DocumentChunk(
                                    chunk_id=f"{self.product_id}::{source_name}::v{version}::c{idx}",
                                    product_id=self.product_id,
                                    document_id=document_id,
                                    source=source_name,
                                    section=heading,
                                    page_number=page_num,
                                    version=version,
                                    text=f"{heading}\n{piece}",
                                )
                            )
                            idx += 1
                        if end >= len(body):
                            break
                        start = max(end - CHUNK_OVERLAP, start + 1)
        return chunks

    # ------------------------------------------------------------------
    # 2. Filesystem Sync, Deduplication, Versioning & Embedding Storage
    # ------------------------------------------------------------------
    def _embed_texts_gemini(self, texts: list[str]) -> list[list[float]] | None:
        if not texts or not has_valid_gemini_key(self.api_key) or not can_reach_gemini():
            return None
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(
                    timeout=15000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            response = client.models.embed_content(
                model=GEMINI_EMBEDDING_MODEL,
                contents=texts,
            )
            return [list(emb.values) for emb in response.embeddings]
        except Exception as exc:
            logger.warning("Gemini dense embedding failed for %s; falling back to lexical: %s", self.product_id, exc)
            return None

    def _index_disk_file(self, path: Path, version: str = "1.0") -> int:
        raw_bytes = path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        file_type = path.suffix.lower().lstrip(".")
        try:
            pages = self._extract_pages(path)
            doc_id = db.upsert_document(
                product_id=self.product_id,
                filename=path.name,
                file_type=file_type,
                size_bytes=len(raw_bytes),
                sha256=sha256,
                version=version,
                chunk_count=0,
                status="Processing",
            )
            chunks = self._chunk_pages(pages, doc_id, path.name, version)
            vectors = self._embed_texts_gemini([c.text for c in chunks])
            rows: list[dict[str, Any]] = []
            for i, c in enumerate(chunks):
                rows.append(
                    {
                        "chunk_id": c.chunk_id,
                        "product_id": self.product_id,
                        "document_name": c.source,
                        "section": c.section,
                        "page_number": c.page_number,
                        "version": c.version,
                        "text": c.text,
                        "embedding": vectors[i] if vectors and i < len(vectors) else None,
                    }
                )
            db.replace_document_chunks(doc_id, rows)
            db.upsert_document(
                product_id=self.product_id,
                filename=path.name,
                file_type=file_type,
                size_bytes=len(raw_bytes),
                sha256=sha256,
                version=version,
                chunk_count=len(rows),
                status="Indexed",
            )
            return doc_id
        except Exception as exc:
            doc_id = db.upsert_document(
                product_id=self.product_id,
                filename=path.name,
                file_type=file_type,
                size_bytes=len(raw_bytes),
                sha256=sha256,
                version=version,
                chunk_count=0,
                status="Failed",
                error_message=str(exc),
            )
            logger.error("Failed to index %s (%s): %s", path.name, self.product_id, exc)
            raise

    def build_index(self) -> None:
        """Sync kb_dir with SQLite, embed missing vectors, and build in-memory hybrid indexes."""
        self.kb_dir.mkdir(parents=True, exist_ok=True)
        disk_files = {
            p.name: p
            for p in sorted(self.kb_dir.iterdir())
            if p.is_file() and p.suffix.lower() in ALLOWED_UPLOAD_EXTENSIONS
        }
        existing_docs = {d["filename"]: d for d in db.list_documents(self.product_id)}

        # Remove DB entries whose files no longer exist on disk
        for fname, doc in existing_docs.items():
            if fname not in disk_files:
                db.delete_document(int(doc["id"]))

        # Index new or modified files on disk
        for fname, path in disk_files.items():
            raw_bytes = path.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            existing = existing_docs.get(fname)
            if existing is None:
                try:
                    self._index_disk_file(path, version="1.0")
                except Exception:
                    pass
            elif existing["sha256"] != sha or existing["status"] == "Needs re-indexing":
                new_ver = existing["version"] if existing["status"] == "Needs re-indexing" else _bump_version(existing["version"])
                try:
                    self._index_disk_file(path, version=new_ver)
                except Exception:
                    pass

        self._reload_from_db()

    def _reload_from_db(self) -> None:
        rows = db.load_product_chunks(self.product_id)
        self.chunks = [
            DocumentChunk(
                chunk_id=r["chunk_id"],
                product_id=r["product_id"],
                document_id=int(r["document_id"]),
                source=r["document_name"],
                section=r["section"],
                page_number=r["page_number"],
                version=r["version"],
                text=r["text"],
            )
            for r in rows
        ]

        if not self.chunks:
            self.dense_matrix = None
            self.tfidf_matrix = None
            self.bm25_doc_tokens = []
            self.embedding_mode = "empty"
            return

        # Backfill missing dense embeddings if Gemini is reachable now
        missing_indices = [i for i, r in enumerate(rows) if not r.get("embedding_json")]
        if missing_indices and has_valid_gemini_key(self.api_key) and can_reach_gemini():
            vectors = self._embed_texts_gemini([rows[i]["text"] for i in missing_indices])
            if vectors and len(vectors) == len(missing_indices):
                with db.get_conn() as conn:
                    for pos, vec in zip(missing_indices, vectors):
                        conn.execute(
                            "UPDATE chunks SET embedding_json = ? WHERE chunk_id = ?",
                            (json.dumps(vec), rows[pos]["chunk_id"]),
                        )
                rows = db.load_product_chunks(self.product_id)

        # Build dense matrix if all chunks have matching-dimension vectors
        parsed_vecs: list[list[float]] = []
        for r in rows:
            if r.get("embedding_json"):
                try:
                    parsed_vecs.append(json.loads(r["embedding_json"]))
                except Exception:
                    parsed_vecs = []
                    break
            else:
                parsed_vecs = []
                break

        if parsed_vecs and len({len(v) for v in parsed_vecs}) == 1:
            mat = np.array(parsed_vecs, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.dense_matrix = mat / norms
            self.embedding_mode = f"hybrid (bm25 + {GEMINI_EMBEDDING_MODEL})"
        else:
            self.dense_matrix = None
            self.embedding_mode = "hybrid (bm25 + tfidf)"

        self._build_lexical_indexes()

    def _build_lexical_indexes(self) -> None:
        tokenized_docs = [_tokenize(c.text) for c in self.chunks]
        df: Counter[str] = Counter()
        self.bm25_doc_tokens = []
        self.bm25_doc_lens = []

        for tokens in tokenized_docs:
            counts = Counter(tokens)
            self.bm25_doc_tokens.append(counts)
            self.bm25_doc_lens.append(max(1, len(tokens)))
            df.update(counts.keys())

        n_docs = len(tokenized_docs)
        self.bm25_avgdl = sum(self.bm25_doc_lens) / float(max(1, n_docs))
        self.bm25_idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

        self.vocab = {term: i for i, term in enumerate(sorted(df.keys()))}
        n_terms = len(self.vocab)
        if n_terms == 0:
            self.tfidf_matrix = np.zeros((n_docs, 1), dtype=np.float32)
            self.idf = np.ones(1, dtype=np.float32)
            return

        self.idf = np.array(
            [math.log((1 + n_docs) / (1 + df[term])) + 1.0 for term in sorted(df.keys())],
            dtype=np.float32,
        )
        matrix = np.zeros((n_docs, n_terms), dtype=np.float32)
        for row_idx, counts in enumerate(self.bm25_doc_tokens):
            for term, count in counts.items():
                col_idx = self.vocab[term]
                matrix[row_idx, col_idx] = (1.0 + math.log(count)) * self.idf[col_idx]

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.tfidf_matrix = matrix / norms

    # ------------------------------------------------------------------
    # 3. Document Upload, Deduplication, Reindex & Deletion
    # ------------------------------------------------------------------
    def ingest_file(self, filename: str, raw_bytes: bytes) -> dict[str, Any]:
        """Validate, deduplicate by SHA-256, version, and index an uploaded document."""
        clean_name = Path(filename).name
        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", clean_name)
        suffix = Path(safe_name).suffix.lower()
        if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
            raise ValueError(f"Unsupported file type '{suffix}'. Allowed: .pdf, .txt, .md")

        max_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024
        if not raw_bytes:
            raise ValueError("Uploaded file is empty.")
        if len(raw_bytes) > max_bytes:
            raise ValueError(f"File exceeds maximum size of {MAX_UPLOAD_SIZE_MB} MB.")

        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        dup_doc = db.get_document_by_hash(self.product_id, sha256)
        if dup_doc is not None:
            return {
                "status": "duplicate",
                "duplicate": True,
                "filename": dup_doc["filename"],
                "version": dup_doc["version"],
                "document": dup_doc,
                "stats": self.get_stats(),
            }

        existing_by_name = db.get_document_by_name(self.product_id, safe_name)
        next_version = _bump_version(existing_by_name["version"]) if existing_by_name else "1.0"

        self.kb_dir.mkdir(parents=True, exist_ok=True)
        target_path = self.kb_dir / safe_name
        target_path.write_bytes(raw_bytes)

        doc_id = self._index_disk_file(target_path, version=next_version)
        self._reload_from_db()
        doc = db.get_document(doc_id)
        return {
            "status": "updated" if existing_by_name else "indexed",
            "duplicate": False,
            "filename": safe_name,
            "version": next_version,
            "document": doc,
            "stats": self.get_stats(),
        }

    def reindex_document(self, doc_id: int) -> dict[str, Any]:
        doc = db.get_document(doc_id)
        if not doc or doc["product_id"] != self.product_id:
            raise ValueError("Document not found for this product.")
        path = self.kb_dir / doc["filename"]
        if not path.exists():
            raise FileNotFoundError(f"Source file '{doc['filename']}' missing on disk.")
        self._index_disk_file(path, version=doc["version"])
        self._reload_from_db()
        return db.get_document(doc_id) or doc

    def delete_document_by_id(self, doc_id: int) -> dict[str, Any]:
        doc = db.get_document(doc_id)
        if not doc or doc["product_id"] != self.product_id:
            raise ValueError("Document not found for this product.")
        path = self.kb_dir / doc["filename"]
        if path.exists() and path.is_file():
            path.unlink()
        deleted = db.delete_document(doc_id)
        self._reload_from_db()
        return deleted or doc

    def add_document(self, filename: str, content: str) -> int:
        """Backward-compatible helper for Streamlit app.py."""
        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(filename).name)
        if not safe_name.lower().endswith((".md", ".txt")):
            safe_name += ".md"
        self.ingest_file(safe_name, content.encode("utf-8"))
        return len(self.chunks)

    # ------------------------------------------------------------------
    # 4. Hybrid Retrieval (Dense + BM25) + Metadata Reranking
    # ------------------------------------------------------------------
    def _embed_query_gemini(self, query: str) -> np.ndarray | None:
        if not has_valid_gemini_key(self.api_key) or not can_reach_gemini():
            return None
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(
                    timeout=15000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            response = client.models.embed_content(
                model=GEMINI_EMBEDDING_MODEL,
                contents=query,
            )
            vec = np.array(response.embeddings[0].values, dtype=np.float32)
            norm = np.linalg.norm(vec)
            return vec / norm if norm > 0 else vec
        except Exception:
            return None

    def _embed_query_tfidf(self, query: str) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        counts = Counter(_tokenize(query))
        for term, count in counts.items():
            if term in self.vocab and self.idf is not None:
                col_idx = self.vocab[term]
                vec[col_idx] = (1.0 + math.log(count)) * self.idf[col_idx]
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def _compute_bm25_scores(self, query: str) -> np.ndarray:
        q_tokens = _tokenize(query)
        n_docs = len(self.chunks)
        scores = np.zeros(n_docs, dtype=np.float32)
        if not q_tokens or n_docs == 0:
            return scores

        k1 = 1.5
        b = 0.75
        for idx, doc_counts in enumerate(self.bm25_doc_tokens):
            dl = self.bm25_doc_lens[idx]
            s = 0.0
            for term in q_tokens:
                tf = doc_counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self.bm25_idf.get(term, 0.0)
                denom = tf + k1 * (1.0 - b + b * (dl / self.bm25_avgdl))
                s += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-6))
            # Saturating normalization into [0, 1)
            scores[idx] = float(s / (s + 2.2)) if s > 0 else 0.0
        return scores

    def _rerank_score(self, query: str, chunk: DocumentChunk, base_hybrid: float, bm25_s: float) -> float:
        q_unigrams = set(_tokenize_unigrams(query))
        if not q_unigrams:
            return base_hybrid

        section_tokens = set(_tokenize_unigrams(chunk.section))
        heading_overlap = len(q_unigrams & section_tokens) / float(len(q_unigrams))

        chunk_lower = chunk.text.lower()
        q_clean = " ".join(_tokenize_unigrams(query))
        phrase_hit = 1.0 if (len(q_clean) >= 5 and q_clean in chunk_lower) else 0.0

        # Domain keyword alignment boost when lexical match exists
        domain_bonus = 0.0
        if bm25_s > 0.05:
            if any(k in q_unigrams for k in {"price", "pricing", "cost", "plan", "plans", "tier", "tiers", "roi"}) and "$" in chunk.text:
                domain_bonus += 0.06
            if any(k in q_unigrams for k in {"security", "compliance", "gdpr", "soc", "pci", "encryption"}) and any(
                w in chunk_lower for w in ("soc", "gdpr", "pci", "iso", "encrypt")
            ):
                domain_bonus += 0.06

        boost = min(0.18, 0.10 * heading_overlap + 0.08 * phrase_hit + domain_bonus)
        return min(1.0, float(base_hybrid + boost))

    def retrieve_detailed(self, query: str, top_k: int = DEFAULT_TOP_K) -> RetrievalResult:
        """Execute Hybrid (Dense + BM25) Retrieval + Reranking with evidence threshold."""
        if not self.chunks:
            return RetrievalResult(
                query=query,
                product_id=self.product_id,
                embedding_mode=self.embedding_mode,
                chunks=[],
                has_relevant_evidence=False,
                best_score=0.0,
            )

        using_dense = False
        dense_scores = np.zeros(len(self.chunks), dtype=np.float32)

        if self.dense_matrix is not None and has_valid_gemini_key(self.api_key):
            q_vec = self._embed_query_gemini(query)
            if q_vec is not None and q_vec.shape[0] == self.dense_matrix.shape[1]:
                dense_scores = np.clip(self.dense_matrix @ q_vec, 0.0, 1.0)
                using_dense = True

        if not using_dense and self.tfidf_matrix is not None:
            q_vec = self._embed_query_tfidf(query)
            dense_scores = np.clip(self.tfidf_matrix @ q_vec, 0.0, 1.0)

        bm25_scores = self._compute_bm25_scores(query)
        hybrid_scores = (0.65 * dense_scores + 0.35 * bm25_scores) if using_dense else (0.45 * dense_scores + 0.55 * bm25_scores)

        cand_k = min(len(self.chunks), max(top_k * 2, 8))
        cand_indices = np.argsort(hybrid_scores)[::-1][:cand_k]

        reranked: list[RetrievedChunk] = []
        for idx in cand_indices:
            i = int(idx)
            c = self.chunks[i]
            d_s = float(dense_scores[i])
            b_s = float(bm25_scores[i])
            r_s = self._rerank_score(query, c, float(hybrid_scores[i]), b_s)
            reranked.append(
                RetrievedChunk(
                    chunk=c,
                    score=r_s,
                    dense_score=d_s,
                    bm25_score=b_s,
                    rerank_score=r_s,
                    relevance_label=_classify_relevance(r_s),
                )
            )

        reranked.sort(key=lambda item: item.rerank_score, reverse=True)
        final_chunks = reranked[: min(top_k, len(reranked))]
        best_score = final_chunks[0].rerank_score if final_chunks else 0.0

        # Calibrated evidence check: require either lexical BM25 overlap or strong dense similarity
        has_evidence = False
        if final_chunks:
            top = final_chunks[0]
            has_evidence = (
                top.rerank_score >= RAG_RELEVANCE_THRESHOLD
                and (top.bm25_score >= 0.06 or (using_dense and top.dense_score >= 0.56))
            )

        return RetrievalResult(
            query=query,
            product_id=self.product_id,
            embedding_mode=self.embedding_mode if using_dense else "hybrid (bm25 + tfidf)",
            chunks=final_chunks,
            has_relevant_evidence=has_evidence,
            best_score=best_score,
        )

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
        """Backward-compatible wrapper returning ranked RetrievedChunk list."""
        return self.retrieve_detailed(query=query, top_k=top_k).chunks

    def get_stats(self) -> dict[str, str | int]:
        sources = sorted({c.source for c in self.chunks})
        return {
            "product_id": self.product_id,
            "documents": len(sources),
            "chunks": len(self.chunks),
            "embedding_mode": self.embedding_mode,
            "sources": ", ".join(sources),
        }
