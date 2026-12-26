"""Hybrid retrieval (BM25 + Dense TF-IDF/SVD + RRF + Cross-Reference Graph Expansion)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .schemas import Clause, RetrievedItem

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


class BM25Index:
    """Lightweight Okapi BM25 index over clauses."""

    def __init__(self, clauses: List[Clause], k1: float = 1.5, b: float = 0.75) -> None:
        self.clauses = clauses
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(f"{c.title} {c.text}") for c in clauses]
        self.doc_lens = [len(t) for t in self.doc_tokens]
        self.avgdl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0
        self.doc_freqs: Dict[str, int] = Counter()
        self.term_freqs = [Counter(t) for t in self.doc_tokens]
        for tf in self.term_freqs:
            for term in tf:
                self.doc_freqs[term] += 1
        self.n_docs = len(clauses)

    def search(self, query: str, top_k: int = 5) -> List[RetrievedItem]:
        q_tokens = tokenize(query)
        scores: List[Tuple[int, float]] = []
        for idx, tf in enumerate(self.term_freqs):
            score = 0.0
            dl = self.doc_lens[idx]
            for qt in q_tokens:
                df = self.doc_freqs.get(qt, 0)
                if df == 0:
                    continue
                idf = math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))
                f = tf.get(qt, 0)
                if f > 0:
                    score += idf * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if score > 0:
                scores.append((idx, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return [
            RetrievedItem(
                item_id=self.clauses[i].clause_id,
                section_no=self.clauses[i].section_no,
                score=round(s, 4),
                source="bm25",
            )
            for i, s in scores[:top_k]
        ]


class DenseIndex:
    """Dense latent-semantic vector index (TF-IDF + optional TruncatedSVD cosine similarity)."""

    def __init__(self, clauses: List[Clause], n_components: int = 32) -> None:
        self.clauses = clauses
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        corpus = [f"{c.title} {c.text}" for c in clauses]
        if not corpus:
            self.matrix = np.zeros((0, 1))
            self.svd: Optional[TruncatedSVD] = None
            return
        tfidf = self.vectorizer.fit_transform(corpus)
        max_comp = min(n_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
        if max_comp >= 2:
            self.svd = TruncatedSVD(n_components=max_comp, random_state=42)
            dense = self.svd.fit_transform(tfidf)
        else:
            self.svd = None
            dense = tfidf.toarray()
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = dense / norms

    def search(self, query: str, top_k: int = 5) -> List[RetrievedItem]:
        if not self.clauses:
            return []
        q_tfidf = self.vectorizer.transform([query])
        q_vec = self.svd.transform(q_tfidf) if self.svd is not None else q_tfidf.toarray()
        norm = float(np.linalg.norm(q_vec))
        if norm == 0.0:
            return []
        q_vec = q_vec / norm
        sims = (self.matrix @ q_vec.T).ravel()
        ranked = np.argsort(-sims)[:top_k]
        return [
            RetrievedItem(
                item_id=self.clauses[int(i)].clause_id,
                section_no=self.clauses[int(i)].section_no,
                score=round(float(sims[int(i)]), 4),
                source="dense",
            )
            for i in ranked
            if sims[int(i)] > 0
        ]


def reciprocal_rank_fusion(
    ranked_lists: List[List[RetrievedItem]],
    top_k: int = 5,
    k: int = 60,
) -> List[RetrievedItem]:
    """Fuse multiple ranked lists via Reciprocal Rank Fusion."""
    fused_scores: Dict[str, float] = {}
    meta: Dict[str, RetrievedItem] = {}
    for rlist in ranked_lists:
        for rank, item in enumerate(rlist, start=1):
            fused_scores[item.item_id] = fused_scores.get(item.item_id, 0.0) + 1.0 / (k + rank)
            meta[item.item_id] = item
    ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        RetrievedItem(
            item_id=item_id,
            section_no=meta[item_id].section_no,
            score=round(score, 5),
            source="hybrid_rrf",
        )
        for item_id, score in ranked
    ]


def expand_with_graph(
    initial: List[RetrievedItem],
    graph: nx.DiGraph,
    clauses_by_id: Dict[str, Clause],
    max_total: int = 8,
) -> List[RetrievedItem]:
    """Expand retrieved clauses with their referenced definitions and linked sections."""
    results = list(initial)
    seen = {item.item_id for item in results}
    for item in initial:
        if item.item_id not in graph:
            continue
        for neighbor_id in graph.successors(item.item_id):
            if neighbor_id in seen or neighbor_id not in clauses_by_id:
                continue
            seen.add(neighbor_id)
            neighbor = clauses_by_id[neighbor_id]
            results.append(
                RetrievedItem(
                    item_id=neighbor.clause_id,
                    section_no=neighbor.section_no,
                    score=round(item.score * 0.85, 5),
                    source="graph_expansion",
                )
            )
            if len(results) >= max_total:
                return results
    return results
