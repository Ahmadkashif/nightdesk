"""Find the right policy paragraph: BM25 + embeddings + rank fusion.

What it is: a chunker, BM25 written from scratch, MiniLM sentence vectors in a
FAISS index, and reciprocal rank fusion of the two lists.
Why it exists: facts such as opening hours belong in documents the practice can
edit, not in model weights. BM25 catches exact words. Vectors catch paraphrase.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from functools import cached_property

import numpy as np

from p10_clinicbrain import EMBEDDER_DIR, KB_DIR

BM25_K1, BM25_B = 1.5, 0.75
RRF_K = 60
EMBED_MAX_TOKENS = 128
EMBED_THREADS = 2              # one short sentence: more threads only wait for each other
FOUND_MIN_COSINE = 0.30        # chosen on dev, see `retrieve --calibrate`
STOPWORDS = set("a an the is are was be do does did i you we my your our to of for in on at it and or if what when "
                "how can will would with me that this have has".split())


def tokenize(text: str) -> list[str]:
    return [re.sub(r"(ing|ed|s)$", "", w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


# [S8] One paragraph, one idea, with its title in front so it stands alone.
def load_chunks(chunk_words: int = 0, overlap: int = 10) -> list[dict]:
    """chunk_words = 0 keeps paragraphs; otherwise use sliding word windows."""
    chunks = []
    for path in sorted(KB_DIR.glob("*.md")):
        title, _, body = path.read_text().partition("\n\n")
        title = title.lstrip("# ").strip()
        if chunk_words:
            tokens = body.split()
            step = max(1, chunk_words - overlap)
            pieces = [" ".join(tokens[i:i + chunk_words]) for i in range(0, max(1, len(tokens) - overlap), step)]
        else:
            pieces = [" ".join(p.split()) for p in body.split("\n\n") if p.strip()]
        chunks += [{"doc": path.stem, "text": f"{title}: {piece}"} for piece in pieces]
    return chunks


class BM25:
    """Score = sum over query words of rarity x saturating word count."""

    def __init__(self, texts: list[str]):
        self.counts = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.mean_length = sum(self.lengths) / len(texts)
        seen_in = Counter(word for c in self.counts for word in c)
        self.idf = {w: math.log(1 + (len(texts) - n + 0.5) / (n + 0.5)) for w, n in seen_in.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.counts))
        for i, (counts, length) in enumerate(zip(self.counts, self.lengths)):
            norm = BM25_K1 * (1 - BM25_B + BM25_B * length / self.mean_length)
            out[i] = sum(self.idf[w] * counts[w] * (BM25_K1 + 1) / (counts[w] + norm)
                         for w in tokenize(query) if w in counts)
        return out


class Embedder:
    """MiniLM sentence vectors: mean of the token vectors, scaled to length 1."""

    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging
        logging.disable_progress_bar()
        torch.set_num_threads(EMBED_THREADS)
        self.tokenizer = AutoTokenizer.from_pretrained(EMBEDDER_DIR)
        self.model = AutoModel.from_pretrained(EMBEDDER_DIR).eval()

    def __call__(self, texts: list[str]) -> np.ndarray:
        import torch
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=EMBED_MAX_TOKENS, return_tensors="pt")
        with torch.inference_mode():
            hidden = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        mean = (hidden * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(mean, dim=1).numpy().astype("float32")


class Retriever:
    def __init__(self, mode: str = "hybrid", chunk_words: int = 0, overlap: int = 10,
                 min_cosine: float = FOUND_MIN_COSINE, extra_chunks: list[dict] | None = None):
        self.mode, self.min_cosine = mode, min_cosine
        self.chunks = load_chunks(chunk_words, overlap) + (extra_chunks or [])
        self.texts = [c["text"] for c in self.chunks]
        self.bm25 = BM25(self.texts)

    @cached_property
    def embed(self) -> Embedder:
        return Embedder()

    @cached_property
    def index(self):
        import faiss
        vectors = self.embed(self.texts)
        index = faiss.IndexFlatIP(vectors.shape[1])        # inner product of unit vectors = cosine
        index.add(vectors)
        return index

    # [S9] Fuse ranks, not scores: BM25 points and cosines have different units.
    def search(self, query: str, k: int = 5) -> list[dict]:
        ranks: list[list[int]] = []
        cosine: dict[int, float] = {}
        if self.mode in ("bm25", "hybrid"):
            scores = self.bm25.scores(query)
            ranks.append([i for i in np.argsort(-scores, kind="stable") if scores[i] > 0])
        if self.mode in ("dense", "hybrid"):
            values, ids = self.index.search(self.embed([query]), len(self.texts))
            cosine = {int(i): float(v) for i, v in zip(ids[0], values[0])}
            ranks.append([int(i) for i in ids[0]])
        fused: Counter = Counter()
        for ranking in ranks:
            for position, i in enumerate(ranking):
                fused[int(i)] += 1 / (RRF_K + position + 1)
        return [self.chunks[i] | {"score": s, "cosine": cosine.get(i)} for i, s in fused.most_common(k)]

    def as_tool(self, k: int = 2):
        """The searcher that ToolBox plugs in. Empty when nothing is close enough."""
        def searcher(query: str) -> list[dict]:
            hits = self.search(query, k)
            best = max((h["cosine"] or 0.0 for h in hits), default=0.0)
            return hits if self.mode == "bm25" or best >= self.min_cosine else []
        return searcher


def recall_at_k(retriever: Retriever, cases: list[dict], k: int = 5) -> tuple[float, list[str]]:
    """A hit is a chunk from the right document that contains the needed fact."""
    misses = []
    for case in cases:
        hits = retriever.search(case["text"], k)
        if not any(h["doc"] == case["doc"] and any(f in h["text"].lower() for f in case["facts"]) for h in hits):
            misses.append(case["id"])
    return 1 - len(misses) / len(cases), misses
