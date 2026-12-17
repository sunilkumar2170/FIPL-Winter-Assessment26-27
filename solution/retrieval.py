"""Hybrid keyword search over the knowledge base.

score = 0.65 * BM25 (normalised to roughly 0..1) + 0.35 * char-trigram cosine
        + bonus when an error code matches exactly

BM25 handles normal wording, trigrams catch typos and odd spellings
("recieved", "paymnt") that word matching misses. Error codes are the
strongest signal we have, so an exact code hit gets a fixed bonus.
"""
import json
import math
from collections import Counter

from solution import config
from solution.kb import build_documents, collect_tech_tokens
from solution.text import char_ngrams, tokenize

K1 = 1.4
B = 0.6
W_BM25 = 0.65
W_TRIGRAM = 0.35
CODE_BONUS = 0.35


def build_index(tickets_path, out_path=config.INDEX_FILE):
    docs = build_documents(tickets_path)
    for d in docs:
        d["tokens"] = tokenize(d["search_text"])
        d["trigrams"] = dict(sorted(Counter(char_ngrams(d["search_text"])).items()))
    index = {
        "version": 1,
        "source": str(tickets_path),
        "docs": docs,
        "tech_tokens": collect_tech_tokens(docs),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1, sort_keys=True, ensure_ascii=False)
    return index


class Searcher:
    def __init__(self, index):
        self.docs = index["docs"]
        self.tech_tokens = index.get("tech_tokens", [])
        self.known_codes = {c for d in self.docs for c in d["error_codes"]}

        self.df = Counter()
        for d in self.docs:
            self.df.update(set(d["tokens"]))
        self.n = len(self.docs)
        self.avgdl = sum(len(d["tokens"]) for d in self.docs) / max(self.n, 1)
        self.tf = [Counter(d["tokens"]) for d in self.docs]

        self.gram_df = Counter()
        for d in self.docs:
            self.gram_df.update(d["trigrams"].keys())
        self.doc_vecs = [self._weigh(d["trigrams"]) for d in self.docs]

    @classmethod
    def load(cls, path=config.INDEX_FILE, tickets_path=config.DEFAULT_TICKETS):
        if not path.exists():
            index = build_index(tickets_path, path)
        else:
            with open(path, encoding="utf-8") as f:
                index = json.load(f)
        return cls(index)

    def idf(self, tok):
        df = self.df.get(tok, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def _weigh(self, grams):
        vec = {}
        for g, c in grams.items():
            idf = math.log((self.n + 1) / (self.gram_df.get(g, 0) + 1)) + 1
            vec[g] = (1 + math.log(c)) * idf
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {g: v / norm for g, v in vec.items()}

    def _bm25(self, q_tokens, i):
        tf = self.tf[i]
        dl = len(self.docs[i]["tokens"])
        score = 0.0
        upper = 0.0
        for tok in set(q_tokens):
            idf = self.idf(tok)
            # best case for a term is tf=1 in an average-length doc; dividing by
            # that gives "how much of the query did we cover", which is easier to
            # threshold than raw BM25
            upper += idf
            f = tf.get(tok, 0)
            if f:
                score += idf * f * (K1 + 1) / (f + K1 * (1 - B + B * dl / self.avgdl))
        return min(score / upper, 1.0) if upper else 0.0

    def search(self, text, codes=(), top_k=8, only=None):
        q_tokens = tokenize(text, drop_negated=True)
        q_vec = self._weigh(Counter(char_ngrams(text)))
        codes = set(codes)
        results = []
        for i, d in enumerate(self.docs):
            if only and d["source_type"] != only:
                continue
            bm = self._bm25(q_tokens, i) if q_tokens else 0.0
            dv = self.doc_vecs[i]
            tri = sum(w * dv.get(g, 0.0) for g, w in q_vec.items())
            score = W_BM25 * bm + W_TRIGRAM * tri
            code_hit = bool(codes & set(d["error_codes"]))
            if code_hit:
                score += CODE_BONUS
            results.append({
                "key": d["key"],
                "id": d["id"],
                "score": round(min(score, 1.0), 4),
                "bm25": round(bm, 4),
                "trigram": round(tri, 4),
                "code_hit": code_hit,
                "doc": d,
            })
        results.sort(key=lambda r: (-r["score"], r["key"]))
        return results[:top_k], len(q_tokens)
