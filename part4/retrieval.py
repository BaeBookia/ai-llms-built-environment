# AI and Large Language Models for the Built Environment: From First Principles to Frontier
# Module 17, Section 17.3: tokens, BM25, LSA and rrf saved together as retrieval.py (book listings 76 to 78)

import math, re, numpy as np
from collections import Counter

STOP = set("a an the and or of to in on for with is are be by it as at that "
           "this how what why "
           "do does which i can from".split())
def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]

class BM25:
    """The classic keyword-ranking formula used by search engines."""
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [Counter(tokens(d)) for d in docs]
        self.len = np.array([sum(d.values()) for d in self.docs])
        self.avg = self.len.mean()
        df = Counter(w for d in self.docs for w in d)
        N = len(docs)
        self.idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w,
                    n in df.items()}
        self.k1, self.b = k1, b
    def scores(self, query):
        s = np.zeros(len(self.docs))
        for w in tokens(query):
            if w not in self.idf:
                continue
            tf = np.array([d[w] for d in self.docs])
            s += self.idf[w] * tf * (self.k1 + 1) / (
                 tf + self.k1 * (1 - self.b + self.b * self.len / self.avg))
        return s

class LSA:
    """TF-IDF vectors compressed to k dimensions with the SVD."""
    def __init__(self, docs, k=100):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(tokenizer=tokens, lowercase=False,
                                   token_pattern=None, sublinear_tf=True)
        X = self.vec.fit_transform(docs).toarray()
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        # the k strongest directions
        self.Vt = Vt[:k]
        D = X @ self.Vt.T
        self.D = D / np.linalg.norm(D, axis=1, keepdims=True)
    def scores(self, query):
        q = self.vec.transform([query]).toarray() @ self.Vt.T
        # cosine similarity
        return self.D @ (q[0] / (np.linalg.norm(q) + 1e-9))

def rrf(*score_lists, k=60):
    """Reciprocal rank fusion: combine rankings from several retrievers."""
    total = np.zeros(len(score_lists[0]))
    for s in score_lists:
        ranks = np.argsort(np.argsort(-s))        # 0 = best
        total += 1 / (k + ranks + 1)
    return total
