# AI and Large Language Models for the Built Environment: From First Principles to Frontier
# Capstone II, Step 3: Module 8's BPE as a reusable class, as used for the book's results (not printed in the book)

"""Module 8's byte-level BPE as a reusable class, with a cache so each distinct word is encoded once."""
import re
from collections import Counter

split = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s+")

def pair_counts(words):
    pairs = Counter()
    for symbols, count in words.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += count
    return pairs

def merge(words, pair):
    a, b = pair
    out = {}
    for symbols, count in words.items():
        new, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                new.append(a + b); i += 2
            else:
                new.append(symbols[i]); i += 1
        out[tuple(new)] = count
    return out

class BPE:
    def __init__(self, text, n_merges):
        words = Counter(tuple(bytes([b]) for b in p.encode("utf-8")) for p in split.findall(text))
        self.merges = []
        for _ in range(n_merges):
            pairs = pair_counts(words)
            best = max(pairs, key=pairs.get)
            words = merge(words, best)
            self.merges.append(best)
        self.rank = {p: i for i, p in enumerate(self.merges)}
        self.vocab = [bytes([b]) for b in range(256)] + [a + b for a, b in self.merges]
        self.id = {t: i for i, t in enumerate(self.vocab)}
        self.cache = {}
    def _piece(self, p):
        if p not in self.cache:
            sym = [bytes([b]) for b in p.encode("utf-8")]
            while len(sym) > 1:
                r, i = min((self.rank.get(pair, 10**9), i) for i, pair in enumerate(zip(sym, sym[1:])))
                if r == 10**9:
                    break
                sym[i:i + 2] = [sym[i] + sym[i + 1]]
            self.cache[p] = [self.id[s] for s in sym]
        return self.cache[p]
    def encode(self, s):
        out = []
        for p in split.findall(s):
            out += self._piece(p)
        return out
    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")
