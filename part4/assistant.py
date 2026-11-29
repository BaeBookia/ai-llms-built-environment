# AI and Large Language Models for the Built Environment: From First Principles to Frontier
# Capstone IV, Step 3 — The system (book listing 87)

import math, re, sys, time, numpy as np
from retrieval import BM25, LSA, rrf, tokens          # Module 17's retrievers

# ---------- 1. Index the specification: one chunk per clause ----------
CLAUSES = []
for line in open("spec.md", encoding="utf-8"):
    m = re.match(r"(C\d+\.\d+) (.*)", line.strip())
    if m:
        CLAUSES.append({"id": m.group(1), "text": m.group(2)})
DOCS = [c["text"] for c in CLAUSES]
bm25, lsa = BM25(DOCS), LSA(DOCS, k=20)

def retrieve(q, k=3):
    s_bm = bm25.scores(q)
    fused = rrf(s_bm, lsa.scores(q))
    order = np.argsort(-fused)[:k]
    # passages, best keyword score
    return [CLAUSES[i] for i in order], float(s_bm.max())

# ---------- 2. Tools: deterministic code implementing specification rules
# ----------
def cube_sets_required(volume_m3: float) -> int:
    """C8.1: one set per 20 m3 or part thereof, minimum one set per day."""
    return max(1, math.ceil(volume_m3 / 20))

def strength_complies(mean4: float, lowest: float, fck: float = 30) -> bool:
    """C8.3: mean of four >= fck + 3 and no result more than 3 below fck."""
    return mean4 >= fck + 3 and lowest >= fck - 3

# ---------- 3. A simple rule-based "router" standing in for an LLM's tool
# choice ----------
def answer(q, threshold):
    passages, best = retrieve(q)
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", q)]
    if re.search(r"how many sets", q, re.I) and nums:
        n = cube_sets_required(nums[0])
        return f"{n} sets of cubes are required [C8.1].", passages, "tool"
    if re.search(r"comply", q, re.I):
        # only stress values
        strengths = [float(x)
                     for x in re.findall(r"(\d+(?:\.\d+)?)\s*N/mm2", q)]
        ok = strength_complies(strengths[0], strengths[1])
        return (("The concrete complies [C8.3]." if ok
                 else "The concrete does not comply [C8.3]."),
                passages, "tool")
    # weak evidence: abstain
    if best < threshold:
        return ("The specification does not appear to cover this.",
                passages, "abstain")
    # extractive baseline: best sentence
    top = passages[0]
    sents = re.split(r"(?<=[.;:])\s+", top["text"])
    qt = set(tokens(q))
    best_sent = max(sents, key=lambda s: len(qt & set(tokens(s))))
    return f"{best_sent} [{top['id']}]", passages, "extract"

def citations_valid(ans, passages):
    cited = set(re.findall(r"\[(C\d+\.\d+)\]", ans))
    return (bool(cited)
            and cited <= {p["id"] for p in passages} | {"C8.1", "C8.3"})
