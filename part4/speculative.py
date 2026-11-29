# AI and Large Language Models for the Built Environment: From First Principles to Frontier
# Module 16, Section 16.5: speculative.py = kvcache.py + the speculative function + the comparison (listings 69 to 71, 74, 75)

# gptkv.py
"""Module 10's GPT, rewritten so each model carries its own settings
and can use a KV cache.
Loads the weights saved by gpt.py unchanged."""
import math, torch, torch.nn as nn, torch.nn.functional as F

class Attention(nn.Module):
    def __init__(self, d, H):
        super().__init__()
        self.d, self.H = d, H
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
    def forward(self, x, cache=None):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).split(self.d, dim=2)
        q, k, v = [t.view(B, T, self.H, self.d // self.H).transpose(1, 2)
                   for t in (q, k, v)]
        # KV cache: prepend the stored keys and values
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        Tk = k.shape[2]                            # total keys (cached + new)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d // self.H)
        # rows for the new queries
        mask = torch.tril(torch.ones(Tk, Tk, device=x.device)).bool()[Tk - T:]
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        return self.proj((att @ v).transpose(1, 2).reshape(B, T, self.d))

class Block(nn.Module):
    def __init__(self, d, H):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, H)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d))
    def forward(self, x, cache=None):
        x = x + self.attn(self.ln1(x), cache)
        return x + self.mlp(self.ln2(x))

class GPT(nn.Module):
    def __init__(self, V, T, d, H, L):
        super().__init__()
        self.T = T
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        self.blocks = nn.Sequential(*[Block(d, H) for _ in range(L)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, V)
    def forward(self, idx, caches=None, start=0):
        pos = torch.arange(start, start + idx.shape[1], device=idx.device)
        x = self.tok(idx) + self.pos(pos)
        for i, b in enumerate(self.blocks):
            x = b(x, None if caches is None else caches[i])
        return self.head(self.ln(x))

def load(path, V=65, T=64, d=128, H=4, L=3):
    m = GPT(V, T, d, H, L)
    m.load_state_dict(torch.load(path))
    m.eval()
    return m
# 0.62 M parameters
small = lambda: load("gpt_shakespeare.pt")
# 1.83 M parameters
big = lambda: load("gpt_shakespeare_big.pt", T=128, d=192, H=6, L=4)

@torch.no_grad()
def generate(model, idx, n, use_cache):
    caches = [dict() for _ in model.blocks] if use_cache else None
    # prefill: the whole prompt at once
    logits = model(idx, caches)
    for i in range(n):
        # greedy, so runs are comparable
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
        if use_cache:
            # decode: only the new token
            logits = model(nxt, caches, start=idx.shape[1] - 1)
        else:
            # recompute everything
            logits = model(idx)
    return idx

import time                # kvcache.py = gptkv.py + generate() + these lines
model, prompt = big(), torch.zeros((1, 1), dtype=torch.long)
outs = {}
for c in (False, True):
    t0 = time.perf_counter()
    outs[c] = generate(model, prompt, 120, use_cache=c)
    print(f"cache={c!s:5s}  {120 / (time.perf_counter() - t0):6.0f} tokens/s")
print("identical output:", torch.equal(outs[False], outs[True]))

@torch.no_grad()
def speculative(idx, n, k=4):
    passes, accepted, proposed = 0, 0, 0
    goal = idx.shape[1] + n
    while idx.shape[1] < goal:
        guess = idx
        # 1. draft proposes k tokens (cheap)
        for _ in range(k):
            nxt = draft(guess[:, -draft.T:])[:, -1].argmax(-1, keepdim=True)
            guess = torch.cat([guess, nxt], 1)
        # 2. target checks them in ONE pass
        logits = target(guess[:, -target.T:])
        passes += 1
        n_ctx = min(guess.shape[1], target.T)
        # target's own choice at each position
        preds = logits[0, n_ctx - k - 1:n_ctx - 1].argmax(-1)
        new = guess[0, -k:]
        m = 0
        # 3. keep the agreeing prefix
        while m < k and preds[m] == new[m]:
            m += 1
        accepted += m; proposed += k
        # target's next token
        fix = preds[m:m + 1] if m < k else logits[0, n_ctx - 1:n_ctx].argmax(-1)
        idx = torch.cat([idx, new[:m].view(1, -1), fix.view(1, -1)], 1)
    return idx[:, :goal], passes, accepted / proposed

draft, target = small(), big()  # speculative.py: kvcache.py + the function
prompt = torch.zeros((1, 1), dtype=torch.long)
ms = lambda t0: (time.perf_counter() - t0) * 1000
t0 = time.perf_counter(); ref = generate(target, prompt, 60, use_cache=False)
print(f"plain greedy:  60 target passes, {ms(t0):.0f} ms")
t0 = time.perf_counter(); out, passes, rate = speculative(prompt, 60)
print(f"speculative:   {passes} target passes, {ms(t0):.0f} ms, "
      f"draft acceptance {rate:.0%}")
print("identical output:", torch.equal(ref, out))
