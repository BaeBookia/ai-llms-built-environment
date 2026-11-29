# AI and Large Language Models for the Built Environment: From First Principles to Frontier
# Module 16, Section 16.5: Module 10's GPT with the larger settings used for gpt_shakespeare_big.pt (not printed in the book)

import math, time, urllib.request
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(1337)

# ---------------- data: characters are the tokens ----------------
url = ("https://raw.githubusercontent.com/karpathy/char-rnn/"
       "master/data/tinyshakespeare/input.txt")
try:
    text = open("input.txt", encoding="utf-8").read()
except FileNotFoundError:
    text = urllib.request.urlopen(url).read().decode()
    open("input.txt", "w", encoding="utf-8").write(text)
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
data = torch.tensor(encode(text))
n = int(0.9 * len(data)); train_data, val_data = data[:n], data[n:]

# ---------------- settings ----------------
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
# GPU settings: T, B, d, H, L, steps = 128, 32, 192, 6, 4, 3000
T, B, d, H, L, steps = 128, 32, 192, 6, 4, 3000
lr = 1e-3

def get_batch(split):
    src = train_data if split == "train" else val_data
    ix = torch.randint(len(src) - T - 1, (B,))
    x = torch.stack([src[i:i + T] for i in ix])
    y = torch.stack([src[i + 1:i + T + 1] for i in ix])   # shifted by one
    return x.to(device), y.to(device)

# ---------------- the model ----------------
class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d)       # W_Q, W_K, W_V in one matrix
        self.proj = nn.Linear(d, d)          # W_O
    def forward(self, x):
        Bb, Tt, _ = x.shape
        q, k, v = self.qkv(x).split(d, dim=2)
        q, k, v = [t.view(Bb, Tt, H, d // H).transpose(1, 2) for t in (q, k, v)]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d // H)       # (B, H, T, T)
        mask = torch.tril(torch.ones(Tt, Tt, device=x.device)).bool()
        att = att.masked_fill(~mask, float("-inf")).softmax(dim=-1)
        self.last_att = att.detach()                           # kept for inspection
        out = (att @ v).transpose(1, 2).reshape(Bb, Tt, d)     # join the heads
        return self.proj(out)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention()
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        x = x + self.attn(self.ln1(x))       # tokens exchange information
        return x + self.mlp(self.ln2(x))     # each token processes it

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, d)        # token embeddings
        self.pos = nn.Embedding(T, d)        # learned position embeddings
        self.blocks = nn.Sequential(*[Block() for _ in range(L)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V)          # unembedding: vector -> logits
    def forward(self, idx, targets=None):
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.tok(idx) + self.pos(pos)
        logits = self.head(self.ln(self.blocks(x)))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(-1, V), targets.view(-1))
    @torch.no_grad()
    def generate(self, idx, n, temperature=1.0):
        for _ in range(n):
            logits, _ = self(idx[:, -T:])                  # predict
            p = F.softmax(logits[:, -1] / temperature, dim=-1)
            nxt = torch.multinomial(p, 1)                  # sample
            idx = torch.cat([idx, nxt], dim=1)             # append, repeat
        return idx

@torch.no_grad()
def estimate_loss(model, n_batches=50):
    model.eval(); out = {}
    for split in ("train", "val"):
        out[split] = sum(model(*get_batch(split))[1].item()
                         for _ in range(n_batches)) / n_batches
    model.train(); return out

if __name__ == "__main__":
    model = GPT().to(device)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, vocabulary {V}")
    start = torch.zeros((1, 1), dtype=torch.long, device=device)   # token 0 is "\n"
    print("BEFORE TRAINING:", repr(decode(model.generate(start, 80)[0].tolist())))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    t0 = time.time()
    for step in range(steps + 1):
        if step % 250 == 0:
            l = estimate_loss(model)
            print(f"step {step:5d}  train {l['train']:.3f}  val {l['val']:.3f}"
                  f"  ({time.time() - t0:.0f} s)")
        if step == steps:
            break
        x, y = get_batch("train")
        _, loss = model(x, y)
        opt.zero_grad(); loss.backward(); opt.step()
    torch.save(model.state_dict(), "gpt_shakespeare_big.pt")
    prompt = torch.tensor([encode("ROMEO:")], device=device)
    print(decode(model.generate(prompt, 400, temperature=0.8)[0].tolist()))