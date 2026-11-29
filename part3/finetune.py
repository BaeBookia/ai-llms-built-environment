# AI and Large Language Models for the Built Environment: From First Principles to Frontier
# Module 14, Section 14.4: the complete fine-tuning script behind the results in the book (run as: python finetune.py lora 1e-2 0.5)

import sys                                    # run as: python finetune.py lora 1e-2 0.5
method, lr, replay = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
import re, random, torch, torch.nn.functional as F
import gpt                                            # Module 10's model, data and helpers
from gpt import GPT, encode, decode
torch.manual_seed(0); random.seed(0)
words = sorted({w for w in re.findall(r"[a-z]+", gpt.text) if 3 <= len(w) <= 10})
random.shuffle(words)
train_w, test_w = words[:3000], words[3000:3200]      # test words never seen in fine-tuning
L = 32                                                # padded example length

def example(w):
    prompt, answer = f"Q: {w}\nA: ", w.upper() + "\n"
    ids = encode((prompt + answer).ljust(L, "\n"))[:L]
    mask = [0] * len(prompt) + [1] * len(answer) + [0] * (L - len(prompt) - len(answer))
    return ids, mask[:L]

def batch(ws):
    ids, mask = zip(*[example(w) for w in ws])
    x = torch.tensor(ids)
    return x[:, :-1], x[:, 1:], torch.tensor(mask)[:, 1:].float()

import math, torch, torch.nn as nn

class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update: W x + (alpha/r) B A x."""
    def __init__(self, base: nn.Linear, r=4, alpha=8):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False                                  # freeze the original
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))     # zero: starts as the base
        self.scale = alpha / r
    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

def add_lora(model, r=4, alpha=8):
    for p in model.parameters():
        p.requires_grad = False
    for block in model.blocks:                     # every attention and MLP matrix
        block.attn.qkv = LoRALinear(block.attn.qkv, r, alpha)
        block.attn.proj = LoRALinear(block.attn.proj, r, alpha)
        block.mlp[0] = LoRALinear(block.mlp[0], r, alpha)
        block.mlp[2] = LoRALinear(block.mlp[2], r, alpha)
    return model
model = GPT(); model.load_state_dict(torch.load("gpt_shakespeare.pt"))
if method == "lora":
    model = add_lora(model)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
for step in range(0 if method == "base" else 400):
    x, y, m = batch(random.sample(train_w, 32))
    logits, _ = model(x)
    loss_tok = F.cross_entropy(logits.reshape(-1, gpt.V), y.reshape(-1), reduction="none")
    loss = (loss_tok * m.reshape(-1)).sum() / m.sum()
    if replay:                                # mix in ordinary next-token loss on Shakespeare
        xs, ys = gpt.get_batch("train")
        loss = (1 - replay) * loss + replay * model(xs, ys)[1]
    opt.zero_grad(); loss.backward(); opt.step()

def accuracy(model, ws):                      # the greedy answer must equal the word in capitals
    model.eval(); right = 0
    with torch.no_grad():
        for w in ws:
            ids = torch.tensor([encode(f"Q: {w}\nA: ")])
            for _ in range(12):               # generate until a newline
                nxt = model(ids)[0][0, -1].argmax().view(1, 1)
                if decode([nxt.item()]) == "\n":
                    break
                ids = torch.cat([ids, nxt], 1)
            right += decode(ids[0].tolist()).split("A: ")[1] == w.upper()
    return right / len(ws)

torch.manual_seed(999)                        # the same evaluation batches for every run
print(method, lr, replay, accuracy(model, test_w), round(gpt.estimate_loss(model)["val"], 3))
