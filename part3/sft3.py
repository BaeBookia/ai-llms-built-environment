# AI and Large Language Models for the Built Environment: From First Principles to Frontier
# Capstone III, Step 3 — Supervised fine-tuning, and the value of labels (book listing 67)

import sys, random, time, torch, torch.nn.functional as F
import gpt
from common import encode, load, answer, NL
from tasks import make_problem, verify

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
# 0 = unlimited fresh examples
n_train = int(sys.argv[2]) if len(sys.argv) > 2 else 0
rng = random.Random(0); torch.manual_seed(0)
# fixed test set
test = [make_problem(random.Random(10_000 + i)) for i in range(200)]
# Capstone II's model
model = load("best_char_s0.pt")

def accuracy(model, probs):
    outs = answer(model, [q for q, a in probs])
    return sum(verify(o, a) for o, (q, a) in zip(outs, probs)) / len(probs)

print("base model accuracy:", accuracy(model, test))
L = 48
# a small labelled set
pool = [make_problem(rng) for _ in range(n_train)]
def batch(n):
    X, Y, M = [], [], []
    for _ in range(n):
        q, a = rng.choice(pool) if pool else make_problem(rng)
        ids = encode(q + a + "\n"); mask = [0] * len(q) + [1] * (len(a) + 1)
        ids, mask = (ids + [NL] * L)[:L], (mask + [0] * L)[:L]
        X.append(ids[:-1]); Y.append(ids[1:]); M.append(mask[1:])
    return torch.tensor(X), torch.tensor(Y), torch.tensor(M).float()

opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
t0 = time.time()
for step in range(1, steps + 1):
    x, y, m = batch(32)
    logits, _ = model(x)
    lt = F.cross_entropy(logits.reshape(-1, gpt.V), y.reshape(-1),
                         reduction="none")
    loss = (lt * m.reshape(-1)).sum() / m.sum()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print(f"step {step}  answer loss {loss.item():.3f}  "
              f"test accuracy {accuracy(model,
                                        test):.3f}  ({time.time() - t0:.0f} s)")
torch.save(model.state_dict(), f"sft_{steps}_{n_train}.pt")
