# AI and Large Language Models for the Built Environment: From First Principles to Frontier
# Capstone III, Step 4 — Reinforcement learning against the verifier (book listing 68)

import sys, random, time, torch, torch.nn.functional as F
import gpt
from common import encode, decode, load, answer, NL
from tasks import make_problem, verify

start = sys.argv[1] if len(sys.argv) > 1 else "sft_300_256.pt"
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
beta_arg = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
# group size, prompts per step, learning rate, KL weight
G, Q, lr, beta = 8, 16, 3e-4, beta_arg
rng = random.Random(1); torch.manual_seed(1)
test = [make_problem(random.Random(10_000 + i)) for i in range(200)]
policy, ref = load(start), load(start)   # ref: frozen copy, for the KL term
for p in ref.parameters():
    p.requires_grad = False
opt = torch.optim.AdamW(policy.parameters(), lr=lr)

def accuracy(model):
    outs = answer(model, [q for q, a in test])
    return sum(verify(o, a) for o, (q, a) in zip(outs, test)) / len(test)

@torch.no_grad()
def sample_group(q, max_new=12):
    """Sample G answers to one question; return token ids and a mask
    of the generated tokens."""
    idx = torch.tensor([encode(q)] * G)
    done = torch.zeros(G, dtype=torch.bool)
    gen_mask = []
    for _ in range(max_new):
        logits = policy(idx)[0][:, -1]
        nxt = torch.multinomial(F.softmax(logits, -1), 1)[:, 0]
        nxt[done] = NL                  # finished answers pad with newlines
        gen_mask.append(~done)
        idx = torch.cat([idx, nxt[:, None]], 1)
        done |= nxt == NL
        if done.all():
            break
    return idx, torch.stack(gen_mask, 1).float()

print(f"start: test accuracy {accuracy(policy):.3f}")
t0 = time.time()
for step in range(1, steps + 1):
    loss_total, rewards = 0.0, []
    for _ in range(Q):
        q, correct = make_problem(rng)  # answer used by the verifier only
        idx, gm = sample_group(q)
        texts = [decode(row[len(q):].tolist()).split("\n")[0] for row in idx]
        r = torch.tensor([float(verify(t, correct)) for t in texts])
        rewards.append(r.mean().item())
        if r.std() == 0:                # all right or all wrong: no signal
            continue
        adv = (r - r.mean()) / (r.std() + 1e-6)   # GRPO: compare within group
        n = len(q)
        # predictions for the generated tokens
        logits = policy(idx[:, :-1])[0][:, n - 1:]
        logp = F.log_softmax(logits, -1).gather(-1, idx[:, n:, None])[..., 0]
        with torch.no_grad():
            ref_logits = ref(idx[:, :-1])[0][:, n - 1:]
            ref_logp = F.log_softmax(ref_logits, -1).gather(
                -1, idx[:, n:, None])[..., 0]
        kl = (logp - ref_logp) * gm     # simple per-token KL estimate
        seq_logp = (logp * gm).sum(1)
        loss = -(adv * seq_logp).mean() + beta * kl.sum(1).mean()
        loss_total = loss_total + loss / Q
    if torch.is_tensor(loss_total):
        opt.zero_grad(); loss_total.backward(); opt.step()
    if step % 100 == 0:
        print(f"step {step}  mean reward {sum(rewards) / len(rewards):.3f}  "
              f"test accuracy {accuracy(policy):.3f}  "
              f"({time.time() - t0:.0f} s)")
torch.save(policy.state_dict(), f"grpo_{start[:-3]}_{steps}_{beta}.pt")
