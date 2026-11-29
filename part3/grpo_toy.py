# AI and Large Language Models for the Built Environment: From First Principles to Frontier
# Module 15, 15.5 GRPO in practice: a toy experiment (book listing 64)

import sys, torch, torch.nn as nn
torch.manual_seed(0)
beta_ent = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0   # entropy bonus

class Policy(nn.Module):
    """Writes 3 digits, one at a time, given a target sum (0-27) and the digits
    written so far."""
    def __init__(self, h=64):
        super().__init__()
        self.target = nn.Embedding(28, h)
        # 10 = "not written yet"
        self.d1, self.d2 = nn.Embedding(11, h), nn.Embedding(11, h)
        self.net = nn.Sequential(nn.Linear(3 * h, 128), nn.ReLU(),
                                 nn.Linear(128, 10))
    def forward(self, t, d1, d2):
        return self.net(torch.cat([self.target(t), self.d1(d1), self.d2(d2)],
                                  -1))

def rollout(pi, t, greedy=False):
    blank = torch.full_like(t, 10)
    prev, logp, ent = [blank, blank], 0, 0
    for k in range(3):
        dist = torch.distributions.Categorical(logits=pi(t, prev[0], prev[1]))
        d = dist.probs.argmax(-1) if greedy else dist.sample()
        logp = logp + dist.log_prob(d); ent = ent + dist.entropy()
        prev = [d, blank] if k == 0 else [prev[0], d] if k == 1 else prev + [d]
    return torch.stack(prev, 1), logp, ent

# the verifier: 1 if the three digits add up to t
def reward(t, digits):
    return (digits.sum(1) == t).float()

pi = Policy(); opt = torch.optim.Adam(pi.parameters(), lr=3e-3)
# completions sampled per prompt (the "group")
G = 8
for step in range(801):
    # 64 prompts × G samples each
    t = torch.randint(0, 28, (64,)).repeat_interleave(G)
    digits, logp, ent = rollout(pi, t)
    r = reward(t, digits).view(-1, G)
    # GRPO advantage
    adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
    # policy gradient + entropy bonus
    loss = -(adv.view(-1) * logp).mean() - beta_ent * ent.mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        with torch.no_grad():
            tt = torch.arange(28)
            acc = reward(tt, rollout(pi, tt, greedy=True)[0]).mean().item()
        print(f"step {step:3d}  mean reward of samples {r.mean():.3f}   greedy "
              f"accuracy {acc:.2f}")
