# AI and Large Language Models for the Built Environment: From First Principles to Frontier
# Module 12, 12.6 Your own scaling experiment (book listing 56)

import sys, time, torch, gpt                # gpt.py from Module 10
d = int(sys.argv[1])                        # run as: python scaling.py 64
gpt.d, gpt.H, gpt.L, gpt.steps = d, 4, 3, 1500
torch.manual_seed(0)
m = gpt.GPT()
N = sum(p.numel() for p in m.parameters())
N -= m.tok.weight.numel() + m.pos.weight.numel()      # non-embedding parameters
opt = torch.optim.AdamW(m.parameters(), lr=gpt.lr)
for step in range(gpt.steps):
    x, y = gpt.get_batch("train"); _, loss = m(x, y)
    opt.zero_grad(); loss.backward(); opt.step()
torch.manual_seed(999)
print(d, N, gpt.estimate_loss(m, 100)["val"])
