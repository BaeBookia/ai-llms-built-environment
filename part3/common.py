# AI and Large Language Models for the Built Environment: From First Principles to Frontier
# Capstone III, Step 2 — Shared helpers (book listing 66)

import random, torch, torch.nn.functional as F
import gpt
text = open("corpus.txt", encoding="utf-8").read()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = dict(enumerate(chars))
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
gpt.V = len(chars)
NL = stoi["\n"]

def load(path):
    m = gpt.GPT(); m.load_state_dict(torch.load(path)); return m

@torch.no_grad()
def answer(model, questions, temperature=0.0, max_new=12):
    """Generate an answer for each question (greedy if temperature is 0),
    stopping at a newline."""
    model.eval()
    outs = []
    for q in questions:
        idx = torch.tensor([encode(q)])
        for _ in range(max_new):
            logits = model(idx[:, -gpt.T:])[0][0, -1]
            if temperature == 0:
                # greedy
                nxt = logits.argmax()
            else:
                nxt = torch.multinomial(F.softmax(logits / temperature, -1),
                                        1)[0]
            if nxt.item() == NL:
                break
            idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
        outs.append(decode(idx[0, len(q):].tolist()))
    model.train()
    return outs
