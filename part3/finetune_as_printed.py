# AI and Large Language Models for the Built Environment: From First Principles to Frontier
# Module 14, 14.4 Catastrophic forgetting (book listing 63); shortened in the book, see finetune.py for the complete script

# finetune.py — run as: python finetune.py lora 1e-2 0.5
import sys
method, lr, replay = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
# ...the setup lines of the fine-tuning listing and the LoRA code go here...
model = GPT(); model.load_state_dict(torch.load("gpt_shakespeare.pt"))
if method == "lora":
    model = add_lora(model)
trainable = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(trainable, lr=lr)
for step in range(0 if method == "base" else 400):
    x, y, m = batch(random.sample(train_w, 32))
    logits, _ = model(x)
    loss_tok = F.cross_entropy(logits.reshape(-1, gpt.V), y.reshape(-1),
                               reduction="none")
    loss = (loss_tok * m.reshape(-1)).sum() / m.sum()
    if replay:              # mix in ordinary next-token loss on Shakespeare
        xs, ys = gpt.get_batch("train")
        loss = (1 - replay) * loss + replay * model(xs, ys)[1]
    opt.zero_grad(); loss.backward(); opt.step()

def accuracy(model, ws):    # the greedy answer must be the word in capitals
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

torch.manual_seed(999)      # the same evaluation batches for every run
val = gpt.estimate_loss(model)["val"]
print(method, lr, replay, accuracy(model, test_w), round(val, 3))
