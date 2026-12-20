import json, math, os, sys, time, platform, torch
from gpt import GPT

torch.set_num_threads(2)
torch.manual_seed(1337)
CFG = dict(ctx=128, d=192, n_layer=4, n_head=6, dropout=0.2, batch=32, lr=1e-3, min_lr=1e-4,
           wd=0.1, clip=1.0, epochs=int(sys.argv[1]) if len(sys.argv) > 1 else 12, warmup=100)
TAG = os.environ.get("TAG", "")          # experiment tag (default: main run)
CFG["lr"] = float(os.environ.get("LR", CFG["lr"])); CFG["dropout"] = float(os.environ.get("DROPOUT", CFG["dropout"]))
if "MIN_LR" in os.environ: CFG["min_lr"] = float(os.environ["MIN_LR"])

text = open("input.txt", encoding="utf8").read()
# split by documents (speech blocks separated by blank line): first 90% -> train, last 10% -> val.
# done BEFORE windowing, so no window crosses / overlaps the border.
docs = text.split("\n\n")
cut = int(len(docs) * 0.9)
train_txt, val_txt = "\n\n".join(docs[:cut]) + "\n\n", "\n\n".join(docs[cut:])
chars = sorted(set(train_txt))                    # vocabulary: train only
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
assert set(val_txt) <= set(chars)
enc = lambda s: torch.tensor([stoi[c] for c in s], dtype=torch.long)
dec = lambda t: "".join(itos[int(i)] for i in t)
tr, va = enc(train_txt), enc(val_txt)
V, T = len(chars), CFG["ctx"]
print(f"docs={len(docs)} train_docs={cut} train_chars={len(tr)} val_chars={len(va)} vocab={V}")


def windows(data, shift=0):
    n = (len(data) - 1 - shift) // T
    x = torch.stack([data[shift + i * T: shift + i * T + T] for i in range(n)])
    y = torch.stack([data[shift + i * T + 1: shift + i * T + T + 1] for i in range(n)])  # shifted by one
    return x, y


vx, vy = windows(va)
model = GPT(V, T, CFG["d"], CFG["n_layer"], CFG["n_head"], CFG["dropout"])
n_params = sum(p.numel() for p in model.parameters())
print("params", n_params)
decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
nodecay = [p for n, p in model.named_parameters() if p.ndim < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": CFG["wd"]}, {"params": nodecay, "weight_decay": 0}],
                        lr=CFG["lr"], betas=(0.9, 0.95))
steps_per_epoch = (len(tr) - 1) // T // CFG["batch"]
total = steps_per_epoch * CFG["epochs"]


def lr_at(s):
    if s < CFG["warmup"]:
        return CFG["lr"] * (s + 1) / CFG["warmup"]
    p = (s - CFG["warmup"]) / max(1, total - CFG["warmup"])
    return CFG["min_lr"] + 0.5 * (CFG["lr"] - CFG["min_lr"]) * (1 + math.cos(math.pi * p))


@torch.no_grad()
def evaluate():
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(vx), 64):
        _, l = model(vx[i:i + 64], vy[i:i + 64])
        tot += l.item() * vx[i:i + 64].numel(); n += vx[i:i + 64].numel()
    model.train()
    return tot / n


PROMPT = "ROMEO:\n"
def sample_text(n=300):
    g = torch.Generator().manual_seed(0)
    ids = enc(PROMPT)[None]
    return dec(model.generate(ids, n, "sample", 0.8, gen=g)[0])


log = dict(cfg=CFG, params=n_params, vocab=V, train_chars=len(tr), val_chars=len(va), steps_per_epoch=steps_per_epoch,
           epochs=[], steps=[], samples={}, hw=dict(cpu=platform.processor() or "Intel Xeon @2.1GHz", threads=2, torch=torch.__version__))
step, t0, best = 0, time.time(), 1e9
for ep in range(1, CFG["epochs"] + 1):
    shift = int(torch.randint(0, T, (1,)))
    x, y = windows(tr, shift)
    perm = torch.randperm(len(x))
    run, cnt = 0.0, 0
    for b in range(steps_per_epoch):
        ix = perm[b * CFG["batch"]:(b + 1) * CFG["batch"]]
        for g_ in opt.param_groups: g_["lr"] = lr_at(step)
        _, loss = model(x[ix], y[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["clip"])
        opt.step()
        run += loss.item(); cnt += 1; step += 1
        if step % 20 == 0:
            log["steps"].append((step, loss.item(), float(gn)))
    vl = evaluate()
    rec = dict(epoch=ep, train_loss=run / cnt, val_loss=vl, val_ppl=math.exp(vl), time=time.time() - t0, lr=lr_at(step))
    log["epochs"].append(rec)
    log["samples"][ep] = sample_text()
    print(rec, flush=True)
    if vl < best:
        best = vl; torch.save(model.state_dict(), f"{TAG}best.pt")
    torch.save(model.state_dict(), f"{TAG}last.pt")
    json.dump(dict(log, stoi=stoi), open(f"{TAG}log.json", "w"), ensure_ascii=False)
log["train_time"] = time.time() - t0
json.dump(dict(log, stoi=stoi), open(f"{TAG}log.json", "w"), ensure_ascii=False)
