"""Compare decoding strategies on the best checkpoint; distinct-n and copy statistics."""
import json, re, sys, torch, itertools
from gpt import GPT

torch.set_num_threads(2)
L = json.load(open("log.json"))
stoi = L["stoi"]; itos = {i: c for c, i in stoi.items()}; c = L["cfg"]
m = GPT(len(stoi), c["ctx"], c["d"], c["n_layer"], c["n_head"], c["dropout"])
m.load_state_dict(torch.load("best.pt")); m.eval()
enc = lambda s: torch.tensor([[stoi[ch] for ch in s]])
dec = lambda t: "".join(itos[int(i)] for i in t)

text = open("input.txt", encoding="utf8").read()
docs = text.split("\n\n"); train_txt = "\n\n".join(docs[:int(len(docs) * 0.9)])
tw = re.findall(r"\w+|[^\w\s]", train_txt.lower())
train_vocab = set(tw)
train5 = set(zip(*[tw[i:] for i in range(5)]))

PROMPTS = ["ROMEO:\n", "First Citizen:\n", "KING RICHARD II:\n", "O, my lord, ", "JULIET:\nWhat"]
N, NSEED = 300, 3
STRATS = [("greedy", dict(mode="greedy")),
          ("temperature 0.5", dict(mode="sample", temperature=0.5)),
          ("temperature 0.8", dict(mode="sample", temperature=0.8)),
          ("temperature 1.0", dict(mode="sample", temperature=1.0)),
          ("temperature 1.3", dict(mode="sample", temperature=1.3)),
          ("top-k 5 (T=1)", dict(mode="sample", top_k=5)),
          ("top-k 40 (T=1)", dict(mode="sample", top_k=40)),
          ("top-p 0.7 (T=1)", dict(mode="sample", top_p=0.7)),
          ("top-p 0.9 (T=1)", dict(mode="sample", top_p=0.9)),
          ("top-p 0.95 (T=1)", dict(mode="sample", top_p=0.95))]


def distinct(tokens, n):
    g = list(zip(*[tokens[i:] for i in range(n)]))
    return len(set(g)) / len(g) if g else 0.0


def metrics(gen_text):
    w = re.findall(r"\w+|[^\w\s]", gen_text.lower())
    ws = re.findall(r"\w+", gen_text.lower())
    g5 = list(zip(*[w[i:] for i in range(5)]))
    return dict(d1=distinct(w, 1), d2=distinct(w, 2), d3=distinct(w, 3),
                oov=sum(x not in train_vocab for x in ws) / max(1, len(ws)),   # words absent from train vocab
                copy5=sum(g in train5 for g in g5) / max(1, len(g5)))           # 5-grams copied verbatim from train


res, examples = {}, {}
for name, kw in STRATS:
    rows = []
    seeds = [0] if kw["mode"] == "greedy" else range(NSEED)
    for s in seeds:
        gen = torch.Generator().manual_seed(s)
        full = ""
        for p in PROMPTS:
            out = m.generate(enc(p), N, gen=gen, **kw)[0]
            t = dec(out[len(p):] if False else out)
            full += t + "\n"
            if s == 0 and p == "ROMEO:\n":
                examples[name] = t
        rows.append(metrics(full))
    res[name] = {k: (sum(r[k] for r in rows) / len(rows), (max(r[k] for r in rows) - min(r[k] for r in rows)) / 2) for k in rows[0]}
    print(name, {k: round(v[0], 3) for k, v in res[name].items()}, flush=True)

# reference: real val text
val_txt = "\n\n".join(docs[int(len(docs) * 0.9):])
res["(реальный текст, val)"] = {k: (v, 0.0) for k, v in metrics(val_txt[:len(PROMPTS) * N * 1]).items()}
json.dump(dict(res=res, examples=examples), open("decode.json", "w"), ensure_ascii=False, indent=1)
