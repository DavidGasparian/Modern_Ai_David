"""Transfer learning: fine-tune distilgpt2 on the SAME Tiny Shakespeare split.
Run in Google Colab (GPU T4) or locally with access to huggingface.co.
Comparison metric: bits-per-char (BPC) on the same val text, since BPE-token and char perplexities are not comparable."""
import json, math, time, torch
import urllib.request
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup

torch.manual_seed(1337)
dev = "cuda" if torch.cuda.is_available() else "cpu"
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
text = urllib.request.urlopen(url).read().decode("utf-8")
docs = text.split("\n\n"); cut = int(len(docs) * 0.9)                         # identical document-level 90/10 split
train_txt, val_txt = "\n\n".join(docs[:cut]) + "\n\n", "\n\n".join(docs[cut:])

tok = AutoTokenizer.from_pretrained("distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilgpt2").to(dev)
n_params = sum(p.numel() for p in model.parameters())
CTX, BS, EPOCHS, LR = 128, 16, 3, 5e-5
tr_ids = torch.tensor(tok(train_txt)["input_ids"]); va_ids = torch.tensor(tok(val_txt)["input_ids"])


def windows(ids):
    n = (len(ids) - 1) // CTX
    return (torch.stack([ids[i * CTX:(i + 1) * CTX] for i in range(n)]),
            torch.stack([ids[i * CTX + 1:(i + 1) * CTX + 1] for i in range(n)]))


@torch.no_grad()
def val():
    model.eval(); vx, vy = windows(va_ids); tot = 0.0
    for i in range(0, len(vx), 32):
        x, y = vx[i:i + 32].to(dev), vy[i:i + 32].to(dev)
        lg = model(x).logits
        tot += torch.nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1), reduction="sum").item()
    model.train()
    ntok = vx.numel()
    chars = len(val_txt) * ntok / len(va_ids)      # characters covered by the evaluated windows
    return tot / ntok, tot / chars / math.log(2)   # token loss, bits-per-char


opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
x, y = windows(tr_ids); spe = len(x) // BS
sch = get_cosine_schedule_with_warmup(opt, 50, spe * EPOCHS)
log, t0 = [], time.time()
l0, b0 = val(); log.append(dict(epoch=0, val_loss=l0, val_ppl_token=math.exp(l0), val_bpc=b0))
for ep in range(1, EPOCHS + 1):
    perm = torch.randperm(len(x)); run = 0.0
    for b in range(spe):
        ix = perm[b * BS:(b + 1) * BS]
        loss = model(x[ix].to(dev), labels=x[ix].to(dev)).loss
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
        run += loss.item()
    vl, bpc = val()
    log.append(dict(epoch=ep, train_loss=run / spe, val_loss=vl, val_ppl_token=math.exp(vl), val_bpc=bpc, time=time.time() - t0))
    print(log[-1], flush=True)
    g = torch.Generator(device=dev).manual_seed(0)
    ids = tok("ROMEO:\n", return_tensors="pt").input_ids.to(dev)
    out = model.generate(ids, max_new_tokens=120, do_sample=True, temperature=0.8, pad_token_id=tok.eos_token_id)
    print(tok.decode(out[0]))
json.dump(dict(params=n_params, device=dev, log=log), open("finetune_log.json", "w"), indent=1)
