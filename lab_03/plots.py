import json, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
L = json.load(open("log.json")); E = L["epochs"]; ep = [e["epoch"] for e in E]
B, O = "#1f5fa8", "#d4651b"

fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.plot(ep, [e["train_loss"] for e in E], "o-", c=B, label="обучение (с dropout)")
ax.plot(ep, [e["val_loss"] for e in E], "s-", c=O, label="валидация")
ax.set_xlabel("Эпоха"); ax.set_ylabel("Cross-entropy, нат/символ"); ax.legend(); ax.set_xticks(ep)
fig.tight_layout(); fig.savefig("fig/loss.png"); plt.close()

fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.plot(ep, [e["val_ppl"] for e in E], "s-", c=O)
for e in (E[0], E[len(E)//2-1], E[-1]): ax.annotate(f'{e["val_ppl"]:.2f}', (e["epoch"], e["val_ppl"]), textcoords="offset points", xytext=(6, 6))
ax.set_xlabel("Эпоха"); ax.set_ylabel("Перплексия на валидации"); ax.set_xticks(ep)
fig.tight_layout(); fig.savefig("fig/ppl.png"); plt.close()

S = L["steps"]
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.4))
ax[0].plot([s[0] for s in S], [s[1] for s in S], c=B, lw=1); ax[0].set_xlabel("Шаг"); ax[0].set_ylabel("Loss (батч)")
ax[1].plot([s[0] for s in S], [s[2] for s in S], c=O, lw=1); ax[1].set_xlabel("Шаг"); ax[1].set_ylabel("Норма градиента до clipping")
fig.tight_layout(); fig.savefig("fig/steps.png"); plt.close()

# architecture
fig, ax = plt.subplots(figsize=(5.6, 6.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 13.2); ax.grid(False)
def box(x, y, w, h, t, fc="#ffffff", **k):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec="black", lw=1)); ax.text(x + w/2, y + h/2, t, ha="center", va="center", fontsize=9.5, **k)
def arr(x, y0, y1): ax.annotate("", (x, y1), (x, y0), arrowprops=dict(arrowstyle="->", lw=1))
box(3, 0.1, 4, .8, "Индексы символов  (B, T)"); arr(5, .9, 1.5)
box(1.2, 1.5, 3.2, .9, "Token Emb\nE[x_t]   (V=65, d=192)"); box(5.6, 1.5, 3.2, .9, "Position Emb\nP_t   (128, d=192)")
ax.text(5, 1.95, "+", fontsize=16, ha="center", va="center"); arr(5, 2.45, 3.0)
ax.add_patch(FancyBboxPatch((1.2, 3.0), 7.6, 6.4, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#f2f2f2", ec="black", lw=1.2, ls="--"))
ax.text(8.7, 9.15, "× 4 блока", ha="right", fontsize=10, style="italic")
box(2, 3.3, 6, .7, "LayerNorm"); box(2, 4.2, 6, 1.0, "Causal Multi-Head\nSelf-Attention (6 голов, d_k=32)"); ax.text(8.5, 4.7, "+", fontsize=15, va="center")
box(2, 5.7, 6, .7, "LayerNorm"); box(2, 6.6, 6, 1.0, "FFN: Linear(192→768) → GELU\n→ Linear(768→192) → Dropout"); ax.text(8.5, 7.1, "+", fontsize=15, va="center")
for y0, y1 in [(4.0, 4.2), (6.4, 6.6)]: arr(5, y0, y1)
arr(5, 5.2, 5.7); arr(5, 7.6, 8.2); ax.text(5, 8.7, "H' = U + FFN(LN(U))\nU = H + Attn(LN(H))", ha="center", va="center", fontsize=8.5)
box(2.5, 9.8, 5, .7, "Final LayerNorm"); arr(5, 9.4, 9.8)
box(2.5, 10.9, 5, .8, "Linear(192 → 65)  логиты"); arr(5, 10.5, 10.9)
box(2.5, 12.0, 5, .8, "softmax → P(x_{t+1} | x_{≤t})"); arr(5, 11.7, 12.0)
fig.savefig("fig/arch.png", bbox_inches="tight"); plt.close()
