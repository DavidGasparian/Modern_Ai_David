"""Decoder-only Transformer (char-level), written from scratch in PyTorch."""
import math, torch, torch.nn as nn, torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_head, ctx, dropout):
        super().__init__()
        assert d % n_head == 0
        self.h, self.dk = n_head, d // n_head
        self.wq = nn.Linear(d, d)
        self.wk = nn.Linear(d, d)
        self.wv = nn.Linear(d, d)
        self.proj = nn.Linear(d, d)
        self.attn_drop = nn.Dropout(dropout)
        self.res_drop = nn.Dropout(dropout)
        # causal mask M: 0 on allowed positions, -inf on future
        m = torch.full((ctx, ctx), float("-inf")).triu(1)
        self.register_buffer("mask", m, persistent=False)

    def forward(self, x):
        B, T, D = x.shape
        sp = lambda t: t.view(B, T, self.h, self.dk).transpose(1, 2)
        q, k, v = sp(self.wq(x)), sp(self.wk(x)), sp(self.wv(x))
        att = q @ k.transpose(-2, -1) / math.sqrt(self.dk) + self.mask[:T, :T]
        att = self.attn_drop(F.softmax(att, dim=-1))
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        return self.res_drop(self.proj(y))


class Block(nn.Module):  # Pre-LN
    def __init__(self, d, n_head, ctx, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_head, ctx, dropout)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))      # U  = H + Attention(LN(H))
        return x + self.ffn(self.ln2(x))    # H' = U + FFN(LN(U))


class GPT(nn.Module):
    def __init__(self, vocab, ctx=128, d=192, n_layer=4, n_head=6, dropout=0.2):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d, n_head, ctx, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        h = self.drop(self.tok(idx) + self.pos(torch.arange(T, device=idx.device)))
        for b in self.blocks:
            h = b(h)
        logits = self.head(self.ln_f(h))
        loss = None if targets is None else F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n_new, mode="greedy", temperature=1.0, top_k=None, top_p=None, gen=None):
        was = self.training
        self.eval()
        for _ in range(n_new):
            logits, _ = self(idx[:, -self.ctx:])
            z = logits[:, -1, :]
            if mode == "greedy":
                nxt = z.argmax(-1, keepdim=True)
            else:
                z = z / temperature
                if top_k is not None:
                    kth = torch.topk(z, top_k).values[:, -1:]
                    z = z.masked_fill(z < kth, float("-inf"))
                if top_p is not None:
                    sl, si = torch.sort(z, descending=True)
                    cp = F.softmax(sl, -1).cumsum(-1)
                    drop = (cp - F.softmax(sl, -1)) >= top_p   # keep minimal set with cum. prob >= p
                    sl = sl.masked_fill(drop, float("-inf"))
                    z = torch.full_like(z, float("-inf")).scatter(-1, si, sl)
                nxt = torch.multinomial(F.softmax(z, -1), 1, generator=gen)
            idx = torch.cat([idx, nxt], 1)
        self.train(was)
        return idx
