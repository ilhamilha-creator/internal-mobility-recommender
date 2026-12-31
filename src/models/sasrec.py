"""SASRec — causal self-attention over user activity sequences.

Sequences are built ONLY from train-split interactions (chronological order),
so validation/test timestamps can never enter the sequence. Users without
train history get a zero vector → honest cold-start behaviour.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common import artifacts_path, load_config, save_json, set_seed
from src.data.store import load_dataset

POSITIVE_EVENTS = {"view", "click", "application", "formation_completion",
                   "assignment_success", "assignment_partial"}


class SASRec(nn.Module):
    def __init__(self, n_items: int, d_model: int, n_heads: int, n_layers: int,
                 max_len: int, dropout: float):
        super().__init__()
        self.item_emb = nn.Embedding(n_items + 1, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.ln = nn.LayerNorm(d_model)
        self.max_len = max_len

    def encode(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: (B, L) item indices, 0 = pad. Returns last-position hidden (B, d)."""
        B, L = seq.shape
        pos = torch.arange(L, device=seq.device).unsqueeze(0).expand(B, L)
        x = self.item_emb(seq) + self.pos_emb(pos)
        # causal mask
        mask = nn.Transformer.generate_square_subsequent_mask(L, device=seq.device)
        h = self.encoder(x, mask=mask)
        return self.ln(h[:, -1, :])

    def forward(self, seq_in: torch.Tensor, seq_tgt: torch.Tensor):
        h = self.encode(seq_in)
        return h @ self.item_emb.weight[1:].T  # (B, n_items) logits over real items


def build_sequences(ds, uidx, iidx, mask, max_len: int) -> dict[int, list[int]]:
    inter = ds.interactions[mask]
    inter = inter[inter.event_type.isin(POSITIVE_EVENTS)]
    inter = inter.sort_values("timestamp")
    seqs: dict[int, list[int]] = {}
    for r in inter.itertuples():
        u, i = uidx.get(r.collaborateur_id), iidx.get(r.item_id)
        if u is None or i is None:
            continue
        seqs.setdefault(u, []).append(i + 1)  # 0 reserved for padding
    return {u: s[-max_len:] for u, s in seqs.items()}


def train(cfg: dict, ds, seed: int = 0):
    set_seed(seed)
    p = cfg["models"]["sasrec"]
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    uidx = {u: i for i, u in enumerate(z["user_ids"])}
    iidx = {item_id: idx for idx, item_id in enumerate(z["item_ids"])}
    n_items = len(z["item_ids"])
    max_len = p["max_len"]

    mask = ds.train_mask if ds.train_mask is not None else np.ones(len(ds.interactions), bool)
    seqs = build_sequences(ds, uidx, iidx, mask, max_len)
    print(f"[sasrec] {len(seqs)} user sequences")

    # training samples: every prefix position predicts next item
    samples = []
    for u, s in seqs.items():
        for t in range(1, len(s)):
            samples.append((u, s[:t], s[t]))
    rng = np.random.default_rng(seed)
    rng.shuffle(samples)
    print(f"[sasrec] {len(samples)} next-item samples")

    model = SASRec(n_items, p["d_model"], p["n_heads"], p["n_layers"], max_len, p["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
    bs = 256
    for ep in range(p["epochs"]):
        tot = 0.0; nb = 0
        for s in range(0, len(samples), bs):
            chunk = samples[s:s + bs]
            L = max(len(c[1]) for c in chunk)
            seq_in = torch.zeros(len(chunk), L, dtype=torch.long)
            tgt = torch.zeros(len(chunk), dtype=torch.long)
            for j, (_, hist, nxt) in enumerate(chunk):
                h = hist[-max_len:]
                seq_in[j, -len(h):] = torch.tensor(h)
                tgt[j] = nxt - 1  # logits exclude padding index → shift
            logits = model(seq_in, seq_in)[:, :n_items]
            loss = F.cross_entropy(logits, tgt)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        if ep % 5 == 0 or ep == p["epochs"] - 1:
            print(f"[sasrec] epoch {ep} loss={tot / max(nb,1):.4f}")

    # score all users with their FULL train sequence (no test leakage)
    model.eval()
    user_emb = np.zeros((len(z["user_ids"]), p["d_model"]), dtype=np.float32)
    with torch.no_grad():
        item_w = model.item_emb.weight[1:].detach().numpy()  # (I, d)
        for u, s in seqs.items():
            h = s[-max_len:]
            seq = torch.zeros(1, max_len, dtype=torch.long)
            seq[0, -len(h):] = torch.tensor(h)
            user_emb[u] = model.encode(seq).numpy()[0]
    scores = user_emb @ item_w.T
    np.savez_compressed(artifacts_path(cfg, "scores_sasrec.npz"), scores=scores.astype(np.float32))
    np.savez_compressed(artifacts_path(cfg, "sasrec_user_emb.npz"), user_emb=user_emb)
    torch.save(model.state_dict(), artifacts_path(cfg, "sasrec.pt"))
    save_json({"model": "sasrec", "d_model": p["d_model"], "n_seq": len(seqs)},
              artifacts_path(cfg, "model_sasrec.json"))
    return scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds = load_dataset(cfg)
    train(cfg, ds, seed=cfg["seed"])
    print("[sasrec] done")


if __name__ == "__main__":
    main()
