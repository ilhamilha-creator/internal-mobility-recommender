"""Off-Policy Evaluation: self-normalized IPS + Doubly Robust.

Logged bandit feedback = test-split interactions with known logging
propensities (recorded at generation time). Evaluation policies are
stochastic: π(i|u) = softmax(score(u,i)/T) over the full catalog — this makes
IPS/DR well-defined; temperature documented in config-free constant below.

Reward: normalized positive signal r = clip(reward/15, 0, 1) — views count
weakly, assignments strongly. Reward model for DR = DCN P(application).
"""
from __future__ import annotations

import argparse

import numpy as np

from src.common import artifacts_path, experiments_path, load_config, save_json, set_seed
from src.data.store import load_dataset
from src.eval.metrics import bootstrap_ci  # noqa: F401  (used for DR CI)

SOFTMAX_TEMP = 0.05
MIN_PROPENSITY = 1e-4


def policy_probs(scores_row: np.ndarray, temp: float = SOFTMAX_TEMP) -> np.ndarray:
    z = scores_row / temp
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def logged_data(cfg, ds):
    """Test interactions -> per-user lists of (item_idx, propensity, reward)."""
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    uidx = {u: i for i, u in enumerate(z["user_ids"])}
    iidx = {item_id: idx for idx, item_id in enumerate(z["item_ids"])}
    data = {}
    for r in ds.test.itertuples():
        u, i = uidx.get(r.collaborateur_id), iidx.get(r.item_id)
        if u is None or i is None or r.propensity <= 0:
            continue
        rew = float(np.clip(r.reward / 15.0, 0.0, 1.0))
        data.setdefault(u, []).append((i, float(r.propensity), rew))
    return data, z


def ips_sn(data, policy_fn, catalog_size: int) -> tuple[float, np.ndarray]:
    """Self-normalized IPS. Returns (estimate, per-user contributions)."""
    num, den = 0.0, 0.0
    contribs = []
    for u, rows in data.items():
        probs = policy_fn(u)  # (I,)
        for i, p_log, r in rows:
            pi = probs[i]
            w = pi / max(p_log, MIN_PROPENSITY)
            num += w * r
            den += w
        contribs.append(num)  # cumulative — caller differences not needed
    return (num / den if den > 0 else 0.0), np.array(contribs)


def ips_per_user(data, policy_fn) -> np.ndarray:
    """SNIPS aggregated then decomposed: return array of weighted rewards sum/den
    computed globally but also per-user numerator for bootstrap."""
    num = np.zeros(len(data)); den = np.zeros(len(data))
    for k, (u, rows) in enumerate(data.items()):
        probs = policy_fn(u)
        for i, p_log, r in rows:
            w = probs[i] / max(p_log, MIN_PROPENSITY)
            num[k] += w * r
            den[k] += w
    return num, den


def dr_estimate(data, policy_fn, reward_model_fn) -> tuple[float, np.ndarray]:
    """Doubly Robust: direct method + IPS correction on logged items."""
    users = list(data.keys())
    est = np.zeros(len(users))
    for k, u in enumerate(users):
        probs = policy_fn(u)
        rhat = reward_model_fn(u)  # (I,)
        direct = float(probs @ rhat)
        correction = 0.0
        for i, p_log, r in data[u]:
            correction += (probs[i] / max(p_log, MIN_PROPENSITY)) * (r - rhat[i])
        est[k] = direct + correction / max(1.0, len(data[u]))
    return float(est.mean()), est


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    ds = load_dataset(cfg)
    ds.split_masks(cfg)
    data, z = logged_data(cfg, ds)
    print(f"[ope] {len(data)} users with logged test feedback")

    def mat(name):
        p = artifacts_path(cfg, f"scores_{name}.npz")
        return np.load(p)["scores"].astype(np.float32) if p.exists() else None

    policies = {}
    for name in ["popularity", "content", "als", "lightgcn", "tower", "sasrec", "dcn"]:
        m = mat(name)
        if m is not None:
            policies[name] = m
    # logging policy itself = uniform over logged? use propensity as policy:
    # value of logging policy estimated by mean reward (on-policy)
    logging_vals = []
    for u, rows in data.items():
        logging_vals += [r for _, _, r in rows]
    on_policy = float(np.mean(logging_vals)) if logging_vals else 0.0

    results = {"on_policy_logging": on_policy, "policies": {}}
    reward_model = None
    p = artifacts_path(cfg, "scores_dcn.npz")
    if p.exists():
        zz = np.load(p)
        if "p_app" in zz:
            reward_model = zz["p_app"].astype(np.float32)

    for name, m in policies.items():
        def pf(u, m=m):
            return policy_probs(m[u])
        num, den = ips_per_user(data, pf)
        ips = float(num.sum() / max(den.sum(), 1e-9))
        # bootstrap over users: resample (num,den) pairs, recompute ratio-of-sums
        rng = np.random.default_rng(cfg["seed"])
        boots = []
        n_u = len(num)
        for _ in range(cfg["eval"]["ope_n_bootstrap"]):
            idx = rng.integers(0, n_u, n_u)
            d = den[idx].sum()
            boots.append(num[idx].sum() / d if d > 0 else 0.0)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        entry = {"ips_sn": ips, "ips_ci95": [float(lo), float(hi)]}
        if reward_model is not None:
            rm = reward_model
            def rfn(u, rm=rm):
                return rm[u]
            dr, dr_per = dr_estimate(data, pf, rfn)
            entry["dr"] = dr
            lo2, hi2 = bootstrap_ci(dr_per, n_boot=cfg["eval"]["ope_n_bootstrap"], seed=cfg["seed"] + 1)
            entry["dr_ci95"] = [lo2, hi2]
        results["policies"][name] = entry
        print(f"[ope] {name}: IPS={ips:.4f}" + (f" DR={entry['dr']:.4f}" if "dr" in entry else ""))

    out = experiments_path(cfg, "ope_results.json")
    save_json(results, out)
    print(f"[ope] -> {out}")


if __name__ == "__main__":
    main()
