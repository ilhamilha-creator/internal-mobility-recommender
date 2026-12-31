"""Synthetic data generator — seeded, parametric, with documented corruptions.

Entities: Collaborateur, Competence (hierarchical taxonomy + proximity links),
Formation, Projet, and timestamped interactions (views, clicks, applications,
formation completions, assignments, successes/failures).

Intentional corruptions (see docs/DATA_CARD.md):
  * power-law popularity on items
  * position/exposure bias in interaction probability
  * cold-start users and items
  * temporal drift across 3 regimes
  * sensitive segments (site, seniority, simulated gender) for fairness eval
  * known logging propensity for off-policy evaluation
"""
from __future__ import annotations

import argparse
import math
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from src.common import artifacts_path, data_path, load_config, save_json, save_pickle, set_seed

# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------

DOMAIN_NAMES = [
    "Data & IA", "Logiciel & Cloud", "Management & Pilotage",
    "Design & Expérience", "Métiers & Secteurs",
]
FAMILY_NAMES = {
    "Data & IA": ["Statistiques", "ML Ops", "LLM & GenAI", "Data Engineering"],
    "Logiciel & Cloud": ["Backend", "Frontend", "DevOps", "Sécurité"],
    "Management & Pilotage": ["Agile", "Budget", "RH & Talent", "Stratégie"],
    "Design & Expérience": ["UX Research", "UI Design", "Accessibilité", "Data Viz"],
    "Métiers & Secteurs": ["Finance", "Santé", "Industrie", "Retail"],
}
LEAF_TOPICS = {
    "Statistiques": ["régression", "bayésien", "séries temporelles", "expérimentation A/B", "causalité"],
    "ML Ops": ["pipeline CI/CD", "feature store", "monitoring drift", "déploiement edge", "MLOps governance"],
    "LLM & GenAI": ["RAG", "fine-tuning", "agents", "évaluation LLM", "prompt engineering"],
    "Data Engineering": ["Spark", "dbt", "streaming Kafka", "modélisation SQL", "data quality"],
    "Backend": ["Python FastAPI", "Java/Kotlin", "API REST", "microservices", "bases distribuées"],
    "Frontend": ["React", "TypeScript", "accessibilité web", "performance front", "tests E2E"],
    "DevOps": ["Kubernetes", "Terraform", "observabilité", "CI/CD", "cloud AWS"],
    "Sécurité": ["authN/authZ", "RGPD", "sécurité applicative", "audit", "cryptographie"],
    "Agile": ["Scrum", "Kanban", "OKR", "facilitation", "coaching d'équipe"],
    "Budget": ["contrôle de gestion", "forecast", "pricing", "ERP", "analyse financière"],
    "RH & Talent": ["recrutement", "GPEC", "formation", "QVT", "mobilité interne"],
    "Stratégie": ["business plan", "études de marché", "M&A", "roadmap produit", "BI décision"],
    "UX Research": ["interviews", "tests utilisateurs", "jornées", "recherche quanti", "persona"],
    "UI Design": ["design system", "Figma", "prototypage", "motion design", "typographie"],
    "Accessibilité": ["WCAG", "lecteurs d'écran", "design inclusif", "audit a11y", "i18n"],
    "Data Viz": ["tableaux de bord", "D3", "storytelling data", "dataviz éthique", "cartographie"],
    "Finance": ["normes IFRS", "trésorerie", "risque", "conformité", "modélisation financière"],
    "Santé": ["données de santé", "dossier patient", "interopérabilité", "éthique médicale", "épidémiologie"],
    "Industrie": ["maintenance prédictive", "IoT industriel", "logistique", "supply chain", "qualité"],
    "Retail": ["merchandising", "fidélisation", "forecast demande", "omnichannel", "pricing retail"],
}
LEVEL_NAMES = {1: "Notion", 2: "Intermédiaire", 3: "Avancé", 4: "Expert", 5: "Référent"}


def build_taxonomy(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (competences, competence_links) DataFrames."""
    n_target = cfg["data"]["n_competences"]
    rng = np.random.default_rng(cfg["seed"] + 1)
    rows, links = [], []
    cid = 0
    for d_i, domain in enumerate(DOMAIN_NAMES):
        for fam in FAMILY_NAMES[domain]:
            leaves = LEAF_TOPICS[fam]
            fam_id = f"fam.{fam.lower().replace(' & ', '_').replace(' ', '_')}"
            rows.append(dict(competence_id=fam_id, parent_id=f"dom.{d_i}", name=fam,
                             level=1, domain=domain))
            for leaf in leaves:
                leaf_id = f"sk.{fam.lower().replace(' & ', '_').replace(' ', '_')}.{leaf.lower().replace(' ', '_').replace('/', '_')}"
                rows.append(dict(competence_id=leaf_id, parent_id=fam_id, name=leaf.title(),
                                 level=2, domain=domain))
                cid += 1
    comps = pd.DataFrame(rows)
    # proximity links: prereq chain inside each family + random complements
    for fam, grp in comps[comps.level == 2].groupby("parent_id"):
        ids = grp.competence_id.tolist()
        for a, b in zip(ids[:-1], ids[1:]):
            links.append(dict(competence_id=b, related_id=a, relation="prereq", strength=0.8))
        for _ in range(min(4, len(ids))):
            a, b = rng.choice(ids, size=2, replace=False)
            links.append(dict(competence_id=a, related_id=b, relation="complement", strength=0.5))
    # a few cross-domain complements
    for _ in range(40):
        ids = comps[comps.level == 2].competence_id.to_numpy()
        a, b = rng.choice(ids, size=2, replace=False)
        links.append(dict(competence_id=a, related_id=b, relation="complement", strength=0.3))
    links_df = pd.DataFrame(links).drop_duplicates(["competence_id", "related_id", "relation"])
    # embeddings: shared domain/family components + leaf noise (semantic clustering)
    dim = 48
    dom_vec = {d: rng.normal(size=dim) for d in DOMAIN_NAMES}
    def _fid(fam: str) -> str:
        return f"fam.{fam.lower().replace(' & ', '_').replace(' ', '_')}"

    fam_vec = {_fid(fam): rng.normal(size=dim) for fams in FAMILY_NAMES.values() for fam in fams}
    embs = {}
    for _, r in comps.iterrows():
        fam = r.parent_id
        base = 0.55 * dom_vec[r.domain] + 0.35 * fam_vec.get(r.parent_id, rng.normal(size=dim))
        embs[r.competence_id] = base + 0.45 * rng.normal(size=dim)
    embs = {k: (v / (np.linalg.norm(v) + 1e-9)) for k, v in embs.items()}
    comps["embedding"] = comps.competence_id.map(embs)
    return comps, links_df


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------

SKILL_WORDS = ["python", "sql", "cloud", "agile", "design", "data", "api", "test",
               "sécurité", "finance", "santé", "industrie", "ux", "devops", "ia"]


def power_law_weights(n: int, alpha: float, rng: np.random.Generator) -> np.ndarray:
    """Power-law popularity via inverse-CDF sampling of ranks."""
    ranks = np.arange(1, n + 1, dtype=float)
    pdf = ranks ** (-alpha)
    pdf /= pdf.sum()
    return pdf


def build_formations(cfg: dict, comps: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    leaves = comps[comps.level == 2].competence_id.to_numpy()
    n = cfg["data"]["n_formations"]
    alpha = cfg["data"]["power_alpha"]
    pop = power_law_weights(n, alpha, rng)
    rows = []
    for i in range(n):
        k = int(rng.integers(1, 4))
        taught = rng.choice(leaves, size=k, replace=False)
        level = str(int(rng.integers(1, 6)))
        title = f"Formation {i:03d} — {rng.choice(SKILL_WORDS)} {rng.choice(['fondamentaux','approfondi','expert'])}"
        rows.append(dict(
            formation_id=f"FRM-{i:04d}", title=title,
            provider=str(rng.choice(["Campus interne", "Partenaire certifié", "MOOC interne"])),
            duration_h=int(rng.integers(4, 80)), level=level,
            target_competences={c: int(rng.integers(1, 4)) for c in taught},
            prerequisites=[],
            popularity=float(pop[i]),
            created_at=str(date(2023, 1, 1) + timedelta(days=int(rng.integers(0, 700)))),
        ))
    df = pd.DataFrame(rows)
    # text embedding = mean of taught competence embeddings + noise
    emb_map = dict(zip(comps.competence_id, comps.embedding))
    df["embedding"] = [
        (np.mean([emb_map[c] for c in r.target_competences], axis=0)
         + 0.15 * rng.normal(size=48)) for r in df.itertuples()
    ]
    df["embedding"] = df.embedding.map(lambda v: v / (np.linalg.norm(v) + 1e-9))
    return df


def _family_leaves(comps: pd.DataFrame) -> dict[str, np.ndarray]:
    """family_id -> array of leaf competence_ids (level==2)."""
    out = {}
    for fam, grp in comps[comps.level == 2].groupby("parent_id"):
        out[fam] = grp.competence_id.to_numpy()
    return out


def build_projects(cfg: dict, comps: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    n = cfg["data"]["n_projects"]
    alpha = cfg["data"]["power_alpha"]
    pop = power_law_weights(n, alpha, rng)
    n_tremplin = int(n * 0.18)
    tremplin_idx = set(rng.choice(n, size=n_tremplin, replace=False).tolist())
    fams = _family_leaves(comps)
    fam_keys = list(fams)
    emb_lookup = comps.set_index("competence_id")["embedding"].to_dict()
    rows = []
    for i in range(n):
        # projects draw competences from 1-2 related families → realistic clusters
        nf = 1 if rng.random() < 0.7 else 2
        chosen_fams = rng.choice(fam_keys, size=nf, replace=False)
        pool = np.concatenate([fams[f] for f in chosen_fams])
        k = int(rng.integers(2, 6))
        req = rng.choice(pool, size=min(k, len(pool)), replace=False)
        req_levels = {c: int(rng.integers(2, 6)) for c in req}
        domain = str(rng.choice(list(FAMILY_NAMES)))
        title = f"Projet {i:03d} — {domain} / {rng.choice(SKILL_WORDS)}"
        emb = np.mean([emb_lookup[c] for c in req], axis=0)
        emb = emb + 0.12 * rng.normal(size=48)
        rows.append(dict(
            projet_id=f"PRJ-{i:04d}", title=title,
            description=f"Projet interne {domain} nécessitant {k} compétences clés.",
            required_competences=req_levels,
            status="ouvert", is_tremplin=int(i in tremplin_idx),
            team_size=int(rng.integers(2, 8)),
            start_date=str(date(2025, 1, 1) + timedelta(days=int(rng.integers(0, 300)))),
            end_date="", segment_site=str(rng.choice(["Casablanca", "Rabat", "Remote"])),
            popularity=float(pop[i]),
            embedding=(emb / (np.linalg.norm(emb) + 1e-9)),
        ))
    return pd.DataFrame(rows)


def build_collaborators(cfg: dict, comps: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    fams = _family_leaves(comps)
    fam_keys = list(fams)
    n = cfg["data"]["n_collaborators"]
    emb_map = dict(zip(comps.competence_id, comps.embedding))
    rows = []
    for i in range(n):
        # users cluster skills in 1-2 families (T-shaped profiles)
        nf = 1 if rng.random() < 0.6 else 2
        chosen = rng.choice(fam_keys, size=nf, replace=False)
        pool = np.concatenate([fams[f] for f in chosen])
        n_skills = int(rng.integers(4, 14))
        sk = rng.choice(pool, size=min(n_skills, len(pool)), replace=False)
        levels = {c: int(rng.integers(1, 6)) for c in sk}
        emb = np.mean([emb_map[c] for c in sk], axis=0) + 0.2 * rng.normal(size=48)
        rows.append(dict(
            collaborateur_id=f"USR-{i:04d}",
            name=f"Collaborateur {i:04d}",
            site=str(rng.choice(["Casablanca", "Rabat", "Remote"])),
            seniority_months=int(rng.integers(0, 240)),
            gender_sim=str(rng.choice(["F", "M", "NB"])),
            skills_level=levels,
            embedding=(emb / (np.linalg.norm(emb) + 1e-9)),
            created_at=str(date(2020, 1, 1) + timedelta(days=int(rng.integers(0, 1400)))),
        ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Interactions
# ---------------------------------------------------------------------------

EVENT_WEIGHTS = {
    "view": 1.0, "click": 3.0, "application": 8.0,
    "formation_completion": 12.0, "assignment": 15.0,
}
SIGNAL_WEIGHT = {  # implicit-feedback weights used by ALS / LightGCN
    "view": 1, "click": 3, "application": 8,
    "formation_completion": 12, "assignment": 15, "assignment_failure": -5,
}


def _user_item_relevance(user_skills: dict, item_req: dict) -> float:
    """Cosine-like relevance between user skills and required competences."""
    if not item_req:
        return 0.5
    num = sum(min(user_skills.get(c, 0), lvl) for c, lvl in item_req.items())
    den = sum(item_req.values()) + 1e-9
    return num / den


def generate_interactions(cfg: dict, comps: pd.DataFrame, projects: pd.DataFrame,
                          formations: pd.DataFrame, users: pd.DataFrame,
                          rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = cfg["data"]
    t0 = date.fromisoformat(d["time_start"])
    t1 = date.fromisoformat(d["time_end"])
    n_days = (t1 - t0).days
    n_regimes = d["drift_regimes"]
    regime_pop = {}
    for itype, df in (("project", projects), ("formation", formations)):
        base = df["popularity"].to_numpy()
        pops = []
        for r in range(n_regimes):
            mult = rng.lognormal(0, 0.35, size=len(df))  # drift around base popularity
            pops.append(base * mult)
        regime_pop[itype] = np.array(pops)  # (regimes, n_items)
    regime_pop["project"] /= regime_pop["project"].sum(axis=1, keepdims=True)
    regime_pop["formation"] /= regime_pop["formation"].sum(axis=1, keepdims=True)

    target = d["n_interactions_target"]
    n_users = len(users)
    events_per_user = rng.poisson(target / n_users, size=n_users)
    # cold-start: a fraction of users gets very few events
    cold_mask = rng.random(n_users) < d["cold_user_frac"]
    events_per_user[cold_mask] = rng.integers(0, 4, size=cold_mask.sum())

    item_ids = {"project": projects.projet_id.tolist(), "formation": formations.formation_id.tolist()}
    item_reqs = {
        "project": projects.required_competences.tolist(),
        "formation": formations.target_competences.tolist(),
    }
    item_pop_idx = {
        "project": {pid: i for i, pid in enumerate(item_ids["project"])},
        "formation": {fid: i for i, fid in enumerate(item_ids["formation"])},
    }
    beta = d["position_bias_beta"]
    temp = d["propensity_temperature"]

    rows, affectations = [], []
    assign_counter = 0
    for ui, user in enumerate(users.itertuples()):
        uid = user.collaborateur_id
        skills = user.skills_level
        for _ in range(events_per_user[ui]):
            day = int(rng.integers(0, n_days))
            ts = int(datetime.combine(t0 + timedelta(days=day), time.min).timestamp()) + int(rng.integers(0, 86400))
            regime = min(n_regimes - 1, int(day / n_days * n_regimes))
            itype = "project" if rng.random() < 0.8 else "formation"
            ids, reqs, pops = item_ids[itype], item_reqs[itype], regime_pop[itype][regime]
            # logging policy: sample displayed pool of 15 items ∝ popularity
            pool_idx = rng.choice(len(ids), size=15, replace=False, p=pops / pops.sum())
            # position of the interacted item inside pool (1..15)
            # choose interacted item from pool weighted by relevance * position decay
            rels = np.array([_user_item_relevance(skills, reqs[j]) for j in pool_idx])
            positions = np.arange(1, len(pool_idx) + 1)
            exposure = np.exp(-beta * (positions - 1))
            probs = rels * exposure + 1e-6
            probs /= probs.sum()
            pick = int(rng.choice(len(pool_idx), p=probs))
            item_i = int(pool_idx[pick])
            position = int(positions[pick])
            # logging propensity = policy probability of this item being in pool * slot prob
            p_in_pool = min(1.0, 15.0 * pops[item_i] / pops.sum())
            propensity = float(max(1e-4, p_in_pool * probs[pick]))
            item_id = ids[item_i]
            relevance = float(rels[pick])
            # funnel: interaction prob grows with relevance, then event drawn
            # from signal-weighted distribution (click < application < ...)
            if rng.random() > 0.10 + 0.80 * relevance:
                continue  # impression without recorded interaction
            # funnel frequencies (views >> clicks >> applications >> completions);
            # SIGNAL_WEIGHT (implicit feedback) is applied downstream, not here.
            if itype == "formation":
                w = np.array([6.0, 3.0, 1.2, 0.8])          # view, click, app, completion
                ev = ["view", "click", "application", "formation_completion"]
                # completions need minimum relevance OR lucky draw
                if relevance < 0.2 and rng.random() < 0.7:
                    w[3] = 0.0
            else:
                w = np.array([6.0, 3.0, 1.5, 0.0])          # view, click, application
                ev = ["view", "click", "application", "none"]
            # assignments: strong matches convert applications with prob ~ gap
            if itype == "project" and relevance > 0.55 and rng.random() < 0.08 + 0.25 * relevance:
                gap = 1.0 - relevance
                outcome = "success" if rng.random() > gap else ("partial" if rng.random() < 0.5 else "failure")
                assign_counter += 1
                affectations.append(dict(
                    affectation_id=assign_counter, collaborateur_id=uid,
                    projet_id=item_id, formation_id="",
                    start_date=str(t0 + timedelta(days=day)), outcome=outcome,
                ))
                rows.append(dict(
                    interaction_id=len(rows) + 1, collaborateur_id=uid, item_type=itype,
                    item_id=item_id, event_type="assignment_" + outcome,
                    timestamp=ts, position=position, propensity=propensity,
                    reward=SIGNAL_WEIGHT.get("assignment_" + outcome, 0),
                    context={"regime": regime, "relevance": round(relevance, 3)},
                ))
                continue
            probs = w / w.sum()
            event = str(rng.choice(ev, p=probs))
            if event == "none":
                continue
            rows.append(dict(
                interaction_id=len(rows) + 1, collaborateur_id=uid, item_type=itype,
                item_id=item_id, event_type=event, timestamp=ts, position=position,
                propensity=propensity, reward=SIGNAL_WEIGHT.get(event, 0),
                context={"regime": regime, "relevance": round(relevance, 3)},
            ))
    inter = pd.DataFrame(rows)
    aff = pd.DataFrame(affectations)
    return inter, aff


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"] + 7)

    comps, links = build_taxonomy(cfg)
    projects = build_projects(cfg, comps, rng)
    formations = build_formations(cfg, comps, rng)
    users = build_collaborators(cfg, comps, rng)
    inter, aff = generate_interactions(cfg, comps, projects, formations, users, rng)

    dd = data_path(cfg, "")
    comps.to_pickle(dd / "competences.pkl")
    links.to_pickle(dd / "competence_links.pkl")
    projects.to_pickle(dd / "projects.pkl")
    formations.to_pickle(dd / "formations.pkl")
    users.to_pickle(dd / "collaborators.pkl")
    inter.to_pickle(dd / "interactions.pkl")
    aff.to_pickle(dd / "affectations.pkl")

    meta = dict(seed=cfg["seed"], n_competences=len(comps), n_projects=len(projects),
                n_formations=len(formations), n_collaborators=len(users),
                n_interactions=len(inter), n_affectations=len(aff),
                event_counts=inter.event_type.value_counts().to_dict())
    save_json(meta, data_path(cfg, "") / "generation_meta.json")
    print(f"[data] {meta}")


if __name__ == "__main__":
    main()
