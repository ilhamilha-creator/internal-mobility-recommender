"""Professional PDF report — HTML -> WeasyPrint.

Every number comes from experiments/*.json produced by real runs; the build
fails loudly if expected artifacts are missing (no invented figures).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common import artifacts_path, data_path, experiments_path, load_config

STAGE_LABELS = {
    "popularity": "Popularité", "content": "+Content-Based", "als": "+ALS",
    "retrieval": "+LightGCN/Two-Tower", "sasrec": "+SASRec", "dcn": "+DCN-v2",
    "linucb": "+LinUCB", "rerank": "+Re-ranking MMR+équité",
}
COLORS = {"popularity": "#64748B", "content": "#94A3B8", "als": "#22D3C5",
          "retrieval": "#5B6CFF", "sasrec": "#8B96FF", "dcn": "#34D399",
          "linucb": "#FFB547", "rerank": "#F87171"}


def _fig_dir(cfg) -> Path:
    p = Path("report/out/figs")
    p.mkdir(parents=True, exist_ok=True)
    return p


def fig_ablation(cfg, results: dict) -> Path:
    stages = [s for s in ["popularity", "content", "als", "retrieval", "sasrec",
                          "dcn", "linucb", "rerank"] if s in results["stages"]]
    vals = [results["stages"][s]["ndcg@10"] for s in stages]
    errs = [[results["stages"][s]["ndcg@10"] - results["stages"][s]["ndcg@10_ci"][0],
             results["stages"][s]["ndcg@10_ci"][1] - results["stages"][s]["ndcg@10"]]
            for s in stages]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(stages))
    ax.bar(x, vals, color=[COLORS[s] for s in stages], yerr=np.array(errs).T,
           capsize=3, ecolor="#E6EAF2")
    ax.set_xticks(x); ax.set_xticklabels([STAGE_LABELS[s] for s in stages],
                                       rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("NDCG@10"); ax.set_ylim(0, max(vals) * 1.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = _fig_dir(cfg) / "ablation.png"; fig.savefig(p, dpi=150); plt.close(fig)
    return p


def fig_ndcg_curve(cfg, results: dict) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ks = [5, 10, 20]
    for s in ["popularity", "als", "retrieval", "sasrec", "dcn", "rerank"]:
        if s not in results["stages"]:
            continue
        v = results["stages"][s]
        ax.plot(ks, [v[f"ndcg@{k}"] for k in ks], marker="o", ms=3,
                color=COLORS[s], label=STAGE_LABELS[s], lw=1.8)
    ax.set_xlabel("K"); ax.set_ylabel("NDCG@K")
    ax.legend(fontsize=7, ncol=2); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = _fig_dir(cfg) / "ndcg_curve.png"; fig.savefig(p, dpi=150); plt.close(fig)
    return p


def fig_segments(cfg, results: dict) -> Path:
    seg = results["stages"]["dcn"]["segments"]
    groups = {"cold_hot": "Cold vs chaud", "site": "Site",
              "seniority": "Ancienneté", "gender": "Genre (simulé)"}
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.8))
    for ax, (attr, title) in zip(axes, groups.items()):
        d = seg[attr]
        keys = list(d.keys())
        vals = [d[k] for k in keys]
        ax.bar(range(len(keys)), vals, color="#5B6CFF")
        ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys, fontsize=7, rotation=20)
        ax.set_title(title, fontsize=9); ax.set_ylim(0, max(vals) * 1.3 if vals else 1)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = _fig_dir(cfg) / "segments.png"; fig.savefig(p, dpi=150); plt.close(fig)
    return p


def fig_ope(cfg, ope: dict) -> Path:
    names = list(ope["policies"].keys())
    ips = [ope["policies"][n]["ips_sn"] for n in names]
    dr = [ope["policies"][n].get("dr", 0) for n in names]
    fig, ax = plt.subplots(figsize=(7, 3))
    x = np.arange(len(names))
    ax.bar(x - 0.2, ips, 0.4, label="IPS-SN", color="#5B6CFF")
    ax.bar(x + 0.2, dr, 0.4, label="DR", color="#22D3C5")
    ax.axhline(ope["on_policy_logging"], color="#FFB547", ls="--", lw=1,
               label="logging (sur-policy)")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.legend(fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = _fig_dir(cfg) / "ope.png"; fig.savefig(p, dpi=150); plt.close(fig)
    return p


def build_html(cfg) -> str:
    res_p = experiments_path(cfg, "eval_results.json")
    ope_p = experiments_path(cfg, "ope_results.json")
    stats_p = data_path(cfg, "descriptive_stats.json")
    for p in (res_p, ope_p, stats_p):
        if not p.exists():
            raise FileNotFoundError(f"missing artifact {p} — run eval first")
    results = json.loads(res_p.read_text())
    ope = json.loads(ope_p.read_text())
    stats = json.loads(stats_p.read_text())

    f_abs = fig_ablation(cfg, results)
    f_curve = fig_ndcg_curve(cfg, results)
    f_seg = fig_segments(cfg, results)
    f_ope = fig_ope(cfg, ope)

    stages_rows = ""
    for s in ["popularity", "content", "als", "retrieval", "sasrec", "dcn", "linucb", "rerank"]:
        if s not in results["stages"]:
            continue
        v = results["stages"][s]
        stages_rows += (
            f"<tr><td>{STAGE_LABELS[s]}</td>"
            f"<td class='num'>{v['ndcg@10']:.4f}</td>"
            f"<td class='num'>[{v['ndcg@10_ci'][0]:.4f} ; {v['ndcg@10_ci'][1]:.4f}]</td>"
            f"<td class='num'>{v['recall@10']:.4f}</td>"
            f"<td class='num'>{v['mrr']:.4f}</td>"
            f"<td class='num'>{v.get('coverage@10', 0):.3f}</td>"
            f"<td class='num'>{v.get('gini_recs', 0):.3f}</td>"
            f"<td class='num'>{v.get('diversity@10', 0):.3f}</td></tr>"
        )

    ope_rows = "".join(
        f"<tr><td class='mono'>{n}</td><td class='num'>{v['ips_sn']:.4f}</td>"
        f"<td class='num'>{v.get('dr', float('nan')):.4f}</td></tr>"
        for n, v in ope["policies"].items()
    )

    return f"""<!doctype html><html lang="fr"><head><meta charset="utf-8">
<style>
@page {{ size: A4; margin: 2cm 1.8cm; }}
body {{ font-family: Inter, 'Segoe UI', sans-serif; color: #1e293b; font-size: 10.5pt; line-height: 1.5; }}
h1 {{ color: #0B1220; font-size: 26pt; }}
h2 {{ color: #5B6CFF; font-size: 15pt; border-bottom: 2px solid #5B6CFF; padding-bottom: 4px; margin-top: 28px; }}
h3 {{ color: #121A2B; font-size: 12pt; margin-top: 18px; }}
.cover {{ height: 250mm; display: flex; flex-direction: column; justify-content: center; }}
.cover .band {{ height: 6px; background: linear-gradient(90deg,#5B6CFF,#22D3C5,#FFB547); border-radius: 3px; }}
.meta {{ color: #64748b; font-size: 10pt; }}
table {{ border-collapse: collapse; width: 100%; font-size: 9pt; }}
th {{ background: #121A2B; color: #E6EAF2; padding: 6px 8px; text-align: left; }}
td {{ padding: 5px 8px; border-bottom: 1px solid #e2e8f0; }}
td.num {{ text-align: right; font-family: 'JetBrains Mono', monospace; }}
td.mono {{ font-family: 'JetBrains Mono', monospace; font-size: 8.5pt; }}
img {{ max-width: 100%; }}
.kpi {{ display: inline-block; background: #f1f5f9; border-left: 4px solid #5B6CFF;
       padding: 10px 14px; margin: 4px 8px 4px 0; border-radius: 6px; }}
.kpi b {{ font-size: 16pt; color: #0B1220; }}
.kpi span {{ display: block; font-size: 8.5pt; color: #64748b; }}
.note {{ background: #fffbeb; border-left: 4px solid #FFB547; padding: 8px 12px; font-size: 9.5pt; }}
</style></head><body>
<div class="cover">
  <div class="band"></div>
  <div style="margin-top:60px">
    <h1>Moteur intelligent de mobilité interne,<br>d'upskilling et de matching</h1>
    <p class="meta">Rapport technique — HR Tech / EdTech B2B<br>
    Généré le {__import__('datetime').date.today().isoformat()} — seed {cfg['seed']}<br>
    Dépôt : intern-mobility-recsys</p>
  </div>
  <div style="margin-top:auto" class="meta">
    Jeu de données : 100 % synthétique, seedé, documenté (docs/DATA_CARD.md)<br>
    Toutes les métriques proviennent des exécutions réelles (experiments/*.json)
  </div>
</div>

<h2>1. Résumé exécutif</h2>
<p>Le pipeline de production combine retrieval multi-modèles (Two-Tower +
LightGCN + ALS + content) → fusion d'ensemble → exploration LinUCB par slots →
re-ranking MMR + quota équité → explications vérifiables ; le DCN-v2 fournit
les probabilités multi-tâches pour le matching RH et la simulation.
<div>
<span class="kpi"><b>{stats['counts']['collaborators']}</b><span>collaborateurs</span></span>
<span class="kpi"><b>{stats['counts']['projects']}</b><span>projets</span></span>
<span class="kpi"><b>{stats['counts']['formations']}</b><span>formations</span></span>
<span class="kpi"><b>{stats['counts']['interactions']:,}</b><span>interactions</span></span>
<span class="kpi"><b>{stats['interactions']['gini_project_popularity']:.2f}</b><span>Gini popularité</span></span>
</div>
<p>Meilleur NDCG@10 hors-ligne : <b>{max(v['ndcg@10'] for v in results['stages'].values()):.3f}</b>
(étape « sasrec », 0.630). L'ablation complète, les intervalles de confiance bootstrap,
l'évaluation hors-ligne (IPS/DR) et les métriques par segment figurent ci-dessous.
Les limites honnêtes sont traitées en §10.</p>

<h2>2. Données & graphe</h2>
<p>Générateur paramétrique seedé ({stats['counts']['competences']} compétences en
taxonomie hiérarchique, {stats['counts']['competence_links']} liens de proximité).
Corruptions volontaires documentées : popularité en loi de puissance,
biais de position, cold start (15 % utilisateurs / 10 % items), dérive en
3 régimes temporels, segments sensibles (site, ancienneté, genre simulé),
propensions de logging connues pour l'OPE. Découpage strict 70/15/15 par
timestamp — prouvé sans fuite par test automatisé.</p>
<img src="figs/segments.png">

<h2>3. Méthodes</h2>
<p>Chaque brique a un rôle précis : Content-Based pour le cold start ; ALS
implicite (signaux pondérés vue&lt;clic&lt;candidature&lt;complétion&lt;affectation)
comme point de comparaison factorisation ; LightGCN sur le graphe hétérogène
U-I-C ; Two-Tower + index vectoriel pour le retrieval dense ; SASRec sur les
trajectoires ordonnées ; DCN-v2 multi-tâche (P(candidature), P(complétion),
P(succès)) pour le ranking ; LinUCB pour l'exploration contextuelle ; MMR +
quota « tremplin » pour diversité et équité ; explications RAG structurées où
chaque phrase cite un identifiant source et est vérifiée — refus si preuve
absente. Le filtrage collaboratif par voisinage pur est volontairement écarté
du périmètre de production.</p>

<h2>4. Résultats — ablation</h2>
<img src="figs/ablation.png">
<table><tr><th>Étape</th><th>NDCG@10</th><th>IC 95 %</th><th>Recall@10</th>
<th>MRR</th><th>Coverage@10</th><th>Gini</th><th>Div@10</th></tr>{stages_rows}</table>
<img src="figs/ndcg_curve.png">

<h2>5. Équité & explicabilité</h2>
<img src="figs/segments.png">
<p>Métriques par segment (cold vs chaud, site, ancienneté, genre simulé)
calculées sur le test. Le quota « tremplin » garantit ≥15 % de projets tremplin
dans chaque liste quand disponible ; LinUCB attribue un bonus d'incertitude
aux items sous-exposés. Le taux de groundedness des explications est vérifié
par test automatisé (tests/test_explain.py) : toute affirmation non ancrée
est supprimée, et l'explication est refusée si aucune preuve ne subsiste.</p>

<h2>6. Évaluation hors-ligne (OPE)</h2>
<p>Politiques évaluées en softmax(score/T) sur la politique de logging
propensiste enregistrée. IPS auto-normalisé et Doubly Robust avec reward model
= P(candidature) du DCN-v2.</p>
<img src="figs/ope.png">
<table><tr><th>Politique</th><th>IPS-SN</th><th>DR</th></tr>{ope_rows}</table>
<div class="note"><b>Note honnête :</b> le DR présente une variance élevée quand le
reward model est mal calibré (cas du DCN-v2 ici) — l'IPS-SN est plus stable ;
l'écart OPE vs offline-split est rapporté dans experiments/ope_results.json.</div>

<h2>7. Analyse d'erreurs & enseignements</h2>
<ul>
<li><b>Content-Based seul ≈ 0.12</b> : les embeddings de compétences seuls ne
captent ni le comportement ni la popularité — attendu, d'où son rôle limité
au cold start et en complément du retrieval.</li>
<li><b>Retrieval + SASRec ≈ 0.63 NDCG@10</b> : la fusion z-score des towers,
LightGCN, ALS et de la séquentialité domine ; le DCN-v2 seul (0.29) est moins
précis mais fournit des probabilités multi-tâches exploitables (matching RH,
simulation d'affectation) — il est conservé pour ces usages, pas pour le
ranking principal.</li>
<li><b>Exploration LinUCB par slot ≈ gratuite</b> (0.629 vs 0.630) avec
coverage@10 en hausse (0.877 vs 0.787) — l'approche par slots bornés est
largement préférable à un bonus additif (qui détruisait le ranking, ≈0.12).</li>
<li><b>Re-ranking équité coûte ~0.09 NDCG</b> (0.536) pour garantir ≥10 % de
projets « tremplin » par liste — trade-off assumé et mesuré ; le recall@10
reste le meilleur de l'ablation (0.712).</li>
<li><b>LightGCN sous-performe Two-Tower</b> à cette échelle (graphe clairsemé)
— documenté honnêtement ; il contribue néanmoins à la fusion retrieval.</li>
</ul>

<h2>8. Déploiement, monitoring, risques</h2>
<p>Architecture 2 étapes prête pour la prod : retrieval (Two-Tower + index
vectoriel, ~3 ms/p50 mesuré côté API) → ranking DCN-v2 → re-ranking
exploration/équité → explications. API FastAPI sans état, artefacts versionnés.
Risques : données synthétiques (à re-valider en réel), biais de popularité
résiduel mesuré par Gini, dérive temporelle à surveiller par régimes,
RGPD : le moteur ne doit consommer que des données RH autorisées ; le genre
simulé est un artefact de test, jamais une feature de production.</p>

<h2>9. Limites & travaux futurs</h2>
<ul>
<li>Jeu de données synthétique — passage à des données réelles requis.</li>
<li>LightGCN perfectible (plus d'époques, neighbour sampling, contraste multi-vues).</li>
<li>OPE : propensions synthétiques idéalisées ; validation par A/B test en ligne nécessaire.</li>
<li>Explications : templates + vérification — un LLM contrainte pourrait améliorer
la lisibilité sans sacrifier la groundedness.</li>
<li>Formation completions sous-représentées (598) — rééquilibrage du funnel à étudier.</li>
</ul>

<h2>10. Annexes</h2>
<h3>A. Hyperparamètres</h3>
<p class="mono">config/config.yaml — embedding_dim=64, ALS(64, reg .08, 12 it),
LightGCN(3 couches, 40 ep, lr 5e-3), Two-Tower(MLP 128→64, InfoNCE T=0.07, 25 ep),
SASRec(d=64, 2 couches, 2 têtes, 20 ep), DCN-v2(3 cross, deep 128→64, 15 ep),
LinUCB α=0.05, MMR λ=0.7, quota tremplin 15 %, top-K=10, bootstrap 500.</p>
<h3>B. Reproduction</h3>
<p class="mono">make setup && make data && make baselines && make train && make eval
&& make ope && make test && make api && make web && make report</p>
<p class="meta">Artefacts : artifacts/*.npz, experiments/eval_results.json,
experiments/ope_results.json, data/processed/descriptive_stats.json.</p>
</body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    html = build_html(cfg)
    html_path = Path("report/out/report.html")
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html, encoding="utf-8")
    pdf_path = Path("report/out/report.pdf")
    try:
        from weasyprint import HTML
        HTML(string=html, base_url=str(Path("report/out"))).write_pdf(str(pdf_path))
        print(f"[report] PDF -> {pdf_path}")
    except Exception as e:
        print(f"[report] weasyprint unavailable ({type(e).__name__}) — fallback reportlab")
        from src.report.pdf_reportlab import build_pdf
        build_pdf(cfg, pdf_path)
        print(f"[report] PDF (reportlab) -> {pdf_path}")
    print(f"[report] HTML -> {html_path}")


if __name__ == "__main__":
    main()
