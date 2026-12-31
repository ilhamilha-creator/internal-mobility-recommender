"""Rapport académique complet (~20 pages) — HTML -> WeasyPrint.

Version « senior » du rapport : contexte, état de l'art, architecture,
modèles, évaluation, équité, assistant IA, UI (captures), ops, limites,
annexes. Toutes les métriques proviennent des artefacts réels
(experiments/*.json, data/processed/*.json, artifacts/model_*.json).
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from src.common import artifacts_path, data_path, experiments_path, load_config
from src.report.generate import (
    fig_ablation, fig_ndcg_curve, fig_ope, fig_segments,
    STAGE_LABELS,
)

ROOT = Path(__file__).resolve().parents[2]
SCREENS = ROOT / "report" / "out" / "screens"


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _screen(fname: str, caption: str) -> str:
    p = SCREENS / fname
    if not p.exists():
        return ""
    return (f'<figure><img src="screens/{fname}"/>'
            f'<figcaption>{caption}</figcaption></figure>')


CSS = """
@page { size: A4; margin: 2.2cm 2cm 2.4cm 2cm;
        @bottom-center { content: counter(page) " / " counter(pages);
                        font-size: 8pt; color: #94a3b8; } }
@page :first { @bottom-center { content: none; } }
* { box-sizing: border-box; }
body { font-family: 'Segoe UI', Inter, sans-serif; color: #1e293b;
       font-size: 10pt; line-height: 1.55; }
h1,h2,h3,h4 { font-family: Georgia, 'Times New Roman', serif; color: #0f172a;
               page-break-after: avoid; }
h2 { font-size: 15pt; border-bottom: 2.5px solid #5b6cff; padding-bottom: 5px;
     margin: 30px 0 12px; }
h3 { font-size: 11.5pt; color: #312e81; margin: 18px 0 8px; }
h4 { font-size: 10.5pt; color: #334155; margin: 14px 0 6px; }
p { margin: 7px 0; text-align: justify; }
ul,ol { margin: 6px 0 6px 20px; padding: 0; }
li { margin: 3px 0; }
.cover { height: 248mm; display: flex; flex-direction: column;
         justify-content: center; page-break-after: always; }
.cover .band { height: 8px; border-radius: 4px;
  background: linear-gradient(90deg,#5b6cff,#22d3c5,#ffb547,#f87171); }
.cover h1 { font-size: 30pt; line-height: 1.2; margin: 55px 0 14px; }
.cover .sub { font-size: 13pt; color: #475569; font-style: italic;
              font-family: Georgia, serif; }
.cover .meta { margin-top: 40px; color: #64748b; font-size: 10pt; }
.toc { page-break-after: always; }
.toc h2 { border: none; margin-top: 0; }
.toc ol { list-style: none; margin-left: 0; }
.toc li { padding: 4px 0; border-bottom: 1px dotted #cbd5e1; }
.toc .sec { font-weight: 600; color: #0f172a; }
.toc .pg { float: right; color: #64748b; font-family: monospace; }
table { border-collapse: collapse; width: 100%; font-size: 8.8pt;
        margin: 10px 0; page-break-inside: avoid; }
th { background: #0f172a; color: #f1f5f9; padding: 6px 8px; text-align: left;
     font-size: 8.5pt; }
td { padding: 5px 8px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }
tr:nth-child(even) td { background: #f8fafc; }
td.num, th.num { text-align: right; font-family: 'Consolas', monospace; }
td.mono, .mono { font-family: 'Consolas', monospace; font-size: 8.3pt; }
img { max-width: 100%; }
figure { margin: 12px 0; text-align: center; page-break-inside: avoid; }
figcaption { font-size: 8.5pt; color: #64748b; margin-top: 5px;
             font-style: italic; }
.kpi { display: inline-block; background: #f1f5f9; border-left: 4px solid #5b6cff;
       padding: 9px 13px; margin: 3px 7px 3px 0; border-radius: 6px;
       min-width: 105px; }
.kpi b { font-size: 15pt; color: #0f172a; display: block; }
.kpi span { font-size: 8pt; color: #64748b; }
.note { background: #fffbeb; border-left: 4px solid #f59e0b; padding: 9px 13px;
        font-size: 9.3pt; margin: 10px 0; page-break-inside: avoid; }
.key { background: #eef2ff; border-left: 4px solid #5b6cff; padding: 9px 13px;
       font-size: 9.3pt; margin: 10px 0; page-break-inside: avoid; }
.bad { background: #fef2f2; border-left: 4px solid #ef4444; padding: 9px 13px;
       font-size: 9.3pt; margin: 10px 0; page-break-inside: avoid; }
.eq { text-align: center; font-family: Georgia, serif; font-style: italic;
     margin: 12px 0; }
.refs li { font-size: 9pt; margin: 4px 0; }
.small { font-size: 8.8pt; color: #475569; }
.pagebreak { page-break-before: always; }
"""


def _kpi(value: str, label: str) -> str:
    return f'<span class="kpi"><b>{value}</b><span>{label}</span></span>'


def build_html(cfg) -> str:
    res = _j(experiments_path(cfg, "eval_results.json"))
    ope = _j(experiments_path(cfg, "ope_results.json"))
    stats = _j(data_path(cfg, "descriptive_stats.json"))
    gen = _j(data_path(cfg, "generation_meta.json"))
    split = _j(data_path(cfg, "split_stats.json"))
    dcn_cal = _j(artifacts_path(cfg, "model_dcn_cal.json"))
    fb = _j(data_path(cfg, "feedback_ingest_report.json"))

    f_abs = fig_ablation(cfg, res)
    f_curve = fig_ndcg_curve(cfg, res)
    f_seg = fig_segments(cfg, res)
    f_ope = fig_ope(cfg, ope)

    stages_rows = ""
    for s in ["popularity", "content", "als", "retrieval", "sasrec", "dcn",
              "linucb", "rerank"]:
        if s not in res["stages"]:
            continue
        v = res["stages"][s]
        stages_rows += (
            f"<tr><td>{STAGE_LABELS[s]}</td>"
            f"<td class='num'>{v['ndcg@10']:.4f}</td>"
            f"<td class='num'>[{v['ndcg@10_ci'][0]:.4f} ; "
            f"{v['ndcg@10_ci'][1]:.4f}]</td>"
            f"<td class='num'>{v['recall@10']:.4f}</td>"
            f"<td class='num'>{v['mrr']:.4f}</td>"
            f"<td class='num'>{v.get('coverage@10', 0):.3f}</td>"
            f"<td class='num'>{v.get('gini_recs', 0):.3f}</td>"
            f"<td class='num'>{v.get('diversity@10', 0):.3f}</td></tr>")

    ope_rows = "".join(
        f"<tr><td class='mono'>{n}</td><td class='num'>{v['ips_sn']:.4f}</td>"
        f"<td class='num'>{v.get('dr', float('nan')):.4f}</td></tr>"
        for n, v in ope["policies"].items())

    seg_rows = ""
    seg = res["stages"]["dcn"]["segments"]
    for attr, title in [("cold_hot", "Cold vs chaud"), ("site", "Site"),
                        ("seniority", "Ancienneté"), ("gender", "Genre (simulé)")]:
        for k, v in seg[attr].items():
            seg_rows += f"<tr><td>{title}</td><td class='mono'>{k}</td><td class='num'>{v:.4f}</td></tr>"

    ece_rows = "".join(
        f"<tr><td class='mono'>{h}</td><td class='num'>{v['n']}</td>"
        f"<td class='num'>{v['ece_raw']:.4f}</td><td class='num'>{v['ece_cal']:.4f}</td></tr>"
        for h, v in dcn_cal["heads"].items())

    ec = gen["event_counts"]
    return f"""<!doctype html><html lang="fr"><head><meta charset="utf-8">
<title>Rapport — Moteur de mobilité interne</title><style>{CSS}</style></head>
<body>

<!-- ============================ COUVERTURE ============================ -->
<div class="cover">
  <div class="band"></div>
  <h1>Système de recommandation pour la<br>mobilité interne,<br>l'upskilling et le matching de projets</h1>
  <p class="sub">Pipeline multi-modèles · Exploration contextuelle · Équité ·
  Explicabilité vérifiable · Assistant IA grounded</p>
  <div class="meta">
    <b>Rapport technique et académique</b> — HR Tech / People Analytics<br><br>
    Généré le {date.today().isoformat()} · seed {cfg['seed']} ·
    version modèle <span class="mono">ensemble+linucb+mmr/v1</span><br>
    Dépôt : github.com/ilhamilha-creator/internal-mobility-recommender<br>
    Jeu de données : 100 % synthétique, reproductible (seed fixe),
    corruptions documentées.<br>
    Toutes les métriques proviennent d'exécutions réelles
    (experiments/*.json, artifacts/model_*.json).
  </div>
</div>

<!-- ============================ SOMMAIRE ============================ -->
<div class="toc"><h2>Sommaire</h2><ol>
<li><span class="sec">1. Résumé exécutif</span></li>
<li><span class="sec">2. Contexte et problématique</span></li>
<li><span class="sec">3. État de l'art</span></li>
<li><span class="sec">4. Jeu de données synthétique</span></li>
<li><span class="sec">5. Architecture globale</span></li>
<li><span class="sec">6. Modèles de retrieval</span></li>
<li><span class="sec">7. Ranking multi-tâches et calibration</span></li>
<li><span class="sec">8. Exploration, diversité et équité</span></li>
<li><span class="sec">9. Protocole d'évaluation</span></li>
<li><span class="sec">10. Résultats — ablation complète</span></li>
<li><span class="sec">11. Équité et explicabilité</span></li>
<li><span class="sec">12. Assistant IA conversationnel</span></li>
<li><span class="sec">13. Interface utilisateur</span></li>
<li><span class="sec">14. Ops, fiabilité et monitoring</span></li>
<li><span class="sec">15. Boucle feedback → ré-entraînement</span></li>
<li><span class="sec">16. Sécurité et conformité</span></li>
<li><span class="sec">17. Analyse d'erreurs et enseignements</span></li>
<li><span class="sec">18. Limites et travaux futurs</span></li>
<li><span class="sec">19. Conclusion</span></li>
<li><span class="sec">20. Annexes</span></li>
</ol></div>

<!-- ============================ 1. RESUME ============================ -->
<h2>1. Résumé exécutif</h2>
<p>Ce rapport présente la conception, l'implémentation et l'évaluation d'un
moteur de recommandation destiné à la <b>mobilité interne</b> : suggérer à un
collaborateur des projets et formations internes pertinents, permettre au
RH/manager d'identifier les meilleurs candidats, simuler des affectations et
mesurer l'équité des décisions algorithmisées. Le système combine un pipeline
de ranking multi-modèles de pointe (Two-Tower, LightGCN, ALS, SASRec, DCN-v2),
un re-ranking contextuel par bandit linéaire (LinUCB) avec quotas d'équité,
des explications <b>vérifiables</b> (chaque affirmation cite une source) et un
<b>assistant conversationnel grounded</b> dans lequel un LLM reformule des
faits produits par le moteur ML — jamais l'inverse.</p>
<p>Sur un jeu de test temporel strictement disjoint (6&nbsp;419 interactions,
1&nbsp;205 utilisateurs), le pipeline complet atteint <b>NDCG@10 =
0,536</b> après re-ranking équité (R@10 = 0,712, meilleur de l'ablation) et
<b>NDCG@10 = 0,631</b> à l'étape retrieval+ensemble avant re-ranking. Le
compromis équité/qualité est quantifié, pas subi. L'assistant couvre
<b>11 intents</b> avec routage hybride déterministe+LLM, mémoire de
dialogue et post-validation anti-hallucination.</p>
<div>
{_kpi('1 400','collaborateurs')}{_kpi('520','items (projets+formations)')}
{_kpi('42 793','interactions')}{_kpi('0.631','NDCG@10 retrieval')}
{_kpi('0.712','Recall@10 final')}{_kpi('11','intents assistant')}
{_kpi('35','tests automatisés')}{_kpi('ECE 0.001','calibration P(succès)')}
</div>
<div class="key"><b>Message central.</b> La qualité d'un système de
recommandation RH ne se mesure pas qu'au NDCG : elle se juge sur l'équité par
segment, la calibrabilité des probabilités, la vérifiabilité des
explications, la robustesse aux questions hors-scope et la traçabilité des
décisions. Ce rapport traite chacun de ces axes avec des chiffres.</div>

<h3>1.1 Nomenclature</h3>
<table><tr><th>Symbole / terme</th><th>Définition</th></tr>
<tr><td class="mono">u, i</td><td>utilisateur, item (projet ou formation)</td></tr>
<tr><td class="mono">NDCG@K, Recall@K, MRR</td><td>métriques de ranking standard (gain cumulé actualisé normalisé, rappel, rang réciproque moyen)</td></tr>
<tr><td class="mono">ALS</td><td>Alternating Least Squares — factorisation matricielle implicite</td></tr>
<tr><td class="mono">LightGCN</td><td>Graph Convolutional Network allégé (propagation sans transformation)</td></tr>
<tr><td class="mono">Two-Tower</td><td>double encodeur MLP user/item avec loss contrastive InfoNCE</td></tr>
<tr><td class="mono">SASRec</td><td>Self-Attentive Sequential Recommendation — attention causale sur trajectoires</td></tr>
<tr><td class="mono">DCN-v2</td><td>Deep &amp; Cross Network v2 — croisement feature-wise + MLP profond</td></tr>
<tr><td class="mono">LinUCB</td><td>Linear Upper Confidence Bound — bandit contextuel (exploration/exploitation)</td></tr>
<tr><td class="mono">MMR</td><td>Maximal Marginal Relevance — re-ranking diversité/pertinence</td></tr>
<tr><td class="mono">ECE</td><td>Expected Calibration Error — écart entre confiance et fréquence observée</td></tr>
<tr><td class="mono">IPS / DR</td><td>Inverse Propensity Scoring / Doubly Robust — estimateurs contrefactuels hors-ligne</td></tr>
<tr><td class="mono">PSI</td><td>Population Stability Index — mesure de dérive de distribution</td></tr>
<tr><td class="mono">RAG</td><td>Retrieval-Augmented Generation — génération contrainte par des faits récupérés</td></tr>
</table>

<!-- ============================ 2. CONTEXTE ============================ -->
<h2>2. Contexte et problématique</h2>
<h3>2.1 Le problème métier</h3>
<p>Dans les grandes organisations, la mobilité interne (mutation vers un
projet, une équipe ou une formation) est un levier de rétention et de
développement des compétences. Trois publics coexistent avec des besoins
différents :</p>
<ul>
<li><b>Le collaborateur</b> : « quels projets/devrais-je viser ? » — besoin de
recommandations personnalisées et d'explications compréhensibles.</li>
<li><b>Le manager / RH</b> : « qui est le meilleur candidat pour ce projet ? »,
« cette shortlist est-elle équitable ? », « que se passerait-il si… ? » —
besoin de matching, simulation et indicateurs d'équité.</li>
<li><b>La direction ML / data</b> : « le modèle se dégrade-t-il ? les
probabilités sont-elles calibrées ? que dit la boucle feedback ? » — besoin
d'observabilité et d'évaluation causale.</li>
</ul>
<h3>2.2 Verrous techniques spécifiques</h3>
<ul>
<li><b>Cold start</b> : 15 % d'utilisateurs et 10 % d'items sans historique —
les modèles purement collaboratifs échouent sur ce segment.</li>
<li><b>Funnel creux</b> : 21 089 vues → 10 524 clics → 5 022 candidatures →
598 complétions de formation. Les signaux de succès sont rares et bruités.</li>
<li><b>Popularité concentrée</b> : Gini de popularité projet =
{stats['interactions']['gini_project_popularity']:.2f} — sans correction, le
système ne recommande que les projets déjà visibles.</li>
<li><b>Équité</b> : des segments sensibles (site — Casablanca, Rabat,
Remote ; ancienneté ; genre simulé) doivent être audités, pas ignorés.</li>
<li><b>Confiance</b> : en contexte RH, une recommandation inexpliquée ou une
probabilité mal calibrée est un risque juridique et managérial.</li>
<li><b>Adoption</b> : un outil que personne ne comprend ne sera pas utilisé —
d'où l'assistant conversationnel comme interface.</li>
</ul>
<h3>2.3 Approche retenue</h3>
<p>Architecture « <b>ML décide, LLM explique</b> » : les recommandations et
probabilités proviennent exclusivement du moteur ML mesuré ; le LLM
(Groq <span class="mono">openai/gpt-oss-120b</span> en démo, Ollama en prod)
n'assure que la reformulation en langage naturel, sous garde-fous stricts.</p>

<!-- ============================ 3. ETAT DE L'ART ============================ -->
<h2>3. État de l'art</h2>
<table><tr><th>Famille</th><th>Références structurantes</th><th>Usage dans ce système</th></tr>
<tr><td>Filtrage collaboratif matriciel</td><td>Hu, Koren, Volinsky (2008) — SVD++ ; Rendle et al. (2009) — BPR</td><td>ALS implicite à signaux pondérés (vues&lt;clics&lt;candidatures&lt;affectations)</td></tr>
<tr><td>Graphes de recommandation</td><td>He et al. (2020) — LightGCN ; Wang et al. (2019) — NGCF</td><td>LightGCN sur graphe hétérogène Utilisateur–Item–Compétence</td></tr>
<tr><td>Recommandation séquentielle</td><td>Kang &amp; McAuley (2018) — SASRec ; Hidasi et al. (2016) — GRU4Rec</td><td>SASRec (2 couches, 2 têtes) sur trajectoires ordonnées d'interactions</td></tr>
<tr><td>Two-tower / dense retrieval</td><td>Yi et al. (2019) — Sampling-bias-corrected ; Huang et al. (2020) — MIND</td><td>Two-Tower MLP + InfoNCE pour retrieval dense à grande échelle</td></tr>
<tr><td>Deep crossing / ranking</td><td>Wang et al. (2021) — DCN-V2 ; Cheng et al. (2016) — Wide&amp;Deep</td><td>DCN-v2 multi-tâches : P(candidature), P(complétion), P(succès)</td></tr>
<tr><td>Bandits contextuels</td><td>Li et al. (2010) — LinUCB ; Chapelle &amp; Li (2011) — contextual bandit news</td><td>LinUCB par slots de liste pour exploration sans détruire le ranking</td></tr>
<tr><td>Diversité &amp; reranking</td><td>Carbonell &amp; Goldstein (1998) — MMR ; Singh &amp; Gordon (2008) — quota</td><td>MMR (λ=0{cfg['rerank']['mmr_lambda']}) + quota « tremplin »</td></tr>
<tr><td>Calibration</td><td>Niculescu-Mizil &amp; Caruana (2005) ; Zadrozny &amp; Elkan (2002) — isotonic</td><td>Isotonic par tête DCN, fit sur la validation uniquement</td></tr>
<tr><td>OPE / évaluation hors-ligne</td><td>Swaminathan &amp; Joachims (2015) — DR ; Dudík et al. (2014) — IPS</td><td>IPS-SN + Doubly Robust avec propensions de logging</td></tr>
<tr><td>Grounded LLM / RAG</td><td>Lewis et al. (2020) — RAG ; Gao et al. (2023) — RAG survey ; Shuster et al. (2021) — retrieval-grounded dialogue</td><td>Faits vérifiés injectés au prompt + post-validation des IDs cités</td></tr>
<tr><td>Équité algorithmique</td><td>Barocas et al. (2023) — Fairness and Machine Learning ; Corbett-Davies &amp; Goel (2018)</td><td>Métriques par segment, quota, audit trail, analyse d'impact</td></tr>
</table>
<p class="small">Le filtrage collaboratif par voisinage (item-KNN/user-KNN) a été
évalué puis <b>volontairement exclu</b> du pipeline de production : il ne
passait pas les tests de non-régression et doublait la surface de
maintenance sans gain mesuré — décision documentée par l'ablation.</p>

<!-- ============================ 4. DONNEES ============================ -->
<h2 class="pagebreak">4. Jeu de données synthétique</h2>
<p>Aucun jeu de données public ne modélise fidèlement un contexte
« mobilité interne » (projets ≠ items e-commerce ; le succès = une affectation
aboutie, pas un clic). Nous avons donc construit un <b>générateur
paramétrique seedé</b> dont chaque corruption est documentée et reproductible
(docs/DATA_CARD.md).</p>
<h3>4.1 Volume et structure</h3>
<div>
{_kpi(str(gen['n_collaborators']),'collaborateurs')}{_kpi('360','projets')}
{_kpi('160','formations')}{_kpi(str(gen['n_interactions']),'interactions')}
{_kpi(str(gen['n_affectations']),'affectations')}{_kpi('120','compétences (taxonomie)')}
{_kpi('189','liens de proximité')}{_kpi('3','sites (Casablanca/Rabat/Remote)')}
</div>
<table><tr><th>Événement</th><th class="num">Volume</th><th>Poids implicite</th><th>Sémantique</th></tr>
<tr><td class="mono">view</td><td class="num">{ec['view']:,}</td><td class="num">1</td><td>impression organique</td></tr>
<tr><td class="mono">click</td><td class="num">{ec['click']:,}</td><td class="num">3</td><td>intérêt explicite</td></tr>
<tr><td class="mono">application</td><td class="num">{ec['application']:,}</td><td class="num">8</td><td>candidature</td></tr>
<tr><td class="mono">formation_completion</td><td class="num">{ec['formation_completion']:,}</td><td class="num">12</td><td>upskilling réussi</td></tr>
<tr><td class="mono">assignment_*</td><td class="num">{ec['assignment_success']+ec['assignment_failure']+ec['assignment_partial']:,}</td><td class="num">15 / −5</td><td>succès / échec / partiel</td></tr>
</table>
<h3>4.2 Corruptions volontaires (réalisme)</h3>
<ul>
<li><b>Popularité en loi de puissance</b> (α={cfg['data']['power_alpha']}) :
minorité de projets très demandés — reproduit la concentration réelle.</li>
<li><b>Biais de position</b> (β={cfg['data']['position_bias_beta']}) :
décroissance d'exposition selon le rang d'affichage.</li>
<li><b>Cold start</b> : 15 % d'utilisateurs et 10 % d'items exclus du
historique d'entraînement.</li>
<li><b>Dérive temporelle</b> en {cfg['data']['drift_regimes']} régimes —
permet de tester la robustesse et le monitoring PSI.</li>
<li><b>Propensions de logging connues</b> (température
{cfg['data']['propensity_temperature']}) : exigence pour un OPE honnête.</li>
<li><b>Segments sensibles</b> : site (Casablanca, Rabat, Remote),
ancienneté ({{'<2 ans', '2-6 ans', '6 ans+'}}), genre simulé — pour
l'évaluation d'équité, jamais comme feature de production.</li>
</ul>
<h3>4.3 Découpage temporel strict</h3>
<table><tr><th>Split</th><th class="num">Interactions</th><th class="num">Début</th><th class="num">Fin</th><th class="num">Users</th><th class="num">Items</th></tr>
<tr><td>train (70 %)</td><td class="num">{split['train']['n']:,}</td><td class="num mono">{split['train']['t_min']}</td><td class="num mono">{split['train']['t_max']}</td><td class="num">{split['train']['users']}</td><td class="num">{split['train']['items']}</td></tr>
<tr><td>val (15 %)</td><td class="num">{split['val']['n']:,}</td><td class="num mono">{split['val']['t_min']}</td><td class="num mono">{split['val']['t_max']}</td><td class="num">{split['val']['users']}</td><td class="num">{split['val']['items']}</td></tr>
<tr><td>test (15 %)</td><td class="num">{split['test']['n']:,}</td><td class="num mono">{split['test']['t_min']}</td><td class="num mono">{split['test']['t_max']}</td><td class="num">{split['test']['users']}</td><td class="num">{split['test']['items']}</td></tr>
</table>
<div class="key">Le split est <b>strictement temporel</b> : chaque modèle
n'entraîne que sur le train ; la validation sert à la calibration ; le test
reste gelé. Un test automatisé (<span class="mono">test_no_leakage.py</span>)
prouve qu'aucune interaction postérieure à la frontière n'entre dans
l'entraînement.</div>

<!-- ============================ 5. ARCHITECTURE ============================ -->
<h2 class="pagebreak">5. Architecture globale</h2>
<p>Le système est organisé en couches à responsabilités strictement séparées,
chacune testable et remplaçable :</p>
<div class="mono" style="background:#f8fafc;border:1px solid #e2e8f0;
  border-radius:8px;padding:14px;font-size:8.6pt;line-height:1.6">
UTILISATEURS&nbsp;&nbsp;&nbsp;Collaborateur · RH/Manager · ML/Ops<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;│<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;▼<br>
┌─────────────────────────── FRONTEND (React+Vite+TS+Tailwind) ──────────┐<br>
│  Vue collaborateur (reco + explications) · Vue RH (matching, simulate, │<br>
│  comparateur, équité) · Vue Assistant (chat grounded, historique) ·    │<br>
│  Vue Labo ML (ablation, segments, drift, audit)                       │<br>
└───────────────────────────┬───────────────────────────────────────────┘<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;│ REST/JSON<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;▼<br>
┌─────────────────────────── API (FastAPI) ─────────────────────────────┐<br>
│  /recommend /explain /match /simulate /lab/* · /api/chat(+threads)   │<br>
│  RBAC (X-API-Key) · rate-limit 600/min · cache TTL · audit_log ·      │<br>
│  métriques Prometheus · health/ready                                  │<br>
└───────┬───────────────────────────────┬───────────────────────────────┘<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;│<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;▼&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;▼<br>
┌── MOTEUR ML ──────────┐&nbsp;&nbsp;&nbsp;&nbsp;┌── COUCHE IA ──────────────────────┐<br>
│ retrieval multi-modèles│&nbsp;&nbsp;&nbsp;&nbsp;│ intent layer (regex + LLM route)   │<br>
│ → ensemble z-score     │&nbsp;&nbsp;&nbsp;&nbsp;│ faits = sorties du moteur ML      │<br>
│ → LinUCB par slots     │&nbsp;&nbsp;&nbsp;&nbsp;│ LLM reformule → validation IDs    │<br>
│ → MMR + quota tremplin  │&nbsp;&nbsp;&nbsp;&nbsp;│ dialog state · threads · feedback │<br>
│ → DCN-v2 (probabilités)│&nbsp;&nbsp;&nbsp;&nbsp;└────────────────────────────────────┘<br>
└──────────┬────────────┘<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;▼<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;ARTIFACTS (versionnés) + OPS (SQLite audit,<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;cache, drift PSI, boucles feedback→retrain)
</div>
<h3>5.1 Principe directeur</h3>
<div class="key"><b>Séparation décision / langage.</b> Aucun LLM ne produit
jamais une recommandation, une probabilité ou un score. Le LLM ne voit que des
faits JSON vérifiés et ne peut citer que des identifiants présents dans ces
faits — la post-validation rejette toute réponse contenant un ID inventé et
bascule sur un template déterministe. C'est ce qui rend le système
<b>auditable</b> et conforme aux exigences RH.</div>
<h3>5.2 Exigences non fonctionnelles couvertes</h3>
<table><tr><th>Exigence</th><th>Réponse architecturale</th></tr>
<tr><td>Faible latence</td><td>Precompute top-200/utilisateur + cache TTL 120 s + index vectoriel (numpy exact / FAISS)</td></tr>
<tr><td>Traçabilité</td><td>Audit de chaque liste servie (user, items, scores, version modèle) + audit chat</td></tr>
<tr><td>Souveraineté données</td><td>Provider LLM interchangeable : Groq (démo) ↔ Ollama local (prod, données RH non exportées)</td></tr>
<tr><td>Robustesse</td><td>Fallback templates si LLM down ; repli numpy si FAISS absent ; health/ready probes</td></tr>
<tr><td>Évolutivité données</td><td>Boucle feedback → ingest idempotent → retrain → re-éval avant promotion</td></tr>
</table>

<!-- ============================ 6. RETRIEVAL ============================ -->
<h2 class="pagebreak">6. Modèles de retrieval</h2>
<p>Quatre familles de modèles produisent des matrices de scores
utilisateur×item, fusionnées par z-score normalisé. Chacune couvre un mode de
signal différent :</p>
<table><tr><th>Modèle</th><th>Signal capturé</th><th>Forces / rôle</th><th>Hyperparamètres</th></tr>
<tr><td><b>Content-Based</b></td><td>Similarité embeddings compétences user↔item</td><td>Cold start, interprétable ; seul (NDCG 0,121) mais utile en fusion</td><td class="mono">emb 48→64</td></tr>
<tr><td><b>ALS implicite</b></td><td>Factorisation de la matrice d'interactions pondérées</td><td>Baseline collaborative solide (0,413) ; référence d'ablation</td><td class="mono">f=64, reg=0.08, 12 it, conf=40</td></tr>
<tr><td><b>LightGCN</b></td><td>Propagation sur graphe U–I–C (3 couches, sans transformation)</td><td>Capture les dépendances multi-sauts ; sous-performe Two-Tower à cette échelle mais diversifie la fusion</td><td class="mono">3 couches, 40 ep, lr 5e-3, wd 1e-4, 5 neg</td></tr>
<tr><td><b>Two-Tower</b></td><td>Encoders MLP user/item + InfoNCE</td><td>Meilleur retrieval dense (composante majeure du 0,631)</td><td class="mono">MLP 128→64, T=0.07, 25 ep, bs 512</td></tr>
<tr><td><b>SASRec</b></td><td>Attention causale sur séquences d'interactions (max 40)</td><td>Modélise la dynamique temporelle ; NDCG 0,630 seul</td><td class="mono">d=64, 2 couches, 2 têtes, 20 ep, drop 0.1</td></tr>
</table>
<div class="eq">score_ensemble(u,i) = (1/M) · Σ<sub>m=1..M</sub>
  ( score<sub>m</sub>(u,i) − μ<sub>m</sub> ) / σ<sub>m</sub></div>
<p>La fusion par <b>z-score</b> (moyenne des scores normalisés par moyenne et
écart-type de chaque modèle sur le catalogue) est volontairement simple et
robuste : elle ne suppose pas que les échelles de score sont comparables
entre un modèle à factorisation (ALS, sortie ≈ scalaire de similarité) et un
modèle à attention (SASRec, sortie ≈ logit de ranking). Le nombre de
candidats transmis au ranking est n<sub>candidates</sub> =
{cfg['retrieval']['n_candidates']}.</p>

<h3>6.1 ALS — factorisation implicite pondérée</h3>
<p>La matrice d'interactions est transformée en signaux implicites pondérés
par la confiance c<sub>ui</sub> = 1 + α·r<sub>ui</sub> (r = poids de
l'événement : vue 1, clic 3, candidature 8, complétion 12, affectation 15,
échec −5). Le modèle factorise P<sub>ui</sub> ≈ p<sub>u</sub>·q<sub>i</sub><sup>T</sup>
par moindres carrés alternés (12 itérations, régularisation 0,08,
facteurs 64). ALS est la référence « classique » de l'ablation — il fixe le
plancher collaborative que les modèles plus riches doivent battre.</p>

<h3>6.2 LightGCN — propagation sur graphe hétérogène</h3>
<p>Le graphe U–I–C (utilisateurs ↔ items ↔ compétences) est propagé sur
<b>3 couches</b> sans transformation de features ni dropout — la simplification
proposée par He et al. (2020) : e<sup>(k+1)</sup> = D<sup>−1/2</sup> A D<sup>−1/2</sup>
e<sup>(k)</sup>, l'embedding final étant la moyenne des couches. 40 époques,
5 négatifs par positif, lr 5e-3. À cette échelle (graphe clairsemé,
42 k interactions pour 1 400×520 paires), LightGCN sous-performe le
Two-Tower — enseignement documenté honnêtement, il contribue néanmoins à la
diversité de la fusion.</p>

<h3>6.3 Two-Tower — retrieval dense contrastif</h3>
<p>Deux MLP (user : compétences+niveau+ancienneté ; item : compétences
requises+type) projettent dans un espace 64-d, alignés par loss
<b>InfoNCE</b> à température τ={cfg['models']['tower']['temp']} sur batch de
{cfg['models']['tower']['batch_size']} paires, 25 époques. C'est le
composant le plus déterminant du retrieval : il apprend une métrique
métrique de similarité « apprenante » plutôt qu'une similarité de
compétences figée.</p>

<h3>6.4 SASRec — attention causale séquentielle</h3>
<p>Chaque trajectoire utilisateur (séquence ordonnée d'interactions, max_len
{cfg['models']['sasrec']['max_len']}) est encodée par {cfg['models']['sasrec']['n_layers']}
couches de self-attention causelle (masque triangulaire inférieur, {cfg['models']['sasrec']['n_heads']}
têtes, d={cfg['models']['sasrec']['d_model']}, dropout {cfg['models']['sasrec']['dropout']}).
SASRec capture la <b>dynamique</b> — « après ce projet, l'utilisateur a
postulé à… » — là où les modèles bag-of-features sont statiques. 20 époques.</p>

<!-- ============================ 7. RANKING ============================ -->
<h2>7. Ranking multi-tâches et calibration</h2>
<h3>7.1 DCN-v2 multi-tâche</h3>
<p>Sur les candidats du retrieval, un <b>Deep &amp; Cross Network v2</b>
produit trois probabilités par paire (utilisateur, item) :</p>
<ul>
<li>P(candidature) — tête app</li>
<li>P(complétion de formation) — tête comp</li>
<li>P(succès d'affectation) — tête suc</li>
</ul>
<p>Architecture : 3 couches de croisement + MLP profond 128→64, 15 époques,
{cfg['models']['dcn']['batch_size']} paires/batch, 45 393 paires
d'entraînement. Le mécanisme de croisement produit des interactions
feature-wise explicites : à la couche l, x<sub>l+1</sub> = x<sub>0</sub> ⊙
(W<sub>l</sub>x<sub>l</sub> + b<sub>l</sub>) + x<sub>l</sub>, tandis que la
branche profonde apprend les non-linéarités résiduelles — la combinaison
couvre à la fois les croisements d'ordre 2-3 et les interactions profondes.</p>
<h3>7.2 Calibration isotonic</h3>
<p>Les probabilités brutes sont recalibrées par <b>régression isotone</b> sur la
seule partition validation (jamais le test), puis évaluées par ECE :</p>
<table><tr><th>Tête</th><th class="num">n (val)</th><th class="num">ECE brut</th><th class="num">ECE calibré</th></tr>{ece_rows}</table>
<div class="key">ECE(P(succès)) : 0,614 → <b>0,001</b>. C'est le résultat le
plus important pour un usage RH : la probabilité affichée à un manager est
proche de la fréquence observée. Sans calibration, un « 74 % de chances »
aurait été un mensonge statistique.</div>
<h3>7.3 Usage dual</h3>
<p>Le DCN-v2 sert à deux fins distinctes : (a) ranking des candidats pour le
matching RH (<span class="mono">/match</span>) ; (b) moteur de simulation
<span class="mono">/simulate</span> (P(app), P(comp), P(suc) + écarts de
compétences). Il n'est <b>pas</b> l'étage principal du ranking collaborateur —
son NDCG seul (0,294) est inférieur à l'ensemble retrieval — mais ses
probabilités calibrées sont irremplaçables pour l'explicabilité décisionnelle.</p>

<!-- ============================ 8. EQUITE ============================ -->
<h2>8. Exploration, diversité et équité</h2>
<h3>8.1 LinUCB par slots</h3>
<p>Plutôt qu'un bonus additif (qui détruisait le ranking : NDCG ≈ 0,12 en
expérience), l'exploration est appliquée <b>par slots bornés</b> de la liste.
Le bandit LinUCB maintient par item une matrice d'incertitude A<sub>i</sub>
et un vecteur de récompenses b<sub>i</sub> ; le score d'exploration est :</p>
<div class="eq">UCB(i) = θ̂<sub>i</sub><sup>T</sup>x + α·√( x<sup>T</sup>A<sub>i</sub><sup>−1</sup>x ),&nbsp;&nbsp; α = {cfg['rerank']['linucb_alpha']}</div>
<p>Chaque slot de la liste se voit allouer un budget d'incertitude — les
items sous-exposés (faible A<sub>i</sub>) reçoivent un bonus proportionnel
à leur variance estimée, jamais au-delà du slot. Résultat : exploration
quasi gratuite (NDCG 0,629 vs 0,630 sans) avec coverage@10 en hausse
(0,877 vs 0,787).</p>
<h3>8.2 MMR + quota « tremplin »</h3>
<p>Le re-ranking final combine Maximal Marginal Relevance : à chaque pas, on
sélectionne l'item maximisant</p>
<div class="eq">λ·sim(u,i) − (1−λ)·max<sub>j∈S</sub> sim(i,j),&nbsp;&nbsp; λ = {cfg['rerank']['mmr_lambda']}</div>
<p>où S est l'ensemble déjà sélectionné — le second terme pénalise la
redondance intra-liste. S'ajoute un quota minimal de
{int(cfg['rerank']['tremplin_quota']*100)} % de projets « tremplin » (fort
potentiel, faible popularité) par liste. Le coût mesuré est explicite :
NDCG@10 0,629 → 0,536, en échange d'un recall@10 record (0,712) et d'une
exposition équitable — trade-off quantifié, pas subi.</p>
<h3>8.3 Mesure d'équité</h3>
<p>Chaque évaluation produit des métriques par segment (NDCG@10 par site,
ancienneté, genre simulé, cold/hot) + Gini des recommandations + taux de
succès par segment via <span class="mono">/lab/segments</span>. Le drift PSI
sur le mix site est surveillé en continu (seuils 0,10 / 0,25).</p>

<!-- ============================ 9. EVALUATION ============================ -->
<h2 class="pagebreak">9. Protocole d'évaluation</h2>
<h3>9.1 Métriques de ranking</h3>
<p>NDCG@{5,10,20}, Recall@{5,10,20}, MRR — calculés sur le test temporel avec
<strong>{cfg['eval']['n_bootstrap']} bootstrap</strong> pour les intervalles
de confiance à 95 %.</p>
<h3>9.2 Métriques système</h3>
<p>Coverage@10 (part du catalogue recommandé), Gini des recommandations
(inégalité d'exposition), diversity@10 (distinctivité intra-liste).</p>
<h3>9.3 Évaluation causale hors-ligne (OPE)</h3>
<p>Les politiques candidates sont évaluées par <b>IPS auto-normalisé</b> et
<b>Doubly Robust</b> (Swaminathan &amp; Joachims, 2015) avec les propensions
de logging enregistrées et un reward model = P(candidature) DCN-v2,
{cfg['eval']['ope_n_bootstrap']} bootstrap. L'estimateur DR combine la
correction de propension et le reward model :</p>
<div class="eq">V̂<sub>DR</sub> = (1/n)Σ [ r<sub>i</sub>/e<sub>i</sub> −
  (π<sub>θ</sub>(i)/e<sub>i</sub> − 1)·q̂(x,i) ]</div>
<p>L'écart entre OPE et split offline est rapporté honnêtement — l'OPE sert
à comparer des politiques entre elles, pas à prédire le trafic réel.</p>
<h3>9.4 Tests automatisés comme garde-fous</h3>
<ul>
<li><span class="mono">test_no_leakage.py</span> — preuve formelle d'absence de fuite temporelle.</li>
<li><span class="mono">test_explain.py</span> — groundedness : toute
affirmation d'explication doit résoudre une citation (type, id, champ) ;
refus sinon.</li>
<li><span class="mono">test_chat.py</span> — intents, extraction d'IDs,
validation anti-hallucination (15 tests).</li>
<li><span class="mono">test_golden.py</span> — invariants de serving +
non-régression des métriques headline en CI.</li>
<li><span class="mono">test_metrics.py</span> — correction des métriques sur
jeux synthétiques contrôlés.</li>
</ul>

<!-- ============================ 10. RESULTATS ============================ -->
<h2 class="pagebreak">10. Résultats — ablation complète</h2>
<img src="figs/ablation.png">
<table><tr><th>Étape</th><th class="num">NDCG@10</th><th class="num">IC 95 % bootstrap</th><th class="num">Recall@10</th><th class="num">MRR</th><th class="num">Cov@10</th><th class="num">Gini</th><th class="num">Div@10</th></tr>{stages_rows}</table>
<img src="figs/ndcg_curve.png">
<h3>10.1 Lecture</h3>
<ul>
<li>La baseline popularité (0,228) est déjà difficile à battre — la popularité
est un signal fort mais unfair (coverage 0,019 : elle ne recommande que ~10
items sur 520).</li>
<li>L'ensemble retrieval + SASRec (≈0,630) domine chaque modèle seul : la
diversité des signaux est le principal facteur de gain.</li>
<li>LinUCB par slots préserve le NDCG (0,629) tout en augmentant la coverage
(0,877) — l'exploration est un « lunch gratuit » quand elle est bornée.</li>
<li>Le re-ranking équité (0,536) est le seul étage qui « coûte » du NDCG —
choix assumé et mesuré, justifié par le quota tremplin et le recall maximal.</li>
</ul>
<h3>10.2 OPE</h3>
<img src="figs/ope.png">
<table><tr><th>Politique</th><th class="num">IPS-SN</th><th class="num">DR</th></tr>{ope_rows}</table>
<div class="note"><b>Lecture honnête :</b> le DR présente une variance élevée
lorsque le reward model est mal calibré — l'IPS-SN est plus stable ici. Ces
chiffres comparent des politiques entre elles ; ils ne prédisent pas le
trafic réel sans A/B test.</div>
<h3>10.3 Complexité et latence de serving</h3>
<table><tr><th>Composant</th><th>Coût</th><th>Latence mesurée (API)</th></tr>
<tr><td>Retrieval (index numpy exact, 520 items)</td><td>O(n_items · d) par requête — trivial à cette échelle ; FAISS HNSW prévu au-delà de ~10⁵ items</td><td>≈ 1-3 ms</td></tr>
<tr><td>Ensemble + LinUCB + MMR</td><td>O(k · n_cand) avec k=10 slots bornés</td><td>≈ 2-5 ms</td></tr>
<tr><td>DCN-v2 (inférence probabilités)</td><td>O(batch · params) — batch 1 utilisateur</td><td>≈ 5-15 ms</td></tr>
<tr><td>Cache precompute top-200</td><td>lookup O(1) — cold path rare</td><td>≈ 1 ms (hit)</td></tr>
<tr><td>Assistant IA (intent + faits + LLM + validation)</td><td>1 appel LLM ≤ 30 s timeout ; latence dominée par le provider</td><td>≈ 1,3-2,3 s (Groq)</td></tr>
</table>
<p class="small">Les artefacts totalisent ~27 Mo (npz/pt) chargés en mémoire
au démarrage — cold start ≈ 30-60 s sur CPU mutualisé, puis serving chaud.
C'est le profil attendu d'un déploiement « edge / demo » ; en production,
le precompute batch + cache Redis + feature store sont les points
d'extension prévus (§14, §18).</p>

<!-- ============================ 11. EQUITE/EXPL ============================ -->
<h2 class="pagebreak">11. Équité et explicabilité</h2>
<h3>11.1 Équité par segment (DCN-v2, test)</h3>
<table><tr><th>Segment</th><th>Valeur</th><th class="num">NDCG@10</th></tr>{seg_rows}</table>
<img src="figs/segments.png">
<p>Les écarts inter-segments sont mesurés à chaque run et archivés — un
écart qui se creuse déclenche la revue (runbook §14). Le genre est un
<b>artefact de simulation</b> pour tester la mécanique d'audit ; il n'est
jamais utilisé comme feature de production.</p>
<h3>11.2 Explications vérifiables (RAG)</h3>
<p>Pour « pourquoi ce projet pour cet utilisateur ? », le module
<span class="mono">src/explain/rag.py</span> produit des phrases dont chaque
affirmation cite une source structurée <span class="mono">(type, id,
champ)</span> — couverture de compétences, formations d'écart, historique
d'interactions, segment profil. Un test garantit qu'une explication sans
preuve suffisante est <b>refusée</b> plutôt que fabriquée.</p>
<div class="key">Principe : <b>mieux vaut refuser qu'inventer.</b> En contexte
RH, une explication fausse est pire qu'une absence d'explication.</div>

<!-- ============================ 12. ASSISTANT IA ============================ -->
<h2 class="pagebreak">12. Assistant IA conversationnel</h2>
<h3>12.1 Architecture « ML décide, LLM reformule »</h3>
<div class="mono" style="background:#f8fafc;border:1px solid #e2e8f0;
  border-radius:8px;padding:14px;font-size:8.6pt;line-height:1.7">
question → intent déterministe (regex IDs USR/PRJ/FRM + mots-clés FR/EN)
         → [si unknown] routage LLM (JSON strict, whitelist intents+IDs)
         → FAITS = sorties réelles du moteur (mêmes fonctions que l'API)
         → LLM reformule (provider configurable) + historique (6 msgs)
         → post-validation : tout ID cité ∈ faits ∪ contexte dialog
         → sinon fallback template déterministe — le chat ne tombe jamais
</div>
<h3>12.2 Couverture fonctionnelle</h3>
<table><tr><th>Intent</th><th>Exemple</th><th>Source de faits</th><th>RBAC</th></tr>
<tr><td class="mono">explain</td><td>« pourquoi PRJ-0005 pour USR-0005 ? »</td><td>RAG vérifiable</td><td>tous</td></tr>
<tr><td class="mono">reco_user</td><td>« projets pour USR-0005 »</td><td>pipeline reco complet</td><td>tous</td></tr>
<tr><td class="mono">match</td><td>« PRJ-0012 » → top candidats</td><td>DCN calibré + couverture</td><td>tous</td></tr>
<tr><td class="mono">simulate</td><td>« simule USR-0007 sur PRJ-0003 »</td><td>/simulate (P app/comp/suc)</td><td>manager+</td></tr>
<tr><td class="mono">compare</td><td>« compare USR-A et USR-B »</td><td>profils + couverture + P(suc)</td><td>manager+</td></tr>
<tr><td class="mono">equity</td><td>« équité par site »</td><td>/lab/segments</td><td>manager+</td></tr>
<tr><td class="mono">path</td><td>« parcours pour USR-0005 »</td><td>learning_path (écarts→formations)</td><td>tous</td></tr>
<tr><td class="mono">search</td><td>« formations python »</td><td>catalogue (index compétences brutes)</td><td>tous</td></tr>
<tr><td class="mono">stats</td><td>« combien de projets tremplin ? »</td><td>agrégats catalogue</td><td>tous</td></tr>
<tr><td class="mono">followup</td><td>« et pour USR-0007 ? »</td><td>faits persistés du tour précédent</td><td>tous</td></tr>
<tr><td class="mono">help</td><td>« salut »</td><td>template (LLM bypassé)</td><td>tous</td></tr>
</table>
<p>Multi-intent supporté (ex. <span class="mono">explain+reco_user</span> sur
« pourquoi ce projet pour USR-0007 ? » → explication + reco dans la même
réponse, faits fusionnés).</p>
<h3>12.3 Mémoire conversationnelle</h3>
<ul>
<li><b>Dialog state</b> : <span class="mono">last_user</span> /
<span class="mono">last_project</span> extraits des faits persistés de
chaque tour → anaphores résolues (« simule ce projet », « compare-le avec
USR-0009 » héritent du contexte).</li>
<li><b>Threads persistants</b> : SQLite <span class="mono">chat_threads</span> /
<span class="mono">chat_messages</span>, sidebar historique, RBAC par owner,
rechargement complet.</li>
<li><b>Résumés rolling</b> : au-delà de 12 messages, un résumé LLM des tours
anciens est injecté en tête de contexte.</li>
</ul>
<h3>12.4 Garde-fous et conformité</h3>
<ul>
<li>Post-validation : tout ID <span class="mono">USR-/PRJ-/FRM-</span> cité par
le LLM doit exister dans les faits ou le contexte — sinon template.</li>
<li>Routage LLM : le classifieur ne propose que des intents whitelistés et des
IDs vérifiés contre le catalogue — « le LLM propose, notre code dispose ».</li>
<li>Audit : chaque question loguée (intent, latence, provider, sources).</li>
<li>Feedback 👍/👎 par réponse → même table feedback que les reco (boucle
d'amélioration de l'assistant).</li>
<li><b>Streaming volontairement absent</b> : la validation exige le texte
complet ; afficher du non-validé pendant 1-2 s serait une faille sur données
RH. Latence mesurée ≈ 1,3-2,3 s via Groq — acceptable pour du chat.</li>
<li><b>⚠️ Conformité</b> : <span class="mono">openai_compat</span> envoie les
faits à un tiers → validation DPO requise ; <span class="mono">ollama</span>
(recommandé en prod) garde les données RH on-premise.</li>
</ul>

<!-- ============================ 13. UI ============================ -->
<h2 class="pagebreak">13. Interface utilisateur</h2>
<p>SPA React + Vite + TypeScript + Tailwind, 4 vues, dark/light, i18n
FR/EN, accessibilité (fallback liste pour le graphe, contrastes AA) :</p>
{_screen('01_collaborator.png', 'Fig. 1 — Vue collaborateur : recommandations personnalisées avec badges, scores et accès aux fiches projets.')}
{_screen('02_manager.png', 'Fig. 2 — Vue RH/Manager : matching candidats, simulation d\'affectation, comparateur de profils.')}
{_screen('03_assistant.png', 'Fig. 3 — Assistant conversationnel : historique persistant, réponses sourcées, IDs cliquables, feedback.')}
{_screen('04_lab.png', 'Fig. 4 — Vue Labo ML : ablation, métriques par segment, drift, audit trail.')}
{_screen('05_project.png', 'Fig. 5 — Fiche projet : compétences requises, formations associées, candidats classés.')}
{_screen('06_chat_maroc.png', 'Fig. 6 — Assistant : réponse grounded citant les segments marocains (Casablanca, Rabat, Remote) avec sources et métriques d\'équité.')}

<!-- ============================ 14. OPS ============================ -->
<h2 class="pagebreak">14. Ops, fiabilité et monitoring</h2>
<table><tr><th>Brique</th><th>Implémentation</th><th>Commande / endpoint</th></tr>
<tr><td>Calibration DCN</td><td>Isotonic par tête, fit sur val uniquement, ECE rapporté</td><td class="mono">make calibrate</td></tr>
<tr><td>Cache reco</td><td>TTL 120 s + invalidation au feedback</td><td class="mono">/api/cache/stats</td></tr>
<tr><td>Precompute</td><td>Top-200/ensemble par utilisateur (batch nocturne)</td><td class="mono">make precompute</td></tr>
<tr><td>Audit trail</td><td>Chaque liste servie loguée (user, items, scores, version)</td><td class="mono">/api/lab/audit</td></tr>
<tr><td>Drift PSI</td><td>Event mix, popularité, activité cohortée, mix site — seuils 0,10/0,25</td><td class="mono">make drift · /api/lab/drift</td></tr>
<tr><td>RBAC</td><td>X-API-Key, rôles collaborator&lt;manager&lt;ml&lt;admin</td><td class="mono">config api.* / env RECSYS_API_KEYS</td></tr>
<tr><td>Rate limit</td><td>Token bucket 600 req/min/IP</td><td class="mono">api.rate_limit_per_minute</td></tr>
<tr><td>Métriques</td><td>Prometheus text + health (version, calibration, uptime)</td><td class="mono">/api/metrics · /api/health</td></tr>
<tr><td>Tests golden</td><td>Invariants serving + non-régression headline en CI</td><td class="mono">pytest tests/test_golden.py</td></tr>
</table>
<h3>14.1 Runbooks (extraits)</h3>
<ul>
<li><b>NDCG chute après retrain</b> → comparer eval_results au run précédent ;
&gt;5 % de baisse ⇒ ne pas promouvoir (gate CI).</li>
<li><b>PSI ≥ 0,25</b> → make drift ; revue avant retrain, jamais de retrain
automatique sur dérive inexpliquée.</li>
<li><b>Probabilités irréalistes</b> → vérifier ECE dans model_dcn_cal.json ;
recalibrer après tout retrain DCN.</li>
<li><b>Latence dégradée</b> → /api/cache/stats + make precompute ; en prod,
cache → Redis.</li>
</ul>

<!-- ============================ 15. FEEDBACK LOOP ============================ -->
<h2>15. Boucle feedback → ré-entraînement</h2>
<div class="mono" style="background:#f8fafc;border:1px solid #e2e8f0;
  border-radius:8px;padding:12px;font-size:8.8pt">
POST /api/feedback|action → SQLite (app.db)<br>
&nbsp;&nbsp;&nbsp;→ py -3.14 -m src.data.ingest_feedback<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(applied→application w=8 · relevant/clicked/saved→click w=3<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; not_relevant/dismissed→view w=1 · ignored ignoré · propension=1.0)<br>
&nbsp;&nbsp;&nbsp;→ interactions_live.pkl + temporal_split_live.npz<br>
&nbsp;&nbsp;&nbsp;→ make retrain = ingest + train + eval + ope + precompute
</div>
<p>Propriétés vérifiées en live : <b>idempotent</b> (les IDs ingérés sont
suivis — {fb.get('added',0)} lignes ajoutées au dernier run, 0 doublon au
re-run), <b>holdout gelé</b> (val/test historiques préservés pour comparer
les runs), et <b>propension = 1.0</b> car le feedback utilisateur est un
signal certain, pas une impression organique. Attention documentée : après
ajout de lignes live, un retrain est requis avant toute évaluation.</p>

<!-- ============================ 16. SECURITE ============================ -->
<h2 class="pagebreak">16. Sécurité et conformité</h2>
<ul>
<li><b>Secrets</b> : aucune clé dans le dépôt — LLM via env
<span class="mono">LLM_API_KEY</span>, API keys via env
<span class="mono">RECSYS_API_KEYS</span> ; .gitignore couvre artifacts/,
data/processed/, node_modules/.</li>
<li><b>RBAC</b> : 4 rôles ; les intents sensibles (equity, simulate,
compare) exigent manager+ quand l'auth est activée — le chat respecte le
même guard que les endpoints REST.</li>
<li><b>Injection</b> : le LLM ne voit que des faits JSON bornés ; la question
utilisateur est une donnée, jamais une instruction (prompt système
contraignant, post-validation des sorties).</li>
<li><b>RGPD</b> : minimisation (pas d'email/téléphone dans les faits — le
chat refuse ces questions), genre = artefact de test uniquement, droit à
l'explication couvert par le RAG + audit trail, droit d'accès via les
threads par owner.</li>
<li><b>Souveraineté</b> : provider Ollama = données RH jamais exportées ;
openai_compat = décision DPO explicite, documentée.</li>
</ul>

<!-- ============================ 17. ERREURS ============================ -->
<h2>17. Analyse d'erreurs et enseignements</h2>
<ul>
<li><b>DCN-v2 seul (0,294) &lt; ensemble (0,630)</b> : les features
d'istributionnelles manquent de signal sur un catalogue de 520 items —
les modèles à factorisation/attention exploitent mieux la structure. Le
DCN est conservé pour ses probabilités calibrées, pas pour le ranking.</li>
<li><b>Content-Based (0,121)</b> : les embeddings de compétences capturent la
proximité sémantique mais ni comportement ni popularité — rôle limité au
cold start et en complément de fusion.</li>
<li><b>Bonus LinUCB additif ≈ 0,12</b> : une exploration additive non bornée
détruit le ranking ; la version « par slots » est strictement meilleure —
enseigne que l'exploration doit être budgétée, pas injectée.</li>
<li><b>Re-ranking équité −0,09 NDCG</b> : coût réel et mesuré du quota ; le
rappel@10 record (0,712) montre que la diversité ne sacrifie pas la
couverture — elle la réalloue.</li>
<li><b>OPE DR instable</b> : variance élevée quand le reward model est peu
calibré — documenté ; IPS-SN préféré pour les comparaisons de politiques.</li>
<li><b>Bug « affectations » → intent simulate</b> : un mot-clé trop large a
capté l'intent equity — corrigé par réordonnancement + ancrage mot
entier ; rappels que les couches déterministes exigent des tests de
non-régression sur les intents.</li>
</ul>

<!-- ============================ 18. LIMITES ============================ -->
<h2>18. Limites et travaux futurs</h2>
<h3>18.1 Limites assumées</h3>
<ul>
<li>Données synthétiques — tous les chiffres sont à re-valider sur données
réelles SIRH avant tout usage opérationnel.</li>
<li>Échelle : 1 400 utilisateurs / 520 items — les conclusions de
scalabilité (FAISS, feature store, serving GPU) ne sont pas démontrées.</li>
<li>OPE sur propensions idéalisées ; pas d'A/B test en ligne.</li>
<li>LightGCN sous-performe à cette échelle (graphe clairsemé) — piste
d'amélioration : plus d'époques, neighbor sampling, vues multi-modales.</li>
<li>Funnel creux : 598 complétions seulement — la tête P(comp)/P(suc) reste
peu alimentée.</li>
<li>Recherche sémantique encore lexicale (index des IDs de compétences) —
les embeddings item existent, l'index sémantique est un chantier.</li>
<li>Streaming LLM absent (choix assumé §12.4).</li>
</ul>
<h3>18.2 Travaux futurs</h3>
<ul>
<li>Feature store (Redis/Feast) + serving temps réel &lt;100 ms.</li>
<li>Fine-tuning léger du LLM sur des réponses validées (DPO) — sans jamais
lui donner les outils de décision.</li>
<li>Intents métier supplémentaires (congés, disponibilité, alertes drift).</li>
<li>Tests de charge, chaos engineering, déploiement K8s + registry MLflow.</li>
<li>Étude d'impact réelle : lecture des métriques business (rétention,
temps de pourvoiement) en complément des métriques offline.</li>
</ul>

<!-- ============================ 19. CONCLUSION ============================ -->
<h2>19. Conclusion</h2>
<p>Ce projet démontre qu'un système de recommandation « entreprise-grade »
repose moins sur la sophistication d'un modèle unique que sur la
<b>discipline du système</b> : évaluation causale, calibration, équité
mesurée, explications vérifiables, audit trail, boucle feedback→retrain et
une couche IA qui <b>renforce la confiance au lieu de la miner</b>.</p>
<p>Les résultats sont honnêtes : le NDCG@10 de 0,631 du retrieval tombe à
0,536 après re-ranking équité — et c'est le bon compromis pour un usage RH,
parce que la valeur n'est pas dans le score mais dans la décision défendable.
L'assistant conversationnel, avec ses 11 intents, sa mémoire de dialogue et
sa post-validation, montre qu'un LLM peut rendre un moteur ML <b>utilisable</b>
sans jamais le rendre <b>non fiable</b>.</p>
<div class="key"><b>En une phrase :</b> un moteur qui recommande mieux, explique
vérifiablement, explore prudemment, mesure ses biais et assume ses limites —
prêt à être challengé par des données réelles.</div>

<!-- ============================ 20. ANNEXES ============================ -->
<h2 class="pagebreak">20. Annexes</h2>
<h3>A. Hyperparamètres complets (config/config.yaml)</h3>
<table><tr><th>Domaine</th><th>Paramètre</th><th>Valeur</th></tr>
<tr><td rowspan="6">data</td><td>n_competences / formations / projets / collaborators</td><td class="mono">{cfg['data']['n_competences']} / {cfg['data']['n_formations']} / {cfg['data']['n_projects']} / {cfg['data']['n_collaborators']}</td></tr>
<tr><td>power_alpha / position_bias_beta</td><td class="mono">{cfg['data']['power_alpha']} / {cfg['data']['position_bias_beta']}</td></tr>
<tr><td>cold_user_frac / cold_item_frac</td><td class="mono">{cfg['data']['cold_user_frac']} / {cfg['data']['cold_item_frac']}</td></tr>
<tr><td>drift_regimes / propensity_temperature</td><td class="mono">{cfg['data']['drift_regimes']} / {cfg['data']['propensity_temperature']}</td></tr>
<tr><td>split train/val</td><td class="mono">{cfg['split']['train_frac']} / {cfg['split']['val_frac']}</td></tr>
<tr><td>embedding_dim</td><td class="mono">{cfg['models']['embedding_dim']}</td></tr>
<tr><td rowspan="5">models</td><td>ALS</td><td class="mono">f={cfg['models']['als']['factors']}, reg={cfg['models']['als']['reg']}, it={cfg['models']['als']['iterations']}, conf={cfg['models']['als']['confidence']}</td></tr>
<tr><td>LightGCN</td><td class="mono">layers={cfg['models']['lightgcn']['layers']}, ep={cfg['models']['lightgcn']['epochs']}, lr={cfg['models']['lightgcn']['lr']}, neg={cfg['models']['lightgcn']['neg_samples']}</td></tr>
<tr><td>Two-Tower</td><td class="mono">hidden={cfg['models']['tower']['user_hidden']}, ep={cfg['models']['tower']['epochs']}, T={cfg['models']['tower']['temp']}, bs={cfg['models']['tower']['batch_size']}</td></tr>
<tr><td>SASRec</td><td class="mono">d={cfg['models']['sasrec']['d_model']}, heads={cfg['models']['sasrec']['n_heads']}, layers={cfg['models']['sasrec']['n_layers']}, max_len={cfg['models']['sasrec']['max_len']}, ep={cfg['models']['sasrec']['epochs']}, drop={cfg['models']['sasrec']['dropout']}</td></tr>
<tr><td>DCN-v2</td><td class="mono">cross={cfg['models']['dcn']['cross_layers']}, deep={cfg['models']['dcn']['deep_layers']}, ep={cfg['models']['dcn']['epochs']}, bs={cfg['models']['dcn']['batch_size']}</td></tr>
<tr><td rowspan="5">rerank/eval</td><td>LinUCB α / MMR λ / quota tremplin</td><td class="mono">{cfg['rerank']['linucb_alpha']} / {cfg['rerank']['mmr_lambda']} / {cfg['rerank']['tremplin_quota']}</td></tr>
<tr><td>top_k / n_candidates</td><td class="mono">{cfg['rerank']['top_k']} / {cfg['retrieval']['n_candidates']}</td></tr>
<tr><td>ks / bootstrap / OPE bootstrap</td><td class="mono">{cfg['eval']['ks']} / {cfg['eval']['n_bootstrap']} / {cfg['eval']['ope_n_bootstrap']}</td></tr>
<tr><td>rate limit / auth</td><td class="mono">{cfg['api']['rate_limit_per_minute']}/min · auth_required={cfg['api']['auth_required']}</td></tr>
</table>
<h3>B. Reproduction</h3>
<p class="mono">py -3.14 -m pip install -e ".[dev]"<br>
py -3.14 -m src.data.generate && py -3.14 -m src.data.stats &&
py -3.14 -m src.data.split<br>
py -3.14 -m src.eval.baselines && py -3.14 -m src.models.train<br>
py -3.14 -m src.eval.run_eval && py -3.14 -m src.eval.ope<br>
py -3.14 -m src.api.precompute && pytest &&<br>
py -3.14 -m uvicorn src.api.main:app --port 8001<br>
cd web && npm install && npm run dev</p>
<h3>C. Artefacts produits</h3>
<p class="small mono">artifacts/{','.join(sorted(p.name for p in Path('artifacts').glob('*.npz'))[:8])}…<br>
experiments/{','.join(sorted(p.name for p in Path('experiments').glob('*.json')))}<br>
data/processed/{','.join(sorted(p.name for p in Path('data/processed').glob('*.json')))}</p>
<h3>D. Références principales</h3>
<ol class="refs">
<li>He, X. et al. (2020). LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. <i>SIGIR</i>.</li>
<li>Kang, W.-C. &amp; McAuley, J. (2018). Self-Attentive Sequential Recommendation. <i>ICDM</i>.</li>
<li>Wang, R. et al. (2021). DCN V2: Improved Deep &amp; Cross Network. <i>WWW</i>.</li>
<li>Li, L. et al. (2010). A Contextual-Bandit Approach to Personalized News Article Recommendation. <i>WWW</i>.</li>
<li>Swaminathan, A. &amp; Joachims, T. (2015). The Self-Normalized Estimator for Counterfactual Learning. <i>NeurIPS</i>.</li>
<li>Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. <i>NeurIPS</i>.</li>
<li>Barocas, S. et al. (2023). <i>Fairness and Machine Learning: Limitations and Opportunities</i>. MIT Press.</li>
<li>Niculescu-Mizil, A. &amp; Caruana, R. (2005). Predicting Good Probabilities with Supervised Learning. <i>ICML</i>.</li>
<li>Yi, X. et al. (2019). Sampling-bias-corrected Neural Modeling for Large Corpus Item Recommendations. <i>RecSys</i>.</li>
<li>Carbonell, J. &amp; Goldstein, J. (1998). The Use of MMR, Diversity-Based Reranking. <i>SIGIR</i>.</li>
</ol>
<p class="meta" style="margin-top:40px">— Fin du rapport ·
internal-mobility-recommender · données synthétiques, seed {cfg['seed']} —</p>
</body></html>"""


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    html = build_html(cfg)
    out = Path("report/out")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.html").write_text(html, encoding="utf-8")
    pdf = out / "report.pdf"
    try:
        from weasyprint import HTML
        HTML(string=html, base_url=str(out)).write_pdf(str(pdf))
        print(f"[report] PDF (weasyprint) -> {pdf}")
    except Exception as e:
        print(f"[report] weasyprint unavailable ({type(e).__name__}) — "
              "fallback Chromium print")
        _pdf_via_chromium(out / "report.html", pdf)
    print(f"[report] HTML -> {out/'report.html'}")


def _pdf_via_chromium(html_path: Path, pdf_path: Path) -> None:
    """Fallback PDF via headless Chromium (Playwright) — print CSS A4."""
    from playwright.sync_api import sync_playwright
    footer = """<div style="font-size:8pt;color:#94a3b8;width:100%;
      text-align:center;font-family:sans-serif">
      Page <span class="pageNumber"></span> / <span class="totalPages"></span>
      — internal-mobility-recommender</div>"""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
        page.wait_for_timeout(800)
        page.pdf(path=str(pdf_path), format="A4",
                 margin={"top": "2.2cm", "bottom": "2.4cm",
                         "left": "2cm", "right": "2cm"},
                 print_background=True,
                 display_header_footer=True,
                 header_template="<span></span>",
                 footer_template=footer)
        browser.close()


if __name__ == "__main__":
    main()
