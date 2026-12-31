---
title: Internal Mobility Recommender
emoji: 🧭
colorFrom: blue
colorTo: teal
sdk: docker
app_port: 8000
pinned: false
license: mit
short_description: Moteur de recommandation mobilité interne + assistant IA grounded
---

# internal-mobility-recommender

[![CI](https://github.com/ilhamilha-creator/internal-mobility-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/ilhamilha-creator/internal-mobility-recommender/actions)

> **Démo live** : espace Hugging Face Spaces — l'app complète (API + ML +
> frontend + assistant IA) tourne dans un seul container Docker.
> Variables d'environnement : `LLM_API_KEY` (secret, pour Groq), `PORT`
> (injecté par HF).

Moteur intelligent de mobilité interne, d'upskilling et de matching de projets
internes — HR Tech / EdTech B2B. Pipeline de recommandation 2 étapes
(retrieval → ranking multi-tâche → exploration/équité/explications vérifiables),
avec couche IA conversationnelle **grounded** (le LLM reformule, le ML décide).

## Résultats (holdout temporel, seed 42)

| Étape | NDCG@10 | Recall@10 |
|---|---|---|
| Popularité (baseline) | 0.228 | 0.304 |
| Content-based | 0.121 | 0.170 |
| ALS (collaboratif) | 0.413 | 0.608 |
| **Retrieval + ensemble** | **0.631** | **0.707** |
| SASRec (séquentiel) | 0.630 | 0.711 |
| DCN multi-tâche | 0.294 | 0.533 |
| LinUCB (exploration) | 0.629 | 0.697 |
| Rerank final (MMR + quota) | 0.536 | 0.712 |

IC bootstrap 95 % et segments (cold/hot, site, seniority, genre) dans
`experiments/eval_results.json` ; OPE IPS/DR dans `experiments/ope_results.json`.

## Stack
Python 3.11+ · PyTorch · FastAPI · pytest · FAISS (optionnel) · React + Vite +
TypeScript + Tailwind · WeasyPrint (rapport PDF) · MLflow-ready artifacts.

## Prérequis
- Python 3.11+ (`py -3.14` utilisé ici), Node 18+ pour le frontend
- Optionnel : Ollama (provider LLM local, recommandé en prod) ou clé Groq
  (`setx LLM_API_KEY gsk_...`) pour l'assistant conversationnel

## Démarrage rapide (Windows)
```bat
:: interpréteur utilisé : py -3.14 (adapter PY dans le Makefile si besoin)
make setup        :: ou : py -3.14 -m pip install -e ".[dev]"
make data         :: génération + stats + split temporel
make baselines    :: popularité + règles métier
make train        :: content → ALS → Two-Tower → LightGCN → SASRec → DCN-v2 → LinUCB
make eval         :: ablation complète (8 étapes, IC bootstrap, segments)
make ope          :: évaluation hors-ligne IPS/DR
make test         :: pytest (incl. test anti-fuite temporelle)
make api          :: uvicorn src.api.main:app --port 8001 (API_PORT dans le Makefile)
make web          :: cd web && npm install && npm run dev
make report       :: rapport PDF (HTML → WeasyPrint)
```

## Architecture
```
src/
  data/        générateur seedé, schéma SQL, split temporel, stats, data card
  features/    matrices user×compétence, item×compétence, embeddings
  models/      content, ALS, LightGCN (graphe U-I-C), Two-Tower, SASRec, DCN-v2
  retrieval/   index vectoriel (FAISS si dispo, sinon numpy exact)
  ranking/     DCN-v2 multi-tâche (P(app), P(complétion), P(succès))
  rerank/      LinUCB contextuel + MMR + quota « tremplin »
  explain/     RAG structuré : chaque phrase cite (type, id, champ) vérifié
  eval/        métriques NDCG/Recall/MRR/Coverage/Gini/diversité, bootstrap,
               segments (cold/hot, site, seniority, genre), OPE IPS+DR
  api/         FastAPI : /recommend, /explain, /match, /lab/*, /simulate
  report/      génération HTML → PDF
web/           React + Vite + TS + Tailwind (4 vues : collaborateur, RH/manager,
               assistant IA, labo ML)
tests/         unitaire + intégration + anti-fuite + golden + groundedness
config/        config.yaml (toutes les hyperparamètres)
experiments/   eval_results.json, ope_results.json (chiffres réels des runs)
artifacts/     scores_*.npz, facteurs, index
```

## Points clés
- **Zéro fuite** : split strict par timestamp ; chaque modèle n'entraîne que sur
  le train ; `tests/test_no_leakage.py` le prouve.
- **Honnêteté** : l'ablation (`experiments/eval_results.json`) montre ce qui
  apporte ou non — aucune métrique inventée.
- **Explications vérifiables** : `src/explain/rag.py` + `tests/test_explain.py`
  garantissent que chaque affirmation cite une source résolvable ; refus sinon.
- **Équité** : métriques par segment + quota tremplin + LinUCB d'exploration.

## Limites connues
- Données synthétiques : résultats à re-valider sur données réelles.
- FAISS peut être indisponible sous certaines politiques Windows → repli
  numpy exact (catalogue 520 items, latence mesurée dans l'API).
- OPE : forte variance sur DR quand le reward model est mal calibré — voir
  `experiments/ope_results.json` et la section dédiée du rapport.

## Ops & production (durcissement)

| Brique | Implémentation | Commande |
|---|---|---|
| Calibration DCN | Isotonic par tête (p_app/p_comp/p_suc), fit sur **val uniquement**, ECE rapporté (`model_dcn_cal.json`) | `make calibrate` (inclus dans `train-stage3`) |
| Cache recommandations | TTL 120 s + invalidation au feedback | automatique dans `/api/recommend` ; stats `/api/cache/stats` |
| Precompute batch | Top-200/ensemble par utilisateur → `artifacts/precomputed_topk.npz` | `make precompute` (cron nocturne en prod) |
| Feedback → boucle | `POST /api/feedback` (SQLite `data/processed/app.db`) ; export CSV pour ré-ingestion | `make feedback-export` |
| Audit trail | Chaque liste servie loguée (user, items, scores, version modèle) — contestabilité RH | `GET /api/lab/audit?user_id=…` |
| Drift PSI | Event mix, popularité, activité (cohorte appariée), mix site — seuils 0.10/0.25 | `make drift` · `GET /api/lab/drift` |
| RBAC + rate limit | Clés API `X-API-Key` (rôles collaborator<manager<ml<admin), `api.auth_required`, token bucket 600/min/IP | config `api.*` ou env `RECSYS_API_KEYS` / `RECSYS_AUTH_REQUIRED=1` |
| Métriques | `/api/metrics` (Prometheus text), `/api/health` (version, calibration, uptime, cache) | — |
| Tests golden | Invariants de serving + non-régression des métriques headline en CI | `pytest tests/test_golden.py` |

### Runbooks
- **NDCG chute après retrain** → comparer `experiments/eval_results.json` au run
  précédent ; si >5 % de baisse, ne pas promouvoir (gate CI via test_golden).
- **Alerte drift (PSI ≥ 0.25)** → `make drift` pour identifier le signal ;
  typiquement dérive de population ou changement de politique d'exposition →
  revue avant retrain, jamais de retrain automatique sur dérive non expliquée.
- **Probabilités DCN irréalistes** → vérifier `model_dcn_cal.json` (ECE) ;
  recalibrer avec `make calibrate` après tout retrain DCN.
- **Latence dégradée** → vérifier `/api/cache/stats` (hit rate) et lancer
  `make precompute` ; en prod migrer le cache vers Redis.
- **Feedback exploitable** → `make feedback-export` produit
  `experiments/feedback_export.csv` à fusionner au flux d'interactions avant
  ré-entraînement (`data/generate.py` ou pipeline d'ingestion réel).

### Écart assumé vers la prod
Vraies données SIRH, OIDC/SSO, vector DB (Qdrant/Weaviate), orchestration
K8s et registry MLflow centralisé restent des chantiers d'intégration —
les points d'extension sont isolés (`src/api/auth.py`, `src/retrieval/index.py`,
`src/api/opsdb.py` → Postgres).

### Boucle d'apprentissage feedback → retrain

```
POST /api/feedback|action  →  SQLite (app.db)
        │
        ▼
py -3.14 -m src.data.ingest_feedback   # mappe labels→events, append interactions_live.pkl
        │                            # feedback ⇒ train_mask=True, holdout val/test gelé
        ▼
make retrain   # = feedback-ingest + train + eval + ope + precompute
```

- **Mapping** : `applied→application(8)`, `relevant/clicked/saved→click(3)`,
  `not_relevant/dismissed→view(1)`, `ignored` ignoré. Propension = 1.0
  (signal certain, pas d'impression organique).
- **Idempotent** : les ids ingérés sont suivis (`feedback_ingested.json`).
- **Holdout préservé** : le split val/test historique reste identique pour
  comparer les runs ; le feedback post-déploiement rejoint le train.
- **Attention** : après `interactions_live.pkl`, il faut retrain avant eval —
  les artefacts existants ne connaissent pas les nouvelles lignes.
  Régénérer les données (`make data`) ⇒ supprimer `interactions_live.pkl`.

### Assistant conversationnel (RAG grounded + reco chat)

`POST /api/chat` — questions en langage naturel, threads persistants
(`chat_threads`/`chat_messages` en SQLite, sidebar historique dans l'UI).
Le LLM **ne décide jamais** :

```
question → intent déterministe (regex IDs USR/PRJ/FRM + mots-clés FR/EN)
         → [si unknown] routage LLM (JSON strict, intents + IDs whitelistés)
         → faits vérifiés produits par NOTRE stack (même pipeline que
           /recommend, /explain, /match, /simulate, /lab/segments, catalogue)
         → LLM reformule les faits (provider configurable)
         → post-validation : tout ID cité doit exister dans les faits
           (élargie aux entités du contexte de conversation)
         → sinon fallback template déterministe
```

- **11 intents** : `explain`, `reco_user`, `match`, `simulate`, `compare`,
  `equity`, `path`, `search`, `stats`, `followup`, `help` — multi-intent
  supporté (`explain+reco_user` sur questions composées).
- **Dialog state** : mémoire d'entités par thread (`last_user`,
  `last_project`) → anaphores résolues (« simule ce projet », « compare-le
  avec USR-0009 »). Résumés rolling LLM au-delà de 12 messages.
- **RBAC** : `equity`/`simulate` réservés manager+ quand l'auth est activée ;
  le chat respecte `guard` comme les endpoints REST.
- **Providers** (`config.llm`) : `openai_compat` (Groq `api.groq.com`, xAI,
  OpenAI — clé dans env `LLM_API_KEY`, jamais dans git) ou `ollama`
  (local, données RH qui ne sortent pas — **défaut prod recommandé**).
- **Garde-fous** : validation des IDs sur chaque réponse LLM, audit de
  chaque question (`audit_log`), feedback 👍/👎 (`POST /api/chat/feedback`),
  métriques `chat_requests_total{intent,llm}`, rate-limit global,
  `GET /api/chat/status` pour l'UI (badge LLM vs templates).
- **Fallback** : provider down / clé absente / réponse invalide → templates ;
  le chat ne tombe jamais. Streaming volontairement absent : la
  post-validation exige le texte complet avant affichage.
- **⚠️ Conformité** : `openai_compat` envoie les faits (données collaborateurs)
  à un tiers — à n'activer qu'après validation DPO. Préférer `ollama` en prod.
- UI : onglet « ✦ Assistant » (sidebar historique, suggestions, IDs cliquables
  vers fiches projets, sources citées, copie, feedback).

## Licence
Projet de démonstration — données 100 % synthétiques. Licence à définir
(MIT recommandé pour un portfolio ; confidentiel si usage interne entreprise).
