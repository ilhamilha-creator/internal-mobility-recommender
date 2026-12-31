# Phase 0 — Architecture & Plan du projet

**Projet** : Moteur intelligent de mobilité interne, d'upskilling et de matching de projets internes (HR Tech / EdTech B2B).
**Dépôt** : `C:\Users\admin\intern-mobility-recsys`
**Date** : 2026-12-21 — Phase 0 livrée, en attente de validation avant Phase 1.

---

## 1. Architecture globale

Pipeline de recommandation en 2 étapes (production-ready) :

```
┌─────────────────────────────────────────────────────────────────────┐
│                              DONNÉES                                  │
│  Générateur synthétique seedé ──► Parquet/SQLite ──► Split temporel   │
│  (Collaborateur, Compétence, Formation, Projet, Interactions)        │
└──────────────┬──────────────────────────────────┬───────────────────┘
               │ features                         │ graphe hétérogène
               ▼                                  ▼
┌──────────────────────────┐        ┌──────────────────────────────┐
│   ÉTAPE 1 — RETRIEVAL    │        │   ÉTAPE 1 — RETRIEVAL        │
│  • Popularité (baseline) │        │  • Content-Based (embeddings)│
│  • Content-Based / TF-IDF│        │  • ALS implicite            │
│  • ALS implicite         │        │  • Two-Tower + FAISS/HNSW    │
│  • Two-Tower + FAISS     │        │  • LightGCN (scores graphe)  │
│  • LightGCN              │        │                              │
│  → candidats top-N (200) │        │  → candidats top-N (200)     │
└──────────────┬───────────┘        └──────────────┬───────────────┘
               └───────────────┬───────────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│   ÉTAPE 2 — RANKING (multi-tâche DCN-v2)                              │
│   Features : embeddings, similarité compétences, contexte projet,     │
│   signaux séquentiels SASRec, stats utilisateur.                      │
│   Têtes : P(candidature), P(formation complétée), P(succès affectation)│
└──────────────┬──────────────────────────────────────────────────────┘
               ▼
┌─────────────────────────────────────────────────────────────────────┐
│   ÉTAPE 3 — EXPLORATION & RE-RANKING                                  │
│   • LinUCB : injection/exploration contextuelle (epsilon décroissant) │
│   • MMR + contrainte équité : quota « projets tremplin » par segment  │
│   • Cohérence avec le parcours SASRec (bonus continuité)              │
└──────────────┬──────────────────────────────────────────────────────┘
               ▼
┌─────────────────────────────────────────────────────────────────────┐
│   EXPLICATIONS — RAG structuré vérifiable                             │
│   Chaque affirmation cite un (type, id) du graphe/catalogue.          │
│   Vérificateur de groundedness : refus si preuve absente.             │
└─────────────────────────────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────────────┐
│   API FastAPI  ──►  Web React/Vite/TS/Tailwind  ──►  Rapport PDF      │
│   (auth simulée, 3 rôles : collaborateur / RH / ML lab)               │
└─────────────────────────────────────────────────────────────────────┘
```

### Décisions d'architecture et alternatives écartées

| Décision | Choix | Alternative écartée | Justification |
|---|---|---|---|
| Langage / stack ML | Python 3.11+, PyTorch | TensorFlow, sklearn seul | PyTorch pour LightGCN/SASRec/DCN/LinUCB ; écosystème homogène. |
| Voisins collaboratifs | **Écartés en prod** | item-KNN / user-KNN | Le brief l'interdit : CF pur par voisinage = pas de scaling, pas d'apprentissage de représentations. Conservé uniquement en baseline d'ablation si coût marginal nul. |
| Retrieval | Two-Tower + index HNSW | Scoring exhaustif | Coût O(catalogue) inacceptable en prod ; on mesurera recall@retrieval vs scoring exhaustif pour quantifier la perte. |
| Index vectoriel | FAISS (HNSW ou IVF) | Annoy, brute-force | Standard industrie, déjà dans l'écosystème PyTorch ; fallback HNSW si build Windows pose problème. |
| Serveur LLM / RAG | **RAG structuré maison** (templates + retrieval sur graphe) | Appel LLM externe | Aucune dépendance externe imposée ; le « LLM » est remplacé par un générateur de phrases contraint + vérificateur de groundedness — plus auditable, reproductible, et c'est le cœur de la valeur « explications vérifiables ». |
| Expériences | MLflow (tracking léger) | W&B, MLflow server | `mlflow` en mode local fichier ; zéro infra. |
| Backend API | FastAPI + SQLite | Postgres | SQLite suffit à l'échelle synthétique (~10⁵ interactions) ; le schéma reste compatible Postgres (SQL standard, migrations Alembic). |
| Frontend | React + Vite + TS + Tailwind + shadcn/ui | Streamlit | Brief impose React ; Streamlit écarté (UI limitée pour 3 rôles + graphe interactif). |
| Conteneurisation | docker-compose (api, web, mlflow) | K8s | Volontairement sobre ; documente le chemin de prod. |

---

## 2. Schéma des données

### 2.1 Schéma relationnel (SQLite, migrations SQL)

```sql
competence (
  competence_id   TEXT PK,          -- 'sk.python', hiérarchie via parent_id
  parent_id       TEXT NULL,        -- taxonomie : domaine > famille > compétence
  name            TEXT, level       INTEGER,
  embedding       BLOB              -- vectoriel figé (pour similarité)
)
competence_link (                   -- relations de proximité (prérequis / compléments)
  competence_id  TEXT, related_id   TEXT, relation TEXT,  -- 'prereq'|'complement'
  strength       REAL,
  PRIMARY KEY (competence_id, related_id, relation)
)
formation (
  formation_id   TEXT PK, title TEXT, provider TEXT,
  duration_h     INTEGER, level TEXT,           -- 'debutant'..'expert'
  target_competences TEXT (JSON), prerequisites TEXT (JSON),
  embedding      BLOB, popularity REAL, created_at DATE
)
projet (
  projet_id      TEXT PK, title TEXT, description TEXT,
  required_competences TEXT (JSON),                -- {comp_id: niveau_requis 1-5}
  status         TEXT,                              -- 'ouvert'|'pourvu'|'tremplin'
  is_tremplin    INTEGER,                           -- quota équité
  team_size      INTEGER, start_date DATE, end_date DATE,
  embedding      BLOB, popularity REAL, segment_site TEXT
)
collaborateur (
  collaborateur_id TEXT PK, name TEXT, site TEXT,   -- segment sensible simulé
  seniority_months INTEGER, gender_sim TEXT,        -- 'F'|'M'|'NB' (simulé, documenté)
  skills_level    TEXT (JSON),                      -- {comp_id: niveau 0-5}
  embedding       BLOB, created_at DATE
)
interaction (                        -- TOUS les signaux horodatés
  interaction_id INTEGER PK, collaborateur_id TEXT, item_type TEXT,
  -- 'project' | 'formation' | 'competence'
  item_id TEXT, event_type TEXT,     -- voir échelle de signaux §3
  timestamp  INTEGER (epoch),        -- strictement croissant
  position    INTEGER,               -- biais de position (1 = premier affiché)
  propensity  REAL,                  -- pour OPE : P(action | politique de log)
  reward      REAL,                  -- succès/échec si affectation
  context     TEXT (JSON)            -- features contextuelles (jour, segment…)
)
affectation (                        -- issue des interactions 'assignment'
  affectation_id INTEGER PK, collaborateur_id TEXT, projet_id TEXT,
  start_date DATE, outcome TEXT       -- 'success'|'partial'|'failure'
)
```

### 2.2 Graphe hétérogène (pour LightGCN / Two-Tower / RAG)

```
Nœuds :  Collaborateur (U) · Projet (P) · Formation (F) · Compétence (C)
Arêtes :
  U─P   interaction (vue/clic/candidature/affectation, pondérée, datée)
  U─F   interaction (vue/complétion formation)
  U─C   possède (niveau, daté → ordre d'acquisition)
  P─C   requiert (poids = niveau requis)
  F─C   enseigne (poids)
  C─C   prereq / complement (poids)
  P─F   prérequis formation recommandé (optionnel)
```

### 2.3 Générateur synthétique — corruption volontaire documentée

- **Popularité en loi de puissance** sur projets/formations (α ≈ 1.1, calibré pour que top-10 % capte ~60 % des interactions).
- **Biais de position** : P(interaction) *= exp(-0,35·(position-1)) — mimique un écran qui sur-expose le haut de liste.
- **Cold start** : ~15 % utilisateurs et ~10 % projets avec < 3 interactions ; projets « tremplin » volontairement sous-exposés.
- **Dérive temporelle** : 3 « régimes » (restructuration → croissance → stabilisation) avec popularité des items et distribution des compétences requises qui dérivent ; la fenêtre test reflète le dernier régime.
- **Groupes sensibles** : `site` (3 sites), `seniority_months` (3 tranches), `gender_sim` (simulé, documenté comme artefact de test d'équité — aucune donnée réelle).
- **Propensités** : politique de logging = softmax sur (popularité + bruit) → permet IPS/DR en OPE.
- **Data card** : `docs/DATA_CARD.md` (provenance, biais injectés, usage autorisé/interdit, RGPD — données 100 % synthétiques).

---

## 3. Périmètre algorithmique — rôle de chaque brique

| Brique | Rôle précis | Ce qu'elle ne fait PAS |
|---|---|---|
| Popularité / règles métier | Baseline naïf + plancher de qualité | Pas de personnalisation |
| Content-Based (embeddings texte/compétences) | Cold-start utilisateurs & projets ; similarité sur compétences/formations/fiches | Ignore le comportement |
| ALS implicite | Point de comparaison factorisation ; signaux pondérés clic<candidature<complétion<affectation | Pas de contexte ni séquence |
| LightGCN | Propagation sur graphe hétérogène (U/P/F/C) ; capture transitivité compétences | Coût d'entraînement ×5 vs Two-Tower → comparé honnêtement |
| Two-Tower + FAISS | Retrieval dense : encode user (compétences+niveau+trajet) / item (fiche+compétences requises) | Pas de ranking fin (pas de features croisées) |
| SASRec | Causal attention sur trajectoires ordonnées (formations complétées, projets, compétences acquises par date) | Ne modélise pas le matching explicite |
| DCN-v2 multi-tâche | Ranking final : P(candidature), P(complétion formation), P(succès affectation) ; features croisées explicites | — |
| LinUCB | Exploration contextuelle en re-ranking : bonus d'incertitude sur segments sous-exposés | Pas un modèle de ranking |
| MMR + quota équité | Diversité intra-liste + quota « tremplin » par segment | Contrainte dure, pas un score |
| RAG vérifiable | Explications : chaque phrase → citation (type,id) ; groundedness vérifiée ; refus si absent | Pas de LLM libre → pas d'hallucination possible par construction |

**Échelle de signaux** (pondération implicite) : vue=1, clic=3, candidature=8, complétion formation=12, candidature acceptée=15, affectation réussie=25, échec=−5 (négatif).

---

## 4. Protocole d'évaluation

- **Split temporel strict** : train < val < test par timestamp (ex. 70/15/15), test = dernier régime. `tests/test_no_leakage.py` vérifie : max(train.ts) < min(val.ts) < min(test.ts) sur TOUS les items, et qu'aucun item du test n'apparaît dans les features train.
- **Métriques** : NDCG@{5,10,20}, Recall@{5,10,20}, MRR, Coverage@K, Gini, α-nDCG (diversité), par segment (cold/hot, site, seniority, gender_sim).
- **Ablation** : baseline → +content → +ALS → +LightGCN/Two-Tower → +SASRec → +DCN-v2 → +LinUCB → +re-ranking. Chaque étape = même protocole, 3 seeds, IC bootstrap 95 %.
- **OPE** : IPS auto-normalisé + Doubly Robust, politique de logging propensiste enregistrée dans `interaction.propensity`. Sanity check : OPE doit classer les modèles dans le même ordre que l'online-split (corrélation de rang rapportée).
- **Latence** : p50/p95 de l'endpoint `/recommend` (retrieval HNSW + ranking batché).

---

## 5. Arborescence du dépôt

```
intern-mobility-recsys/
├── pyproject.toml / requirements*.txt / Makefile / docker-compose.yml
├── config/                  # YAML : data, model, train, eval, api
├── src/
│   ├── data/                # generator, schema, split, stats, data_card
│   ├── features/            # feature store léger, séquences, embeddings
│   ├── models/              # content, als, lightgcn, two_tower, sasrec, dcn
│   ├── retrieval/           # index FAISS/HNSW, candidate generation
│   ├── ranking/             # DCN-v2 multi-tâche, pointwise/pairwise
│   ├── rerank/              # LinUCB, MMR, équité
│   ├── explain/             # RAG structuré + vérificateur groundedness
│   ├── eval/                # métriques, bootstrap, ablation, OPE
│   ├── api/                 # FastAPI : /recommend, /match, /explain, /lab/*
│   └── report/              # génération PDF (WeasyPrint/HTML)
├── web/                     # React + Vite + TS + Tailwind + shadcn/ui
│   ├── src/{pages,components,api,i18n}
├── tests/                   # unit, integration, no-leakage, groundedness
├── experiments/             # sorties MLflow + artifacts par run
├── report/                  # template HTML→PDF + figures générées
└── docs/                    # DATA_CARD, ARCHITECTURE, RUNBOOK
```

---

## 6. Plan par phases & risques

| Phase | Contenu | Validation |
|---|---|---|
| **0** ✅ | Ce document | ← en attente |
| 1 | Générateur + split + baselines + eval | `make data && make eval-baselines` |
| 2 | Content-Based, ALS, LightGCN, Two-Tower + index | `make train-stage2` + métriques |
| 3 | SASRec, DCN-v2, pipeline 2 étapes | `make train-stage3` |
| 4 | LinUCB, re-ranking équité, RAG vérifiable | `make train-stage4` + taux groundedness |
| 5 | Ablation complète, OPE, analyse d'erreurs | `make ablation` |
| 6 | API FastAPI + UI React (3 écrans) | `make app` + tests E2E légers |
| 7 | Rapport PDF + README + reproduction | `make report` |

**Risques identifiés**

| Risque | Mitigation |
|---|---|
| Windows + PyTorch/FAISS : wheels manquants ou lents | Docker comme chemin principal ; CPU-only PyTorch ; fallback index HNSW via `hnswlib` si FAISS bloque. |
| Périmètre énorme → dilution | Ordre strict des phases ; chaque phase livre du mesurable ; honnêteté : si un modèle n'apporte rien, l'ablation le montre. |
| LightGCN coûteux à l'échelle choisie | Graphe sparse PyTorch ; embeddings 64-d ; early-stop sur val NDCG. |
| Groundedness « trop facile » avec templates | Le vérificateur valide (type,id) ∈ graphe + cohérence numérique (ex. « niveau 4 » ⇒ skills_level réel) — test dédié. |
| OPE peu fiable si propensions mal calibrées | Propension = softmax connu du générateur → controle ; on rapporte aussi l'écart OPE vs offline-split. |
| i18n + accessibilité = coût caché | i18next dès le premier composant ; skeletons + contrastes AA vérifiés sur palette dès Phase 6. |
| Rapport PDF « chiffres inventés » | Tous les tableaux injectés depuis `experiments/metrics.json` produits par les runs ; build LaTeX/HTML échoue si une métrique manque. |

---

## 7. Critères de « terminé » (rappel)

`make setup && make data && make train && make eval && make app && make report` de bout en bout ; tests verts ; ablation chiffrée avec IC ; explications 100 % ancrées (vérifiées par test) ; UI fonctionnelle sur API réelle ; PDF généré automatiquement.

---

**STOP — Phase 0 terminée. J'attends votre validation (ou corrections sur : nommage, stack, périmètre d'échelle des données, choix RAG maison vs LLM externe) avant de lancer la Phase 1.**
