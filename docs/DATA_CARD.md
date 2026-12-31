# Data Card — Jeu de données synthétique

## Provenance
100 % synthétique, généré par `src/data/generate.py` (seed=42, paramétrable via `config/config.yaml`). Aucune donnée réelle, aucun individu identifiable. `gender_sim` est un artefact de test d'équité — ne pas utiliser en production.

## Entités
- **Competence** (120) : taxonomie domaine > famille > feuille + embeddings 48-d en grappes sémantiques + liens prereq/complement.
- **Formation** (160) : métadonnées (durée, niveau, compétences cibles), popularité loi de puissance.
- **Projet** (360) : compétences requises avec niveaux, flag `is_tremplin` (18 %), site.
- **Collaborateur** (1400) : compétences déclarées (niveaux 1-5), site, ancienneté, genre simulé.
- **Interactions** (~43k) : vues/clics/candidatures/complétions/affectations horodatées avec position, propension et récompense.

## Biais injectés volontairement (documentés)
| Biais | Mécanisme | Usage |
|---|---|---|
| Popularité power-law | α=1.15 sur items | tester la tête longue, coverage, équité |
| Biais de position | exp(-0.35·(pos-1)) | justification du debiasing / OPE |
| Cold start | 15 % users <3 events, 10 % items | évaluer les baselines froides |
| Dérive temporelle | 3 régimes (restructuration→croissance→stabilisation) | valider la robustesse temporelle |
| Groupes sensibles | site (3), ancienneté (3 tranches), genre simulé | métriques d'équité par segment |
| Policy de logging | softmax(popularité+régime) → propensions connues | OPE IPS/DR |

## Découpage
Train 70 % / Val 15 % / Test 15 % **par timestamp** — prouvé sans fuite par `tests/test_no_leakage.py`.

## Usage autorisé / interdit
- Autorisé : recherche, enseignement, benchmark de systèmes de recommandation.
- Interdit : toute décision RH réelle, données de personnes réelles.
