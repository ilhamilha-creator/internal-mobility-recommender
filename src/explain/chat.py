"""Conversational assistant: intent routing → verified facts → LLM phrasing.

Architecture (enterprise pattern — the LLM never decides):
  1. `classify` maps the question to a deterministic intent (regex on our
     real ID schemes + FR/EN keywords). No LLM involved in understanding.
  2. The intent's fact-builder queries OUR stack (recommend pipeline, DCN
     match, RAG explainer, catalog) → a `facts` dict + `sources`.
  3. If Ollama is up, `llm.generate` rewrites the facts in natural language;
     `validate_answer` re-checks every ID cited against the facts. On any
     failure → deterministic template answer. The chat never goes down
     because the LLM did.
"""
from __future__ import annotations

import re
import time

from src.explain import llm
from src.explain.rag import explain_user_project

ID_RE = re.compile(r"\b(?:USR|PRJ|FRM)-\d+\b")

# contextual anchors that legitimately refer to the previous turn
_ANCHOR_RE = re.compile(
    r"ça|ceci|cela|cette?s?\b|le même|la même|aussi|encore|pareil|"
    r"vraiment|sûr|certain|et si|alors|donc|mais|pourquoi|comment|"
    r"\bet\b|le meilleur|la meilleure|le pire|même projet|même utilisateur",
    re.I)

_PATTERNS = [
    ("explain", re.compile(r"pourquoi|why\b|expliq|explique|raisons?|because", re.I)),
    ("compare", re.compile(r"compar|\bvs\b|versus|diff[eé]rence entre|lequel|laquelle|entre USR", re.I)),
    ("equity", re.compile(r"[ée]quit|disparit|genre|femme|homme|segment|biais|fairness|repr[eé]sentation", re.I)),
    ("simulate", re.compile(r"simule|simulation|affecte\b|si on affecte|"
                            r"va[- ]t[- ]il r[eé]ussir|chance de r[eé]ussite|"
                            r"r[eé]ussir sur|ad[ée]quation|marchera", re.I)),
    ("match", re.compile(r"\bmatch\w*|matche\w*|compatible|ad[eé]qu|adapte|correspond|ça colle|fit\b", re.I)),
    ("reco", re.compile(r"recommand|suggest|projets? pour|mobilit|que faire|next step|pour moi|meilleur", re.I)),
    ("path", re.compile(r"parcours|devenir|monter en|learning|skill|formation.*(pour|afin)|certif", re.I)),
    ("stats", re.compile(r"combien|how many|stat|chiffre|volume|r[eé]partition|combien de", re.I)),
    ("search", re.compile(r"cherche|search|trouve|find\b|liste|montre|affiche|formations?|projets?", re.I)),
    ("help", re.compile(r"^(salut|hello|hi|bonjour|bonsoir|aide|help|coucou|yo)\b", re.I)),
]


def _extract_ids(text: str) -> list[str]:
    return ID_RE.findall(text)


def classify(question: str) -> tuple[str, list[str]]:
    """Return (intent, found_ids). Order: explicit IDs + strongest keyword."""
    ids = _extract_ids(question)
    for intent, pat in _PATTERNS:
        if pat.search(question):
            return intent, ids
    # bare "USR-… PRJ-…" with no keyword → explain the pair (richest answer)
    if any(i.startswith("USR-") for i in ids) and any(i.startswith("PRJ-") for i in ids):
        return "explain", ids
    if any(i.startswith("PRJ-") for i in ids):
        return "match", ids
    return "unknown", ids


def _dialog_state(history: list[dict] | None) -> dict:
    """Conversation memory: last-mentioned entities across turns.

    Scans persisted message facts + texts for USR/PRJ/FRM ids — the LAST
    occurrence wins, mirroring how a human carries referents forward
    (« et ses projets ? » → the user from the previous turn).
    """
    st = {"user": None, "project": None}
    for m in history or []:
        blob = m.get("text", "")
        f = m.get("facts")
        if f:
            import json as _json
            try:
                blob += " " + _json.dumps(f, ensure_ascii=False)
            except Exception:
                pass
        for iid in ID_RE.findall(blob):
            if iid.startswith("USR-"):
                st["user"] = iid
            elif iid.startswith("PRJ-"):
                st["project"] = iid
    return st


class ChatEngine:
    """Answers grounded questions. Dependencies injected by the API layer so
    the chat reuses the *same* serving path as the REST endpoints."""

    def __init__(self, cfg: dict, ds, store, *,
                 reco_fn, path_fn, match_fn, sim_fn=None, seg_fn=None):
        self.cfg = cfg
        self.ds = ds
        self.store = store
        self.reco_fn = reco_fn      # (user_id, k) -> {"items":[{item_id,title,...}]}
        self.path_fn = path_fn      # (user_id, project_id|None, k) -> {"path":[...]}
        self.match_fn = match_fn    # (project_id, k) -> {"candidates":[...]}
        self.sim_fn = sim_fn        # (user_id, project_id) -> simulate() payload
        self.seg_fn = seg_fn        # () -> lab_segments() payload (equity)
        # catalog for search/stats — built once
        self._catalog = []
        comp_names = {c: str(c).split(".")[-1].replace("_", " ")
                      for c in store.comp_ids}
        pops = ds.projects.set_index("projet_id")["popularity"].to_dict()

        def _entry(iid, title, typ, tremplin, comp_dict, pop):
            names = [comp_names.get(str(c), str(c)) for c in comp_dict]
            # raw comp ids ("sk.llm_genai.rag") also searchable — « rag »,
            # « kafka », « dbt » match even when the display name differs
            raw = " ".join(str(c) for c in comp_dict)
            return dict(id=iid, title=title, type=typ, is_tremplin=tremplin,
                        comps=names, hay=f"{title} {' '.join(names)} {raw}".lower(),
                        pop=pop)

        for _, r in ds.projects.iterrows():
            self._catalog.append(_entry(
                r.projet_id, r.title, "project", bool(r.is_tremplin),
                r.required_competences, float(pops.get(r.projet_id, 0))))
        for _, r in ds.formations.iterrows():
            self._catalog.append(_entry(
                r.formation_id, r.title, "formation", False,
                r.target_competences, 0.0))
        self._llm_ok = llm.available(cfg)

    # ---------------- fact builders ----------------

    @staticmethod
    def _pick(ids: list[str], prefix: str, dlg: dict | None, key: str) -> str | None:
        """Explicit ID first, else the entity carried by dialog state."""
        for i in ids:
            if i.startswith(prefix):
                return i
        return (dlg or {}).get(key)

    def _f_reco(self, q: str, ids: list[str], ctx_user: str | None = None,
                role: str = "collaborator", dlg: dict | None = None) -> dict | None:
        uid = ctx_user or self._pick(ids, "USR-", dlg, "user")
        if not uid or self.store.user_index(uid) is None:
            return None
        rec = self.reco_fn(uid, 5)
        u = self.ds.users[self.ds.users.collaborateur_id == uid].iloc[0]
        return dict(
            intent="reco_user",
            template=(f"Top recommandations pour {u.name} ({uid}) : "
                      + ", ".join(f"{i['title']} [{i['item_id']}]" for i in rec["items"][:5])
                      + ". Utilisez /recommend pour la liste détaillée."),
            facts=dict(
                user=dict(id=uid, name=u.name, site=u.site,
                          seniority_months=int(u.seniority_months)),
                recommendations=[dict(id=i["item_id"], title=i["title"],
                                      type=i["type"], coverage=i["coverage"],
                                      badges=i.get("badges", []))
                                 for i in rec["items"][:5]],
                note="Scores produits par l'ensemble ML (content+ALS+LightGCN+TwoTower+SASRec) + LinUCB + MMR.",
            ),
            sources=[("recommend", uid), ("user", uid)],
        )

    def _f_explain(self, q: str, ids: list[str], ctx_user=None, role="collaborator", dlg: dict | None = None) -> dict | None:
        us = [i for i in ids if i.startswith("USR-")]
        ps = [i for i in ids if i.startswith("PRJ-")]
        if not us and dlg and dlg.get("user"):
            us = [dlg["user"]]
        if not ps and dlg and dlg.get("project"):
            ps = [dlg["project"]]
        if not us or not ps:
            return None
        uid, pid = us[0], ps[0]
        if self.store.user_index(uid) is None or pid not in self.store.iidx:
            return None
        out = explain_user_project(self.cfg, uid, pid)
        if out.get("refused"):
            return dict(intent="explain",
                        template="Je n'ai pas assez d'éléments vérifiables pour expliquer ce couple user/projet.",
                        facts=dict(refusal=out["reason"]), sources=[])
        claims = [c["text"] for c in out["claims"]]
        cov = out.get("coverage", {})
        return dict(
            intent="explain",
            template="Explication pour " + uid + " → " + pid + " : " + " ".join(claims[:4]),
            facts=dict(user=uid, project=pid, coverage=cov, verified_claims=claims[:8]),
            sources=[(c[0], c[1]) for cl in out["claims"][:8] for c in cl["citations"][:1]],
        )

    def _f_match(self, q: str, ids: list[str], ctx_user=None, role="collaborator", dlg: dict | None = None) -> dict | None:
        ps = [i for i in ids if i.startswith("PRJ-")]
        if not ps and dlg and dlg.get("project"):
            ps = [dlg["project"]]
        if not ps or ps[0] not in self.store.iidx:
            return None
        pid = ps[0]
        m = self.match_fn(pid, 5)
        cands = [dict(id=c["user_id"], name=c["name"], site=c["site"],
                      coverage=c["coverage"],
                      p_success=round(c.get("p_success") or 0, 3))
                 for c in m["candidates"][:5]]
        return dict(
            intent="match",
            template=f"{len(cands)} candidats classés pour {m['title']} : "
                     + ", ".join(f"{c['name']} ({c['coverage']:.0%} couverture)" for c in cands[:5]),
            facts=dict(project=dict(id=pid, title=m["title"]), top_candidates=cands,
                       model="DCN-v2 multi-têtes, probabilités calibrées (isotonic)"),
            sources=[("match", pid)],
        )

    def _f_search(self, q: str, ids: list[str], ctx_user=None, role="collaborator", dlg: dict | None = None) -> dict:
        terms = [w.lower() for w in re.findall(r"[a-zA-ZÀ-ÿ]{3,}", q)
                 if w.lower() not in
                 {"pour", "les", "des", "une", "avec", "sur", "qui", "que", "est",
                  "sont", "projet", "projets", "formation", "formations", "cherche",
                  "trouve", "montre", "liste", "affiche", "vous", "votre", "mon",
                  "mes", "quel", "quelle", "comment", "dans", "plus", "tout"}]
        scored = []
        for it in self._catalog:
            hits = sum(1 for t in terms if t in it["hay"])
            if hits:
                scored.append((hits, it))
        scored.sort(key=lambda x: (-x[0], -x[1]["pop"]))
        top = [it for _, it in scored[:8]]
        if not top:
            return dict(intent="search",
                        template="Aucun projet ou formation ne correspond à ces critères dans le catalogue.",
                        facts=dict(query=q, results=[]), sources=[])
        return dict(
            intent="search",
            template=f"{len(top)} résultat(s) : "
                     + ", ".join(f"{i['title']} [{i['id']}]" for i in top[:5]),
            facts=dict(query=q, results=[dict(id=i["id"], title=i["title"],
                                               type=i["type"], competences=i["comps"][:5])
                                          for i in top]),
            sources=[("catalog", i["id"]) for i in top[:8]],
        )

    def _f_stats(self, q: str, ids: list[str], ctx_user=None, role="collaborator", dlg: dict | None = None) -> dict:
        n_users = len(self.ds.users); n_proj = len(self.ds.projects)
        n_frm = len(self.ds.formations)
        n_trem = int(self.ds.projects.is_tremplin.sum()) if "is_tremplin" in self.ds.projects else 0
        n_int = len(self.ds.interactions)
        return dict(
            intent="stats",
            template=(f"Catalogue : {n_users} collaborateurs, {n_proj} projets "
                      f"({n_trem} tremplin), {n_frm} formations, {n_int} interactions."),
            facts=dict(collaborators=n_users, projects=n_proj, tremplin_projects=n_trem,
                       formations=n_frm, interactions=n_int),
            sources=[("dataset", "stats")],
        )

    def _f_path(self, q: str, ids: list[str], ctx_user: str | None = None,
                role: str = "collaborator", dlg: dict | None = None) -> dict | None:
        uid = ctx_user or self._pick(ids, "USR-", dlg, "user")
        if not uid or self.store.user_index(uid) is None:
            return None
        pid = next((i for i in ids if i.startswith("PRJ-")), None) or \
            (dlg or {}).get("project")
        p = self.path_fn(uid, pid, 6)
        steps = [dict(id=s.get("formation_id"), title=s.get("title", "?"),
                      competence=s.get("competence_name"), gap=s.get("gap"),
                      duration_h=s.get("duration_h"))
                 for s in p.get("path", [])[:6]]
        if not steps:
            return None
        return dict(
            intent="path",
            template=f"Parcours proposé pour {uid} : "
                     + " → ".join(s["title"] for s in steps),
            facts=dict(user=uid, target_project=pid, ordered_steps=steps,
                       rule="ordonnancement greedy par écart de compétences (prérequis d'abord)"),
            sources=[("learning_path", uid)],
        )

    # ---------------- answer assembly ----------------

    def _coverage(self, ui: int, ii: int) -> float:
        req, have = self.store.item_comp[ii], self.store.user_comp[ui]
        mask = req > 0
        if mask.sum() == 0:
            return 0.0
        return float(((have[mask] * 5) >= (req[mask] * 5)).mean())

    def _f_simulate(self, q: str, ids: list[str], ctx_user: str | None = None,
                    role: str = "collaborator", dlg: dict | None = None) -> dict | None:
        """« si j'affecte USR-X à PRJ-Y, ça marche ? » → DCN calibrated probs."""
        us = [i for i in ids if i.startswith("USR-")]
        ps = [i for i in ids if i.startswith("PRJ-")]
        uid = ctx_user or (us[0] if us else None) or (dlg or {}).get("user")
        pid = (ps[0] if ps else None) or (dlg or {}).get("project")
        if not uid or not pid or self.sim_fn is None:
            return None
        if self.store.user_index(uid) is None or pid not in self.store.iidx:
            return None
        if role == "collaborator" and ctx_user and uid != ctx_user:
            return dict(intent="simulate",
                        template="Vous ne pouvez simuler que votre propre profil.",
                        facts={}, sources=[])
        s = self.sim_fn(uid, pid)
        ui, ii = self.store.user_index(uid), self.store.iidx[pid]
        gaps = s.get("missing_competences", [])[:5]
        def pct(v):
            return f"{v:.0%}" if isinstance(v, (int, float)) else "n/a"
        return dict(
            intent="simulate",
            template=(f"Simulation {uid} → {pid} : P(candidature) "
                      f"{pct(s.get('p_application'))}, P(complétion) "
                      f"{pct(s.get('p_completion'))}, P(succès) "
                      f"{pct(s.get('p_success'))}, couverture "
                      f"{self._coverage(ui, ii):.0%}."),
            facts=dict(user=uid, project=pid,
                       p_application=s.get("p_application"),
                       p_completion=s.get("p_completion"),
                       p_success=s.get("p_success"),
                       coverage=round(self._coverage(ui, ii), 3),
                       missing_competences=gaps,
                       model="DCN-v2 multi-têtes, probabilités calibrées (isotonic)"),
            sources=[("simulate", f"{uid}/{pid}"), ("user", uid), ("project", pid)],
        )

    def _f_equity(self, q: str, ids: list[str], ctx_user: str | None = None,
                  role: str = "collaborator", dlg: dict | None = None) -> dict:
        """« équité par genre/site ? » → segment outcomes (HR/ML only)."""
        if role not in ("manager", "ml", "admin") or self.seg_fn is None:
            return dict(intent="equity",
                        template=("Les indicateurs d'équité par segment sont "
                                  "réservés aux rôles RH et ML."),
                        facts={}, sources=[])
        data = self.seg_fn()
        lines = []
        for seg, entries in data.items():
            for k, v in list(entries.items())[:4]:
                lines.append(f"{seg}={k}: {v['success_rate']:.0%} succès "
                             f"(n={v['n']})")
        return dict(
            intent="equity",
            template="Équité — taux de succès par segment : " + "; ".join(lines[:8]),
            facts=dict(segments=data,
                       note="Taux de succès sur affectations passées, par segment."),
            sources=[("segments", "affectations")],
        )

    def _f_compare(self, q: str, ids: list[str], ctx_user: str | None = None,
                   role: str = "collaborator", dlg: dict | None = None) -> dict | None:
        """« compare USR-A et USR-B (pour PRJ-X) » → side-by-side facts."""
        us = [i for i in ids if i.startswith("USR-")][:3]
        # anaphora: « compare-le avec USR-0009 » → dlg user + explicit id
        if len(us) == 1 and dlg and dlg.get("user") and dlg["user"] not in us:
            us = [dlg["user"]] + us
        if len(us) < 2:
            return None
        pid = next((i for i in ids if i.startswith("PRJ-")), None) or \
            (dlg or {}).get("project")
        suc = self.store.scores.get("dcn_p_suc")
        rows = []
        for uid in us:
            ui = self.store.user_index(uid)
            if ui is None:
                continue
            u = self.ds.users[self.ds.users.collaborateur_id == uid]
            if u.empty:
                continue
            u = u.iloc[0]
            cov = psuc = None
            if pid and pid in self.store.iidx:
                ii = self.store.iidx[pid]
                cov = round(self._coverage(ui, ii), 3)
                psuc = round(float(suc[ui, ii]), 3) if suc is not None else None
            rows.append(dict(id=uid, name=str(u.name) if u.name is not None else uid,
                             site=u.site,
                             seniority_months=int(u.seniority_months),
                             n_skills=len(u.skills_level),
                             coverage=cov, p_success=psuc))
        if len(rows) < 2:
            return None
        names = " vs ".join(r["name"] for r in rows)
        tpl = f"Comparaison {names}"
        if pid:
            tpl += " pour " + pid + " : " + "; ".join(
                f"{r['name']} couverture {r['coverage']:.0%}"
                if r["coverage"] is not None else r["name"]
                for r in rows)
        else:
            tpl += " : " + "; ".join(
                f"{r['name']} ({r['site']}, {r['n_skills']} compétences)"
                for r in rows)
        return dict(
            intent="compare",
            template=tpl,
            facts=dict(project=pid, candidates=rows),
            sources=[("compare", "|".join(us))] + ([("project", pid)] if pid else []),
        )

    def _f_help(self, q: str, ids: list[str], ctx_user=None, role="collaborator", dlg: dict | None = None) -> dict:
        return dict(
            intent="help",
            template=("Bonjour ! Je suis l'assistant mobilité interne. Je peux : "
                      "expliquer une recommandation (« pourquoi PRJ-0003 pour USR-0005 ? »), "
                      "lister les projets d'un collaborateur (« projets pour USR-0005 »), "
                      "classer les candidats d'un projet (« PRJ-0003 »), simuler une "
                      "affectation (« simule USR-0005 sur PRJ-0003 »), comparer des profils "
                      "(« compare USR-0005 et USR-0007 »), donner des indicateurs d'équité "
                      "(« équité par genre »), chercher dans le catalogue "
                      "(« formations python ») et des statistiques (« combien de projets ? »)."),
            facts=dict(capabilities=["explain", "reco", "match", "search", "stats",
                                     "path", "simulate", "equity", "compare"]),
            sources=[],
        )

    _BUILDERS = {"reco": "_f_reco", "explain": "_f_explain", "match": "_f_match",
                 "search": "_f_search", "stats": "_f_stats", "path": "_f_path",
                 "simulate": "_f_simulate", "equity": "_f_equity",
                 "compare": "_f_compare",
                 "help": "_f_help", "unknown": "_f_help"}

    def answer(self, question: str, *, user_id: str | None = None,
               role: str = "collaborator",
               history: list[dict] | None = None) -> dict:
        t0 = time.time()
        dlg = _dialog_state(history)
        intent, ids = classify(question)

        # LLM routing fallback — regex found nothing → ask the LLM to PROPOSE
        # an intent + entity ids; we validate everything against the catalog
        # before use (LLM proposes, our code disposes).
        if intent == "unknown" and self._llm_ok:
            routed = llm.route(self.cfg, question)
            if routed and routed.get("intent") not in (None, "help"):
                cand = [e for e in (routed.get("user_id"),
                                    routed.get("project_id")) if e]
                valid = [e for e in cand if self._entity_exists(e)]
                intent = routed["intent"]
                ids = ids + [v for v in valid if v not in ids]

        builder = getattr(self, self._BUILDERS.get(intent, "_f_help"))
        try:
            res = builder(question, ids, user_id, role, dlg)
        except Exception:
            res = None
        if res is None:
            # intent needs an entity we don't have → guide the user
            res = dict(intent=intent,
                       template=self._clarify(intent, ids),
                       facts=dict(missing_entity=True), sources=[])
        # follow-up on a previous answer — ONLY when the question is anchored
        # to the context (an entity ID, a pronoun, or a short continuation).
        # A vague question (« est-ce que je suis bon ? ») must NOT inherit the
        # previous turn's facts: a P(success) on one project is not an answer
        # to "am I good?" — that would be grounded but misleading.
        if intent == "unknown":
            anchored = bool(_extract_ids(question)) or bool(_ANCHOR_RE.search(question))
            prev_facts = next((m.get("facts") for m in reversed(history or [])
                               if m.get("facts")), None) if anchored else None
            if prev_facts:
                res = dict(intent="followup",
                           template=("Concernant la réponse précédente, voici les "
                                     "faits vérifiés sur lesquels elle s'appuie."),
                           facts=dict(previous_answer_facts=prev_facts),
                           sources=[("thread", "previous_turn")])
        # compound questions: a second data intent in the same sentence
        # (« formations python pour USR-0011 » → search + path).
        # Secondary restricted to data intents — search/stats/help add noise.
        _SECONDARY = {"explain", "match", "simulate", "compare", "equity",
                      "reco", "path"}
        second = next((it for it, pat in _PATTERNS
                       if it != intent and it in _SECONDARY and pat.search(question)),
                      None)
        if (second and intent != "unknown" and res.get("facts")
                and "missing_entity" not in res["facts"]):
            try:
                res2 = getattr(self, self._BUILDERS[second])(
                    question, ids, user_id, role, dlg)
            except Exception:
                res2 = None
            if res2 and res2.get("facts") and not (
                    res2["intent"] == "search" and not res2["facts"].get("results")):
                res = dict(
                    intent=f"multi:{res['intent']}+{res2['intent']}",
                    template=res["template"] + " " + res2["template"],
                    facts={"part1": res["facts"], "part2": res2["facts"]},
                    sources=(res.get("sources") or []) + (res2.get("sources") or []))
        # LLM phrasing over verified facts — optional, validated, fallback-safe
        text, used_llm, llm_ms = res["template"], False, 0.0
        # IDs already present in conversation history are citable too —
        # the user may legitimately reference an entity from a previous turn.
        extra_ids = set()
        for m in (history or [])[-6:]:
            extra_ids.update(ID_RE.findall(m.get("text", "")))
        # help/clarify answers are deterministic by design — letting the LLM
        # rephrase them turns a greeting into a refusal (system-prompt rule 5).
        if (self._llm_ok and res["facts"]
                and res["intent"] != "help"
                and "missing_entity" not in res["facts"]):
            gen, llm_ms = llm.generate(self.cfg, res["facts"], question,
                                       history=history)
            if gen and self._validate(gen, res["facts"], extra_ids):
                text, used_llm = gen, True
        return dict(
            answer=text, intent=res["intent"], used_llm=used_llm,
            llm_latency_ms=llm_ms,
            sources=[dict(kind=k, ref=str(r)) for k, r in res.get("sources", [])[:10]],
            latency_ms=round((time.time() - t0) * 1000, 1),
            role=role,
            facts=res.get("facts"),
        )

    def _entity_exists(self, eid: str) -> bool:
        if not isinstance(eid, str):
            return False
        if eid.startswith("USR-"):
            return self.store.user_index(eid) is not None
        return eid in self.store.iidx

    def _clarify(self, intent: str, ids: list[str]) -> str:
        if intent == "explain":
            return ("Pour expliquer une recommandation, précisez un utilisateur et un projet, "
                    "ex. « pourquoi PRJ-0003 pour USR-0005 ? ».")
        if intent == "reco":
            return ("Pour des recommandations, précisez un collaborateur, "
                    "ex. « projets pour USR-0005 ».")
        if intent == "match":
            return "Pour le matching, précisez un projet, ex. « PRJ-0003 »."
        if intent == "path":
            return "Pour un parcours, précisez un collaborateur, ex. « parcours pour USR-0005 »."
        if intent == "simulate":
            return ("Pour simuler une affectation, précisez un collaborateur et un projet, "
                    "ex. « USR-0005 sur PRJ-0003 »." )
        if intent == "compare":
            return "Pour comparer, citez au moins deux collaborateurs, ex. « compare USR-0005 et USR-0007 »."
        if intent == "equity":
            return "Les indicateurs d'équité sont réservés aux rôles RH/ML."
        return ("Je peux répondre à des questions sur les projets, formations, "
                "recommandations, matching, simulation, équité et statistiques. "
                "Essayez « projets pour USR-0005 » ou « pourquoi PRJ-0003 pour USR-0005 ? ».")

    @staticmethod
    def _validate(answer: str, facts: dict,
                  extra_ids: set[str] | None = None) -> bool:
        """Every entity ID cited in the LLM answer must exist in the facts (or
        in recent conversation history) — same guarantee as verify_claims,
        applied to free text."""
        import json as _json
        fact_ids = set(ID_RE.findall(_json.dumps(facts, ensure_ascii=False)))
        fact_ids |= extra_ids or set()
        cited = set(ID_RE.findall(answer))
        if cited - fact_ids:
            return False
        return 0 < len(answer) <= 2000
