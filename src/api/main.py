"""FastAPI backend — serves the trained pipeline to the web app.

Roles are simulated via ?role= (collaborator | manager | ml); auth is out of
scope for the synthetic demo but the role gates which endpoints make sense.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from src.api import cache as rec_cache
from src.api import opsdb, ratelimit
from src.api.auth import _auth_required, guard, role_dependency
from src.api.store import Store
from src.common import artifacts_path, experiments_path, load_config
from src.data.store import load_dataset
from src.explain.rag import explain_user_project
from src.rerank.mmr import mmr_rerank

cfg = load_config()
store = Store(cfg)
ds = load_dataset(cfg)
opsdb.init_db()
START_TS = time.time()
MODEL_VERSION = "ensemble+linucb+mmr/v1"
ROLE_DEP = role_dependency(cfg)

app = FastAPI(title="Intern Mobility Recommender", version="1.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])


@app.middleware("http")
async def rate_limit_and_metrics(request: Request, call_next):
    ip = request.client.host if request.client else "?"
    if not ratelimit.allow(ip, cfg.get("api", {}).get("rate_limit_per_minute", 600)):
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": "rate limit exceeded"}, status_code=429)
    opsdb.inc_metric("http_requests_total", {"path": request.url.path})
    return await call_next(request)

# item metadata lookups
ITEM_META = {}
for _, r in ds.projects.iterrows():
    ITEM_META[r.projet_id] = dict(title=r.title, type="project",
                                  is_tremplin=bool(r.is_tremplin),
                                  required=r.required_competences,
                                  site=r.segment_site, popularity=float(r.popularity))
for _, r in ds.formations.iterrows():
    ITEM_META[r.formation_id] = dict(title=r.title, type="formation",
                                     is_tremplin=False,
                                     required=r.target_competences,
                                     site=None, popularity=float(r.popularity))
USER_META = {r.collaborateur_id: r for _, r in ds.users.iterrows()}
TRAIN_COUNT = ds.interactions[ds.train_mask].groupby("collaborateur_id").size().to_dict() \
    if ds.train_mask is not None else {}


def _coverage(ui: int, ii: int) -> float:
    req = store.item_comp[ii]
    have = store.user_comp[ui]
    mask = req > 0
    if mask.sum() == 0:
        return 0.0
    return float(((have[mask] * 5) >= (req[mask] * 5)).mean())


def _enrich(ui: int, item_ids: list[str], scores: np.ndarray) -> list[dict]:
    out = []
    for iid, sc in zip(item_ids, scores):
        ii = store.iidx[iid]
        meta = ITEM_META.get(iid, {})
        cov = _coverage(ui, ii)
        badges = []
        if meta.get("is_tremplin"):
            badges.append("tremplin")
        if 0.6 <= cov < 1.0:
            badges.append("presque pret")
        if TRAIN_COUNT.get(store.user_ids[ui], 0) < 3:
            badges.append("cold start")
        out.append(dict(
            item_id=iid, title=meta.get("title", iid), type=meta.get("type"),
            score=float(sc), coverage=round(cov, 3), badges=badges,
            is_tremplin=meta.get("is_tremplin", False),
        ))
    return out


@app.get("/api/health")
def health():
    return {"status": "ok", "users": len(store.user_ids), "items": len(store.item_ids),
            "model_version": MODEL_VERSION, "calibrated": store.calibrated,
            "uptime_s": round(time.time() - START_TS, 1),
            "cache": rec_cache.stats()}


@app.get("/api/meta")
def meta():
    st = experiments_path(cfg, "eval_results.json")
    op = experiments_path(cfg, "ope_results.json")
    return dict(
        n_users=len(store.user_ids), n_items=len(store.item_ids),
        n_competences=len(store.comp_ids),
        eval=str(st) if st.exists() else None,
        ope=str(op) if op.exists() else None,
    )


@app.get("/api/users")
def users(q: str = "", limit: int = 50):
    rows = []
    for uid, r in USER_META.items():
        if q and q.lower() not in uid.lower() and q.lower() not in str(r.name).lower():
            continue
        rows.append(dict(id=uid, name=r.name, site=r.site,
                         seniority_months=int(r.seniority_months),
                         n_interactions=int(TRAIN_COUNT.get(uid, 0)),
                         n_skills=len(r.skills_level)))
        if len(rows) >= limit:
            break
    return rows


@app.get("/api/users/{user_id}")
def user_profile(user_id: str):
    ui = store.user_index(user_id)
    if ui is None:
        raise HTTPException(404, "unknown user")
    r = USER_META[user_id]
    return dict(id=user_id, name=r.name, site=r.site,
                seniority_months=int(r.seniority_months),
                gender_sim=r.gender_sim, skills=r.skills_level,
                train_interactions=int(TRAIN_COUNT.get(user_id, 0)))


@app.get("/api/users/{user_id}/timeline")
def user_timeline(user_id: str, limit: int = Query(30, le=100)):
    ui = store.user_index(user_id)
    if ui is None:
        raise HTTPException(404, "unknown user")
    sub = ds.interactions[ds.interactions.collaborateur_id == user_id] \
        .sort_values("timestamp").tail(limit)
    out = []
    for r in sub.itertuples():
        out.append(dict(
            ts=int(r.timestamp), item_type=r.item_type, item_id=r.item_id,
            event=r.event_type, title=ITEM_META.get(r.item_id, {}).get("title", r.item_id),
        ))
    return out


@app.get("/api/items/{item_id}")
def item_detail(item_id: str, role: str = Depends(ROLE_DEP)):
    """Full item card: metadata + competence requirements (names+levels)."""
    ii = store.iidx.get(item_id)
    if ii is None:
        raise HTTPException(404, "unknown item")
    meta = ITEM_META.get(item_id, {})
    req = store.item_comp[ii]
    comp_ids = store.comp_ids
    required = []
    for c_idx in np.where(req > 0)[0]:
        required.append(dict(id=comp_ids[c_idx],
                             name=comp_ids[c_idx].split(".")[-1].replace("_", " "),
                             level=int(round(req[c_idx] * 5))))
    out = {k: v for k, v in meta.items() if k != "required"}
    out.update(id=item_id, required_competences=required,
               popularity=float(store.item_pop[ii]),
               is_tremplin=bool(store.item_tremplin[ii]))
    return out


@app.get("/api/items")
def items(type: str = Query("project", pattern="^(project|formation)$")):
    out = []
    for iid, meta in ITEM_META.items():
        if meta["type"] == type:
            out.append(dict(id=iid, title=meta["title"], type=type,
                            is_tremplin=meta["is_tremplin"]))
    return out[:500]


def _serve_full(user_id: str, k: int, t0: float) -> dict:
    """Full serving pipeline — shared by /api/recommend and the chat engine so
    conversational answers use *exactly* the same ranking as the REST API."""
    from src.rerank.linucb import apply_exploration, bonus as linucb_bonus
    ui = store.user_index(user_id)
    row = store.ensemble[ui] if store.ensemble is not None else store.scores["dcn"][ui]
    pool_n = min(200, len(row))
    if store.precomputed is not None and user_id in store.precomputed:
        pool = np.array(store.precomputed[user_id][:pool_n], dtype=np.int64)
    else:
        pool = np.argpartition(-row, pool_n - 1)[:pool_n]
    us = np.full(len(pool), ui)
    try:
        b = linucb_bonus(cfg, ds, us, pool)
    except Exception:
        b = np.zeros(len(pool))
    sel = apply_exploration(row, pool, b, k=k, n_explore=1)
    chosen = set(sel)
    rest = [int(i) for i in pool if int(i) not in chosen]
    rest.sort(key=lambda i: -row[i])
    all_idx = (sel + rest)[:50]
    # MMR selects a diverse top-k out of the top-50 pool (+ tremplin quota)
    pool_ids = [store.item_ids[i] for i in all_idx]
    sub_scores = row[all_idx]
    trem = store.item_tremplin[all_idx] > 0
    ranked = mmr_rerank(sub_scores, pool_ids, store.item_comp, store.iidx, k=k,
                        lam=cfg["rerank"]["mmr_lambda"], tremplin_mask=trem,
                        quota=cfg["rerank"]["tremplin_quota"])
    chosen2 = set(ranked)
    tail = [store.item_ids[i] for i in all_idx if store.item_ids[i] not in chosen2]
    final_ids = (ranked + tail)[:k]
    sc = np.array([row[store.iidx[i]] for i in final_ids])
    lat = round((time.time() - t0) * 1000, 1)
    out = dict(user_id=user_id, stage="full", latency_ms=lat,
               items=_enrich(ui, final_ids, sc))
    # audit trail: every served list is logged for contestability/monitoring
    try:
        opsdb.log_recommendation(user_id, final_ids, sc.tolist(), lat, MODEL_VERSION)
    except Exception:
        pass  # never break serving on audit failure
    return out


@app.get("/api/recommend/{user_id}")
def recommend(user_id: str, k: int = Query(10, ge=1, le=50),
              stage: str = Query("full", pattern="^(full|dcn|sasrec|retrieval|rules)$")):
    ui = store.user_index(user_id)
    if ui is None:
        raise HTTPException(404, "unknown user")
    t0 = time.time()
    # cache: identical (user, k, stage) within TTL returns instantly
    ck = ("rec", user_id, k, stage)
    hit = rec_cache.get(ck)
    if hit is not None:
        return hit
    if stage != "full":
        name = {"dcn": "dcn", "sasrec": "sasrec", "retrieval": "tower",
                "rules": "rules"}[stage]
        row = store.scores[name][ui]
        top = np.argsort(-row)[:k]
        out = dict(user_id=user_id, stage=stage, latency_ms=round((time.time()-t0)*1000, 1),
                   items=_enrich(ui, [store.item_ids[i] for i in top], row[top]))
        rec_cache.set(ck, out)
        return out
    out = _serve_full(user_id, k, t0)
    rec_cache.set(ck, out)
    return out


@app.get("/api/explain/{user_id}/{item_id}")
def explain(user_id: str, item_id: str):
    ui, ii = store.user_index(user_id), store.iidx.get(item_id)
    if ui is None or ii is None:
        raise HTTPException(404, "unknown user or item")
    out = explain_user_project(cfg, user_id, item_id)
    if out.get("refused"):
        return dict(refused=True, reason=out["reason"], claims=[])
    return dict(refused=False, claims=out["claims"], coverage=out["coverage"])


@app.get("/api/match/project/{project_id}")
def match_project(project_id: str, k: int = Query(20, ge=1, le=100),
                  role: str = Depends(ROLE_DEP)):
    guard(cfg, role, "manager")
    ii = store.iidx.get(project_id)
    if ii is None:
        raise HTTPException(404, "unknown project")
    # score users for this project: DCN p_app + p_suc column ii
    app = store.scores.get("dcn_p_app")
    suc = store.scores.get("dcn_p_suc")
    if app is None:
        # fall back to rules overlap
        col = store.item_comp[ii]
        scores = store.user_comp @ col
    else:
        scores = app[:, ii] + 0.5 * suc[:, ii]
    top = np.argsort(-scores)[:k]
    out = []
    for ui in top:
        uid = store.user_ids[ui]
        r = USER_META.get(uid)
        out.append(dict(
            user_id=uid, name=r.name if r is not None else uid,
            site=r.site if r is not None else None,
            seniority_months=int(r.seniority_months) if r is not None else 0,
            score=float(scores[ui]), coverage=round(_coverage(ui, ii), 3),
            n_skills=len(r.skills_level) if r is not None else 0,
        ))
    return dict(project_id=project_id, title=ITEM_META[project_id]["title"],
                candidates=out)


@app.get("/api/lab/models")
def lab_models(role: str = Depends(ROLE_DEP)):
    guard(cfg, role, "ml")
    import json
    p = experiments_path(cfg, "eval_results.json")
    if not p.exists():
        raise HTTPException(404, "eval not run")
    return json.loads(p.read_text())


@app.get("/api/lab/ope")
def lab_ope(role: str = Depends(ROLE_DEP)):
    guard(cfg, role, "ml")
    import json
    p = experiments_path(cfg, "ope_results.json")
    if not p.exists():
        raise HTTPException(404, "ope not run")
    return json.loads(p.read_text())


@app.get("/api/lab/graph")
def lab_graph(max_nodes: int = Query(400, le=2000),
              role: str = Depends(ROLE_DEP)):
    guard(cfg, role, "ml")
    nodes = [{"id": c, "label": c.split(".")[-1], "group": 1}
             for c in store.comp_ids[:max_nodes]]
    edges = []
    comp_set = set(store.comp_ids)
    for r in ds.competence_links.itertuples():
        if r.competence_id in comp_set and r.related_id in comp_set:
            edges.append(dict(source=r.competence_id, target=r.related_id,
                              relation=r.relation, strength=float(r.strength)))
    return dict(nodes=nodes, edges=edges)


@app.get("/api/lab/segments")
def lab_segments(role: str = Depends(ROLE_DEP)):
    guard(cfg, role, "ml")
    """Equity indicators: interaction distribution + assignment outcomes by segment."""
    import pandas as pd
    users = ds.users.copy()
    aff = ds.affectations.merge(users[["collaborateur_id", "site", "seniority_months",
                                       "gender_sim"]], on="collaborateur_id", how="left")
    out = {"by_site": {}, "by_seniority": {}, "by_gender": {}}
    aff["seniority_bin"] = pd.cut(aff.seniority_months, [0, 24, 72, 999],
                                  labels=["junior", "mid", "senior"])
    for attr, col in [("by_site", "site"), ("by_seniority", "seniority_bin"),
                      ("by_gender", "gender_sim")]:
        g = aff.groupby(col, observed=True).agg(
            assignments=("outcome", "size"),
            success_rate=("outcome", lambda s: (s == "success").mean()),
        )
        out[attr] = {str(k): dict(n=int(v.assignments), success_rate=round(float(v.success_rate), 3))
                     for k, v in g.iterrows() if str(k) != "nan"}
    return out


@app.get("/api/users/{user_id}/learning_path")
def learning_path(user_id: str, project_id: str | None = None, k: int = Query(8, le=20)):
    """Ordered upskilling path: formations closing the competence gaps between
    the user and a target project (default: top recommendation)."""
    ui = store.user_index(user_id)
    if ui is None:
        raise HTTPException(404, "unknown user")
    if project_id is None:
        rec = recommend(user_id, k=1, stage="full")
        if not rec["items"]:
            return dict(path=[], target=None)
        project_id = rec["items"][0]["item_id"]
    ii = store.iidx.get(project_id)
    if ii is None or store.item_type[ii] != "project":
        raise HTTPException(404, "unknown project")
    req = store.item_comp[ii]
    have = store.user_comp[ui]
    comp_ids = store.comp_ids
    gaps = []
    for c_idx in np.where(req > 0)[0]:
        need, got = req[c_idx] * 5, have[c_idx] * 5
        if got < need:
            gaps.append((comp_ids[c_idx], need, got))
    # formations covering each gap, ordered by level fit then popularity
    path = []
    for cid, need, got in gaps:
        cands = []
        for fi, f in enumerate(ds.formations.itertuples()):
            tc = f.target_competences
            if cid in tc:
                lvl = int(f.level) if str(f.level).isdigit() else 3
                cands.append((abs(lvl - max(1, int(need) - 1)),
                              -float(f.popularity), fi, f))
        cands.sort(key=lambda x: (x[0], x[1]))
        for _, __, fi, f in cands[:2]:
            path.append(dict(
                step=len(path) + 1, competence=cid,
                competence_name=cid.split(".")[-1].replace("_", " "),
                gap=f"{got:.0f}→{need:.0f}",
                formation_id=f.formation_id, title=f.title,
                duration_h=int(f.duration_h), level=f.level,
            ))
    # de-duplicate formations, keep order
    seen, out = set(), []
    for p in path:
        if p["formation_id"] not in seen:
            seen.add(p["formation_id"]); out.append(p)
        if len(out) >= k:
            break
    return dict(user_id=user_id, target=project_id, path=out)


ACTION_LABELS = {"relevant", "not_relevant", "clicked", "applied",
                 "saved", "ignored", "dismissed"}


@app.post("/api/feedback")
def feedback(payload: dict, role: str = Depends(ROLE_DEP)):
    """Explicit user feedback — closes the learning loop.

    label ∈ {relevant, not_relevant, clicked, applied, saved, ignored,
             dismissed}. Export for retraining:
    ``py -3.14 -m src.api.opsdb export``.
    """
    user_id, item_id, label = payload.get("user_id"), payload.get("item_id"), payload.get("label")
    if not user_id or not item_id or label not in ACTION_LABELS:
        raise HTTPException(422, "user_id, item_id and valid label required")
    if store.user_index(user_id) is None or item_id not in store.iidx:
        raise HTTPException(404, "unknown user or item")
    fid = opsdb.log_feedback(user_id, item_id, label, payload.get("stage"),
                             payload.get("context"))
    rec_cache.invalidate_user(user_id)  # fresh signal → drop stale recs
    opsdb.inc_metric("feedback_total", {"label": label})
    return {"ok": True, "feedback_id": fid}


@app.get("/api/lab/audit")
def lab_audit(user_id: str | None = None, limit: int = Query(50, le=500),
              role: str = Depends(ROLE_DEP)):
    guard(cfg, role, "ml")
    return {"entries": opsdb.recent_audit(user_id, limit)}


@app.get("/api/lab/feedback")
def lab_feedback(role: str = Depends(ROLE_DEP)):
    guard(cfg, role, "ml")
    return opsdb.feedback_stats()


@app.get("/api/lab/drift")
def lab_drift(window: str = Query("val", pattern="^(val|test)$"),
              role: str = Depends(ROLE_DEP)):
    guard(cfg, role, "ml")
    from src.eval.drift import distribution_drift
    p = experiments_path(cfg, f"drift_{window}.json")
    if p.exists():
        import json
        return json.loads(p.read_text())
    return distribution_drift(cfg, ds, window)


@app.post("/api/action")
def action(payload: dict, role: str = Depends(ROLE_DEP)):
    """Product action on a recommendation: apply | save | dismiss.

    Thin wrapper over the feedback store with product semantics — these events
    feed the same learning loop and the audit trail.
    """
    amap = {"apply": "applied", "save": "saved", "dismiss": "dismissed"}
    act = payload.get("action")
    if act not in amap:
        raise HTTPException(422, "action must be apply|save|dismiss")
    return feedback({**payload, "label": amap[act]})


@app.get("/api/users/{user_id}/actions")
def user_actions(user_id: str, role: str = Depends(ROLE_DEP)):
    """Current user's applied/saved items — 'Mes candidatures'."""
    if store.user_index(user_id) is None:
        raise HTTPException(404, "unknown user")
    rows = opsdb.user_actions(user_id)
    out = []
    for r in rows:
        meta = ITEM_META.get(r["item_id"], {})
        out.append(dict(item_id=r["item_id"], title=meta.get("title", r["item_id"]),
                        type=meta.get("type"), action=r["action"], ts=r["ts"]))
    return out


@app.get("/api/metrics", response_class=PlainTextResponse)
def metrics():
    return opsdb.metrics_text()


@app.get("/api/cache/stats")
def cache_stats():
    return rec_cache.stats()


@app.get("/api/simulate/{user_id}/{project_id}")
def simulate(user_id: str, project_id: str, role: str = Depends(ROLE_DEP)):
    guard(cfg, role, "manager")
    ui, ii = store.user_index(user_id), store.iidx.get(project_id)
    if ui is None or ii is None:
        raise HTTPException(404, "unknown user or project")
    app_p = store.scores.get("dcn_p_app")
    suc_p = store.scores.get("dcn_p_suc")
    comp_p = store.scores.get("dcn_p_comp")
    # top competence gaps for this pair (for candidate comparison UI)
    req, have = store.item_comp[ii], store.user_comp[ui]
    gaps = []
    for c_idx in np.where(req > 0)[0]:
        need, got = req[c_idx] * 5, have[c_idx] * 5
        if got < need - 1e-6:
            gaps.append(dict(id=store.comp_ids[c_idx],
                             name=store.comp_ids[c_idx].split(".")[-1].replace("_", " "),
                             have=round(float(got), 1), need=round(float(need), 1)))
    gaps.sort(key=lambda g: g["need"] - g["have"], reverse=True)
    return dict(
        user_id=user_id, project_id=project_id,
        p_application=float(app_p[ui, ii]) if app_p is not None else None,
        p_completion=float(comp_p[ui, ii]) if comp_p is not None else None,
        p_success=float(suc_p[ui, ii]) if suc_p is not None else None,
        coverage=round(_coverage(ui, ii), 3),
        missing_competences=gaps[:8],
    )


# ---------------- conversational assistant (grounded RAG + chat reco) ----------------

_chat_engine = None


def _chat_match(project_id: str, k: int) -> dict:
    """match_project enriched with calibrated DCN probabilities for the chat."""
    out = match_project(project_id, k, "manager")
    suc = store.scores.get("dcn_p_suc")
    ii = store.iidx.get(project_id)
    for c in out["candidates"]:
        ui = store.user_index(c["user_id"])
        c["p_success"] = round(float(suc[ui, ii]), 3) if (suc is not None and ui is not None) else None
    return out


def _engine():
    """Lazy singleton — chat reuses the exact serving functions as the API."""
    global _chat_engine
    if _chat_engine is None:
        from src.explain.chat import ChatEngine
        _chat_engine = ChatEngine(
            cfg, ds, store,
            reco_fn=lambda u, k: recommend(u, k, "full"),
            path_fn=lambda u, p, k: learning_path(u, p, k),
            match_fn=_chat_match,
            sim_fn=lambda u, p: simulate(u, p, "manager"),
            seg_fn=lambda: lab_segments("ml"),
        )
    return _chat_engine


@app.get("/api/chat/status")
def chat_status(role: str = Depends(ROLE_DEP)):
    """LLM availability — UI shows 'mode templates' when Ollama is down."""
    guard(cfg, role, "collaborator")
    from src.explain import llm
    return {"enabled": llm.is_enabled(cfg), "available": llm.available(cfg),
            "provider": cfg.get("llm", {}).get("provider"),
            "model": cfg.get("llm", {}).get("model")}


@app.post("/api/chat")
def chat(payload: dict, role: str = Depends(ROLE_DEP)):
    """Conversational assistant with persistent threads.

    The LLM only rephrases *verified* facts produced by our ML stack; every
    entity ID it cites is re-validated against those facts (+ recent history),
    with deterministic template fallback. Threads/messages are persisted in
    opsdb — owner = user_id (or role bucket for anonymous sessions).
    """
    guard(cfg, role, "collaborator")
    q = str(payload.get("question") or "").strip()
    if not q or len(q) > 1000:
        raise HTTPException(422, "question required (≤1000 chars)")
    owner = str(payload.get("user_id") or f"role:{role}")

    # resolve or create thread
    thread_id = payload.get("thread_id")
    if thread_id:
        msgs = opsdb.chat_thread_messages(int(thread_id), owner)
        if msgs is None:
            raise HTTPException(404, "unknown thread")
    else:
        thread_id = opsdb.chat_create_thread(owner, q)
        msgs = []
    # long threads: rolling LLM summary of older turns keeps the prompt compact
    history = [{"role": m["role"], "text": m["text"],
                "facts": (m.get("meta") or {}).get("facts")}
               for m in msgs[-6:]]
    if len(msgs) > 12:
        try:
            meta = opsdb.chat_get_meta(thread_id)
            older = msgs[:-6]
            if older and meta.get("summary_count") != len(older):
                from src.explain import llm as _llm
                summ = _llm.summarize(
                    cfg, [{"role": m["role"], "text": m["text"]} for m in older])
                if summ:
                    meta.update(summary=summ, summary_count=len(older))
                    opsdb.chat_set_meta(thread_id, meta)
            if meta.get("summary"):
                history.insert(0, {"role": "system", "facts": None,
                                   "text": "Résumé des échanges précédents : "
                                           + meta["summary"]})
        except Exception:
            pass  # summarization is best-effort, never blocks chat

    # dev mode (auth off) → guards are no-ops, so intent gating sees "admin",
    # mirroring the open lab endpoints; prod enforces the real role.
    eff_role = role if _auth_required(cfg) else "admin"
    out = _engine().answer(q, user_id=payload.get("user_id"), role=eff_role,
                           history=history)
    # persist both turns (facts kept for follow-up grounding)
    try:
        opsdb.chat_add_message(thread_id, "user", q)
        opsdb.chat_add_message(thread_id, "assistant", out["answer"], meta={
            "intent": out["intent"], "used_llm": out["used_llm"],
            "sources": out["sources"], "latency_ms": out["latency_ms"],
            "facts": out.get("facts")})
        opsdb.chat_touch_thread(thread_id)
        opsdb.log_chat(owner, q, out["intent"], out["used_llm"], out["latency_ms"])
    except Exception:
        pass  # never break chat on persistence failure
    opsdb.inc_metric("chat_requests_total",
                     {"intent": out["intent"], "llm": str(out["used_llm"]).lower()})
    return {**out, "thread_id": thread_id}


@app.get("/api/chat/threads")
def chat_threads(owner: str | None = None, role: str = Depends(ROLE_DEP)):
    """List the caller's conversation threads (sidebar history)."""
    guard(cfg, role, "collaborator")
    own = owner or f"role:{role}"
    return {"threads": opsdb.chat_threads(own)}


@app.get("/api/chat/threads/{thread_id}")
def chat_thread(thread_id: int, owner: str | None = None,
                role: str = Depends(ROLE_DEP)):
    """Load a full conversation — only its owner may read it."""
    guard(cfg, role, "collaborator")
    own = owner or f"role:{role}"
    msgs = opsdb.chat_thread_messages(thread_id, own)
    if msgs is None:
        raise HTTPException(404, "unknown thread")
    return {"thread_id": thread_id, "messages": msgs}


@app.post("/api/chat/feedback")
def chat_feedback(payload: dict, role: str = Depends(ROLE_DEP)):
    """Thumbs up/down on an assistant answer — closes the eval loop on the
    assistant itself (same feedback table as recommendation signals)."""
    guard(cfg, role, "collaborator")
    label = payload.get("label")
    if label not in ("relevant", "not_relevant"):
        raise HTTPException(422, "label must be relevant|not_relevant")
    owner = str(payload.get("user_id") or f"role:{role}")
    fid = opsdb.log_feedback(
        owner, f"chat:{payload.get('thread_id', '?')}", label, "chat",
        {"question": str(payload.get("question", ""))[:300],
         "intent": payload.get("intent")})
    opsdb.inc_metric("chat_feedback_total", {"label": label})
    return {"ok": True, "feedback_id": fid}


@app.delete("/api/chat/threads/{thread_id}")
def chat_thread_delete(thread_id: int, owner: str | None = None,
                       role: str = Depends(ROLE_DEP)):
    guard(cfg, role, "collaborator")
    own = owner or f"role:{role}"
    if not opsdb.chat_delete_thread(thread_id, own):
        raise HTTPException(404, "unknown thread")
    return {"ok": True}


# --- Static SPA (production build web/dist) — same-origin so /api is relative.
# Must stay last: API routes are matched first, this only catches the rest.
_web_dist = Path("web/dist")
if _web_dist.exists():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=str(_web_dist), html=True), name="web")
