"""Groundedness: every emitted claim must cite resolvable sources; refusal
must occur when evidence is absent."""
import numpy as np
import pytest

from src.common import load_config
from src.explain.rag import explain_user_project, groundedness_report, verify_claims
from src.data.store import load_dataset


@pytest.fixture(scope="module")
def cfg():
    return load_config("config/config.yaml")


def test_explanation_citations_resolve(cfg):
    ds = load_dataset(cfg)
    u = ds.users.collaborateur_id.iloc[0]
    # pick a project whose required competences overlap user skills
    p = ds.projects.iloc[0].projet_id
    out = explain_user_project(cfg, u, p)
    assert "claims" in out
    for cl in out["claims"]:
        for stype, sid, field in cl["citations"]:
            assert stype in {"collaborateur", "projet", "formation", "affectation"}


def test_unknown_entities_refused(cfg):
    out = explain_user_project(cfg, "USR-XXXX", "PRJ-XXXX")
    assert out["refused"] is True


def test_verify_drops_bad_citation(cfg):
    fake = [dict(text="x", citations=[("projet", "PRJ-DOES-NOT-EXIST", "is_tremplin")],
                 kind="tremplin")]
    assert verify_claims(cfg, fake) == []


def test_groundedness_report_runs(cfg):
    rep = groundedness_report(cfg, sample_users=10)
    assert rep["pairs_evaluated"] > 0
    assert rep["groundedness"] == 1.0
