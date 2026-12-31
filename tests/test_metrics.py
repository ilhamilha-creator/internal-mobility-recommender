import pytest

from src.eval.metrics import (bootstrap_ci, coverage_at_k, evaluate_rankings,
                              gini, intra_list_diversity, mrr, ndcg_at_k,
                              recall_at_k)


def test_ndcg_perfect():
    assert ndcg_at_k(["a", "b", "c"], {"a", "b"}, 3) == pytest.approx(1.0)


def test_ndcg_partial():
    v = ndcg_at_k(["a", "x", "b"], {"a", "b"}, 3)
    assert 0.5 < v < 1.0


def test_recall_and_mrr():
    assert recall_at_k(["a", "b"], {"a", "c"}, 2) == 0.5
    assert mrr(["x", "a"], {"a"}) == 0.5


def test_coverage_and_gini():
    lists = [["a", "b"], ["b", "c"], ["a", "c"]]
    assert coverage_at_k(lists, {"a", "b", "c", "d"}, 2) == 0.75
    assert 0.0 <= gini([1, 1, 1]) <= 1.0
    assert gini([100, 1, 1]) > gini([1, 1, 1])


def test_evaluate_rankings_empty():
    m = evaluate_rankings({"u1": ["a"]}, {"u1": {"a"}}, ks=(5,))
    assert m["ndcg@5"] == pytest.approx(1.0)


def test_bootstrap_ci_contains_mean():
    import numpy as np
    vals = np.random.default_rng(0).normal(0.5, 0.1, 200)
    lo, hi = bootstrap_ci(vals, n_boot=100, seed=0)
    assert lo < vals.mean() < hi


def test_diversity_range():
    import numpy as np
    comp = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=float)
    idx = {"a": 0, "b": 1, "c": 2, "d": 3}
    div_same = intra_list_diversity(["a", "c"], comp, idx)
    div_diff = intra_list_diversity(["a", "b"], comp, idx)
    assert div_same < div_diff
