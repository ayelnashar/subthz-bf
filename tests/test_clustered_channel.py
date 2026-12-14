import numpy as np
import pytest

from subthz_bf.channel import CLUSTER_MODELS, make_clustered_paths, user_population
from subthz_bf.studies import raw_ensemble


def test_default_channel_is_unchanged():
    a = user_population(6, seed=3)
    b = user_population(6, seed=3, channel="two_reflection")
    assert len(a) == len(b)
    for pa, pb in zip(a, b):
        assert [p["kind"] for p in pa] == ["LoS", "NLoS1", "NLoS2"]
        assert all(np.isclose(x["angle"], y["angle"]) and np.isclose(x["loss_db"], y["loss_db"]) for x, y in zip(pa, pb))


@pytest.mark.parametrize("case", sorted(CLUSTER_MODELS))
def test_los_cluster_has_unit_power(case):
    rng = np.random.default_rng(1)
    for _ in range(200):
        paths = make_clustered_paths(10.0, rng, **CLUSTER_MODELS[case])
        p0 = sum(10 ** (-q["loss_db"] / 10) for q in paths if q["kind"] == "LoS" or q["kind"].startswith("C0"))
        assert p0 == pytest.approx(1.0)


@pytest.mark.parametrize("case, clusters", [("los", 1.69), ("rich", 2.82)])
def test_mean_cluster_count(case, clusters):
    users = user_population(4000, seed=5, channel=case)
    n = [1 + len({q["kind"].split("S")[0] for q in u if q["kind"].startswith("C") and not q["kind"].startswith("C0")}) for u in users]
    assert np.mean(n) == pytest.approx(clusters, abs=0.06)


def test_clustered_ensemble_runs():
    raw = raw_ensemble(300e9, 10e9, 4, np.array([2, 8, 16]), draws=2, kinds=("hybrid", "digital"), channel="los")
    assert np.all(np.isfinite(raw["se"]["digital"])) and raw["se"]["digital"].shape == (2, 3)
