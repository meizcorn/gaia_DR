import numpy as np
import pandas as pd
import pytest

from gaiastreams import anomaly, candidates


def test_poisson_z_is_monotonic_and_zero_at_the_mean():
    z = anomaly.poisson_z(np.array([1, 5, 10, 20, 40]), np.full(5, 5.0))
    assert np.all(np.diff(z) > 0)
    assert abs(anomaly.poisson_z(np.array([50]), np.array([50.0]))[0]) < 0.3
    assert np.isneginf(anomaly.poisson_z(np.array([0]), np.array([1.0]))[0])


def test_box_counts_use_boxes_in_sky_and_pm():
    pos = np.array([[0.0, 0.0], [0.4, 0.4], [0.6, 0.0], [0.1, 0.1]])
    pm = np.array([[0.0, 0.0], [0.4, -0.4], [0.0, 0.0], [2.0, 0.0]])
    _, n_box = anomaly.box_counts(pos, pm, np.array([0]), r_sky=0.5, r_pm=0.5)
    assert n_box[0] == 2   # star 2 is outside the sky box, star 3 outside the PM box


def test_sky_box_counts_match_exact_counts():
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    pos = np.vstack([rng.uniform(-5, 5, (200_000, 2)), rng.normal(0, 0.3, (10_000, 2))])
    q = np.arange(0, len(pos), 97)
    est = anomaly.sky_box_counts(pos, q, r_sky=0.5)
    exact = cKDTree(pos / 0.5).query_ball_point(pos[q] / 0.5, r=1.0, p=np.inf,
                                                return_length=True)
    rel = (est - exact) / exact
    assert abs(np.median(rel)) < 0.005 and np.percentile(np.abs(rel), 95) < 0.05


def _synthetic_patch(n_bg=40_000, n_stream=150, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-6, 6, (n_bg, 2))
    pm = rng.normal([-2.0, -3.0], 2.5, (n_bg, 2)) + 0.3 * pos  # background PM drifts with position
    t = rng.uniform(-5, 5, n_stream)
    spos = np.column_stack([t, 0.3 * t + rng.normal(0, 0.15, n_stream)])
    spm = np.column_stack([6 + 0.1 * t, 2 + rng.normal(0, 0.1, n_stream)])
    df = pd.DataFrame(np.vstack([np.hstack([pos, pm]), np.hstack([spos, spm])]),
                      columns=["xi", "eta", "mu_xi", "mu_eta"])
    df["stream"] = np.r_[np.zeros(n_bg, bool), np.ones(n_stream, bool)]
    df["core"] = True
    for c, v in (("source_id", np.arange(len(df))), ("ra", df.xi), ("dec", df.eta),
                 ("pmra", df.mu_xi), ("pmdec", df.mu_eta), ("pm_err", 0.1),
                 ("phot_g_mean_mag", 19.0), ("bp_rp", 0.7)):
        df[c] = v
    return df


@pytest.mark.slow
def test_injected_stream_scores_high_and_background_does_not():
    from sklearn.metrics import roc_auc_score

    df = _synthetic_patch()
    scores, flow = anomaly.score_patch(df, anomaly.FlowConfig(epochs=6, hidden=(32, 32)))
    z = np.nan_to_num(scores.z.to_numpy(), neginf=-10)
    assert roc_auc_score(df.stream, z) > 0.95
    assert np.mean(z[df.stream] > anomaly_threshold()) > 0.5
    assert np.mean(z[~df.stream] > anomaly_threshold()) < 0.002


def anomaly_threshold():
    return candidates.Z_MIN


def test_describe_flags_elongated_and_compact_clusters():
    rng = np.random.default_rng(2)
    t = rng.uniform(-3, 3, 60)
    line = pd.DataFrame({"ra": 150 + t, "dec": 20 + rng.normal(0, 0.1, 60)})
    blob = pd.DataFrame({"ra": 200 + rng.normal(0, 0.1, 40), "dec": 40 + rng.normal(0, 0.1, 40)})
    df = pd.concat([line, blob], ignore_index=True)
    df["pmra"], df["pmdec"], df["phot_g_mean_mag"], df["z"] = 1.0, -1.0, 19.0, 5.0
    labels = candidates.cluster(df)
    cands = candidates.describe(df, labels).sort_values("ra")
    assert len(cands) == 2
    assert bool(cands.elongated.iloc[0]) and not bool(cands.elongated.iloc[1])
    assert 4.5 < cands.length.iloc[0] < 6.5
