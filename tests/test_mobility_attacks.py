import numpy as np
import pandas as pd

from itsbench.attacks.inference import membership_trial
from itsbench.attacks.linkage import link_pseudonyms
from itsbench.reports import (PseudonymPolicy, apply_pseudonyms, assign_rsu,
                              grid_rsus, synthetic_grid, windows)
from itsbench.schemes import make


def traces(rotation=60, silent=0, n=40, dur=600):
    rng = np.random.default_rng(0)
    df = synthetic_grid(n, dur, rng=rng)
    df = assign_rsu(df, grid_rsus(df, 500), 400)
    return apply_pseudonyms(df, PseudonymPolicy(rotation, silent), rng)


def test_pseudonyms_rotate_and_hide_identity():
    df = traces(rotation=60)
    per_v = df.groupby("vid").pid.nunique()
    assert (per_v > 1).mean() > 0.8
    # Each pseudonym belongs to exactly one vehicle.
    assert (df.groupby("pid").vid.nunique() == 1).all()


def test_silent_period_removes_samples():
    a, b = traces(60, 0), traces(60, 10)
    assert len(b) < len(a)


def test_one_report_per_vehicle_per_rsu_window():
    w = windows(traces(), 60)
    assert not w.duplicated(["w", "rsu", "vid"]).any()


def test_tracker_links_changes_without_silent_period():
    r = link_pseudonyms(traces(60, 0))
    assert r.true_changes > 0
    assert r.link_precision > 0.5


def test_silent_period_reduces_linkage():
    r0 = link_pseudonyms(traces(60, 0), max_gap_s=15)
    r1 = link_pseudonyms(traces(60, 10), max_gap_s=15)
    assert r1.link_recall <= r0.link_recall


def test_membership_exact_vs_dp():
    rng = np.random.default_rng(9)
    speeds = rng.uniform(0, 30, 10)
    pos = rng.uniform(0, 100, (10, 2))
    acc = {}
    for name, kw in [("baseline", {}), ("central_dp", dict(noise_multiplier=1.0, vmax=40))]:
        sc = make(name, **kw)
        trials = [membership_trial(sc, speeds, pos, rng) for _ in range(2000)]
        acc[name] = np.mean([t == g for t, g in trials if t is not None])
    assert acc["baseline"] == 1.0
    assert acc["central_dp"] < 0.6
