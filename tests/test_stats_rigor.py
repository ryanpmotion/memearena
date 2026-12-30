"""Unit tests for Tier 1 statistical rigor module (PSR, DSR, CSCV/PBO, WF)."""
from __future__ import annotations

import math
import random
from pathlib import Path

from src.research.stats_rigor import (
    append_trial_log,
    build_daily_return_series,
    calc_moments,
    cscv_pbo,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    rolling_walk_forward,
    total_logged_trials,
)


def test_moments_and_psr_distinguish_edge_from_noise():
    rng = random.Random(42)
    strong = [0.004 + rng.gauss(0.0, 0.005) for _ in range(200)]
    noise = [rng.gauss(0.0, 0.01) for _ in range(200)]

    _, _, _, kurt = calc_moments(strong)
    assert kurt > 1.0

    p_strong = probabilistic_sharpe_ratio(strong, benchmark_sr=0.0)
    p_noise = probabilistic_sharpe_ratio(noise, benchmark_sr=0.0)
    assert p_strong["psr"] > 0.99
    assert p_noise["psr"] < 0.85


def test_dsr_penalizes_multiple_testing():
    rng = random.Random(7)
    # Modest positive stream that looks okay in isolation but weakens under high N_trials
    rets = [0.0018 + rng.gauss(0.0, 0.01) for _ in range(180)]
    sr0_low = expected_max_sharpe(2, 0.05)
    sr0_high = expected_max_sharpe(200, 0.05)
    assert sr0_high > sr0_low

    d_low = deflated_sharpe_ratio(rets, num_trials=2, trial_sr_std=0.05)
    d_high = deflated_sharpe_ratio(rets, num_trials=200, trial_sr_std=0.05)
    assert d_low["dsr"] > d_high["dsr"]
    assert d_high["sr0_threshold"] > d_low["sr0_threshold"]


def test_cscv_pbo_detects_clear_edge_vs_pure_noise():
    rng = random.Random(99)
    # Dominant genuine-edge strategy should almost never fall below median OS
    good = {
        "winner": [0.006 + rng.gauss(0.0, 0.008) for _ in range(160)],
        "flat_1": [rng.gauss(0.0, 0.008) for _ in range(160)],
        "flat_2": [-0.002 + rng.gauss(0.0, 0.008) for _ in range(160)],
        "flat_3": [-0.004 + rng.gauss(0.0, 0.008) for _ in range(160)],
    }
    res_good = cscv_pbo(good, n_partitions=8)
    assert res_good["n_splits"] == 70
    assert res_good["pbo"] is not None and res_good["pbo"] < 0.15

    # Pure random strategies should have high PBO (overfitting)
    noisy = {f"s{i}": [rng.gauss(0.0, 0.01) for _ in range(160)] for i in range(6)}
    res_noisy = cscv_pbo(noisy, n_partitions=8)
    assert res_noisy["pbo"] is not None and res_noisy["pbo"] >= 0.30


def test_daily_return_series_and_rolling_walk_forward():
    start_ts = 1_700_000_000
    day = 86400
    trades = [
        {"exit_ts": start_ts + 5 * day, "net": 2.0},
        {"exit_ts": start_ts + 10 * day, "net": -1.0},
        {"exit_ts": start_ts + 70 * day, "net": 3.0},
        {"exit_ts": start_ts + 130 * day, "net": 1.5},
    ]
    end_ts = start_ts + 150 * day
    daily = build_daily_return_series(trades, start_ts, end_ts, starting_eq=100.0)
    assert len(daily) == 151
    assert math.isclose(sum(daily), 0.055, rel_tol=1e-6)

    wf = rolling_walk_forward(trades, start_ts, end_ts, window_days=60.0, step_days=30.0)
    assert wf["active_windows"] >= 3
    assert wf["pass_ratio"] == 1.0


def test_trial_log_persistence(tmp_path: Path):
    log_file = tmp_path / "trials.jsonl"
    assert total_logged_trials("demo", baseline_floor=20, path=log_file) == 20
    n1 = append_trial_log("demo", 8, note="run1", path=log_file)
    assert n1 == 8
    assert total_logged_trials("demo", baseline_floor=20, path=log_file) == 20
    append_trial_log("demo", 15, note="run2", path=log_file)
    assert total_logged_trials("demo", baseline_floor=20, path=log_file) == 23
