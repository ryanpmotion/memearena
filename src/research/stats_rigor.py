"""Tier 1 Statistical Rigor Module (Pure Stdlib Python, $0 Dependencies).

Implements anti-overfitting metrics from Bailey & López de Prado (2014, 2017):
  - Sample moments (mean, sample std, skewness, raw Pearson kurtosis)
  - Probabilistic Sharpe Ratio (PSR)
  - Deflated Sharpe Ratio (DSR) with persistent multi-trial accounting
  - Combinatorially Symmetric Cross-Validation (CSCV) & Probability of
    Backtest Overfitting (PBO)
  - Chronological Rolling Walk-Forward Stability

Zero third-party dependencies so GitHub Actions CI and Render stay lean.
"""
from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

EULER_GAMMA = 0.5772156649015329
TRIALS_LOG_PATH = Path("data/trials_log.jsonl")


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation for the standard normal inverse CDF."""
    if p <= 0.0:
        return -8.0
    if p >= 1.0:
        return 8.0
    a = (
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e00, 3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


def calc_moments(returns: Sequence[float]) -> tuple[float, float, float, float]:
    """Return (mean, sample_std, skewness, raw_kurtosis) where normal kurtosis=3.0."""
    n = len(returns)
    if n < 2:
        return (returns[0] if n == 1 else 0.0), 0.0, 0.0, 3.0
    mean = sum(returns) / n
    diffs = [r - mean for r in returns]
    var = sum(d * d for d in diffs) / (n - 1)
    std = math.sqrt(max(var, 0.0))
    if std <= 1e-12:
        return mean, 0.0, 0.0, 3.0
    m3 = sum((d / std) ** 3 for d in diffs) / n
    m4 = sum((d / std) ** 4 for d in diffs) / n
    return mean, std, m3, max(m4, 1.0)


def sharpe_non_annualized(returns: Sequence[float]) -> float:
    mean, std, _, _ = calc_moments(returns)
    if std <= 1e-12:
        return 0.0
    return mean / std


def probabilistic_sharpe_ratio(
    returns: Sequence[float],
    benchmark_sr: float = 0.0,
) -> dict[str, Any]:
    """Bailey & López de Prado PSR: P(true SR > benchmark_sr)."""
    n = len(returns)
    if n < 3:
        return {
            "psr": 0.0,
            "sr": 0.0,
            "annualized_sr": 0.0,
            "benchmark_sr": round(benchmark_sr, 4),
            "skew": 0.0,
            "kurtosis": 3.0,
            "n_obs": n,
        }
    mean, std, skew, kurt = calc_moments(returns)
    sr = (mean / std) if std > 1e-12 else 0.0
    # Variance adjustment factor for non-normality
    denom_sq = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr * sr)
    denom = math.sqrt(max(denom_sq, 1e-6))
    z = (sr - benchmark_sr) * math.sqrt(n - 1.0) / denom
    psr = _norm_cdf(z)
    return {
        "psr": round(psr, 4),
        "sr": round(sr, 4),
        "annualized_sr": round(sr * math.sqrt(365.0), 3),
        "benchmark_sr": round(benchmark_sr, 4),
        "skew": round(skew, 3),
        "kurtosis": round(kurt, 3),
        "n_obs": n,
    }


def expected_max_sharpe(num_trials: int, trial_sr_std: float) -> float:
    """Expected maximum SR across `num_trials` independent null trials."""
    n = max(int(num_trials), 1)
    if n <= 1 or trial_sr_std <= 0.0:
        return 0.0
    term1 = (1.0 - EULER_GAMMA) * _norm_ppf(1.0 - 1.0 / n)
    term2 = EULER_GAMMA * _norm_ppf(1.0 - 1.0 / (n * math.e))
    return trial_sr_std * (term1 + term2)


def deflated_sharpe_ratio(
    returns: Sequence[float],
    num_trials: int,
    *,
    trial_srs: Sequence[float] | None = None,
    trial_sr_std: float | None = None,
) -> dict[str, Any]:
    """Bailey & López de Prado DSR: PSR against expected max SR under multiple testing."""
    n_trials = max(int(num_trials), 1)
    if trial_sr_std is None:
        if trial_srs and len(trial_srs) >= 2:
            _, sr_std, _, _ = calc_moments(trial_srs)
            # Floor prevents artificially zero threshold when few strategies are tested
            trial_sr_std = max(sr_std, 0.02)
        else:
            trial_sr_std = 0.05
    sr0 = expected_max_sharpe(n_trials, trial_sr_std)
    res = probabilistic_sharpe_ratio(returns, benchmark_sr=sr0)
    return {
        "dsr": res["psr"],
        "sr": res["sr"],
        "annualized_sr": res["annualized_sr"],
        "sr0_threshold": round(sr0, 4),
        "num_trials": n_trials,
        "trial_sr_std": round(trial_sr_std, 4),
        "skew": res["skew"],
        "kurtosis": res["kurtosis"],
        "n_obs": res["n_obs"],
    }


def build_daily_return_series(
    trades: Sequence[dict[str, Any]],
    start_ts: float,
    end_ts: float,
    starting_eq: float = 100.0,
) -> list[float]:
    """Convert trade dicts (`exit_ts`, `net`) into aligned daily fractional returns."""
    start_day = int(start_ts // 86400)
    end_day = int(end_ts // 86400)
    n_days = max(end_day - start_day + 1, 1)
    daily_pnl = [0.0] * n_days
    for t in trades:
        day_idx = int(t["exit_ts"] // 86400) - start_day
        if 0 <= day_idx < n_days:
            daily_pnl[day_idx] += float(t.get("net", 0.0))
    eq = max(starting_eq, 1e-6)
    return [pnl / eq for pnl in daily_pnl]


def cscv_pbo(
    strategy_returns: dict[str, Sequence[float]],
    n_partitions: int = 8,
) -> dict[str, Any]:
    """Combinatorially Symmetric Cross-Validation (CSCV) Probability of Backtest Overfitting.

    Parameters
    ----------
    strategy_returns:
        Mapping of strategy name -> time-aligned return series (equal length T).
    n_partitions:
        Even number of chronological blocks S (default 8 -> C(8,4)=70 splits).
    """
    names = list(strategy_returns.keys())
    n_strats = len(names)
    if n_strats < 2:
        return {"pbo": None, "n_splits": 0, "median_logit": None, "n_strategies": n_strats, "note": "Need >=2 strategies"}

    min_len = min(len(strategy_returns[k]) for k in names)
    s = n_partitions if n_partitions % 2 == 0 else max(n_partitions - 1, 2)
    while s > 2 and min_len < s * 2:
        s -= 2
    if min_len < s * 2:
        return {"pbo": None, "n_splits": 0, "median_logit": None, "n_strategies": n_strats, "note": "Insufficient bars"}

    # Split [0, min_len) into S contiguous chunks
    chunk_bounds: list[tuple[int, int]] = []
    for k in range(s):
        lo = (k * min_len) // s
        hi = ((k + 1) * min_len) // s
        chunk_bounds.append((lo, hi))

    series_list = [list(strategy_returns[k][:min_len]) for k in names]
    half = s // 2
    overfit_count = 0
    logits: list[float] = []
    best_is_counts: dict[str, int] = {k: 0 for k in names}

    for is_parts in itertools.combinations(range(s), half):
        is_set = set(is_parts)
        is_srs: list[float] = []
        os_srs: list[float] = []
        for si in range(n_strats):
            arr = series_list[si]
            is_vals: list[float] = []
            os_vals: list[float] = []
            for p_idx, (lo, hi) in enumerate(chunk_bounds):
                if p_idx in is_set:
                    is_vals.extend(arr[lo:hi])
                else:
                    os_vals.extend(arr[lo:hi])
            is_srs.append(sharpe_non_annualized(is_vals))
            os_srs.append(sharpe_non_annualized(os_vals))

        best_idx = max(range(n_strats), key=lambda idx: is_srs[idx])
        best_is_counts[names[best_idx]] += 1
        best_os_sr = os_srs[best_idx]

        # Mid-rank of best IS strategy in OS performance (1..N)
        less = sum(1 for v in os_srs if v < best_os_sr)
        equal = sum(1 for v in os_srs if v == best_os_sr)
        rank = less + 0.5 * (equal + 1)
        w = rank / (n_strats + 1.0)
        w = min(max(w, 1e-4), 1.0 - 1e-4)
        logit = math.log(w / (1.0 - w))
        logits.append(logit)
        if logit <= 0.0:
            overfit_count += 1

    logits.sort()
    n_splits = len(logits)
    mid = n_splits // 2
    med_logit = logits[mid] if n_splits % 2 == 1 else 0.5 * (logits[mid - 1] + logits[mid])
    return {
        "pbo": round(overfit_count / n_splits, 4),
        "n_splits": n_splits,
        "n_partitions": s,
        "n_strategies": n_strats,
        "median_logit": round(med_logit, 4),
        "best_is_share": {k: round(v / n_splits, 3) for k, v in best_is_counts.items()},
    }


def rolling_walk_forward(
    trades: Sequence[dict[str, Any]],
    start_ts: float,
    end_ts: float,
    *,
    window_days: float = 60.0,
    step_days: float = 20.0,
) -> dict[str, Any]:
    """Evaluate chronological rolling test windows (`net`, `pf`, profitability ratio)."""
    win_sec = window_days * 86400.0
    step_sec = step_days * 86400.0
    windows: list[dict[str, Any]] = []
    cur = start_ts
    while cur + win_sec <= end_ts + 1.0:
        hi = cur + win_sec
        wt = [t for t in trades if cur <= float(t["exit_ts"]) < hi]
        if wt:
            wins = sum(float(t["net"]) for t in wt if float(t["net"]) > 0)
            losses = sum(abs(float(t["net"])) for t in wt if float(t["net"]) <= 0)
            net = sum(float(t["net"]) for t in wt)
            pf = (wins / losses) if losses > 0 else (99.0 if wins > 0 else 0.0)
            windows.append({
                "n": len(wt),
                "net": round(net, 2),
                "pf": round(pf, 2),
                "profitable": net > 0.0,
            })
        cur += step_sec

    active = len(windows)
    profitable = sum(1 for w in windows if w["profitable"])
    return {
        "active_windows": active,
        "profitable_windows": profitable,
        "pass_ratio": round(profitable / active, 3) if active else 0.0,
        "window_days": window_days,
        "step_days": step_days,
    }


def append_trial_log(
    suite: str,
    n_trials_added: int,
    *,
    note: str = "",
    path: Path = TRIALS_LOG_PATH,
) -> int:
    """Append a backtest trial batch and return cumulative trials for `suite`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": time.time(),
        "suite": suite,
        "trials": int(n_trials_added),
        "note": note,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return total_logged_trials(suite, path=path)


def total_logged_trials(
    suite: str,
    *,
    baseline_floor: int = 0,
    path: Path = TRIALS_LOG_PATH,
) -> int:
    """Return cumulative logged trials for `suite` (at least `baseline_floor`)."""
    total = 0
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("suite") == suite:
                    total += int(rec.get("trials", 0))
            except Exception:
                continue
    return max(total, int(baseline_floor))
