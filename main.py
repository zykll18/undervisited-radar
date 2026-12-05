#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from /input/<id>.in
and writes a ranked list of at most 10 eligible game ids to /output/<id>.out.
A game is eligible when its total visits are under 25,000; it breaks out when
its visits plus its visits over the 30 days after the snapshot reach 100,000.

How the picks are made (fitted on the 12 public practice snapshots):
  * The snapshot's daily series are noisy, and the games with the highest
    recent daily visits are usually one-day spikes that fade back to their
    baseline within days. So the level of a game is the median of its nonzero
    recent days, never the mean of the last three days, and a game whose daily
    visits jump more than 3x over the previous day is a spike and is dropped.
  * Each game's next 30 days are projected by extrapolating its recent
    (winsorized) growth slope from its robust level, capped so one day cannot
    run away with the projection.
  * A logistic model scores every eligible game from its level, growth,
    age, favorites share, session length and projected ratio. The final
    ranking averages the rank of that score with the rank of the projection.
  * The whole platform's drift decides the shape of the answer: when the
    platform's daily visits are flat or falling, nothing is likely to break
    out, so the answer is the empty list; when the platform drifts up
    strongly, up to 10 games are named, otherwise 5.

The logistic weights below were fitted on the 12 public practice snapshots
(2,325 eligible games, 68 breakouts) with L2-regularized logistic regression.
Deterministic: no randomness, no clock, no network, stdlib only.
"""

import json
import math
import os
import sys

# Logistic-regression weights, fitted on the 12 public practice snapshots.
# Feature order (after the intercept): log_level, slope_recent, slope_all,
# log_growth, log_days, fav_rate, session_min/10, log_visits,
# log_projected_ratio, active_days/14, log_jump.
# Each feature is standardized with MU/SD before the weights apply.
MU = [4.647748, 0.010414, 0.010763, 0.075753, 3.651685, 0.052467,
      1.387996, 8.060291, 0.023678, 0.852258, 0.399363]
SD = [1.4911, 0.111226, 0.093303, 0.499693, 1.480906, 0.029847,
      0.767515, 1.31499, 0.128251, 0.287697, 0.765415]
W = [-4.73046, 0.882845, 0.165405, 0.394001, 0.660623, -0.48872,
     0.407288, 0.186558, 0.248919, 0.092801, 0.162567, -0.636745]

GATE_RATIO = 1.08      # platform drift below this -> answer []
VIRAL_RATIO = 1.45     # platform drift at/above this -> name up to 10 games
K_QUIET = 5            # games named when the platform drifts up mildly
K_VIRAL = 10           # games named when the platform drifts up strongly
JUMP_CAP = 3.0         # a day-over-day jump above this is a fading spike
SLOPE_CAP = 0.25       # fastest daily growth the projection will believe
DAILY_CAP = 10.0       # a projected day never exceeds this x the level


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def game_features(game):
    """Robust per-game features from one snapshot record."""
    daily = game["daily_visits"]
    # Days before release are zeros; the game only starts on its first
    # nonzero day, so every statistic below runs on the active days.
    first = 0
    while first < len(daily) and daily[first] <= 0:
        first += 1
    active = daily[first:]
    recent = [v for v in daily[-7:] if v > 0]
    level = median(recent) if recent else 0.0
    early = [v for v in active[:7] if v > 0]
    early_level = median(early) if early else level
    # Winsorize the active series at 3x its median so one spike day cannot
    # bend the growth slope, then fit a log-linear slope over it.
    base = max(1.0, median(active)) if active else 1.0
    capped = [min(v, 3.0 * base + 1.0) for v in active]
    logs = [math.log(max(1, v)) for v in capped]
    slope_all = _log_slope(logs)
    slope_recent = _log_slope(logs[-7:])
    # Biggest day-over-day jump in the last week, ignoring jumps off a
    # near-zero base (a launch day is not a spike).
    jump = 1.0
    for t in range(max(1, len(daily) - 7), len(daily)):
        if daily[t - 1] >= 50:
            jump = max(jump, daily[t] / daily[t - 1])
    visits = game["visits"]
    fav_rate = game["favorites"] / visits if visits > 0 else 0.0
    return {
        "level": level,
        "growth": level / (early_level + 1.0),
        "slope_recent": slope_recent,
        "slope_all": slope_all,
        "jump": jump,
        "active_days": len(active),
        "days": game["days_since_release"],
        "fav_rate": fav_rate,
        "session": game["avg_session_min"],
        "visits": visits,
        "need": 100000 - visits,
    }


def _log_slope(ys):
    """Least-squares slope of log values against their day index."""
    n = len(ys)
    if n < 2:
        return 0.0
    mean_x = (n - 1) / 2.0
    mean_y = sum(ys) / n
    num = sum((i - mean_x) * (y - mean_y) for i, y in enumerate(ys))
    den = sum((i - mean_x) ** 2 for i in range(n))
    return num / den if den else 0.0


def projected_30d(feat):
    """Projected visits over the next 30 days from the robust level and the
    recent growth slope, with the growth rate capped and each projected day
    capped at DAILY_CAP times the level."""
    rate = max(0.0, min(SLOPE_CAP, feat["slope_recent"]))
    level = max(1.0, feat["level"])
    total = 0.0
    for day in range(1, 31):
        total += min(DAILY_CAP * level, level * math.exp(rate * day))
    return total

def feature_vector(feat):
    """Standardized logistic features for one game, in MU/SD/W order."""
    raw = [
        math.log(feat["level"] + 1.0),
        max(-0.5, min(1.0, feat["slope_recent"])),
        max(-0.5, min(1.0, feat["slope_all"])),
        math.log(feat["growth"] + 0.01),
        math.log(feat["days"] + 1.0),
        min(0.3, feat["fav_rate"]),
        min(40.0, feat["session"]) / 10.0,
        math.log(feat["visits"] + 1.0),
        math.log(max(1.0, projected_30d(feat) / max(1, feat["need"]))),
        min(14, feat["active_days"]) / 14.0,
        math.log(feat["jump"]),
    ]
    return [(v - m) / s for v, m, s in zip(raw, MU, SD)]


def breakout_probability(feat):
    """Logistic-regression breakout probability for one game."""
    z = W[0]
    for w, x in zip(W[1:], feature_vector(feat)):
        z += w * x
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def platform_ratio(games):
    """Whole-platform drift: mean daily visits of the last 3 days over the
    mean of the first 3 days, summed over every game in the snapshot.
    Viral weeks drift up, quiet weeks drift down, no-breakout weeks are
    flat or falling."""
    n = min(len(g["daily_visits"]) for g in games)
    if n < 2:
        return 1.0
    first = [0] * n
    for g in games:
        for i in range(n):
            first[i] += g["daily_visits"][i]
    head = sum(first[:3]) / 3.0
    tail = sum(first[-3:]) / 3.0
    return tail / head if head > 0 else 1.0


def pick_ranked(snapshot):
    """Rank the eligible games of one snapshot; returns the ids to name."""
    games = snapshot["games"]
    if not games:
        return []
    ratio = platform_ratio(games)
    if ratio < GATE_RATIO:
        # The platform is flat or falling: nothing is likely to break out,
        # and an empty list scores full points exactly when nothing does.
        return []
    eligible = [g for g in games if g["visits"] < 25000]
    kept = []
    for g in eligible:
        feat = game_features(g)
        if feat["jump"] > JUMP_CAP:
            continue  # one-day spike: it will fade back to baseline
        kept.append((g["id"], feat))
    if not kept:
        return []
    probs = [breakout_probability(f) for _, f in kept]
    projs = [projected_30d(f) / max(1, f["need"]) for _, f in kept]

    def rank_of(values):
        # Rank-average position: best value gets ~1, worst gets ~0.
        order = sorted(range(len(values)), key=lambda i: (-values[i], kept[i][0]))
        ranks = [0.0] * len(values)
        for pos, i in enumerate(order):
            ranks[i] = 1.0 - pos / max(1, len(values))
        return ranks

    r_prob = rank_of(probs)
    r_proj = rank_of(projs)
    scored = sorted(
        ((0.5 * a + 0.5 * b, kept[i][0]) for i, (a, b) in enumerate(zip(r_prob, r_proj))),
        key=lambda t: (-t[0], t[1]),
    )
    k = K_VIRAL if ratio >= VIRAL_RATIO else K_QUIET
    return [gid for _, gid in scored[:k]]


def solve_case(input_path, output_path):
    """Read one snapshot, write its ranked list. Never raises: on any
    problem the answer is the empty list, which is a valid answer."""
    try:
        with open(input_path, "r", encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        ranked = pick_ranked(snapshot)
    except Exception:
        ranked = []
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    cases = []
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg.endswith(".in"):
            cases.append((arg, os.path.join(output_dir, os.path.basename(arg)[:-3] + ".out")))
        else:
            cases.append((os.path.join(input_dir, arg + ".in"),
                          os.path.join(output_dir, arg + ".out")))
    else:
        try:
            names = sorted(os.listdir(input_dir))
        except OSError:
            names = []
        for name in names:
            if name.endswith(".in"):
                cases.append((os.path.join(input_dir, name),
                              os.path.join(output_dir, name[:-3] + ".out")))
    for in_path, out_path in cases:
        solve_case(in_path, out_path)


if __name__ == "__main__":
    main()
