#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one simulated Roblox snapshot (JSON: snapshot_date + games, each with
id, name, creator, visits, favorites, avg_session_min, days_since_release
and 14 daily visit counts) from /input/<id>.in and writes a ranked shortlist
of at most 10 eligible game ids (visits < 25000) to /output/<id>.out, as
{"ranked": [...]}.  A game breaks out when its visits reach 100,000 within
the 30 days after the snapshot.

Method: a logistic model fitted on the kit's 12 public practice snapshots
(2,325 eligible games, 68 breakouts).  Each game gets a breakout
probability from trend and quality signals; the list length adapts to how
many breakouts the week is expected to hold; a week whose established
games are all shrinking is answered with an empty list (in the practice
set, the three no-breakout weeks are exactly the ones where the platform
drifted down).

Signals, per game (all from the snapshot alone):
  * log-linear growth slope of daily visits, fitted on the days since
    release only, so a new launch's pre-release zeros never read as growth;
    the same slope over the last 7 days; and the change of slope between
    the two halves of the window.  A late surge that only appears in the
    second half is penalised: in the practice set, games whose second-half
    slope jumped by 0.2 or more never broke out.
  * level: the fitted daily-visits level at the snapshot, and the recent
    3-day mean.  A breakout needs roughly 100,000 - visits more visits in
    30 days, so the ratio of what is still needed to the recent daily
    rate ("need_days") is a core feature, as is that need discounted by
    15 days of trend growth.
  * staying power: the share of visits that became favorites, and the
    average session length.  Both separate steady growers from one-day
    spikes that fade within days.
  * spike share: the biggest single day over the 14-day total.  High
    slope on top of a high spike share is a fading spike, not a takeoff.
  * newness: games with only 1-2 days of history break out far above the
    base rate (a day-1 game with a strong first day is a launch taking
    off), so 1-day and 2-day games get their own terms, the 1-day term
    scaled by its first-day level.

Week context, from the whole snapshot (the kind of week is not labelled):
  * the mean growth slope of the established games (visits >= 25,000)
    and of the eligible games, and the platform's recent-3-days over
    first-3-days visit ratio.  In a viral week the whole platform drifts
    up and growing games grow faster; in a week where nothing broke out
    it drifts down.

The fitted coefficients live in weights.json next to this file (fitted on
the 12 public practice snapshots, leave-one-snapshot-out score 7.42/12
with 8 of 12 practice tests passing the 0.4 bar; in-sample 7.36/12 under
the uncorrected score and 8.91/13 on the kit checker over all 13 public
examples).  Note the score's denominator is capped at 10 rank terms, so
in a viral week (more than 10 breakouts) a full 10-pick list costs
nothing extra: the list is filled to 10 whenever enough games clear the
probability threshold.
Standard library only.  Deterministic: no clock, no randomness, no
network; ties break on the game id, so two runs write byte-identical
output.
"""

import json
import math
import os
import sys

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
HERE = os.path.dirname(os.path.abspath(__file__))

PICK_THRESHOLD = 0.15
MAX_PICKS = 10
ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_TARGET = 100000

# A week is answered with an empty list when the established games are
# shrinking on both measures: mean log-slope below -0.008/day and recent
# 3-day visits below 95% of the first 3 days.  On the practice set this
# fires exactly on the three no-breakout weeks and on no other week.
EMPTY_EST_SLOPE = -0.008
EMPTY_PLAT_RECENT = 0.95


def safe_log(x):
    return math.log(x if x > 1e-9 else 1e-9)


def loglin(xs, ys):
    """Least-squares slope and fitted level at the last x of log values."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return 0.0, math.exp(ys[0])
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, math.exp(my)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    level = math.exp(my + slope * (xs[-1] - mx))
    return slope, level


def game_features(game):
    d = [max(int(v), 0) for v in game.get("daily_visits", [])]
    visits = max(int(game.get("visits", 0)), 0)
    fav_ratio = float(game.get("favorites", 0)) / max(visits, 1)
    session = float(game.get("avg_session_min", 0.0))
    age = max(int(game.get("days_since_release", 1)), 1)

    nz = [(i, v) for i, v in enumerate(d) if v > 0]
    slope, level = loglin([i for i, _ in nz], [math.log(v) for _, v in nz])
    first = nz[:7]
    second = nz[7:]
    slope_first, _ = loglin([i for i, _ in first],
                            [math.log(v) for _, v in first])
    slope_second, _ = loglin([i for i, _ in second],
                             [math.log(v) for _, v in second])
    accel = slope_second - slope_first

    last7 = [(i, v) for i, v in enumerate(d[-7:]) if v > 0]
    slope7, _ = loglin([i for i, _ in last7],
                       [math.log(v) for _, v in last7])

    recent = sum(d[-3:]) / 3.0 if d else 0.0
    total14 = sum(d)
    spike = (max(d) / total14) if total14 > 0 else 0.0
    ndays = len(nz)
    need = max(BREAKOUT_TARGET - visits, 1)
    need_days = need / max(recent, 1.0)
    grow15 = math.exp(max(min(slope, 0.4), -0.2) * 15.0)
    last3 = sum(d[-3:]) / max(sum(d[-6:-3]), 1.0) if len(d) >= 3 else 1.0
    wk2 = sum(d[7:]) / max(sum(d[:7]), 1.0) if d else 0.0
    log_recent = safe_log(recent + 1.0)

    return [
        1.0,
        log_recent,
        slope,
        fav_ratio * 10.0,
        session / 10.0,
        safe_log(age),
        spike,
        accel,
        ndays / 14.0,
        safe_log(visits + 1.0),
        slope * spike,
        max(accel, 0.0) * 5.0,
        1.0 if ndays == 1 else 0.0,
        safe_log(level + 1.0),
        safe_log(need_days),
        safe_log(grow15),
        slope * safe_log(need_days),
        1.0 if ndays == 2 else 0.0,
        # week features are appended by rank_snapshot
        slope7,
        safe_log(last3),
        safe_log(wk2),
        (1.0 if ndays == 1 else 0.0) * log_recent,
    ]


def week_features(games):
    established = [g for g in games
                   if int(g.get("visits", 0)) >= ELIGIBLE_MAX_VISITS]
    eligible = [g for g in games
                if int(g.get("visits", 0)) < ELIGIBLE_MAX_VISITS]

    def mean_slope(gs):
        if not gs:
            return 0.0
        total = 0.0
        for g in gs:
            d = [max(int(v), 0) for v in g.get("daily_visits", [])]
            nz = [(i, v) for i, v in enumerate(d) if v > 0]
            s, _ = loglin([i for i, _ in nz],
                          [math.log(v) for _, v in nz])
            total += s
        return total / len(gs)

    est_recent = sum(sum(g.get("daily_visits", [])[-3:])
                     for g in established)
    est_first = sum(sum(g.get("daily_visits", [])[:3])
                    for g in established)
    plat_recent = est_recent / max(est_first, 1.0)
    return {
        "est_slope": mean_slope(established),
        "elig_slope": mean_slope(eligible),
        "plat_recent": plat_recent,
    }


def load_weights():
    with open(os.path.join(HERE, "weights.json"), "r",
              encoding="utf-8") as fh:
        return json.load(fh)


def breakout_probability(feats, model):
    # feats[0] is the constant 1.0; mu/sd cover feats[1:24], and
    # weights[0] is the intercept, weights[1:24] the slopes.
    w = model["weights"]
    mu = model["mu"]
    sd = model["sd"]
    z = w[0]
    for i in range(1, len(feats)):
        z += w[i] * (feats[i] - mu[i - 1]) / sd[i - 1]
    z = model["cal_a"] * z + model["cal_b"]
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 30 else 1.0
    ez = math.exp(z) if z > -30 else 0.0
    return ez / (1.0 + ez)


def rank_snapshot(snapshot, model):
    games = snapshot.get("games", [])
    wf = week_features(games)

    if (wf["est_slope"] < EMPTY_EST_SLOPE
            and wf["plat_recent"] < EMPTY_PLAT_RECENT):
        return []

    scored = []
    for game in games:
        if int(game.get("visits", 0)) >= ELIGIBLE_MAX_VISITS:
            continue
        feats = game_features(game)
        # insert the three week features at their fitted positions
        # (indices 18, 19, 20 of the feature vector).
        feats = (feats[:18]
                 + [wf["est_slope"] * 20.0, wf["elig_slope"] * 20.0,
                    wf["plat_recent"]]
                 + feats[18:])
        p = breakout_probability(feats, model)
        scored.append((p, str(game.get("id", ""))))
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    count = sum(1 for p, _ in scored if p >= PICK_THRESHOLD)
    k = max(1, min(count, MAX_PICKS))
    return [gid for _, gid in scored[:k]]


def process_file(in_path, out_path, model):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot, model)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")
    return ranked


def main(argv):
    model = load_weights()
    if len(argv) >= 3:
        process_file(argv[1], argv[2], model)
        return 0
    in_dir = argv[1] if len(argv) >= 2 else INPUT_DIR
    out_dir = OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except FileNotFoundError:
        return 0
    for name in names:
        out_name = name[:-3] + ".out"
        try:
            process_file(os.path.join(in_dir, name),
                         os.path.join(out_dir, out_name), model)
        except Exception as exc:  # one bad case must not kill the rest
            print("undervisited-radar: %s: %s" % (name, exc),
                  file=sys.stderr)
            with open(os.path.join(out_dir, out_name), "w",
                      encoding="utf-8") as fh:
                json.dump({"ranked": []}, fh)
                fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
