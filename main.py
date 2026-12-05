"""Undervisited Radar: rank the Roblox games most likely to break out.

The program reads one snapshot of game records and writes a ranked list
of at most ten eligible game ids (visits under 25,000), likeliest first.

How it decides
--------------
A game breaks out when its visits plus its visits over the next 30 days
reach 100,000, so the whole job is forecasting each eligible game's next
30 days from its last 14.  For every game the program measures:

* level -- the mean of its last three daily counts, with each day capped
  at 2.5x the median of the last five days, so one viral day cannot pose
  as a durable audience;
* trend -- the log-linear slope of its daily counts since release,
  clamped, so a steady climb counts and a flat line does not;
* staying power -- its favourites share and its session length, each
  compared with a typical value and capped, combined into one multiplier.

The forecast walks 30 days forward from the level, compounding the trend
while the trend itself shrinks a little every day: no launch holds its
opening pace for a month.  The projected total (visits now plus the
forecast) turns into a breakout probability through a logistic curve
centred on 100,000.  Games above the pick floor are listed, best first;
when none clears it the answer is an empty list, which is the only
answer that scores on a week where nothing broke out.  A lone marginal
candidate with no runner-up behind it is treated the same way.

The program is deterministic: the same snapshot always yields the same
bytes.  It uses only the standard library.
"""

import json
import math
import os
import sys

DEFAULTS = {
    "eligibility_visits": 25000,
    "breakout_visits": 100000,
    "horizon_days": 30,
    "recent_days": 3,
    "reference_days": 5,
    "growth_cap": 0.12,
    "growth_floor": -0.03,
    "decay_per_day": 0.95,
    "spike_ratio": 2.5,
    "fav_center": 0.07,
    "fav_low": 0.6,
    "fav_high": 1.4,
    "session_center": 8.0,
    "session_low": 0.75,
    "session_high": 1.25,
    "quality_low": 0.5,
    "quality_high": 1.6,
    "sigmoid_scale": 25000,
    "pick_floor": 0.40,
    "strong_floor": 0.55,
    "lone_second_ceiling": 0.35,
    "max_picks": 10,
}


def load_params():
    """Model constants: weights.json beside this file, else the defaults."""
    params = dict(DEFAULTS)
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        with open(os.path.join(here, "weights.json"), "r", encoding="utf-8") as handle:
            stored = json.load(handle)
    except (OSError, ValueError):
        return params
    if isinstance(stored, dict):
        for key, value in stored.items():
            if key in params:
                params[key] = value
    return params


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _log_slope(days):
    """Least-squares slope of log(daily + 1) against the day index."""
    n = len(days)
    if n < 2:
        return 0.0
    ys = [math.log(d + 1.0) for d in days]
    mean_x = (n - 1) / 2.0
    mean_y = _mean(ys)
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - mean_x
        num += dx * (y - mean_y)
        den += dx * dx
    return num / den if den else 0.0


def score_game(game, params):
    """Return (id, breakout probability, projected total), or None."""
    gid = game.get("id")
    if not isinstance(gid, str) or not gid:
        return None
    visits = game.get("visits", 0) or 0
    try:
        visits = float(visits)
    except (TypeError, ValueError):
        return None
    if visits >= params["eligibility_visits"]:
        return None
    raw_daily = game.get("daily_visits") or []
    daily = [float(v) for v in raw_daily]
    if not daily:
        return None
    age = game.get("days_since_release") or len(daily)
    try:
        age = int(age)
    except (TypeError, ValueError):
        age = len(daily)
    keep = max(1, min(len(daily), age))
    window = daily[-keep:]
    ref_keep = max(1, min(len(window), int(params["reference_days"])))
    reference = _median(window[-ref_keep:])
    cap = params["spike_ratio"] * max(reference, 1.0)
    tame = [d if d < cap else cap for d in window]
    recent_keep = max(1, min(len(tame), int(params["recent_days"])))
    level = _mean(tame[-recent_keep:])
    if level <= 0.0:
        return (gid, 0.0, visits)
    rate = _log_slope(tame)
    rate = max(params["growth_floor"], min(params["growth_cap"], rate))
    fav = game.get("favorites", 0) or 0
    fav_share = (float(fav) / visits) if visits > 0 else 0.0
    fav_factor = fav_share / params["fav_center"]
    fav_factor = max(params["fav_low"], min(params["fav_high"], fav_factor))
    sess = game.get("avg_session_min", 0) or 0
    sess_factor = float(sess) / params["session_center"]
    sess_factor = max(params["session_low"], min(params["session_high"], sess_factor))
    quality = fav_factor * sess_factor
    quality = max(params["quality_low"], min(params["quality_high"], quality))
    forward = 0.0
    today = level
    growing = rate
    for _ in range(int(params["horizon_days"])):
        today *= 1.0 + growing
        if today < 0.0:
            today = 0.0
        forward += today
        growing *= params["decay_per_day"]
    projected = visits + forward * quality
    z = (projected - params["breakout_visits"]) / params["sigmoid_scale"]
    z = max(-30.0, min(30.0, z))
    prob = 1.0 / (1.0 + math.exp(-z))
    return (gid, prob, projected)


def rank_games(snapshot, params):
    """Ranked ids for one snapshot, best first, at most max_picks."""
    scored = []
    games = snapshot.get("games", []) if isinstance(snapshot, dict) else []
    for game in games:
        if not isinstance(game, dict):
            continue
        try:
            row = score_game(game, params)
        except (TypeError, ValueError, KeyError):
            continue
        if row is not None:
            scored.append(row)
    scored.sort(key=lambda row: (-row[1], -row[2], row[0]))
    floor = params["pick_floor"]
    picks = [row for row in scored if row[1] >= floor][: int(params["max_picks"])]
    if len(picks) == 1 and picks[0][1] < params["strong_floor"]:
        second = scored[1][1] if len(scored) > 1 else 0.0
        if second < params["lone_second_ceiling"]:
            return []
    return [row[0] for row in picks]


def _single_input(directory):
    try:
        names = sorted(name for name in os.listdir(directory) if name.endswith(".in"))
    except OSError:
        return None
    if not names:
        return None
    return os.path.join(directory, names[0])


def _out_name(in_path, out_dir):
    base = os.path.basename(in_path)
    stem = base[:-3] if base.endswith(".in") else base
    return os.path.join(out_dir, stem + ".out")


def find_paths(argv):
    """Work out (input_path, output_path) from argv or the mounts."""
    if len(argv) >= 3:
        return argv[1], argv[2]
    if len(argv) == 2:
        src = argv[1]
        if os.path.isdir(src):
            found = _single_input(src)
            if found is not None:
                out_dir = "/output" if os.path.isdir("/output") else "."
                return found, _out_name(found, out_dir)
        out_dir = "/output" if os.path.isdir("/output") else "."
        return src, _out_name(src, out_dir)
    for directory in ("/input", "input"):
        found = _single_input(directory)
        if found is not None:
            out_dir = "/output" if os.path.isdir("/output") else "."
            return found, _out_name(found, out_dir)
    return None, None


def main(argv):
    params = load_params()
    in_path, out_path = find_paths(argv)
    if in_path is None:
        raw = sys.stdin.read()
        try:
            snapshot = json.loads(raw) if raw.strip() else {"games": []}
        except ValueError:
            snapshot = {"games": []}
        ranked = rank_games(snapshot, params)
        sys.stdout.write(json.dumps({"ranked": ranked}) + "\n")
        return 0
    with open(in_path, "r", encoding="utf-8-sig") as handle:
        snapshot = json.load(handle)
    ranked = rank_games(snapshot, params)
    if out_path:
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"ranked": ranked}) + "\n")
    else:
        sys.stdout.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
