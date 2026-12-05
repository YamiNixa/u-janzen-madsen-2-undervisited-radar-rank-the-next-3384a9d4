# Undervisited Radar: Rank the Next Roblox Breakout

Entry for make.fun competition
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4` ($500).

`main.py` reads one snapshot of Roblox game records from
`/input/<id>.in` and writes a ranked shortlist of at most 10 game ids
(only games under 25,000 total visits) to `/output/<id>.out`.
It predicts which small games will pass 100,000 visits within the
30 days after the snapshot.

## Method

A logistic model over trend and quality signals, fitted on the kit's
12 public practice snapshots (leave-one-snapshot-out: 7.42/12 total
score with the checker's denominator, 8 of 12 practice tests passing
the 0.4 bar; kit checker over all 13 public examples: 8.91/13):

- **Sustained growth over spikes.** Log-linear growth slope of daily
  visits (fitted on days since release only, so pre-release zeros never
  read as growth), the last-7-day slope, and the change of slope between
  the two halves of the window. A late surge is penalised — in the
  practice set, games whose second-half slope jumped by 0.2+/day never
  broke out. High slope on top of a high single-day spike share is a
  fading spike, not a takeoff.
- **How far to go.** The ratio of visits still needed to reach 100,000
  over the recent daily rate, discounted by 15 days of trend growth.
- **Staying power.** Favourites share and average session length
  separate steady growers from one-day spikes.
- **New launches.** Games with 1–2 days of history break out far above
  the base rate, so they get their own terms (the 1-day term scaled by
  its first-day level).
- **Week context.** The mean growth slope of the established games and
  of the eligible games, plus the platform's recent-3-days over
  first-3-days ratio. A week where the established games are shrinking
  on both measures is answered with an empty list — on the practice set
  that fires exactly on the three no-breakout weeks.

List length adapts to the expected number of breakouts (games with
probability ≥ 0.15, capped at 10, at least 1 when the week is not
empty).

## Files

- `main.py` — the entry (Python 3.13, standard library only,
  deterministic: no clock, no randomness, no network).
- `weights.json` — the fitted logistic coefficients (readable data,
  fitted on the 12 public practice snapshots).

## Run locally

```sh
mkdir -p /tmp/in /tmp/out
cp <kit>/examples/input/*.in /tmp/in/
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
```

Or grade with the kit CLI:

```sh
node <kit>/cli/makefun.mjs grade-local --kit <kit> --bot <this repo> --driver process
```
