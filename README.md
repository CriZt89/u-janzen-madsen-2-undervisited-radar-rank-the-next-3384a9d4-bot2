# Undervisited Radar

[![make.fun bounty](https://img.shields.io/badge/make.fun-undervisited--radar-blue)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![owner CriZt89](https://img.shields.io/badge/owner-CriZt89-green)](https://github.com/CriZt89)

Entry for the make.fun bounty
[u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
rank games under 25,000 visits by likelihood of passing 100,000 visits
within 30 days.

## Approach

- Week kind (empty / quiet / normal / viral) is estimated from the median
  drift of established games (visits >= 25,000): last-4-days vs first-4-days
  log change. Empty weeks return an empty list; viral weeks return 10.
- Each eligible game is scored by an ensemble of three linear models
  (log final visits, sqrt final visits, breakout log-odds) over features
  for level, growth slope and acceleration, damped 30-day projections,
  spike/fade shape (including spike-robust slopes), age band, and staying
  power (favorites ratio and session length), plus within-snapshot
  percentile features and drift interactions. Weights were fitted offline
  on the 12 public practice snapshots and are hardcoded in `main.py`.
- For quiet and normal weeks the list length is chosen to maximise the
  expected number of passed score bars (0.2 / 0.4 / 0.6) under a prior
  over the breakout count for that week kind.

## Interface

`main.py` (Python 3, stdlib only, deterministic, no network) reads every
`/input/<id>.in` snapshot and writes `/output/<id>.out` as
`{"ranked": [...]}` with at most 10 eligible ids. Optional argv or
`RADAR_IN` / `RADAR_OUT` environment variables override the directories
for local testing.

On the 13 public examples it scores 1.0 on the brief example
(`["g114"]`) and passes all 12 practice snapshots at the 0.4 bar.
