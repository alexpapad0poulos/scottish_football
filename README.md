# Scottish football: does the league split affect Old Firm dominance?

A Bayesian goals model (team attack/defence + home advantage, Poisson or Negative
Binomial) is fitted to Scottish top-flight results. Seasons are then simulated
from the posterior under three formats, comparing the points-per-game gap between
Celtic/Rangers and the rest:

| Format      | Structure                                    | Games |
|-------------|----------------------------------------------|-------|
| `nosplit44` | 4 round-robins                               | 44    |
| `split32`   | 2 round-robins, then 2 within each half      | 32    |
| `split38`   | 3 round-robins, then 1 within each half (current) | 38 |

Each simulated season uses a real season's 12-club line-up (cycling through all
seasons in `data/`).

## Data

`data/scotland_YYYYYY.csv`, one file per season, in the football-data.co.uk
layout. Only `Date, HomeTeam, AwayTeam, FTHG, FTAG` are used. There are 20
seasons from 2000‑01 to 2024‑25. 2012‑13 to 2015‑16 (Rangers not in the top
flight) and 2019‑20 (curtailed) are not included. The loader checks that every
season has 228 matches, 12 clubs and 38 games per club, and raises an error
otherwise.

## Environment

```bash
conda env create -f environment.yml
conda activate scottish_football
```

## Running

Run all commands from the repository root.

1. **Fit.** Use HTCondor (16 cores, both models):
   ```bash
   condor_submit condor/fit.sub
   ```
   Or run directly:
   ```bash
   python run_league.py --model negbinom          # writes out_negbinom/
   ```
   The result's metadata records the model type, team index and seasons, and
   the later scripts read them from there.

2. **Format comparison:**
   ```bash
   python ppc_run.py --result out_negbinom/football_multiseason_result.json
   ```
   This writes `format_metrics_draws.csv`, `format_metrics_summary.csv` and
   `format_comparison.png` next to the result.

3. **Hold-out validation.** Fit without the season, then predict its pre-split points:
   ```bash
   condor_submit condor/fit.sub \
       -append 'extra = --exclude-season 200304 --outdir out_holdout_200304_$(model)' \
       -append 'tag = _holdout_200304'
   python LOO.py --result out_holdout_200304_negbinom/football_multiseason_result.json --season 200304
   ```

4. **Synthetic recovery.** Generate seasons from known parameters, then refit:
   ```bash
   python generate_mock_season_data.py --result out_negbinom/football_multiseason_result.json --outdir sim_data
   python run_league.py --data-dir sim_data --outdir out_mock_negbinom
   ```

Every script takes `--help` and `--seed`. Results fitted before metadata was
recorded can still be used by passing `--model poisson|negbinom`.

## Code layout

| Module | Purpose |
|---|---|
| `src/load_data.py` | Read and validate season CSVs |
| `src/league_formats.py` | Pre-split selection, team index, likelihood arrays, line-ups |
| `src/likelihood.py` | Priors, likelihood, and `effective_strengths` / `expected_goals` (shared with the simulator) |
| `src/league_format_sim.py` | Fixtures, format simulation, gap metrics |
| `src/table.py` | League table and ranking (points, goal difference, goals for) |
| `src/plotting.py` | Figures |
| `src/results.py` | Read a fitted result with its model type and team index |

## Known modelling limitations

- Team strengths are constant across all seasons (an "era-average").
- The spread of team strengths (`sigma_attack`, `sigma_defence`) is learnt with a
  HalfNormal(0.5) prior. This partially pools clubs with little data (e.g.
  Gretna) towards the league average. `run_league.py --sigma fixed` reproduces
  the original model, with the spread fixed at 1 and no pooling, for a
  sensitivity check.
- By default only pre-split matches are fitted. A pre-split match is one where
  both clubs are within their first 33 games. Postponed fixtures leave a few
  clubs with 31–32 such games (2002‑03, 2007‑08, 2010‑11).
