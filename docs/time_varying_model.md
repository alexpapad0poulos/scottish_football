# Design note: time-varying team strengths

Status: proposal for sign-off.

## Why

The stationary model fits each club with one strength for 2000–2025. Its
predictive check against the real seasons fails in a systematic way:

| Old Firm statistic | Simulated (stationary, 38-game) | Real |
|---|---|---|
| Finish 1‑2 | 97.5% | 85% |
| PPG gap, mean (sd) | 1.01 (0.14) | 1.11 (0.17) |
| Weaker Old Firm club − best other club, sd | 0.23 | 0.32 |

6 of 20 real seasons fall outside the simulated 90% range (about 2 expected).
The model averages away eras when both clubs were strong (2001–04, 2022‑23) and
seasons when one was weak (2006‑07, 2017‑18). The format question depends on
exactly those close seasons.

## Decisions

| Choice | Decision |
|---|---|
| Strength dynamics | AR(1) deviations around a long-run club mean |
| Sampler | NumPyro NUTS (replaces nessai for this model) |
| Matches fitted | Pre-split only (first 33 per club), as in the stationary model |
| Season-level terms | Goal level `mu` and home advantage both vary by season (partially pooled) |
| Observation model | Poisson. The data shows no overdispersion: the NB fit is prior-limited and Poisson is preferred by a Bayes factor of about 130:1 |

## Model

Indices: club *c* (19), data season *s* (20, in order). Δ_s is the number of
calendar seasons between data seasons s−1 and s. It is usually 1, but 5 for
2011‑12 → 2016‑17 and 2 for 2018‑19 → 2020‑21.

**Goals**

```
home_goals ~ Poisson(exp(mu_s + h_s + att[c_home,s] − def[c_away,s]))
away_goals ~ Poisson(exp(mu_s        + att[c_away,s] − def[c_home,s]))
```

**Season-level terms** (non-centred):

```
mu_s = mu + σ_mu · u_s        u_s ~ N(0,1)
h_s  = h  + σ_h  · v_s        v_s ~ N(0,1)
```

**Team strengths:** a long-run club mean plus an AR(1) deviation. The attack
strength is shown here; defence is the same, with its own parameters.

```
att[c,s] = σ_att · a_c + d[c,s]          a_c ~ N(0,1)
d[c,1]   = σ_dev · z[c,1]
d[c,s]   = ρ^Δ_s · d[c,s−1] + σ_dev · sqrt(1 − ρ^(2Δ_s)) · z[c,s]      z ~ N(0,1)
```

This is a stationary AR(1): σ_dev is the size of a club's season-to-season
departure from its own mean, and ρ is the persistence per calendar year.
- ρ = 0 means independent seasons; ρ → 1 is close to a random walk.
- Gaps simply mean more drift has accumulated.
- Each club's deviation is defined in every data season, including seasons it
  wasn't in the league. Those cells only follow the prior; they keep the code
  vectorised and give a natural forecast for a club returning after a gap
  (e.g. Rangers in 2016‑17).

**Identifiability:** in each season, attack and defence are centred over the
12 clubs actually in the league that season.

**Priors**

| Parameter | Prior | Reasoning |
|---|---|---|
| mu, h | N(0, 1.5), N(0, 0.3) | As in the stationary model |
| σ_att, σ_def | HalfNormal(0.5) | As in the stationary model (fitted ≈ 0.25–0.30) |
| σ_dev (attack, defence) | HalfNormal(0.3) | Season-to-season changes smaller than between-club differences |
| ρ (attack, defence) | Beta(2, 2) | Weakly favours intermediate persistence |
| σ_mu, σ_h | HalfNormal(0.1) | Goals/game vary ~2.5–2.9 by season; 2020‑21 home advantage likely reduced |

**Size:** 2 × (19 club means + 19 × 20 AR deviations) + 2 × 20 season terms + 10
scalars ≈ **850 sampled parameters**, about 520 of which are informed by
matches. This is routine for NUTS: expect minutes per fit on CPU (3,956 matches).

## Sampling and outputs

- NUTS: 4 chains, 1000 warm-up + 1000 draws each, seeded.
- Diagnostics are saved and printed, and the run fails loudly if they fail:
  R-hat < 1.01, bulk/tail effective sample size > 400, zero divergences.
- The posterior is saved as a compressed `.npz` file plus `meta.json`
  (model type, dynamics, teams, seasons). The loader exposes the same
  `.posterior` DataFrame interface as bilby results, adding per-season effective
  strengths (`attack_eff_{i}_{season}`, `defence_eff_…`, `mu_{season}`,
  `home_adv_{season}`). This keeps `ppc_run.py`, `LOO.py` and
  `recovery_check.py` working.
- Model comparison (stationary vs dynamic): PSIS-LOO on match-level
  log-likelihoods (arviz), since NUTS gives no evidence.

## Code changes

| File | Change |
|---|---|
| `src/dynamic_model.py` (new) | NumPyro models: `stationary` (re-implementation of the current model) and `ar1`; derivation of per-season effective strengths |
| `run_dynamic.py` (new) | CLI: fit, diagnostics, save |
| `src/results.py` | Load NumPyro fits alongside bilby results |
| `src/league_format_sim.py` | `MatchModel.from_sample(..., season=)` uses season-specific strengths, `mu` and home advantage when present; `run_comparison` passes each draw's season |
| `generate_mock_season_data.py` | Dynamic injection: known AR(1) trajectories |
| `recovery_check.py` | Compare per-season strengths and the AR/season hyper-parameters |
| `LOO.py` | Held-out season becomes a latent season with no data (its strengths are inferred from neighbouring seasons) |
| `environment.yml` | Add `jax`, `numpyro`, `arviz` |
| `tests/` | Model shapes, centring, AR(1) gap variance, stationary-model equivalence, season-aware simulation |

## Validation sequence

1. **Sampler cross-check.** Fit the stationary model with NUTS and compare it
   with the existing nessai posterior (out_poisson): parameter medians and
   intervals should agree within Monte Carlo error. This validates the new
   code and sampler before anything new is added.
2. **Dynamic injection–recovery.** Simulate seasons from known AR(1)
   trajectories (real line-ups, 38-game split). Recover the trajectories, ρ and
   σ_dev at the right coverage.
3. **Real fit.** Diagnostics clean; PSIS-LOO dynamic vs stationary.
4. **Predictive check:** reproduces Old Firm 1‑2 in about 85% of seasons,
   the spread of gaps, and roughly uniform per-season percentiles.
5. **Format comparison per season**, then the hold-out test.

## Extending the data (after validation step 3)

Extra seasons to add:
- the seasons without Rangers in the top flight (2012‑13 to 2015‑16);
- the curtailed 2019‑20;
- the seasons before the split (10-club leagues with 4 round-robins and no split).

**Fit on them; don't simulate formats from them.**

| | Fit the model | Format simulations |
|---|---|---|
| 2012‑16 (no Rangers) | Yes. Fills the 5-year gap, so AR(1) persistence and the other clubs' trajectories are estimated from data rather than prior drift. Rangers simply have no matches (latent). | No: the Old Firm question needs both clubs |
| 2019‑20 (curtailed) | Yes, all matches (all are before any split) | No: incomplete season |
| Pre-split era | Yes, all matches (nothing to exclude). Longer series for ρ and σ_dev; season-level `mu` and home advantage absorb changes in scoring | Possibly as a check: simulate them under their own no-split format and compare with reality |

**Code needed:**
- **The loader** checks each season against its expected structure (number of clubs, games per club, split or not, complete or curtailed) instead of a fixed 12 clubs and 38 games.
- **`pre_split_matches`** keeps all matches when a season had no split.
- **Centring within season** already handles 10- and 12-club leagues.
- **Simulation line-ups:** only seasons containing both Old Firm clubs, as now. That selection gets recorded explicitly.

**Caveats:**
- Club names in older files need checking for consistency.
- Before 1994‑95 a win was worth 2 points. This doesn't affect a goals model, but any real-table baselines must use the right rule.

## Interpretation changes

- Results read as *"had season S been played under format X, given that
  season's strengths"*. Pooling over seasons averages over realistic strength
  configurations, and the format effect can be split by close and dominant
  seasons.
- Strengths stay exogenous: the model captures the mechanical effect of the
  schedule, not feedback such as the split changing revenue and therefore
  strength.
