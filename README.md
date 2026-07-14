# LosAlamos_NAU-CModel_Flu — 2025–2026 Season

Model files, configurations, fitting targets, and submissions for the
**LosAlamos_NAU-CModel_Flu** entry in the CDC
[FluSight forecasting challenge](https://github.com/cdcepi/FluSight-forecast-hub), 2025–2026 season.

- **Team:** Los Alamos National Laboratory & Northern Arizona University
- **Model:** Compartmental model with Bayesian inference — `CModel_Flu` (v2.0)
- **Method:** a compartmental SIR model with a time-dependent transmission rate, parametrized from
  hospitalization data by Bayesian inference (PyBNF), with uncertainty quantification and calibration.

This repository shares the files needed to reproduce and build on the season's models. Large model
outputs (MCMC chains, posterior trajectories) are intentionally **not** included.

## The model

A per-jurisdiction SIR model written in [BioNetGen](https://bionetgen.org) (BNGL) and fit with
[PyBNF](https://pybnf.readthedocs.io):

- **State** (fractions of the initial susceptible pool): `S → I → R`, plus a `counter()` observable
  that advances at rate 1 so the observable `t` tracks simulation time in weeks.
- **Dynamics:** infection `S + I → I + I` at rate `beta(t)`; removal `I → R` at rate `gamma`.
- **Transmission `beta(t)`** is a piecewise-constant (step) function whose phase boundaries are
  cumulative offsets `t0, t0+t1, t0+t1+t2, …`; the final phase governs the forecast horizon.
- **Observation:** `H_weekly = I · S · mult · beta(t) · scaled`, where `mult` is a fitted ~O(1)
  reporting scaler and `scaled` is a **fixed per-state magnitude anchor** (≈5–6× the season peak)
  that absorbs the ~100× population range so `mult` keeps the same prior across states.
- **Inference:** adaptive MCMC (`fit_type = am`) with a dynamic negative-binomial likelihood
  (`objfunc = neg_bin_dynamic`); parameter `r` is the NB dispersion.

### Two- vs five-phase `beta`

The 2025–26 season was single-wave in most states but **genuinely two-wave in seven**. Each state uses
the number of `beta` phases its data warranted, chosen by a fast Differential-Evolution + sum-of-squares
triage (see `scripts/`):

| structure | free `beta` params | jurisdictions |
|-----------|--------------------|---------------|
| **5-phase** | `b0…b4`, `t0…t4` | Alabama, Arizona, Arkansas, Florida, Mississippi, Oklahoma, Tennessee |
| **2-phase** | `b0, b1`, `t0, t1` | the other 45 |

Each `conf_files/<state>.conf` carries `starting_params` = the DE maximum-likelihood estimate, which
seeds the adaptive-MCMC run.

## Repository layout

| path | contents |
|------|----------|
| `model_files/` | 52 BNGL models (one per jurisdiction), 2- or 5-phase per the triage |
| `conf_files/`  | 52 PyBNF configs (`am` + `neg_bin_dynamic`), seeded with DE MLEs |
| `exp_files/`   | 53 fitting targets (weekly flu admissions), full 2025–26 season |
| `submissions/` | 28 weekly CDC-format quantile submissions (2025-11-22 … 2026-05-30) |
| `data/`        | `locations.csv`; `target-hospital-admissions.csv` (hub final truth) |
| `scripts/`     | exp generation, mass file automation, PyBNF→CDC conversion, plotting |
| `templates/`   | model & conf templates used to generate per-state files |
| `model-metadata/` | FluSight hub team metadata (`.yml`) |
| `figures/`     | per-state fit montage + example fits |
| `config.py`    | central path configuration (auto-detects the repo; override via env vars) |

## Fitting targets and the backfill caveat

`exp_files/*.exp` are weekly influenza hospital admissions per jurisdiction, indexed from
**week 0 = MMWR epiweek 26/2025 (week ending 2025-06-28)** through **2026-05-30** (49 weeks). They are
derived from the FluSight hub's **final** `target-hospital-admissions.csv`.

> **Backfill.** These targets are the fully-revised, end-of-season values. The real-time weekly
> submissions in `submissions/` were made against provisional snapshots that under-counted the most
> recent weeks (median ≈ 3%, up to +35% for individual week/state pairs). Models re-fit against these
> final targets will therefore differ slightly from what was submitted in real time. Note that `scaled`
> is a *constant* and does **not** correct backfill (that would require a time-varying term).

## Running the pipeline

Requires Python 3 with `pybnf`, `bionetgen`, `numpy`, `scipy`, `pandas`, `matplotlib`, `pymmwr`
(see `requirements.txt`). Set the two machine-specific paths (or rely on the auto-detected repo root):

```bash
export BNG_COMMAND=/path/to/BioNetGen/BNG2.pl    # required to run fits
# export NAU_FLU_ROOT=/path/to/this/repo         # optional; config.py auto-detects it
```

Typical flow:

0. **Localize the conf paths** to your machine (one time after cloning) —
   `python scripts/setup_paths.py` (fills the `{{REPO_ROOT}}`/`{{BNG_COMMAND}}` placeholders;
   leave the resulting local path edits uncommitted).
1. **Build fitting targets** from the included hub data — `python scripts/build_exp_from_target_data.py`
   (or `110624_exp_generator_v2.py` to regenerate from a raw CDC HRD `*_Hdata.csv` snapshot).
2. **Fit all states in parallel** — `python scripts/110624_paralell.py` (runs `pybnf -c <conf>` per state).
3. **Convert MCMC output → CDC quantile CSV** — `python scripts/PyBNF_to_CDC_121524.py`.

`scripts/110624_everything.py` bundles the mass file-management helpers: generate per-state model/conf
files from the templates, add `beta` steps + parameters, and propagate MLEs into `starting_params`.

## Season notes & known limitations

- **Puerto Rico** is a persistent misfit for this temperate single-winter-wave SIR — it shows
  year-round circulation (an elevated summer baseline and a sustained tail) that additional `beta`
  phases do not resolve. Kept 2-phase and flagged for different treatment.
- The **US** row in each submission is aggregated across states in `PyBNF_to_CDC_121524.py`.
- Only the `wk inc flu hosp` quantile target is produced; the optional FluSight targets
  (rate-change, peak, ED-visit) are not.

## Contributors

**Northern Arizona University:** Ely Finn Miller, Ye Chen, Richard Posner, Jaechoul Lee,
Joseph R Mihaljevic, Avery Drennan, Colin James Grosvenor, Bria Jayde Fiebiger, Kylie Ann Geist,
Amir Aman Gill, Y-Minh B Truong, Ozbej Bernik, Maya Baltz, Adam Smart.

**Los Alamos National Laboratory:** William Scott Hlavacek, Yen Ting Lin, Abhishek Mallela.

See `model-metadata/LosAlamos_NAU-CModel_Flu.yml` for contacts.

## License

[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) (per the team's FluSight model metadata).
