# Contextual xG: XGBoost + Calibration + SHAP

**Decoding Contextual Expected Goals (xG): An End-to-End Visual Investigation of Shot Conversion Dynamics Using Gradient Boosted Trees (XGBoost) and SHAP**

A model of the probability that a shot becomes a goal (expected goals, xG) for every shot in the top five European leagues, 2012–2017. The model uses the shot location and the match context (score, fast breaks, body part, …). Its probabilities are calibrated, explained with SHAP, and used to re-rate the finishing of players and teams.

| Question | Content | Where |
|---|---|---|
| **RQ1** | Shot distribution and conversion rates by pitch zone; differences by match state, fast breaks and body part | Step 3 · `notebook/02_eda_rq1.ipynb` |
| **RQ2** | How well XGBoost estimates xG, and whether its probabilities can be trusted (calibration) | Steps 5–6 · `notebook/03_modeling_rq2.ipynb` |
| **RQ3** | SHAP: which features and interactions drive xG; how xG re-rates finishing performance | Steps 7–8 · `notebook/04_shap_finishing_rq3.ipynb` |

---

## 1. Data

[Kaggle: Football Events](https://www.kaggle.com/datasets/secareanualin/football-events). Put the 3 files in `data/raw/` (do not modify them):

```
data/raw/events.csv       # ~941k in-match events
data/raw/ginf.csv         # match information (league, season, final score)
data/raw/dictionary.txt   # code book
```

After filtering (steps 2.2–2.3), the modelling set contains **219,801 shots from 9,049 matches**, excluding penalties, direct free kicks and own goals. All xG figures in this project are **non-penalty**.

## 2. Installation

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Tested with Python 3.12.6, pandas 2.3.1, scikit-learn 1.7.1, xgboost 3.1.3, optuna 5.1.0, shap 0.54.1.

## 3. Usage

```bash
python run_all.py                 # full pipeline; the first run tunes Optuna (~12 min), later runs resume from models/optuna_xgb.db
python run_all.py --fresh         # delete the Optuna study -> re-tune from scratch (~20 min on a laptop)
python run_all.py --from 6        # start from a given step (earlier steps must already have results)
python run_all.py --notebooks     # also re-run the 5 notebooks at the end
python -m pytest -q               # 28 tests
python -m src.quality             # quality gates -> report/tables/quality_gates.csv
```

Each step can also be run on its own: `python -m src.models.xgb_model` (step 5), `python -m src.evaluate` (6), `python -m src.explain` (7), `python -m src.finishing` (8).

**Reproducibility:** `RANDOM_STATE = 42` for every random component (GroupKFold, Optuna TPE, XGBoost, bootstrap, simulations). All parameters live in `config.yaml`. A rerun from scratch reproduces the saved tables exactly (gate 6b, see section 6).

## 4. Pipeline

```
[2.1] Load + audit        events.csv + ginf.csv → check codes, missing values, goals vs final score
   │
[2.2-2.3] Shot table      keep real shots · match state (score BEFORE the shot) · context · leakage guard
   │                      drop 25 matches whose goal events do not match the final score
[2.4] Split               train 2012–2015 · calib 2016 · test 2017 (by season)
   │                      + GroupKFold(5) by match on train
[3]   EDA (RQ1)           rates by zone/context, Wilson CI, chi², zone-standardised rates, odds ratios
   │
[5]   Models (RQ2)        constant → logistic (location) → logistic (all features) → XGBoost
   │                      Optuna, 60 trials, log-loss objective, no class re-balancing
[6]   Calibration (RQ2)   raw / Platt / isotonic, chosen by CV inside the calib season → evaluated on test,
   │                      1,000 bootstrap resamples of matches
[7]   SHAP (RQ3)          TreeSHAP + interaction values on test
   │
[8]   Finishing (RQ3)     out-of-fold xG for all 6 seasons → goals − xG for players/teams,
   │                      bootstrap, FDR, no-skill simulation, season-to-season stability
[10]  Paper numbers       src/report_numbers.py → report/ieee/{numbers.tex, tab_*.tex} (LaTeX macros generated from CSV)
   │
[9]   Quality gates       src/quality.py (runs last)
```

**The model's 9 features:** `location`, `bodypart`, `situation`, `assist_method`, `match_state`, `league` (native XGBoost categoricals); `fast_break`, `is_home` (binary); `time` (numeric).
**Never used:** `shot_place`, `shot_outcome`, `text`, `player2`. They are only known after the shot (leakage); this is enforced by tests and quality gates.

## 5. Repository structure

```
config.yaml                 parameters (split, features, tuning, calibration, bootstrap, finishing)
run_all.py                  runs the whole pipeline + quality gates
src/
  config.py                 reads config.yaml, PATHS, RANDOM_STATE
  codebook.py               code book (checked against dictionary.txt)
  data_loader.py            step 2.1: load, merge, audit
  features.py               steps 2.2–2.3: shot filter, match state, context, leakage guard
  split.py                  step 2.4: season split + GroupKFold by match
  eda.py, viz.py            step 3 (RQ1) + shared figure style + pitch-zone diagram
  models/
    common.py               design matrix (categoricals with fixed levels), CV loop
    baseline.py             constant, logistic regression
    xgb_model.py            step 5: Optuna, XGBoost, sensitivity analysis
    calibrate.py            Platt / isotonic, calibrator selection, predict_xg()
    plots*.py               figures of steps 5–8
  evaluate.py               step 6: metrics, ECE, slope/intercept, match bootstrap, reliability
  explain.py                step 7: TreeSHAP, interactions, waterfalls
  finishing.py              step 8: goals − xG, bootstrap, FDR, simulation, stability
  quality.py                step 9: quality gates + reproducibility comparison
  report_numbers.py         step 10: LaTeX macros + tables from CSV, gate 6a check
tests/                      28 tests: leakage, match state, models, SHAP, finishing
notebook/                   00 data viewer · 01 audit · 02 EDA (RQ1) · 03 models (RQ2) · 04 SHAP + finishing (RQ3)
models/                     final models: xgb_raw.json, xgb_params.json, logreg.pkl, 2 calibrators
data/raw/                   put the Kaggle data here (not included in the repo)
data/interim, data/processed   # built by run_all.py (not included in the repo)
report/tables/*.csv         EVERY reported number is read from here
report/figures/*.png        rq0_* (data, pipeline) · rq1_* · rq2_* · rq3_*
```

The IEEE paper and the slides are not included in the repo. `run_all.py` still writes their number files (`report/ieee/`, `report/slide/`) locally; these folders are listed in `.gitignore`.

## 6. Quality gates (`report/tables/quality_gates.csv`)

| Gate | Check | Result |
|---|---|---|
| 1a–1d | No leaky column among the features or in the saved table; each match in exactly one split; seasons do not overlap | PASS |
| 2a–2b | Match state: 3 matches checked by hand; agrees with the score in the commentary for 99.89% of goals (in the retained matches) | PASS |
| 3a–3d | Test AUC 0.780 (within 0.75–0.82, < 0.90); calibration-slope CI contains 1; ECE < 0.01 | PASS |
| 4a | Total xG vs total goals on test: −5.2% (threshold 3%) | **FAIL, known limitation** |
| 4b–4c | Out-of-fold over all 6 seasons: +0.01%; SD across league × season 4.3% → a half-season off by 5% is within normal season-to-season variation | PASS / INFO |
| 5a–5b | No class re-balancing; full test suite passes | PASS |
| 6a | Every number in the paper (`report/ieee/main.tex`) is generated from CSV (`src/report_numbers.py`). Skipped when `main.tex` is absent | PASS: 217 macros, 0 hand-typed numbers |
| 6b | A rerun from scratch (`run_all.py --fresh`, including Optuna re-tuning) reproduces the saved tables | **PASS**: 58/58 tables identical; models, parquet files and SHAP identical byte for byte / value for value (16.5 min) |

## 7. Main results (details in `report/tables/` and the notebooks)

- **RQ1:** shot location drives conversion.
  - Conversion: 1–3% from outside the box or further; 15% in the centre of the box; 50% from very close range.
  - 40% of shots are taken from outside the box.
  - Controlling for location, body part and fast breaks: leading vs drawing has an odds ratio of 1.30; trailing vs drawing 0.92.
- **RQ2:**
  - XGBoost on test: log loss 0.2676, AUC 0.780, ECE 0.006, calibration slope 1.03.
  - Slightly but significantly better than logistic regression (log loss −0.0008, CI excludes 0).
  - No post-hoc calibration needed: Platt does not improve it, isotonic makes it worse.
- **RQ3:**
  - Shot geometry (location + body part) accounts for 67.7% of total mean |SHAP|, match pressure for 10.6%. Interactions account for about 25%, mainly location × assist and location × body part.
  - 88% of players finish in line with their xG. Only 9 players beat their xG significantly after FDR control (Messi +49).
  - Finishing above xG is barely repeatable across seasons (r = 0.09), whereas shot quality is very stable (r = 0.71).

## 8. Limitations

- No exact coordinates: `location` has only 13 zones. No information on goalkeepers or defenders.
- The 2016/17 test season covers only half a season; total xG is 5.2% below total goals (gate 4a).
- `goals − xG` mixes skill, luck and everything the model does not see.
- All results are associations, not causal effects. For example, the effect of match state may be confounded with team strength.
