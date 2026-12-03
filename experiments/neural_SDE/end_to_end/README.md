# End-to-end experiment

This runner connects **input prices -> generator fitting -> synthetic training data
and held-out Monte Carlo paths -> classifier fitting -> Tables 1-3 and plots**.
It calls the existing `NeuralSDERunner`, generator architectures, Euler rollout,
`LinearTrendDataset`, and `LinearTrendRunner`. Gate equations, expert constraints,
regularizer formulas, classifier architecture, 21-day/5-day labels, normalization,
optimizer, and classifier scheduler are unchanged. Existing entry points still work.

Run from the repository root with the project environment:

```powershell
.venv/Scripts/python.exe -m experiments.neural_SDE.run_end_to_end --smoke --output-dir workspace/neural_SDE/end_to_end/smoke
```

The smoke profile uses two local stocks, two existing gate regularization modes,
one generator seed, a 32-step horizon, 20 small generator epochs, one classifier
epoch, 60 balanced classifier training examples, and shares 0%, 50%, 100%.
It checks integration only: small samples and missing events cannot support
scientific conclusions. Insufficient history, rejected synthetic paths, or missing
classes produce explicit errors; there is no automatic budget reduction or sampling
with replacement.

Inspect the full settings without training:

```powershell
.venv/Scripts/python.exe -m experiments.neural_SDE.run_end_to_end --output-dir workspace/neural_SDE/end_to_end/full --print-config
```

Run the full experiment:

```powershell
.venv/Scripts/python.exe -m experiments.neural_SDE.run_end_to_end --output-dir workspace/neural_SDE/end_to_end/full
```

Full defaults run 50 stocks, three independent generator seeds, ten classifier
seeds, gate regularizers and gate-input variants, MLP/PatchTST generator baselines, 20 MC paths
per origin, 100/252/504-step tests, 21k classifier training samples and 0/25/50/75/100%
synthetic shares. This entails hundreds of classifier fits and is a substantial CPU
experiment. It is **not** run automatically by installing or importing this package.

Override settings with `--config path/to/settings.json`. Settings replace the named
top-level value; in particular `variants` replaces the entire variant dictionary.
For example, compare just the original and adaptive entropy gate:

```json
{
  "generator_seeds": [1, 2, 3],
  "classifier_seeds": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
  "variants": {
    "baseline": {},
    "adaptive_entropy": {"gate_reg_mode": "adaptive_entropy"}
  }
}
```

`data_path` accepts a tab-separated or comma-separated file containing `IssueId`,
`Date`, `ClAdjLoc`. IDs are strings; dates must be ISO calendar dates. `issue_ids`
can specify the exact cohort. Otherwise the runner samples candidate IDs from
`universe_path` with `cohort_seed`, checks their coverage, and records the selected
cohort. All variants and seeds reuse the same selected input data and origins.

## Gate-input benchmark

The default and paper profiles include the gate-input variants from
`gate_collapse_benchmark.ipynb` on main. Paired tables compare every variant to
the original MoE and also compare the three regional-variance gate-input
variants to regional variance with the original gate inputs.

| Variant | Gate setting | Gate-input control |
|---|---|---|
| `baseline_gate_features` | `features` with `price_v1` | Original MoE |
| `regional_variance_gate_features` | `features` with `price_v1` | Regional variance |
| `regional_variance_vol_only` | `features` with `vol_only` | Regional variance |
| `regional_variance_h_plus_features` | `h+features` with `price_v1` | Regional variance |

This two-stock test exercises these four variants, both controls, and both
neural generator baselines. It uses three forecast horizons and five synthetic
shares, with one generator seed, two classifier seeds, and 300 classifier
training examples per fit. The small cohort makes this an integration check.

```powershell
.venv/Scripts/python.exe -m experiments.neural_SDE.run_end_to_end --smoke --config experiments/neural_SDE/end_to_end/configs/experiment5_gate_input_smoke.json --output-dir workspace/neural_SDE/end_to_end/gate_input_verified
```

In custom variants, use `model_cfg.gate_inputs`, `model_cfg.gate_feature_set`,
and `model_cfg.gate_feature_options`. The latter accepts feature keyword
arguments. Set `comparison_baseline` to an included variant to add a paired
comparison.

## Paper-comparable and all-data profiles

The completed `full` run used 21k classifier samples and a 50-stock downstream
cohort. Its Tables 1-3 already exist, but they are not a matched reproduction of
the PDF's 60k/500-stock experiment. Export all three side-by-side tables, including
all nine confusion cells, without altering that run:

```cmd
python -m experiments.neural_SDE.run_end_to_end --compare-with-paper workspace/neural_SDE/end_to_end/full --output-dir workspace/neural_SDE/end_to_end/paper_comparison_current
```

Use the **paper** profile for the closest supported comparison to the published
protocol, rather than expanding every experimental component indiscriminately:

```cmd
python -m experiments.neural_SDE.run_end_to_end --profile paper --preflight --output-dir workspace/neural_SDE/end_to_end/paper_60k_ready
python -m experiments.neural_SDE.run_end_to_end --resume --output-dir workspace/neural_SDE/end_to_end/paper_60k_ready
```

Preflight prepares the actual data and checks class availability **before** training.
It does not fit models or generate scientific results. Use a fresh output directory
for a different profile; existing checkpoints from the 21k protocol cannot serve
as the newly trained paper-protocol models.

| Component | Paper profile |
|---|---|
| Generator cohort | 50 eligible stocks, selected reproducibly from classifier-training stocks |
| Generator dates | 2014-12-31 through 2017-12-31 |
| Generator split | Random 80%/20% historical windows, shared across variants |
| Generator architecture/training | Existing 64/32 encoder, 256 batch size, 20 epochs |
| Classifier test cohort | 500 eligible stocks, real 2018-2020 windows |
| Classifier training | 60,000 samples, 20,000 per class, no replacement |
| Synthetic shares | 0%, 25%, 50%, 75%, 100% |
| Repeats | Ten classifier seeds; one generator seed by default, configurable |
| Table 1 | 50 stocks x 10 origins x 20 MC paths, 100 steps |
| Financial statistics | 50 stocks x 200 origins x 20 MC paths = 200,000 trajectories/model |
| Statistical dates | Complete historical futures ending by 2017-12-31, matching the paper's described historical evaluation |
| Outputs | Compact `index.html`: five diagnostic plots and Tables 1-3 versus the paper; CSV measurements consolidated into `measurements.zip` |

The PDF does **not** disclose stock IDs, seeds, or the downstream classifier's
validation split. We explicitly reserve 20% of the 500 stocks (100) for classifier
validation **within the historical period**, train the classifier on the other 400,
and test on all 500 in the later period. This avoids choosing checkpoints on the
final test set. It is an additional documented choice, not a claim of exact
reproduction. The original repository's classifier script uses another stock split;
the paper itself specifies 500 downstream testing stocks. Model and label logic
are identical in every case.

Historical generator statistics are in-sample in time and should not be described
as held-out forecasting performance. The previous chronological run supplies a
separate out-of-time comparison. Table 1 and financial statistics intentionally
use different shared cohorts, as specified in the paper. Diagnostics use only the
Table 1 subset; raw trajectory artifacts retain all financial evaluation paths.
Random historical windows can overlap, as in the PDF; stock-bootstrap intervals
do not make these windows independent observations.

For **every eligible security in `security_data.txt`** over the same date range:

```cmd
python -m experiments.neural_SDE.run_end_to_end --profile all --preflight --output-dir workspace/neural_SDE/end_to_end/all_data
python -m experiments.neural_SDE.run_end_to_end --resume --output-dir workspace/neural_SDE/end_to_end/all_data
```

For a fresh run, omit `--preflight`. The all profile automatically uses the
checked-in all-stock configuration (100/252/504 steps, with test-period
trajectories). Pass `--config` to use your own overrides or `--data-path` to
point to another price file. A resume with only the output directory reads the
saved run settings. Use `--print-config` to preview settings before fitting.
If you specify `--variants`, the runner includes the original MoE and the
selected variants' paired controls. Use `--variants all` for every available
variant, including adaptive entropy with temperature scheduling and the MLP
and PatchTST generator baselines. To select a subset:

```powershell
python -m experiments.neural_SDE.run_end_to_end --profile all --variants regional_variance_gate_features regional_variance_vol_only MLP PatchTST --print-config
```

The all profile includes every eligible stock in downstream testing and every
historically eligible classifier-training stock in generator fitting/evaluation.
It still reserves validation stocks, excludes unusable data, and separates periods.
It does not mean every file in `Data/`, and it is a larger-data extension rather
than the same sample-size comparison as the PDF. All-data financial generation
can be substantially more expensive than the already sizeable paper profile.

New artifacts include `stock_cohorts.csv`, `classifier_capacity.csv`, explicit
Table 1 membership in `generation_cohort.csv`, and `prepared_counts` in the manifest.

## Statistics without classifier training

To evaluate a MoE checkpoint on every eligible stock in the input file, run the
real-price gate diagnostics, then reuse their exact cohort for matched synthetic
trajectories:

```powershell
python -m experiments.neural_SDE.analyze_gating --checkpoint path/to/model.ckpt --all-stocks --output-dir workspace/neural_SDE/gating_diagnostics/all_real
python -m experiments.neural_SDE.analyze_temporal_gating --analysis-run workspace/neural_SDE/gating_diagnostics/all_real --paths-per-origin 20 --output-dir workspace/neural_SDE/gating_diagnostics/all_temporal
```

The first command measures gate weights against Fibonacci distance on real
windows. The second compares real and synthetic gates over time, including
switch rates, duration distributions and transitions. Both use the existing
2018–2020, 100-step diagnostic protocol. Use the existing `--training-run`
option of `analyze_gating` to include recorded expert utilization by epoch.
`--data-path` accepts a tab- or comma-separated adjusted-price file.

To extract the end-to-end tables and trajectory statistics from a completed
run without fitting models or rerendering plots:

```powershell
python -m experiments.neural_SDE.run_end_to_end --export-statistics workspace/neural_SDE/end_to_end/all_data --output-dir workspace/neural_SDE/end_to_end/all_data_statistics
```

## Existing chronological profile

- Training ends 2016-12-31, validation ends 2017-12-31, test ends 2020-12-31.
  These dates are configurable and must be strictly ordered.
- SDE windows are assigned using their **next-price target date**. Historical
  context can overlap earlier dates; validation targets never enter training.
- Checkpoints are selected using the existing unregularized validation NLL.
  The saved temperature schedule is restored before inference.
- Synthetic classifier-training paths are seeded and end within the training
  period. Real seed history and its endpoint are omitted from the exported price
  series. Each path has its own synthetic security ID and real trading dates.
  Samples from different paths are never spliced together.
- The classifier uses the existing class-balanced fixed-size real/synthetic
  sampling rule. Validation and test use the existing `smallest` class balancing,
  fixed once per study. Classifier checkpoint selection sees validation only;
  final metrics use the selected checkpoint and untouched real test examples.
- Same stock identities can appear in multiple chronological periods. This tests
  generalization in time, **not** generalization to unseen securities.
- Held-out test futures are disjoint within a stock/horizon, with the same origins
  and Gaussian random innovations across variants. Long horizons can have fewer
  complete origins; actual coverage is recorded rather than padded.

## Outputs

### Full-dataset Experiment 5

The provided `configs/experiment5_all_stocks.json` is used with `--profile all`.
It includes every eligible stock in the price file, keeps a historical stock
holdout for classifier validation, fits generator dynamics on all eligible
generator-training windows, and evaluates real versus synthetic futures in the
later 2018-2020 period at 100, 252 and 504 steps. It compares original MoE,
adaptive entropy, temperature scheduling, regional variance, mutual information,
and the four gate-input variants with three generator seeds and ten classifier
seeds. Each classifier fit retains
the controlled 60,000-example balanced budget drawn from the full source pool;
this does not mean every source window is used in every classifier fit.

Ten forecast origins per stock/horizon and twenty Monte Carlo paths per origin
bound the generation workload without restricting the input stock universe.
Only stocks with sufficient valid history and complete futures can enter each
stage. Counts and exclusions are saved in the manifest and measurement archive.

The dashboard uses this run's measured results alongside the published Tables
1-3 and financial statistics. Run the paper profile for a comparison with the
paper's sample budgets.

```powershell
python -m experiments.neural_SDE.run_end_to_end --profile all --config experiments/neural_SDE/end_to_end/configs/experiment5_all_stocks.json --output-dir workspace/neural_SDE/end_to_end/experiment5_full_dataset
```

Use `--resume` with the same output directory for an interrupted run. A preflight is available
with `--preflight`. This is a substantially larger experiment than the completed
paper benchmark; the older two-stock integration report is not its result.

Open `index.html` for the compact dashboard. It has five plot sections:
Bounce/Break/Hover frequencies and locations, real/synthetic gate distributions,
soft and argmax expert utilization, trajectory statistics across available horizons,
and downstream classification. Tables 1-3 compare every method with the paper,
including numerical winners and margins. Expandable sections contain paired
tests, event-aligned gates, and cross-stock financial gaps. Images are separate, lazy-loaded PNGs rather than embedded
base64 data; keep the dashboard with its `figures/` and `table_visualizations/` folders.

The current main dashboard is `workspace/neural_SDE/end_to_end/full/index.html`.
Its five plots and paired tests use the completed 50-stock, 21,000-example,
three-generator-seed experiment with 100/252/504-step evaluation. Tables 1-3 use
the unchanged `paper_60k_ready` benchmark. This presentation choice is persisted
under `report_settings.paper_reference_run` in the full run's manifest, leaving
its original training configuration and measured results intact. `--render-only`
preserves the same separation. The cancelled all-stock run supplies no results.

| Output | Purpose |
|---|---|
| `index.html` | Main compact dashboard with five plot sections and the three table comparisons |
| `figures/*.png` | Five focused scientific figures |
| `table_visualizations/` | Three all-method table figures and a three-page PDF |
| `measurements.zip` | All CSV measurements, splits, histories and logs in one compressed archive |
| `input_prices.parquet` | Exact selected input snapshot |
| `<variant>/seed_*/checkpoints/` | Trained generator models |
| `<variant>/seed_*/training_paths/*.npz`, `test_paths/*.npz` | Generated paths and real/synthetic dynamics |
| `classifiers/**/checkpoints/`, `test_predictions.npz`, `training_membership.npz` | Classifier models, predictions and exact training membership |
| `manifest.json`, `generator.json`, `result.json` | Configuration, provenance and stage completion |

CSV files are staging inputs during a run. After all plots and HTML are written,
they are consolidated into `measurements.zip`, CRC-verified, and their loose
copies removed. Models and trajectories are retained. Rebuilding reports or
statistics reads the archive directly, without extracting or retraining.
`report.html` and `table_visualizations/index.html` are tiny compatibility redirects
to the main dashboard. Interrupted training keeps its staging measurements.

Drift/diffusion arrays in NPZs are in original-price units, matching the existing
rollout. `expert_mu`/`expert_sigma` are in each rolling normalized window's units;
`rolling_range` converts them back. The weighted expert outputs are checked
against the model's actual aggregate at each inference step by observational hooks.

Rebuild tables and plots without training:

Every completed run and `--render-only` rebuild creates the same compact layout.
Missing 100-step results are marked unavailable in the Table 1 winner summary;
other horizons are explicitly labeled in the figure. A run with only a 100-step
horizon does not provide 252/504-step evidence.

```powershell
.venv/Scripts/python.exe -m experiments.neural_SDE.run_end_to_end --render-only --output-dir workspace/neural_SDE/end_to_end/full
```

Use `--resume` with the same output directory after an interrupted run. It
checks configuration, implementation and input hashes, checks saved generator
checkpoint integrity, and reuses completed checkpoints, per-origin paths and
classifier results. It restarts incomplete model fits rather than resuming their
optimizer state. Choose a new directory after changing code/configuration/data.

## Interpretation and paper comparison

### Full paper-scale gate-input comparison

To run regional variance with the new 14-feature price vector on a fresh checkout:

```powershell
python -m experiments.neural_SDE.run_end_to_end --profile paper --variants regional_variance_gate_features --output-dir workspace/neural_SDE/end_to_end/paper_regional_price
```

The runner includes the original MoE and regional variance with the original
inputs as controls. The equivalent matrix selector is
`--gate-recipe regional_variance --gate-input price_only`. Omit
`--gate-input` to run all five inputs for regional variance, or use
`--gate-input original_plus_price` to test the original inputs and the price
vector together. Add `--threads N` to set the CPU thread count for a fresh run.

The matrix tests six training recipes (original entropy, adaptive entropy,
temperature scheduling, adaptive entropy with temperature scheduling, regional
variance, and mutual information) against five gate inputs (original,
price features only, volatility only, original plus price, and original plus
volatility). Each input change is paired with the same recipe's original-input
gate. The paper profile uses 50 generator stocks, 500 real test stocks, 60,000
training samples per classifier, ten classifier seeds, and 100-step trajectories.

```powershell
python -m experiments.neural_SDE.run_paper_gate_matrix --print-plan
python -m experiments.neural_SDE.run_paper_gate_matrix --reference workspace/neural_SDE/end_to_end/paper_60k_gate_inputs --output-dir workspace/neural_SDE/end_to_end/paper_60k_gate_matrix --review-dir workspace/neural_SDE/end_to_end/paper_60k_comparison_review --wait-seconds 60
```

The reference is the paper-scale run of the initial four gate-input variants
and their two controls. The matrix waits for that run to finish, reuses its
completed results and control artifacts, and verifies the exact cohorts before
running each remaining regularizer batch. The review updates after every batch.
The matrix folder contains classifier and trajectory CSVs. Paired accuracy tests
are adjusted across the full matrix after all batches complete. A subsequent
invocation with the same paths can continue an interrupted matrix.

The [shareable comparison report](../../../Results/experiment5_paper_comparison/comparison.html)
includes the paper-sized regularizer results and the two-stock gate-input
integration results. Rebuild its Experiment 5 figures from completed run
directories with:

```powershell
python -m experiments.neural_SDE.plot_paper_comparison --earlier-run workspace/neural_SDE/end_to_end/paper_60k_ready --gate-input-run workspace/neural_SDE/end_to_end/gate_input_verified --output-dir Results/experiment5_paper_comparison/figures
```

Table 1 is conditional on event type; it does not measure event rates or prove
gate calibration. Event rates, no-event frequency, and timeouts are saved separately.
Hover can precede Bounce/Break and is not a mutually exclusive class. Model gates
use rolling levels while the unchanged event detector uses fixed origin levels.
The gate summary compares the matching weight one step before each event anchor
with that weight before the other two outcomes in the same stock and seed. It
reports those contrasts for real and synthetic paths with stock support and
intervals. Read these together with expert utilization and trajectory fidelity.

Financial fidelity compares each origin's MC-mean statistic to its one observed
real future, then averages within stocks and gives stocks equal weight. Paired
variant differences use origins with estimates from both models. The separate
paper comparison uses the absolute gap between the cross-stock means at 100
steps for mean return, daily volatility, and maximum drawdown. Intervals resample
stocks after averaging generator seeds. Generator-seed variation is
reported separately; common-date dependence is not modeled. Classifier paired
tests average generator replicates per classifier seed. They describe training
repeat variation on the same market history. The same classifier seed and
synthetic share select the same real training examples across generators. Full
predictions are retained for alternative clustered analyses.

Numerically positive finite paths enter price/event fidelity even when the existing
sanity filter rejects them; all failures remain in raw artifacts and coverage.
Only sanity-valid training paths enter the classifier, matching the existing
generation filter. Conditional-valid fidelity must always be read alongside failure
rates. Undefined event comparisons stay missing rather than becoming zero distance.

Vasicek uses the paper's fixed parameters and exact OU steps, without refitting.
The main classifier architecture remains the same MLP for every generator; MLP
and PatchTST labels in the tables identify **generator** architectures.

Compared with the PDF, this protocol uses a separate chronological validation
period instead of random overlapping-window validation, and potentially fewer
origins where the held-out span cannot supply the requested nonoverlapping futures.
The default classifier budget is 21,000 (7,000 per class), rather than the paper's
60,000, to fit the available real training cohort without replacement.
Record those differences when reporting results. Matching table structure does
not imply exact reproduction of the published numbers.

## Verification

```powershell
.venv/Scripts/python.exe -m pytest -q
```

Protocol tests check temporal boundaries, fixed-size class mixtures, byte-for-byte
unchanged generated paths under instrumentation, observational expert aggregation,
temperature restoration, confusion label order and invalid-path handling.
