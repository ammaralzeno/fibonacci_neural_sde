import json

import pandas as pd

from experiments.neural_SDE.end_to_end.config import GATE_INPUT_VARIANTS
from experiments.neural_SDE.paper_gate_matrix_report import collect, paired_sign_probability
from experiments.neural_SDE.run_paper_gate_matrix import matrix_specification, prepare_batches


def test_matrix_covers_supported_gates_without_retraining_reference_variants():
    cells = matrix_specification()
    initial = {"baseline", "regional_variance", *GATE_INPUT_VARIANTS}
    assert len(cells) == 30
    for name, options in GATE_INPUT_VARIANTS.items():
        assert cells[name]["options"] == options
    groups = list(prepare_batches(cells, initial))
    assert {name for _, variants, _ in groups for name in variants} == set(cells) - initial
    assert all("baseline" in controls for _, _, controls in groups)
    assert ("regional_variance", ["regional_variance_h_plus_vol_only"],
            ["baseline", "regional_variance"]) in groups


def test_paper_matrix_keeps_pending_rows_and_pairs_same_recipe_across_batches(tmp_path):
    cells = matrix_specification()
    active = "regional_variance_h_plus_vol_only"
    paths = {}
    for model, acc in [("regional_variance", .60), (active, .61)]:
        run = tmp_path / model
        run.mkdir()
        (run / "manifest.json").write_text(json.dumps({"status": "complete"}))
        pd.DataFrame([dict(variant=model, synthetic_share=.75, classifier_seed=seed, generator_seed=1,
                           accuracy=acc, macro_f1=.54) for seed in range(1, 11)]).to_csv(run / "classifier_runs.csv", index=False)
        pd.DataFrame([dict(variant=model, horizon=100, event="Bounce", mean=.1)]).to_csv(
            run / "table1_fibonacci_js_summary.csv", index=False)
        pd.DataFrame([dict(variant=model, horizon=100, metric="maximum_drawdown", stocks=50,
                           real=.15, synthetic=.17)]).to_csv(run / "quality_summary.csv", index=False)
        paths[model] = str(run)
    (tmp_path / "matrix_status.json").write_text(json.dumps({
        "status": "running", "variants": cells, "source_runs": paths,
    }))
    _, _, scores, trajectory = collect(tmp_path)
    assert len(scores) == 120
    row = scores[(scores.variant == active) & (scores.synthetic_share == .75)].iloc[0]
    assert row.classifier_repeats == 10 and abs(row.improvement_pp - 1.) < 1e-8
    assert row.paired_p_value == 2 / 1024
    assert scores.holm_p_value.isna().all()
    assert len(trajectory) == 4
    assert paired_sign_probability([0.] * 10) == 1
