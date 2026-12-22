"""CLI contracts for full cohorts, resume and no-training exports."""
import json
import zipfile

from experiments.neural_SDE.run_end_to_end import main


def test_all_profile_uses_held_out_all_stock_preset(capsys):
    main(["--profile", "all", "--print-config"])
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["cohort_scope"] == "all"
    assert cfg["generator_scope"] == "all_training"
    assert cfg["statistics_period"] == "test"
    assert cfg["horizons"] == [100, 252, 504]


def test_partial_all_profile_override_keeps_other_preset_settings(tmp_path, capsys):
    settings = tmp_path / "overrides.json"
    settings.write_text('{"paths_per_origin": 5}', encoding="utf-8")
    main(["--profile", "all", "--config", str(settings), "--print-config"])
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["paths_per_origin"] == 5
    assert cfg["statistics_period"] == "test"
    assert cfg["horizons"] == [100, 252, 504]


def test_gate_variant_selection_retains_controls(capsys):
    main(["--profile", "paper", "--variants", "regional_variance_vol_only", "--print-config"])
    cfg = json.loads(capsys.readouterr().out)
    assert set(cfg["variants"]) == {"baseline", "regional_variance", "regional_variance_vol_only"}
    assert cfg["classifier_samples"] == 60000


def test_paper_gate_recipe_price_only_keeps_both_controls(capsys):
    main(["--profile", "paper", "--gate-recipe", "regional_variance",
          "--gate-input", "price_only", "--threads", "8", "--print-config"])
    cfg = json.loads(capsys.readouterr().out)
    assert set(cfg["variants"]) == {"baseline", "regional_variance", "regional_variance_gate_features"}
    assert cfg["variants"]["regional_variance_gate_features"]["model_cfg.gate_inputs"] == "features"
    assert cfg["classifier_samples"] == 60000 and cfg["threads"] == 8


def test_gate_recipe_can_select_its_entire_input_family(capsys):
    main(["--profile", "paper", "--gate-recipe", "regional_variance", "--print-config"])
    cfg = json.loads(capsys.readouterr().out)
    assert len(cfg["variants"]) == 6
    assert cfg["variants"]["regional_variance_h_plus_vol_only"]["model_cfg.gate_feature_set"] == "vol_only"


def test_all_variants_includes_neural_controls_and_combined_regularizer(capsys):
    main(["--profile", "all", "--variants", "all", "--print-config"])
    cfg = json.loads(capsys.readouterr().out)
    assert {"MLP", "PatchTST", "adaptive_entropy_temperature"} <= cfg["variants"].keys()
    combined = cfg["variants"]["adaptive_entropy_temperature"]
    assert combined["gate_reg_mode"] == "adaptive_entropy"
    assert combined["gate_temperature_max"] == 5.


def test_resume_reads_exact_saved_configuration(tmp_path, capsys):
    cfg = {"variants": {"baseline": {}}, "classifier_samples": 900}
    (tmp_path / "manifest.json").write_text(json.dumps({"configuration": cfg}), encoding="utf-8")
    main(["--resume", "--output-dir", str(tmp_path), "--print-config"])
    assert json.loads(capsys.readouterr().out) == cfg


def test_statistics_export_reads_archive_and_loose_measurements(tmp_path):
    source, output = tmp_path / "run", tmp_path / "stats"
    source.mkdir()
    (source / "manifest.json").write_text(json.dumps({"status": "complete", "configuration": {}}), encoding="utf-8")
    (source / "coverage.csv").write_bytes(b"issue_id,count\n00001,42\n")
    with zipfile.ZipFile(source / "measurements.zip", "w") as archive:
        archive.writestr("quality_summary.csv", "metric,error\ndrawdown,0.1\n")
    main(["--export-statistics", str(source), "--output-dir", str(output)])
    assert (output / "coverage.csv").read_bytes() == (source / "coverage.csv").read_bytes()
    assert (output / "quality_summary.csv").read_bytes() == b"metric,error\ndrawdown,0.1\n"
    assert json.loads((output / "source.json").read_text())["measurements"] == ["coverage.csv", "quality_summary.csv"]
