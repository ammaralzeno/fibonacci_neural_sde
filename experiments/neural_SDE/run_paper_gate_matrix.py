"""Run the paper-scale gate input matrix in resumable regularizer batches."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from experiments.neural_SDE.end_to_end.artifacts import csv_stream
from experiments.neural_SDE.end_to_end.config import DEFAULTS, configuration


INPUTS = {
    "original": {},
    "price_only": {"model_cfg.gate_inputs": "features"},
    "vol_only": {"model_cfg.gate_inputs": "features", "model_cfg.gate_feature_set": "vol_only"},
    "original_plus_price": {"model_cfg.gate_inputs": "h+features"},
    "original_plus_vol": {"model_cfg.gate_inputs": "h+features", "model_cfg.gate_feature_set": "vol_only"},
}
SUFFIXES = {
    "price_only": "gate_features", "vol_only": "vol_only",
    "original_plus_price": "h_plus_features", "original_plus_vol": "h_plus_vol_only",
}
CONTROL_COHORTS = (
    "generator_split.csv", "generation_cohort.csv", "classifier_train_cohort.csv",
    "classifier_validation_cohort.csv", "classifier_test_cohort.csv",
)


def matrix_specification():
    defaults = DEFAULTS["variants"]
    recipes = {name: defaults[name] for name in
               ("baseline", "adaptive_entropy", "temperature", "regional_variance", "mutual_info")}
    recipes["adaptive_entropy_temperature"] = {**defaults["adaptive_entropy"], **defaults["temperature"]}
    cells = {}
    for recipe, settings in recipes.items():
        for inputs, options in INPUTS.items():
            name = recipe if inputs == "original" else f"{recipe}_{SUFFIXES[inputs]}"
            overrides = {**settings, **options}
            if inputs != "original" and recipe != "baseline":
                overrides["comparison_baseline"] = recipe
            cells[name] = dict(recipe=recipe, inputs=inputs, options=overrides)
    return cells


def read_manifest(run):
    path = run / "manifest.json"
    if not path.is_file():
        return {}
    for attempt in range(3):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            # The SDE runner writes its manifest in place while changing stages.
            if attempt == 2:
                raise
            time.sleep(.2)


def write_status(root, status, variants, **kwargs):
    temporary = root / "matrix_status.json.pending"
    temporary.write_text(json.dumps(dict(status=status, variants=variants, **kwargs), indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(root / "matrix_status.json")


def wait_for_reference(source, wait_seconds):
    while True:
        manifest = read_manifest(source)
        if manifest.get("status") == "complete":
            return manifest
        if manifest.get("status") != "running" or not wait_seconds:
            raise ValueError(f"{source} must complete first. Status: {manifest.get('status', 'missing')}.")
        time.sleep(wait_seconds)


def digest_measurement(root, name):
    digest = sha256()
    with csv_stream(root, name) as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_reference(source, manifest, cells):
    cfg = manifest["configuration"]
    expected = configuration(profile="paper")
    actual = {k: v for k, v in cfg.items() if k != "variants"}
    expected.pop("variants")
    if actual != expected:
        raise ValueError(f"{source} has different settings from the paper profile")
    for variant, options in cfg["variants"].items():
        if variant not in cells or cells[variant]["options"] != options:
            raise ValueError(f"Reference variant settings differ for {variant}")
    if not {"baseline", "regional_variance"}.issubset(cfg["variants"]):
        raise ValueError("The reference must contain the original MoE and regional variance")
    for name, old_digest in manifest["source_hashes"].items():
        path = Path(name)
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != old_digest:
            raise ValueError(f"The reference source hash changed: {name}")
    return {name: digest_measurement(source, name) for name in CONTROL_COHORTS}


def verify_batch(root, reference_manifest, cohort_digests):
    current = read_manifest(root)
    for field in ("input_sha256", "stock_cohorts", "prepared_counts", "source_hashes"):
        if current[field] != reference_manifest[field]:
            raise ValueError(f"{root} differs from the matched reference on {field}")
    for name, expected in cohort_digests.items():
        if digest_measurement(root, name) != expected:
            raise ValueError(f"Matched sample identities differ in {root / name}")


def copy_cache(source, target):
    """Share immutable model files in a new run without editing the source."""
    for file in source.rglob("*"):
        if not file.is_file():
            continue
        output = target / file.relative_to(source)
        if output.exists():
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        # Prediction arrays, rollouts and checkpoints are read-only on resume.
        if file.suffix in (".npz", ".ckpt"):
            try:
                os.link(file, output)
                continue
            except OSError:
                pass
        shutil.copy2(file, output)


def seed_control_cache(reference, batch, controls, seeds):
    for control in controls:
        for seed in seeds:
            relative = Path(control) / f"seed_{seed}"
            copy_cache(reference / relative, batch / relative)
            loss = relative / "loss_history.csv"
            if not (batch / loss).exists():
                with csv_stream(reference, loss) as original, (batch / loss).open("wb") as target:
                    shutil.copyfileobj(original, target)
        copy_cache(reference / "classifiers" / control, batch / "classifiers" / control)
    copy_cache(reference / "classifiers" / "real_only", batch / "classifiers" / "real_only")


def prepare_batches(cells, reference_variants):
    groups = {}
    for name, cell in cells.items():
        if name not in reference_variants:
            groups.setdefault(cell["recipe"], []).append(name)
    for recipe, owned in groups.items():
        controls = [name for name in dict.fromkeys(["baseline", recipe]) if name in reference_variants]
        yield recipe, owned, controls


def run_matrix(root, source, wait_seconds, review):
    from experiments.neural_SDE.paper_gate_matrix_report import publish

    cells = matrix_specification()
    root.mkdir(parents=True, exist_ok=True)
    current = read_manifest(source)
    runs = {name: str(source) for name in current.get("configuration", {}).get("variants", {})}
    try:
        write_status(root, "waiting_for_reference", cells, source_runs=runs)
        publish(review, root)
        reference = wait_for_reference(source, wait_seconds)
        cohort_digests = verify_reference(source, reference, cells)
        for recipe, owned, controls in prepare_batches(cells, reference["configuration"]["variants"]):
            batch = root / recipe
            config_file = root / f"{recipe}.json"
            variants = {name: cells[name]["options"] for name in dict.fromkeys(["baseline", recipe, *owned])}
            settings = json.dumps({"variants": variants}, indent=2) + "\n"
            if config_file.exists() and config_file.read_text(encoding="utf-8") != settings:
                raise ValueError(f"Batch configuration changed: {config_file}")
            config_file.write_text(settings, encoding="utf-8")
            phase = read_manifest(batch).get("status")
            if phase != "complete":
                write_status(root, "running", cells, source_runs=runs, active_batch=recipe)
                args = [sys.executable, "-u", "-m", "experiments.neural_SDE.run_end_to_end",
                        "--profile", "paper", "--config", str(config_file), "--output-dir", str(batch)]
                if phase != "prepared":
                    subprocess.run([*args, "--preflight", *(["--resume"] if phase else [])], check=True)
                verify_batch(batch, reference, cohort_digests)
                publish(review, root)
                seed_control_cache(source, batch, controls, reference["configuration"]["generator_seeds"])
                subprocess.run([*args, "--resume"], check=True)
            verify_batch(batch, reference, cohort_digests)
            runs.update({variant: str(batch) for variant in owned})
            write_status(root, "running", cells, source_runs=runs)
            publish(review, root)
        write_status(root, "complete", cells, source_runs=runs)
        publish(review, root)
    except Exception as error:
        write_status(root, "failed", cells, source_runs=runs, error=f"{type(error).__name__}: {error}")
        publish(review, root)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Paper-scale gate-input run to finish and reuse")
    parser.add_argument("--output-dir", type=Path, help="Directory for matrix status, batches, and summaries")
    parser.add_argument("--review-dir", type=Path, help="Directory with the existing comparison HTML and Markdown")
    parser.add_argument("--wait-seconds", type=int, default=0, help="Poll an active reference run at this interval")
    parser.add_argument("--print-plan", action="store_true", help="Print all gate-input and regularizer settings")
    args = parser.parse_args(argv)
    if args.print_plan:
        print(json.dumps(matrix_specification(), indent=2))
        return
    if not args.reference or not args.output_dir or args.wait_seconds < 0:
        parser.error("Provide --reference, --output-dir, and a nonnegative polling interval")
    source, output = args.reference.resolve(), args.output_dir.resolve()
    if source == output or source in output.parents or output in source.parents:
        parser.error("The reference and matrix output must be separate directories")
    run_matrix(output, source, args.wait_seconds, args.review_dir.resolve() if args.review_dir else None)


if __name__ == "__main__":
    main()
