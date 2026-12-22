"""Run from the repository root: python -m experiments.neural_SDE.run_end_to_end."""
import argparse
import json
import shutil
from pathlib import Path

from experiments.neural_SDE.end_to_end.config import DEFAULTS, configuration


ALL_STOCKS_CONFIG = Path(__file__).with_name("end_to_end") / "configs" / "experiment5_all_stocks.json"
STATISTICS = (
    "coverage.csv", "generation_cohort.csv", "stock_cohorts.csv",
    "quality_summary.csv", "paired_quality_tests.csv", "gate_event_summary.csv",
    "table1_fibonacci_js.csv", "table1_fibonacci_js_summary.csv",
    "table2_classification.csv", "table3_confusion.csv", "paired_classifier_tests.csv",
    "loss_components.csv",
)


def export_statistics(run, destination):
    """Extract the summary CSVs without model training or report rendering."""
    from experiments.neural_SDE.end_to_end.artifacts import csv_stream

    source, output = run.resolve(), destination.resolve()
    if source == output or source in output.parents:
        raise ValueError("Choose a statistics output directory outside the source run")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Statistics export requires a completed run")
    try:
        with csv_stream(source, "quality_summary.csv"):
            pass
    except (FileNotFoundError, KeyError) as error:
        raise ValueError("The completed run is missing quality_summary.csv") from error
    output.mkdir(parents=True, exist_ok=True)
    exported = []
    for name in STATISTICS:
        try:
            with csv_stream(source, name) as incoming, (output / name).open("wb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
        except (FileNotFoundError, KeyError):
            continue  # Some historical runs predate optional measurements.
        exported.append(name)
    (output / "source.json").write_text(json.dumps({
        "source_run": str(source), "configuration": manifest["configuration"], "measurements": exported,
    }, indent=2) + "\n", encoding="utf-8")
    return output


def resolve_configuration(args):
    explicit = args.config or args.profile or args.smoke or args.data_path or args.threads or args.variants or args.gate_recipe
    if args.resume and not explicit:
        manifest = args.output_dir / "manifest.json"
        if not manifest.is_file():
            raise ValueError("No previous run found. Provide the original settings or start a fresh run.")
        return json.loads(manifest.read_text(encoding="utf-8"))["configuration"]

    profile = args.profile or "chronological"
    overrides = json.loads(ALL_STOCKS_CONFIG.read_text(encoding="utf-8")) if profile == "all" else {}
    if args.config:
        custom = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(custom, dict):
            raise ValueError("The experiment config must be a JSON object")
        overrides.update(custom)
    if args.data_path:
        overrides["data_path"] = str(args.data_path)
    if args.threads is not None:
        overrides["threads"] = args.threads
    if args.gate_recipe:
        from experiments.neural_SDE.run_paper_gate_matrix import INPUTS, matrix_specification

        matrix = matrix_specification()
        recipes = {cell["recipe"] for cell in matrix.values()}
        if args.gate_recipe not in recipes:
            raise ValueError(f"Unknown gate recipe {args.gate_recipe!r}. Available: {', '.join(sorted(recipes))}")
        gate_inputs = set(args.gate_input or INPUTS)
        if gate_inputs - INPUTS.keys():
            raise ValueError(f"Unknown gate input. Available: {', '.join(INPUTS)}")
        selected = {"baseline": matrix["baseline"]["options"],
                    args.gate_recipe: matrix[args.gate_recipe]["options"]}
        selected.update({name: cell["options"] for name, cell in matrix.items()
                         if cell["recipe"] == args.gate_recipe and cell["inputs"] in gate_inputs})
        overrides["variants"] = selected
    elif args.variants:
        defaults = DEFAULTS["variants"]
        combined = {**defaults["adaptive_entropy"], **defaults["temperature"]}
        custom_variants = overrides.get("variants", {})
        if not isinstance(custom_variants, dict) or any(not isinstance(options, dict) for options in custom_variants.values()):
            raise ValueError("variants must be a JSON object mapping names to options")
        available = {**defaults, "adaptive_entropy_temperature": combined, **custom_variants}
        if "all" in args.variants and args.variants != ["all"]:
            raise ValueError("Use --variants all on its own or list individual variants")
        requested = available if args.variants == ["all"] else args.variants
        selected = dict.fromkeys(["baseline", *requested])
        unknown = set(selected) - set(available)
        if unknown:
            raise ValueError(f"Unknown variant(s): {', '.join(sorted(unknown))}. Available: {', '.join(available)}")
        controls = list(selected)
        for variant in controls:
            control = available[variant].get("comparison_baseline", "baseline")
            if control not in available:
                raise ValueError(f"Unknown comparison control {control!r} for {variant}")
            if control not in selected:
                selected[control] = None
                controls.append(control)
        overrides["variants"] = {name: available[name] for name in selected}
    return configuration(overrides, smoke=args.smoke, profile=profile)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Input-to-classification benchmark with unchanged models")
    parser.add_argument("--config", type=Path, help="JSON overrides for the experiment settings")
    parser.add_argument("--profile", choices=["chronological", "paper", "all"],
                        help="Existing study (default), PDF-comparable budgets, or all eligible securities")
    parser.add_argument("--data-path", type=Path, help="Read prices from this file instead of the configured path")
    parser.add_argument("--threads", type=int, help="Override the CPU thread count")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--variants", nargs="+", metavar="NAME",
                        help="Run selected variants or all known variants. Includes required paired controls.")
    models.add_argument("--gate-recipe", metavar="NAME",
                        help="Select one regularizer from the gate matrix, for example regional_variance")
    parser.add_argument("--gate-input", nargs="+", metavar="NAME",
                        help="With --gate-recipe, select original, price_only, vol_only, original_plus_price or original_plus_vol. Defaults to all five.")
    parser.add_argument("--output-dir", type=Path, help="Run directory or export destination")
    parser.add_argument("--smoke", action="store_true", help="Small real-data integration run, not scientific evidence")
    parser.add_argument("--resume", action="store_true", help="Reuse completed stages only when input/config/code hashes match")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true", help="Prepare cohorts and check real class budgets without training")
    modes.add_argument("--compare-with-paper", type=Path, help="Compare this completed run to published Tables 1-3")
    modes.add_argument("--export-statistics", type=Path, help="Export summary CSVs from this completed run without training")
    modes.add_argument("--render-only", action="store_true", help="Rebuild tables and figures in a completed run")
    modes.add_argument("--print-config", action="store_true", help="Print resolved configuration without running")
    args = parser.parse_args(argv)
    if not args.output_dir and (not args.print_config or args.resume):
        parser.error("--output-dir is required")
    if args.gate_input and not args.gate_recipe:
        parser.error("--gate-input requires --gate-recipe")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be positive")
    if args.compare_with_paper or args.export_statistics or args.render_only:
        if args.config or args.profile or args.smoke or args.resume or args.data_path or args.threads or args.variants or args.gate_recipe:
            parser.error("Report and export modes read the saved run configuration")
    try:
        if args.compare_with_paper:
            from experiments.neural_SDE.end_to_end.paper_comparison import export_comparison
            print(export_comparison(args.compare_with_paper, args.output_dir))
            return
        if args.export_statistics:
            print(export_statistics(args.export_statistics, args.output_dir))
            return
        if args.render_only:
            from experiments.neural_SDE.end_to_end.measurements import build_tables
            from experiments.neural_SDE.end_to_end.report import render
            manifest = json.loads((args.output_dir / "manifest.json").read_text(encoding="utf-8"))
            if manifest["status"] != "complete":
                raise ValueError("Report rendering requires a completed run")
            build_tables(args.output_dir, manifest["configuration"])
            print(render(args.output_dir))
            return
        cfg = resolve_configuration(args)
        if args.print_config:
            print(json.dumps(cfg, indent=2))
            return
    except (OSError, ValueError) as error:
        parser.error(str(error))

    from experiments.neural_SDE.end_to_end.pipeline import run
    print(run(args.output_dir, cfg, resume=args.resume, preflight=args.preflight))


if __name__ == "__main__":
    main()
