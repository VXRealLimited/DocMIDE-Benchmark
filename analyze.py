"""Inspects a completed evaluation run: a per-model score table, and
optionally the raw right/wrong/all answers for one model.

    python analyze.py                       # most recent run
    python analyze.py results/20260730_17h05m34s
    python analyze.py --show qwen3.5-4b-grpo-new --mode wrong
"""

import argparse
import json
from pathlib import Path

import config
from run_eval import print_summary, summarize_results


def latest_results_dir(results_root: Path) -> Path:
    runs = sorted(p for p in results_root.glob("*") if p.is_dir())
    if not runs:
        raise FileNotFoundError(f"No result runs found under {results_root}")
    return runs[-1]


def load_run_results(results_dir: Path) -> dict[str, list[dict]]:
    result_files = sorted(results_dir.glob("eval_results_*.json"))
    if not result_files:
        raise FileNotFoundError(f"No eval_results_*.json files in {results_dir}")

    run_results = {}
    for result_file in result_files:
        model_name = result_file.stem.replace("eval_results_", "")
        run_results[model_name] = json.loads(result_file.read_text(encoding="utf-8"))
    return run_results


def print_per_model_summaries(run_results: dict[str, list[dict]], results_dir: Path) -> list[dict]:
    summary_table = []
    for model_name, results in run_results.items():
        summary = summarize_results(results)
        print(f"\n{'=' * 72}\nModel: {model_name}\n{'=' * 72}")
        print_summary(model_name, summary)
        summary_table.append({
            "model": model_name, "avg": summary["avg"], "perfect": summary["wins"],
            "n": summary["n"],
        })

    print(f"\n{'=' * 60}\nSummary table ({results_dir})\n{'=' * 60}")
    header = f"{'Model':<24} {'Avg':>8} {'Perfect':>10}"
    print(header)
    print("-" * len(header))
    for row in sorted(summary_table, key=lambda r: r["avg"], reverse=True):
        print(f"{row['model']:<24} {row['avg']:>8.3f} {row['perfect']:>6}/{row['n']:<4}")
    return summary_table


def show_answers(results_dir: Path, model_name: str, mode: str = "wrong") -> None:
    result_file = results_dir / f"eval_results_{model_name}.json"
    results = json.loads(result_file.read_text(encoding="utf-8"))

    if mode == "right":
        filtered = [r for r in results if r["score"] == 1.0]
    elif mode == "wrong":
        filtered = [r for r in results if r["score"] == 0.0]
    elif mode == "all":
        filtered = results
    else:
        raise ValueError(f"mode must be 'right', 'wrong', or 'all', got {mode!r}")

    print(f"{len(filtered)}/{len(results)} {mode} for {model_name}")
    for entry in filtered:
        print(json.dumps(entry, ensure_ascii=False, indent=2))
        print("-" * 80)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path, nargs="?", default=None,
                         help="Defaults to the most recent run under results/.")
    parser.add_argument("--show", metavar="MODEL", default=None, help="Print raw answers for one model.")
    parser.add_argument("--mode", choices=["right", "wrong", "all"], default="wrong",
                         help="Which answers to print with --show.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir or latest_results_dir(config.RESULTS_DIR)

    run_results = load_run_results(results_dir)
    print_per_model_summaries(run_results, results_dir)

    if args.show:
        print()
        show_answers(results_dir, args.show, args.mode)


if __name__ == "__main__":
    main()
