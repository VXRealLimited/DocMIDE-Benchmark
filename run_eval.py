"""Sweeps the configured vLLM models (config.py::MODELS) over the held-out
test split, spinning each model's container up/down in turn and saving
per-model results to results/<timestamp>/.

    python run_eval.py
    python run_eval.py --models qwen3.5-4b-sft-old qwen3.5-4b-grpo-new
    python run_eval.py --no-thinking --max-workers 8
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import config
from common.hf_data import ensure_data_downloaded
from scoring import load_test_cases, score_answer
from vllm_client import container_down, container_up, load_image_bytes, query_vlm


def run_test_case(case: dict, model_name: str, use_thinking: bool, verbose: bool = False) -> dict:
    try:
        if case["image"] is None:
            raise FileNotFoundError("no resolvable image path for this case")
        img = load_image_bytes(Path(case["image"]))
        answer, thinking = query_vlm(img, case["question"], model_name, use_thinking)
    except Exception as e:
        print(f"  !! [{case['id']}] run_test_case failed, treating as empty answer: {e!r}")
        answer, thinking = "", ""

    score = 1.0 if score_answer(answer, case) == 1.0 else 0.0

    if verbose:
        print(f"[{case['id']}] score={score:.2f}  GT={case['ground_truth']!r}  Pred={answer[:80]!r}")

    return {
        **case,
        "model": model_name,
        "thinking": thinking,
        "answer": answer,
        "score": score,
    }


def summarize_results(results: list[dict]) -> dict:
    n = len(results)
    avg = sum(r["score"] for r in results) / n if n else 0.0
    wins = sum(1 for r in results if r["score"] == 1.0)

    return {"n": n, "avg": avg, "wins": wins}


def print_summary(model_name: str, summary: dict) -> None:
    print(f"{model_name}: avg={summary['avg']:.3f}  perfect={summary['wins']}/{summary['n']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=None, choices=sorted(config.MODELS), metavar="MODEL",
                         help="Subset of config.py::MODELS to run. Defaults to all of them.")
    parser.add_argument("--test-jsonl", type=Path, default=config.TEST_JSONL)
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=None,
                         help="Defaults to results/<timestamp>/.")
    parser.add_argument("--max-workers", type=int, default=config.MAX_WORKERS)
    parser.add_argument("--thinking", dest="use_thinking", action=argparse.BooleanOptionalAction,
                         default=config.USE_THINKING)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    ensure_data_downloaded(config.HF_DATASET_REPO, args.test_jsonl, args.data_dir)
    if not args.test_jsonl.exists():
        raise FileNotFoundError(f"{args.test_jsonl} not found.")

    model_names = args.models or list(config.MODELS)
    results_dir = args.results_dir or (config.RESULTS_DIR / datetime.now().strftime("%Y%m%d_%Hh%Mm%Ss"))
    results_dir.mkdir(parents=True, exist_ok=True)

    test_cases = load_test_cases(args.test_jsonl, args.data_dir)
    print(f"{len(test_cases)} held-out test cases")

    run_summary_rows = []

    for model_name in model_names:
        print(f"\n{'=' * 72}\nRunning model: {model_name}\n{'=' * 72}")

        try:
            container_up(model_name)
            with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
                results = list(executor.map(
                    lambda c: run_test_case(c, model_name, args.use_thinking), test_cases
                ))
        except Exception as e:
            print(f"!! {model_name} failed: {e!r} -- skipping and continuing to next model.")
            results = None
        finally:
            try:
                container_down(model_name)
            except Exception:
                pass

        if results is None:
            continue

        summary = summarize_results(results)
        print_summary(model_name, summary)
        run_summary_rows.append({
            "model": model_name, "avg": summary["avg"], "perfect": summary["wins"],
            "n": summary["n"],
        })

        out_path = results_dir / f"eval_results_{model_name}.json"
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved -> {out_path}")

    print(f"\nResults directory: {results_dir}")
    for row in run_summary_rows:
        print(row)


if __name__ == "__main__":
    main()
