#!/usr/bin/env python3
"""
Run the full embedding → annotation → training-data → inference evaluation pipeline.

Steps:
1) ``genembeds.py`` to embed raw or minutes transcripts (GIST embeddings).
2) ``embed_merged2.py`` to attach similarity and novelty features.
3) ``minimal_inference_final.py`` to score with saved models and apply predictions.
4) ``generate_training_data.py`` to build the Llama training/eval JSONL.
5) Launch ``llama-server`` and execute ``testboard.py`` against it.

The script supports minutes-first or transcript-first pipelines and can inject the
generated training data path into ``testboard.py`` via the ``TRAINING_DATA_PATH``
environment variable. Use ``--dry-run`` to preview commands without executing.

Use ``--files`` to limit processing to specific transcript JSON files. The
paths are forwarded positionally to the embedding steps and via ``--files`` to
the inference/training stages so CLI callers and the Flask UI stay in sync on
filter semantics.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

from topics_config import load_allowed_topics, save_allowed_topics

SCRIPT_DIR = Path(__file__).parent
GENEMBEDS_SCRIPT = SCRIPT_DIR / "genembeds.py"
EMBED_MERGED_SCRIPT = SCRIPT_DIR / "embed_merged2.py"
MINIMAL_INFERENCE_FINAL_SCRIPT = SCRIPT_DIR / "minimal_inference_final.py"
ANALYSIS3_SCRIPT = SCRIPT_DIR / "analysis3.py"
GENERATE_TRAINING_SCRIPT = SCRIPT_DIR / "generate_training_data.py"
TESTBOARD_SCRIPT = SCRIPT_DIR / "testboard.py"
SAMPLEOUTPUTS_SCRIPT = SCRIPT_DIR / "sampleoutputs.py"
DEFAULT_PLOTS_DIR = SCRIPT_DIR / "board_plots"

DEFAULT_MODEL_PATH = r"C:\\Users\\pc\\llama.cpp\\board-merged-IQ4_NL.gguf"
DEFAULT_SERVER_CMD = r"C:\\Users\\pc\\llama.cpp\\build\bin\llama-server.exe --ctx-size 1536 --no-warmup"
TRAINING_DATA_OUTPUT = SCRIPT_DIR / "training_data.jsonl"
PREDICTIONS_DIR = SCRIPT_DIR / "generated_transcripts_with_predictions"
INFERENCE_DIR = PREDICTIONS_DIR / "inference"


def run_command(
    cmd: List[str],
    description: str,
    env: Optional[dict[str, str]] = None,
    dry_run: bool = False,
) -> None:
    """Execute a command with logging."""
    printable_cmd = " ".join(cmd)
    print(f"▶ {description}\n   $ {printable_cmd}")
    if dry_run:
        return
    subprocess.run(cmd, check=True, env=env)
    print(f"✅ {description} completed")


def build_server_command(base_cmd: str, model_path: str) -> List[str]:
    cmd = shlex.split(base_cmd, posix=False)
    has_model_flag = any(flag in {"-m", "--model"} for flag in cmd)
    if model_path and not has_model_flag:
        cmd.extend(["-m", model_path])
    return cmd


def start_server(cmd: List[str], wait_seconds: int, dry_run: bool) -> Optional[subprocess.Popen]:
    print(f"▶ Starting llama-server (waiting {wait_seconds}s for readiness)")
    if dry_run:
        return None
    proc = subprocess.Popen(cmd)
    time.sleep(wait_seconds)
    return proc


def stop_server(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    print("⏹️  Stopping llama-server")
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Orchestrate embedding and inference pipeline.")
    parser.add_argument(
        "--minutes",
        action="store_true",
        help="Process minutes_transcripts instead of raw transcripts.",
    )
    parser.add_argument(
        "--training",
        action="store_true",
        help="Use segmented annotations/simple runs for training-style embeddings.",
    )
    parser.add_argument(
        "--logit",
        action="store_true",
        help="Use logistic-regression inference models instead of XGBoost.",
    )
    parser.add_argument(
        "--norm",
        action="store_true",
        help="Normalize selected features to within-document percentiles for inference.",
    )
    parser.add_argument(
        "--no-norm",
        action="store_true",
        help="Disable within-document percentile normalization for inference.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help=(
            "Use saved models from minimal_inference.py (trained_models*/ directories) "
            "instead of the default trained_models_transcripts/minutes set."
        ),
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing saved construct models (forwarded to minimal_inference_final.py)."
        ),
    )
    parser.add_argument(
        "--minutes-use-default-models",
        action="store_true",
        help=(
            "When processing minutes, reuse transcript sentiment/constructiveness/"
            "vagueness/substantiveness models in embed_merged2.py."
        ),
    )
    parser.add_argument(
        "--minutes-use-substantiveness",
        action="store_true",
        help="Enable substantiveness-based weighting when processing minutes.",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Fully standardize select embed_merged2 features.",
    )
    parser.add_argument(
        "--use-wfstestb",
        action="store_true",
        help=(
            "Enable sentence-weighted WFS via wfstestb resources in embed_merged2.py."
        ),
    )
    parser.add_argument(
        "--files",
        nargs="*",
        help=(
            "Optional JSON transcript paths to limit processing across the pipeline "
            "(positional for embedding scripts; passed via --files to inference/training)."
        ),
    )
    parser.add_argument(
        "--add",
        action="store_true",
        help="Append new embeddings to the existing parquet when running genembeds.",
    )
    parser.add_argument(
        "--server-cmd",
        default=DEFAULT_SERVER_CMD,
        help="Base llama-server command (model flag injected if absent).",
    )
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH,
        help="Path to the GGUF model used by llama-server.",
    )
    parser.add_argument(
        "--server-wait",
        type=int,
        default=10,
        help="Seconds to wait after starting the server before running evaluation.",
    )
    parser.add_argument(
        "--test-limit",
        type=int,
        default=None,
        help="Optional limit for testboard.py (number of JSONL rows).",
    )
    parser.add_argument(
        "--skip-testboard",
        action="store_true",
        help="Launch llama-server only; do not run testboard.py.",
    )
    parser.add_argument(
        "--skip-sampleoutputs",
        action="store_true",
        help="Skip plot generation via sampleoutputs.py.",
    )
    parser.add_argument(
        "--merged-eval",
        help=(
            "Path to evaluation predictions for sampleoutputs plotting "
            "(defaults to board_eval_predictions.jsonl for local runs or "
            "analysis3_predictions.json when using --api)."
        ),
    )
    parser.add_argument(
        "--plots-dir",
        default=str(DEFAULT_PLOTS_DIR),
        help="Output directory for sampleoutputs plots.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    parser.add_argument(
        "--api",
        action="store_true",
        help="Use analysis3.py against OpenRouter API instead of local llama-server.",
    )
    parser.add_argument(
        "--topics",
        nargs="+",
        help="Optional custom allowed topics (comma or space separated).",
    )
    return parser.parse_args()


def _normalize_topics_arg(raw_topics: Optional[List[str]]) -> Optional[List[str]]:
    if not raw_topics:
        return None

    parsed: List[str] = []
    for entry in raw_topics:
        parts = [part.strip() for part in entry.split(",")]
        for part in parts:
            if part:
                parsed.append(part)

    return parsed or None


def _sync_prediction_outputs(source_dir: Path, dest_dir: Path) -> None:
    if not source_dir.exists():
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    for json_path in source_dir.glob("*.with_sims.json"):
        target_path = dest_dir / json_path.name
        if target_path.exists() and target_path.samefile(json_path):
            continue
        target_path.write_bytes(json_path.read_bytes())


def main() -> None:
    args = parse_args()

    custom_topics = _normalize_topics_arg(args.topics)
    active_topics = (
        save_allowed_topics(custom_topics) if custom_topics is not None else load_allowed_topics()
    )

    started_at_env = os.getenv("LLM_RUN_STARTED_AT")
    started_at: Optional[float] = None
    if started_at_env:
        try:
            started_at = float(started_at_env)
        except ValueError:
            started_at = None

    print(f"Using allowed topics: {', '.join(active_topics)}")

    genembeds_cmd = [sys.executable, str(GENEMBEDS_SCRIPT)]
    embed_cmd = [sys.executable, str(EMBED_MERGED_SCRIPT)]
    minimal_inference_cmd = [sys.executable, str(MINIMAL_INFERENCE_FINAL_SCRIPT)]
    analysis3_cmd = [sys.executable, str(ANALYSIS3_SCRIPT)]
    training_cmd = [sys.executable, str(GENERATE_TRAINING_SCRIPT)]
    predicted_dir = PREDICTIONS_DIR
    raw_transcripts_dir = SCRIPT_DIR / "generated_transcripts" / (
        "minutes_transcripts" if args.minutes else "raw_transcripts"
    )

    if args.minutes:
        genembeds_cmd.append("--minutes")
        embed_cmd.append("--minutes")
        minimal_inference_cmd.append("--minutes")
        analysis3_cmd.append("--minutes")
        training_cmd.append("--minutes")

    if custom_topics:
        analysis3_cmd.extend(["--topics", *active_topics])

    if args.training:
        genembeds_cmd.append("--training")
        embed_cmd.append("--training")
        minimal_inference_cmd.append("--training")
        training_cmd.append("--training")

    if args.minutes_use_default_models:
        embed_cmd.append("--minutes-use-default-models")

    if args.minutes_use_substantiveness:
        embed_cmd.append("--minutes-use-substantiveness")

    if args.normalize:
        embed_cmd.append("--normalize")

    if args.use_wfstestb:
        embed_cmd.append("--use-wfstestb")

    if args.logit:
        minimal_inference_cmd.append("--logit")

    use_norm = not args.no_norm
    if args.norm:
        use_norm = True
    if use_norm:
        minimal_inference_cmd.append("--norm")

    if args.test:
        minimal_inference_cmd.append("--test")

    if args.model_dir:
        minimal_inference_cmd.extend(["--model-dir", str(args.model_dir)])

    if args.files:
        genembeds_cmd.extend(["--files", *args.files])
        embed_cmd.extend(args.files)
        minimal_inference_cmd.extend(["--files", *args.files])
        training_cmd.extend(["--files", *args.files])

    predicted_candidates = list(INFERENCE_DIR.glob("*.with_sims.json"))
    if not predicted_candidates:
        predicted_candidates = list(INFERENCE_DIR.glob("*.json"))

    if not predicted_candidates:
        predicted_candidates = list(predicted_dir.glob("*.with_sims.json"))
        if not predicted_candidates:
            predicted_candidates = list(predicted_dir.glob("*.json"))

    api_input_dir = INFERENCE_DIR if predicted_candidates else raw_transcripts_dir

    analysis3_cmd.extend(["--input-dir", str(api_input_dir)])

    if args.add:
        genembeds_cmd.append("--add")

    server_cmd = build_server_command(args.server_cmd, args.model_path)

    print("\n=== Embedding and annotation steps ===")
    run_command(genembeds_cmd, "Embedding transcripts via genembeds.py", dry_run=args.dry_run)
    run_command(embed_cmd, "Attaching similarity/novelty via embed_merged2.py", dry_run=args.dry_run)
    if not args.dry_run:
        _sync_prediction_outputs(predicted_dir, INFERENCE_DIR)
    run_command(
        minimal_inference_cmd,
        "Applying saved-model predictions via minimal_inference_final.py",
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        _sync_prediction_outputs(INFERENCE_DIR, predicted_dir)
    run_command(
        training_cmd,
        "Generating training_data.jsonl via generate_training_data.py",
        dry_run=args.dry_run,
    )

    if not args.dry_run:
        try:
            from parsedoc import _persist_llm_run_state_from_path
        except Exception:
            _persist_llm_run_state_from_path = None

        if _persist_llm_run_state_from_path is not None:
            persist_started_at = started_at if started_at is not None else time.time()
            _persist_llm_run_state_from_path(TRAINING_DATA_OUTPUT, persist_started_at)

    if args.api:
        print("\n=== API inference via analysis3 ===")
        run_command(
            analysis3_cmd,
            "Running analysis3.py against OpenRouter API",
            dry_run=args.dry_run,
        )
    else:
        print("\n=== Inference server and evaluation ===")
        server_proc = start_server(server_cmd, wait_seconds=args.server_wait, dry_run=args.dry_run)

        try:
            if args.skip_testboard:
                print("⚠️ Skipping testboard.py; stopping server before plotting.")
            else:
                testboard_cmd = [sys.executable, str(TESTBOARD_SCRIPT)]
                if args.test_limit is not None:
                    testboard_cmd.extend(["--limit", str(args.test_limit)])

                test_env = os.environ.copy()
                test_env["TRAINING_DATA_PATH"] = str(TRAINING_DATA_OUTPUT.resolve())

                run_command(
                    testboard_cmd,
                    "Running testboard.py against llama-server",
                    env=test_env,
                    dry_run=args.dry_run,
                )
        finally:
            stop_server(server_proc)

    default_sample_input = (
        Path("analysis3_predictions.json") if args.api else Path("board_eval_predictions.jsonl")
    )
    sample_input = Path(args.merged_eval) if args.merged_eval else default_sample_input

    if not args.dry_run and not sample_input.exists():
        fallback_candidates = [
            candidate
            for candidate in [default_sample_input, Path("analysis3_predictions.json"), Path("board_eval_predictions.jsonl")]
            if candidate != sample_input
        ]

        for candidate in fallback_candidates:
            if candidate.exists():
                print(
                    f"⚠️  Input file {sample_input} not found; using {candidate} for sampleoutputs.py."
                )
                sample_input = candidate
                break

    sampleoutputs_cmd = [
        sys.executable,
        str(SAMPLEOUTPUTS_SCRIPT),
        str(sample_input),
        args.plots_dir,
    ]

    if args.skip_sampleoutputs:
        print("⚠️  Skipping sampleoutputs.py plotting step.")
    elif not args.dry_run and not sample_input.exists():
        print(f"⚠️  sampleoutputs input not found at {sample_input}; skipping sampleoutputs.py.")
    else:
        print("\n=== Plot generation via sampleoutputs ===")
        run_command(
            sampleoutputs_cmd,
            "Creating evaluation plots via sampleoutputs.py",
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
