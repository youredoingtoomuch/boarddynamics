#!/usr/bin/env python3
"""
Orchestration script to run the full transcript generation pipeline for multiple meetings in parallel.

Pipeline Steps:
1. gentemplate.py: Generate structural templates (Step 0).
2. gentranscript3part1.py: Semantic planning (Step 1).
3. gentranscript3part2.py: Response valence calculation (Step 2).
4. gentranscript3part3.py: Content generation (Step 3).

Usage:
  python orchestrate_transcripts.py --count 10 --workers 5
"""

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List

# Define paths to the scripts
SCRIPT_DIR = Path(__file__).parent.absolute()
STEP0_SCRIPT = SCRIPT_DIR / "gentemplate.py"
STEP1_SCRIPT = SCRIPT_DIR / "gentranscript3part1.py"
STEP2_SCRIPT = SCRIPT_DIR / "gentranscript3part2.py"
STEP3_SCRIPT = SCRIPT_DIR / "gentranscript3part3.py"

OUTPUT_DIR = SCRIPT_DIR / "generated_transcripts"


def run_command(cmd: List[str], description: str) -> None:
    """Run a subprocess command and raise error on failure."""
    print(f"▶ Starting: {description}")
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"✅ Finished: {description}")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed: {description}")
        print(f"   Error output:\n{e.stderr}")
        raise


def process_single_meeting(template_path: Path) -> None:
    """
    Run Steps 1, 2, and 3 for a single meeting template.
    """
    base_name = template_path.name
    
    # --- Step 1: Semantic Planning ---
    step1_out = template_path.with_suffix(".planned.json")
    if not step1_out.exists():
        run_command(
            [sys.executable, str(STEP1_SCRIPT), str(template_path), "--output", str(step1_out)],
            f"Step 1 (Planning) for {base_name}"
        )
    else:
        print(f"⏩ Skipping Step 1 for {base_name} (output exists)")

    # --- Step 2: Valence Calculation ---
    step2_out = step1_out.with_suffix(".with_v.json")
    # Note: gentranscript3part2 usually appends suffix, so input "x.planned.json" -> "x.planned.json.with_v.json"
    # Let's be explicit with output path to match expectation
    if not step2_out.exists():
        run_command(
            [sys.executable, str(STEP2_SCRIPT), str(step1_out), "--output", str(step2_out)],
            f"Step 2 (Valence) for {base_name}"
        )
    else:
        print(f"⏩ Skipping Step 2 for {base_name} (output exists)")

    # --- Step 3: Content Generation ---
    step3_out = step2_out.with_suffix(".final.json")
    if not step3_out.exists():
        run_command(
            [sys.executable, str(STEP3_SCRIPT), str(step2_out), "--output", str(step3_out)],
            f"Step 3 (Content) for {base_name}"
        )
    else:
        print(f"⏩ Skipping Step 3 for {base_name} (output exists)")


def main():
    parser = argparse.ArgumentParser(description="Run full transcript generation pipeline.")
    parser.add_argument("--count", type=int, default=10, help="Number of meetings to generate templates for.")
    parser.add_argument("--workers", type=int, default=5, help="Number of parallel workers for processing.")
    args = parser.parse_args()

    # Ensure output directory exists
    OUTPUT_DIR.mkdir(exist_ok=True)

    print(f"🚀 Starting orchestration for {args.count} meetings with {args.workers} workers.")

    # --- Step 0: Generate Templates ---
    # gentemplate.py handles generating N templates internally via MEETING_COUNT env var
    # We run it once to generate all the initial templates.
    print("\n--- Step 0: Generating Templates ---")
    env = {**dict(subprocess.os.environ), "MEETING_COUNT": str(args.count)}
    try:
        subprocess.run([sys.executable, str(STEP0_SCRIPT)], check=True, env=env)
    except subprocess.CalledProcessError:
        print("❌ Step 0 failed. Aborting.")
        return

    # Find all generated templates (pattern: *_a*_*.json, excluding intermediate steps)
    # We look for files that look like the initial output of gentemplate.py
    # They usually have a timestamp and NO ".planned" or ".with_v" in the name.
    all_files = list(OUTPUT_DIR.glob("*.json"))
    templates = [
        f for f in all_files 
        if "planned" not in f.name 
        and "with_v" not in f.name 
        and "final" not in f.name
        and "checkpoint" not in f.name
        and "api_errors" not in f.name
    ]

    if not templates:
        print("⚠ No templates found after Step 0. Exiting.")
        return

    print(f"✅ Found {len(templates)} templates to process.")

    # --- Steps 1, 2, 3: Process in Parallel ---
    print(f"\n--- Processing Steps 1-3 in Parallel ({args.workers} workers) ---")
    
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_single_meeting, tmpl) for tmpl in templates]
        
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"❌ A meeting processing task failed: {e}")

    print("\n🎉 All pipeline tasks completed.")


if __name__ == "__main__":
    main()
