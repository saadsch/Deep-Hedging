"""Run the whole project with one command:  python main.py

With the licensed OptionMetrics files in data/raw/, every step runs (about 20 minutes).
Without them, the steps that need the data are skipped and the saved files in results/ are used (about 3 minutes).
    python main.py --quick     skips the steps that need the data, even if the data are there

Step 1 of the README (extraction at CEDIF, on Windows) is not included.
Written with Claude (Anthropic); see the declaration of tools in the paper.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# (script, what it does, what it needs: None, "raw" or "clean" data)
STEPS = [
    ("tests/test_core.py", "tests", None),
    ("src/build_dataset.py", "clean the data", "raw"),
    ("src/real_inputs.py", "rates, volatilities and fair coupon", "raw"),
    ("src/simulation_check.py", "experiment in a simulated market", None),
    ("src/both_sides.py", "main experiment on real prices", "clean"),
    ("src/option_hedge.py", "investor's side with an added option", "clean"),
    ("src/short_benchmark.py", "investor's side, constant index shorts", "clean"),
    ("src/analyse_results.py", "confidence intervals and diagnosis", None),
    ("src/make_paper_assets.py", "tables and figures of the paper", None),
]


def available(need):
    if need is None:
        return True
    if "--quick" in sys.argv:
        return False
    if need == "raw":
        return any(p.name.upper().startswith("IVYSECPR") for p in (ROOT / "data" / "raw").rglob("*"))
    return any((ROOT / "data" / "clean").glob("brc_inputs.*"))  # .parquet or .csv


def main():
    start, skipped = time.time(), []
    for i, (script, what, need) in enumerate(STEPS, 1):
        head = f"[{i}/{len(STEPS)}] {script}: {what}"
        if not available(need):
            print(f"\n{head}\n    skipped (needs the licensed data, or --quick was used)", flush=True)
            skipped.append(script)
            continue
        print(f"\n{head}", flush=True)
        if subprocess.run([sys.executable, "-u", script], cwd=ROOT).returncode:
            sys.exit(f"\nStopped: {script} failed.")
    print(f"\nDone in {(time.time() - start) / 60:.1f} minutes. Tables: paper/tables/, figures: figures/")
    if skipped:
        print(f"{len(skipped)} steps skipped; their saved results in results/ were used instead.")


if __name__ == "__main__":
    main()
