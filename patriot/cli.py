"""
Single command-line entry point for the Patriot simulator.

The CLI changes the working directory to the project root, so the default
`models/` and `results/` paths resolve correctly regardless of where the
command is launched from.

Usage:
    python run.py all
    python run.py env | vv | train | eval | test
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def _run_module(module: str, extra=()) -> int:
    cmd = [PYTHON, "-m", module, *extra]
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


def _run_tests() -> int:
    cmd = [PYTHON, "-m", "unittest", "discover", "-v"]
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


MENU_OPTIONS = [
    ("Sanity check: env + V&V + tests", "all"),
    ("Gymnasium conformance + learned baseline", "env"),
    ("V&V report", "vv"),
    ("Train the DAgger controller", "train"),
    ("Evaluate Random / learned", "eval"),
    ("Run unit tests", "test"),
]


def _run_command(command: str, extra=()) -> int:
    if command == "all":
        for module in ("patriot.rl.env", "patriot.vv.engine"):
            code = _run_module(module)
            if code != 0:
                return code
        return _run_tests()
    if command == "test":
        return _run_tests()
    modules = {
        "env": "patriot.rl.env",
        "vv": "patriot.vv.engine",
        "train": "patriot.rl.train_dagger",
        "eval": "patriot.rl.evaluate_rl",
    }
    return _run_module(modules[command], extra)


def _interactive_menu() -> int:
    """Menu used when the launcher is started without arguments."""
    while True:
        print("\nPatriot simulator")
        print("=" * 44)
        for index, (label, _) in enumerate(MENU_OPTIONS, start=1):
            print(f"  {index}) {label}")
        print("  0) Exit")

        try:
            choice = input("\nSelect an option: ").strip()
        except EOFError:
            return 0

        if choice in ("0", "q", "quit", "exit"):
            return 0
        if not choice:
            continue
        if not choice.isdigit() or not 1 <= int(choice) <= len(MENU_OPTIONS):
            print("Invalid selection.")
            continue

        label, command = MENU_OPTIONS[int(choice) - 1]
        print(f"\n=== {label} ===", flush=True)
        code = _run_command(command)
        print(f"\nExit code: {code}", flush=True)
        try:
            input("Press Enter to return to the menu...")
        except EOFError:
            return code


def main() -> int:
    os.chdir(ROOT)
    if len(sys.argv) == 1:
        return _interactive_menu()

    parser = argparse.ArgumentParser(
        prog="run.py",
        description="One entry point for the Patriot simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("env", help="Gymnasium conformance check + learned baseline")
    vv = sub.add_parser("vv", help="V&V report (LTI analysis + Monte Carlo)")
    vv.add_argument("--monte-carlo", type=int, default=50,
                    help="Number of Monte Carlo runs (default: 50)")
    vv.add_argument("--delay-steps", type=int, default=0,
                    help="Observation delay in steps (default: 0)")
    vv.add_argument("--dropout-prob", type=float, default=0.0,
                    help="Observation dropout probability in [0, 1] (default: 0.0)")
    vv.add_argument("--first-seed", type=int, default=0,
                    help="First Monte Carlo seed (default: 0)")
    vv.add_argument("--out", type=str, default="results/vv_summary.json",
                    help="Summary JSON path (default: results/vv_summary.json)")
    train = sub.add_parser("train", help="Train the DAgger controller", add_help=False)
    evaluate = sub.add_parser("eval", help="Paired Random / learned evaluation",
                              add_help=False)
    sub.add_parser("test", help="Run the unit and conformance tests")
    sub.add_parser("all", help="Run env + vv + test (fast sanity pipeline)")

    args, extra = parser.parse_known_args()

    if args.command == "env":
        if extra:
            parser.error(f"unrecognized arguments: {' '.join(extra)}")
        return _run_module("patriot.rl.env")
    if args.command == "vv":
        if extra:
            parser.error(f"unrecognized arguments: {' '.join(extra)}")
        return _run_module("patriot.vv.engine", [
            "--monte-carlo", str(args.monte_carlo),
            "--delay-steps", str(args.delay_steps),
            "--dropout-prob", str(args.dropout_prob),
            "--first-seed", str(args.first_seed),
            "--out", args.out,
        ])
    if args.command == "train":
        return _run_module("patriot.rl.train_dagger", extra)
    if args.command == "eval":
        return _run_module("patriot.rl.evaluate_rl", extra)
    if args.command == "test":
        if extra:
            parser.error(f"unrecognized arguments: {' '.join(extra)}")
        return _run_command("test")
    if args.command == "all":
        if extra:
            parser.error(f"unrecognized arguments: {' '.join(extra)}")
        return _run_command("all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
