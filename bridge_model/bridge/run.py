"""End-to-end execution. Uses only the official dataset and frozen language features."""

import os, sys, subprocess, argparse
from pathlib import Path

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2"
from features import Inputs, ROOT, HERE
from produce import produce, FILES, DEST
from mix import fit_all


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--torch-python", default=sys.executable, help="Interpreter with NumPy and PyTorch"
    )
    ap.add_argument(
        "--test-only",
        action="store_true",
        help="Train on all available labels and skip development evaluation",
    )
    ap.add_argument(
        "--stress",
        action="store_true",
        help="Also evaluate mixed marginal shift on the held-out blocks",
    )
    args = ap.parse_args()
    if args.stress and args.test_only:
        ap.error("--stress needs all validation folds")
    d = Inputs()
    flags = ["--test-only"] if args.test_only else []
    for exe, filename in [(args.torch_python, "network.py"), (sys.executable, "collaborative.py")]:
        subprocess.run([exe, "-B", "-u", str(HERE.parent / filename), *flags], cwd=ROOT, check=True)
    fit_all(d, args.test_only)
    produce(args.test_only)
    subprocess.run(
        [
            args.torch_python,
            "-B",
            str(HERE.parent / "check.py"),
            *[str(DEST / filename) for filename in FILES.values()],
        ],
        cwd=ROOT,
        check=True,
    )
    if args.stress:
        from stress import test

        test()


if __name__ == "__main__":
    run()
