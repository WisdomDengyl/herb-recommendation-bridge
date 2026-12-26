"""Run the original Bridge experiment against a local official competition package."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys


REPOSITORY = Path(__file__).resolve().parent
MODEL = REPOSITORY / "bridge_model"
REFERENCE_SHA256 = "6af3396f1430b5bbaab45375547e1262f5e85b7e2becf0aa58a1dafa2440a4c8"
OFFICIAL_FILES = (
    "SHA256SUMS.txt",
    "data.py",
    "metrics.py",
    "data/items.csv",
    "data/symptoms.csv",
    "data/test.csv",
    "data/train_interactions.csv",
    "data/user_features.csv",
    "features/herb_bge.npz",
    "features/symptom_bge.npz",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_semantic_assets(directory):
    manifest = REPOSITORY / "docs" / "semantic-assets.sha256"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, filename = line.split()
        asset = directory / filename
        if not asset.is_file():
            raise ValueError(f"Missing frozen semantic feature: {asset}")
        if sha256(asset) != expected:
            raise ValueError(f"Frozen semantic feature differs from the reference: {asset}")


def report_reference(path):
    digest = sha256(path)
    print(f"\nSHA-256: {digest}", flush=True)
    if digest == REFERENCE_SHA256:
        print("Exact byte match with the reference submission_bridge.csv.", flush=True)
    else:
        print(f"Reference SHA-256: {REFERENCE_SHA256}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Extracted official project root")
    parser.add_argument("--output-dir", type=Path, default=REPOSITORY / "outputs" / "bridge")
    parser.add_argument("--semantic-dir", type=Path, default=REPOSITORY / "local" / "semantic")
    parser.add_argument("--torch-python", default=sys.executable, help="Python executable with PyTorch")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test-only", action="store_true", help="Train on all available labels")
    mode.add_argument("--stress", action="store_true", help="Four folds, final training, and shift stress test")
    mode.add_argument("--check", type=Path, metavar="CSV", help="Validate an existing submission without training")
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    semantic_dir = args.semantic_dir.resolve()
    missing = [name for name in OFFICIAL_FILES if not (data_dir / name).is_file()]
    if missing:
        parser.error(f"Missing files under {data_dir}: {', '.join(missing)}")
    torch_python = shutil.which(args.torch_python)
    if torch_python is None:
        parser.error(f"Python executable not found: {args.torch_python}")

    environment = os.environ.copy()
    environment.update(
        BRIDGE_DATA_DIR=str(data_dir),
        BRIDGE_OUTPUT_DIR=str(output_dir),
        BRIDGE_SEMANTIC_DIR=str(semantic_dir),
        PYTHONUTF8="1",
    )
    if args.check is not None:
        prediction = args.check.resolve()
        if not prediction.is_file():
            parser.error(f"Submission not found: {prediction}")
        command = [torch_python, "-B", str(MODEL / "check.py"), str(prediction)]
    else:
        if sys.platform != "win32":
            parser.error("Training requires Windows zh-CN_stroke collation.")
        try:
            check_semantic_assets(semantic_dir)
        except ValueError as error:
            parser.error(str(error))
        prediction = output_dir / "submission_bridge.csv"
        command = [
            sys.executable,
            "-B",
            "-u",
            str(MODEL / "bridge" / "run.py"),
            "--torch-python",
            str(Path(torch_python).resolve()),
        ]
        if args.test_only:
            command.append("--test-only")
        if args.stress:
            command.append("--stress")

    result = subprocess.run(command, cwd=REPOSITORY, env=environment, check=False)
    if result.returncode != 0:
        return result.returncode
    report_reference(prediction)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
