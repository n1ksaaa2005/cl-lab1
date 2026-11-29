"""Repeat all four conditions and transfer in isolated temporary directories.

Run from the repository root: python scripts/reproduce.py
The original configuration and source CSV files are not changed.
"""
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "verification"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=ROOT, check=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "src", "tests", "data/raw", "config.json", "scripts"], cwd=ROOT, text=True).strip():
        raise RuntimeError("Commit changes to computational inputs before running.")
    base = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    before = {p.name: sha(p) for p in (ROOT / "data" / "raw").glob("*.csv")}
    OUT.mkdir(parents=True, exist_ok=True)
    cases = [("A", False, 1), ("B", True, 1), ("C", False, 2), ("D", True, 2), ("transfer", False, 1)]
    for name, hyphen, length in cases:
        cfg = dict(base, input_file="data/raw/homework_texts.csv", dataset_version="module01_homework_v1", output_file="outputs/" + name + ".csv", lowercase=True, keep_hyphenated=hyphen, min_token_length=length)
        if name == "transfer":
            cfg.update(input_file="data/raw/transfer_texts.csv", dataset_version="module01_transfer_v1")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for folder in ("src", "tests", "data"):
                shutil.copytree(ROOT / folder, work / folder, ignore=shutil.ignore_patterns("__pycache__"))
            (work / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            subprocess.run([sys.executable, "src/pipeline.py", "--project-root", "."], cwd=work, check=True)
            result = work / cfg["output_file"]
            expected = ROOT / "outputs" / (name + ".csv")
            with result.open(encoding="utf-8", newline="") as a, expected.open(encoding="utf-8", newline="") as b:
                assert list(csv.DictReader(a)) == list(csv.DictReader(b)), name
            manifest = json.loads((work / "run_manifest.json").read_text(encoding="utf-8"))
            assert manifest["input_sha256"] == sha(work / cfg["input_file"])
            assert manifest["output_sha256"] == sha(result)
            assert manifest["config_sha256"] == sha(work / "config.json")
            target = OUT / name
            target.mkdir(exist_ok=True)
            for file in ("config.json", "environment.json", "run_manifest.json"):
                shutil.copyfile(work / file, target / file)
            shutil.copyfile(result, target / result.name)
            (target / "source_commit.txt").write_text(commit + "\n", encoding="utf-8")
    assert before == {p.name: sha(p) for p in (ROOT / "data" / "raw").glob("*.csv")}
    print("ALL_CONDITIONS_MATCH; RAW_PRESERVED")


if __name__ == "__main__":
    main()
