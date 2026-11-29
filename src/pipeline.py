from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

TOKEN_RE_SIMPLE = re.compile(r"[A-Za-zА-Яа-яЁё]+", re.UNICODE)
TOKEN_RE_HYPHEN = re.compile(
    r"[A-Za-zА-Яа-яЁё]+(?:-[A-Za-zА-Яа-яЁё]+)*",
    re.UNICODE,
)


def sha256_file(path: Path) -> str:
    """Возвращает контрольную сумму SHA-256 файла."""
    return hashlib.sha256(path.read_bytes()).hexdigest()

def sha256_tree(root: Path) -> str:
    """Возвращает детерминированный SHA-256 всех Python-тестов в каталоге."""
    files = sorted(p for p in root.rglob("*.py") if p.is_file())
    if not files:
        return "not_available"
    digest = hashlib.sha256()
    for path in files:
        rel = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(rel); digest.update(b"|"); digest.update(path.read_bytes()); digest.update(b"|")
    return digest.hexdigest()


def normalize_text(text: str | None) -> str:
    """Нормализует пробельные символы; None преобразуется в пустую строку."""
    return " ".join((text or "").strip().split())


def tokenize(
    text: str | None,
    *,
    lowercase: bool = True,
    keep_hyphenated: bool = False,
    min_token_length: int = 1,
) -> list[str]:
    """Намеренно упрощённый учебный токенизатор на регулярном выражении."""
    if min_token_length < 1:
        raise ValueError("min_token_length должен быть не меньше 1")

    normalized = normalize_text(text)
    if lowercase:
        normalized = normalized.lower()

    pattern = TOKEN_RE_HYPHEN if keep_hyphenated else TOKEN_RE_SIMPLE
    tokens = pattern.findall(normalized)
    return [token for token in tokens if len(token) >= min_token_length]


def analyse_text(text: str | None, **settings) -> dict[str, int]:
    tokens = tokenize(text, **settings)
    return {
        "token_count": len(tokens),
        "unique_token_count": len(set(tokens)),
        "char_count": len(text or ""),
    }


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        required = {"document_id", "text"}
        missing = required - fieldnames
        if missing:
            raise ValueError(f"Нет обязательных столбцов: {sorted(missing)}")
        rows = list(reader)

    ids = []
    for line_no, row in enumerate(rows, start=2):
        if None in row or row.get("text") is None:
            raise ValueError(f"Некорректная строка CSV {line_no}: отсутствует text или есть лишние поля")
        doc_id = row.get("document_id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"Пустой document_id в строке CSV {line_no}")
        ids.append(doc_id)
    if len(ids) != len(set(ids)):
        raise ValueError("Значения document_id должны быть уникальными")
    return rows


def current_git_commit(project_root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return result.stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "not_available"


def run_pipeline(project_root: Path) -> list[dict[str, int | str]]:
    config_path = project_root / "config.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))

    input_path = project_root / cfg["input_file"]
    output_path = project_root / cfg["output_file"]
    code_path = project_root / "src" / "pipeline.py"
    tests_dir = project_root / "tests"
    environment_path = project_root / "environment.json"

    rows = load_rows(input_path)

    settings = {
        "lowercase": cfg.get("lowercase", True),
        "keep_hyphenated": cfg.get("keep_hyphenated", False),
        "min_token_length": cfg.get("min_token_length", 1),
    }

    output_rows = []
    for row in rows:
        stats = analyse_text(row["text"], **settings)
        output_rows.append({"document_id": row["document_id"], **stats})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "document_id",
                "token_count",
                "unique_token_count",
                "char_count",
            ],
        )
        writer.writeheader()
        writer.writerows(output_rows)

    environment = {
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "external_packages": [],
    }
    environment_path.write_text(
        json.dumps(environment, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "run_id": datetime.now(timezone.utc).isoformat(),
        "dataset_version": cfg.get("dataset_version", "unspecified"),
        "method_version": cfg.get("method_version", "unspecified"),
        "model_version": "not_applicable_lab1",
        "split_version": "not_applicable_lab1",
        "git_commit": current_git_commit(project_root),
        "python_version": environment["python_version"],
        "platform": environment["platform"],
        "input_file": cfg["input_file"],
        "input_sha256": sha256_file(input_path),
        "config_file": "config.json",
        "config_sha256": sha256_file(config_path),
        "code_file": "src/pipeline.py",
        "code_sha256": sha256_file(code_path),
        "tests_sha256": sha256_tree(tests_dir),
        "environment_file": "environment.json",
        "environment_sha256": sha256_file(environment_path),
        "output_file": cfg["output_file"],
        "output_sha256": sha256_file(output_path),
        "document_count": len(output_rows),
        "parameters": settings,
    }
    (project_root / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    rows = run_pipeline(Path(args.project_root))
    print(f"Обработано документов: {len(rows)}")


if __name__ == "__main__":
    main()
