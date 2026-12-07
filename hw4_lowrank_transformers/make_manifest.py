"""Create a reproducibility manifest with SHA256 hashes."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_files():
    skip_dirs = {"__pycache__", ".git", "kaggle", ".ipynb_checkpoints"}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.name in {"MANIFEST.json", "CODE_VERSION.txt"}:
            continue
        if path.name.endswith(".pyc") or path.name == ".DS_Store":
            continue
        yield path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-commit", default="uncommitted")
    parser.add_argument("--results-commit", default="uncommitted")
    parser.add_argument("--submission-commit", default="uncommitted")
    args = parser.parse_args()

    config_path = ROOT / "results" / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    files = {}
    for path in iter_files():
        files[str(path.relative_to(ROOT))] = sha256(path)

    manifest = {
        "project": "HW4 — rank structure and low-rank compression of a time-series Transformer",
        "author": "Демьянов Степан Тимофеевич, НИУ ВШЭ, 3 курс, 2026",
        "experiment_code_commit": args.experiment_commit,
        "results_commit": args.results_commit,
        "submission_manifest_commit": args.submission_commit,
        "data": config.get("data", {}),
        "protocol": {
            "model": config.get("model", {}),
            "training": config.get("training", {}),
            "rank": config.get("rank", {}),
            "compression": config.get("compression", {}),
        },
        "environment": config.get("environment", {}),
        "sanity": "results/compression_sanity.json",
        "post_run_code_changes": "After the Kaggle run, only the fig03 title was changed "
                                  "to remove a misleading 'low-rank' wording; no numerical "
                                  "code or results were changed.",
        "sha256": files,
        "note": "Post-hoc SVD compression; no fine-tuning. "
                "The experiment was run on a private Kaggle CPU kernel; "
                "the public repository contains code, data, checkpoints and results, "
                "but no Kaggle account or URL metadata.",
    }
    out = ROOT / "results" / "MANIFEST.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    code_version = ROOT / "results" / "CODE_VERSION.txt"
    code_version.write_text(
        f"experiment_code_commit={args.experiment_commit}\n"
        f"results_commit={args.results_commit}\n"
        f"submission_commit={args.submission_commit}\n"
        f"model={json.dumps(config.get('model', {}), ensure_ascii=False)}\n"
        f"seeds={config.get('training', {}).get('seeds', [])}\n"
        f"device={config.get('environment', {}).get('device', 'unknown')}\n",
        encoding="utf-8")
    print("wrote", out, "files", len(files))
    print("wrote", code_version)


if __name__ == "__main__":
    main()
