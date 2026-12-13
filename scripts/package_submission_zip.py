"""
Build a clean submission ZIP for JARVIS with all secrets and local state excluded.

Usage:
    python3 scripts/package_submission_zip.py --dry-run
    python3 scripts/package_submission_zip.py --output JARVIS_Submission_Clean.zip
"""

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXCLUDED_EXACT = {
    ".env",
    "token.json",
    "credentials.json",
    "logs/daily_digest_state.json",
    "presentation_notes.html",
    "JARVIS_Final_Presentation_backup.pptx",
    "JARVIS_Final_Presentation.pptx",
    "JARVIS_Final_Presentation_New.pptx",
    "JARVIS_1_Minute_Demo_Video.mp4",
    "PRESENTATION_SPEAKER_NOTES.md",
    "JARVIS_Presentation_Speaker_Notes.docx",
    "JARVIS_Agentic_AI_Final_Presentation_and_Technical_Defense_Guide.docx",
    "training/JARVIS_LoRA_Training_Colab.ipynb",
    "logs/academic_benchmark_20261101_200008.json",
    "logs/academic_benchmark_20261101_200017.json",
    "logs/academic_benchmark_20261101_200027.json",
    "logs/academic_benchmark_20261101_205006.json",
}

EXCLUDED_DIRS = {
    ".git",
    ".vscode",
    ".idea",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ipynb_checkpoints",
    "comparison_snips",
    "JARVIS_Submission_Clean",
    "JARVIS_for_Colab",
}

EXCLUDED_SUFFIXES = (".pyc", ".pyo", ".secret", ".key", ".zip", ".DS_Store")


def should_include(rel_path: Path) -> bool:
    rel_str = rel_path.as_posix()
    if rel_str in EXCLUDED_EXACT:
        return False
    if any(part in EXCLUDED_DIRS for part in rel_path.parts):
        return False
    if (
        rel_path.name.endswith(EXCLUDED_SUFFIXES)
        or rel_path.name.startswith("client_secret")
        or rel_path.name.startswith("~$")
    ):
        return False
    return True


def collect_files(root: Path = ROOT) -> list[Path]:
    files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if should_include(rel):
            files.append(rel)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="JARVIS_Submission_Clean.zip")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    files = collect_files()
    if args.dry_run:
        print(f"[Dry Run] {len(files)} clean files selected (secrets & .env excluded):")
        for rel in files:
            print(f"  + {rel.as_posix()}")
        return 0

    out_path = ROOT / args.output
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in files:
            zf.write(ROOT / rel, rel.as_posix())
    print(f"Created clean submission ZIP: {out_path} ({len(files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
