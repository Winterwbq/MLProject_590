from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def ensure_src_on_path(repo_root: Path | None = None, *, include_scripts: bool = False) -> Path:
    root = repo_root or REPO_ROOT
    src_dir = root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    if include_scripts:
        scripts_dir = root / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
    return root


def format_seconds(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def remap_ambiguous_v03_results_root(
    *,
    raw_dir: Path,
    results_root: Path,
    canonical_name: str,
    log_prefix: str = "[runner]",
) -> Path:
    if raw_dir.name == "NERS590_data_V03" and results_root.name == "ners590_v03":
        canonical = results_root.parent / canonical_name
        print(
            f"{log_prefix} remapping ambiguous v03 results root | "
            f"requested={results_root} -> canonical={canonical}",
            flush=True,
        )
        return canonical
    return results_root
