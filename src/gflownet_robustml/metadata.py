"""Run metadata saved next to every experiment's results, for reproducibility."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

METADATA_FILENAME = "metadata.json"


def _git(*args: str) -> str | None:
    """Run a git command, returning stripped stdout or None if unavailable."""
    try:
        result = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def git_state() -> dict[str, Any]:
    """Commit hash and whether the working tree has uncommitted changes."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def collect_metadata(cfg: DictConfig) -> dict[str, Any]:
    """Everything needed to understand and rerun a run: config, seed, code and environment."""
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "seed": cfg.get("seed"),
        "config": OmegaConf.to_container(cfg, resolve=True),
        "git": git_state(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "package_version": importlib_metadata.version("gflownet-robustml"),
            "dependencies": {
                name: importlib_metadata.version(name) for name in ("numpy", "scipy", "torch")
            },
            "thread_environment": {
                name: os.environ.get(name)
                for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
            },
        },
    }


def write_metadata(cfg: DictConfig, output_dir: Path) -> Path:
    """Write `metadata.json` into `output_dir` and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / METADATA_FILENAME
    path.write_text(json.dumps(collect_metadata(cfg), indent=2, default=str) + "\n")
    # A dirty git hash alone cannot reproduce a run. Preserve the actual code/config inputs,
    # including untracked implementation files, without copying generated outputs or secrets.
    root = Path(__file__).resolve().parents[2]
    with zipfile.ZipFile(output_dir / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        files = [*root.glob("src/**/*.py"), *root.glob("configs/**/*.yaml")]
        files += [root / "pyproject.toml", root / "uv.lock", root / "docs/spec_6_1.md"]
        for source in sorted(files):
            if source.is_file():
                archive.write(source, source.relative_to(root))
    return path
