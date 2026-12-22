"""Project persistence: versioned JSON save/load, SHA-256 verification, autosave, portable mode."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Tuple

from .migrations import migrate_project_dict
from .project_model import Project


def compute_file_hash(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file without loading it all into memory."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def save_project(
    project: Project,
    path: str | Path,
    portable: bool = False,
    update_project_path: bool = True,
) -> Path:
    """Save project metadata atomically to JSON.

    If portable=True, source recordings are copied into `<project_dir>/sources/`
    without altering original files, and relative paths are stored in the project file.
    """
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    data = project.to_dict()

    if portable:
        sources_dir = target.parent / "sources"
        sources_dir.mkdir(parents=True, exist_ok=True)
        for rec_dict in data.get("recordings", []):
            src = Path(rec_dict["file_path"])
            if src.exists():
                dest = sources_dir / f"{rec_dict['id']}_{src.name}"
                if not dest.exists():
                    shutil.copy2(src, dest)
                rec_dict["file_path"] = os.path.relpath(dest, target.parent)

    tmp_path = target.with_suffix(target.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, target)

    if update_project_path:
        project.project_path = str(target)
    return target


def load_project(path: str | Path) -> Tuple[Project, list[str]]:
    """Load a project file and return (Project, warnings).

    Resolves relative paths against the project directory and checks source file
    existence and SHA-256 hashes.
    """
    target = Path(path).resolve()
    with open(target, "r", encoding="utf-8") as f:
        raw = json.load(f)

    migrated = migrate_project_dict(raw)
    project = Project.from_dict(migrated, project_path=str(target))
    warnings: list[str] = []

    for rec in project.recordings:
        p = Path(rec.file_path)
        if not p.is_absolute():
            p = (target.parent / p).resolve()
            rec.file_path = str(p)
        if not p.exists():
            warnings.append(f"Missing source audio file for '{rec.name}': {p}")
        elif rec.file_hash:
            current_hash = compute_file_hash(p)
            if current_hash != rec.file_hash:
                warnings.append(
                    f"Source file changed on disk for '{rec.name}' (hash mismatch)."
                )

    return project, warnings


def autosave_path_for(project: Project, fallback_dir: str | Path) -> Path:
    """Determine autosave file path next to project or in fallback app directory."""
    if project.project_path:
        p = Path(project.project_path)
        return p.with_name(p.name + ".autosave")
    base = Path(fallback_dir)
    base.mkdir(parents=True, exist_ok=True)
    return base / "untitled.rfel.json.autosave"
