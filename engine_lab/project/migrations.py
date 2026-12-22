"""Project JSON schema migrations."""

from __future__ import annotations

from typing import Any

from .project_model import SCHEMA_VERSION


def migrate_project_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Upgrade an older project dictionary to the current SCHEMA_VERSION."""
    version = int(data.get("schema_version", 1))
    if version > SCHEMA_VERSION:
        raise ValueError(
            f"Project schema version {version} is newer than supported version {SCHEMA_VERSION}."
        )
    # Future schema upgrades will run sequentially here.
    data["schema_version"] = SCHEMA_VERSION
    return data
