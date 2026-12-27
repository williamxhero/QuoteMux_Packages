"""Best-effort failure diagnostics for opt-in provider evidence directories."""

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from tempfile import mkdtemp


def write_failure_manifest(root_env: str, payload: dict[str, object]) -> None:
    """Publish a complete manifest without persisting raw exceptions or responses."""
    root = os.getenv(root_env, "").strip()
    if not root:
        return
    try:
        Path(root).mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        directory = Path(mkdtemp(prefix=now.strftime("%Y%m%dT%H%M%S%fZ-"), dir=root))
        pending = directory / "manifest.tmp"
        pending.write_text(
            json.dumps({**payload, "captured_at": now.isoformat()}, indent=2), encoding="utf-8"
        )
        pending.replace(directory / "manifest.json")
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).warning(
            "Cannot save provider evidence for %s (%s)", root_env, type(exc).__name__
        )
