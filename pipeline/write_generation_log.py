#!/usr/bin/env python3
"""Reconstruct image-generation receipts from Codex session audit logs."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image


DEFAULT_ROOT = Path("/home/dev/.codex/sessions/2026/11/29")
DEFAULT_OUT = Path("review/generation-log.csv")
ACCOUNT = "existing ChatGPT subscription session; named user unverified"


def locate_output(name: str) -> Path | None:
    if name == "re001-a.png":
        return Path("stage1/raw/A.png")
    if re.fullmatch(r"r[1-4]c[1-4]\.png", name):
        return Path("tiles/generated") / name
    candidates = [
        Path("stage1/raw") / name,
        Path("stage2") / name,
    ]
    return next((path for path in candidates if path.exists()), None)


def write_log(root: Path = DEFAULT_ROOT, output: Path = DEFAULT_OUT) -> int:
    rows: list[dict[str, str]] = []
    for path in sorted(root.glob("rollout-*01a225*.jsonl")):
        session_id = path.stem.rsplit("-", 1)[-1]
        completion = None
        for line in path.open(encoding="utf-8"):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            payload = record.get("payload", {})
            if record.get("type") == "event_msg" and payload.get("type") == "task_complete":
                completion = payload
        if completion is None:
            continue
        message = completion.get("last_agent_message", "")
        match = re.search(r"\[[^\]]+\.png\]\(([^()]+\.png)\)", message)
        filename = Path(match.group(1)).name if match else "unknown.png"
        image_path = locate_output(filename)
        dimensions, file_bytes = "", ""
        if image_path and image_path.is_file():
            with Image.open(image_path) as image:
                dimensions = f"{image.width}x{image.height}"
            file_bytes = str(image_path.stat().st_size)
        started = datetime.fromtimestamp(completion["started_at"], timezone.utc).isoformat()
        elapsed_ms = str(completion.get("duration_ms", ""))
        rows.append({
            "session_id": session_id,
            "created_utc": started,
            "duration_ms": elapsed_ms,
            "account": ACCOUNT,
            "output": str(image_path or filename),
            "dimensions": dimensions,
            "output_bytes": file_bytes,
            "status": "success" if image_path and image_path.is_file() else "missing_output",
            "agent_note": message.replace("\n", " "),
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["status"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    print(f"Logged {write_log()} completed Codex image-generation sessions")
