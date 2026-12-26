#!/usr/bin/env python3
"""Regenerate JSON catalog copies from the YAML sources."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src" / "onprem_ai_kit" / "data"


def main() -> None:
    for stem in ("models", "gpus"):
        raw = yaml.safe_load((DATA / f"{stem}.yaml").read_text(encoding="utf-8"))
        (DATA / f"{stem}.json").write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {stem}.json")


if __name__ == "__main__":
    main()
