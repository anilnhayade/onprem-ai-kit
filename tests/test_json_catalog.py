from __future__ import annotations

import json
from pathlib import Path

import yaml

DATA = Path(__file__).resolve().parents[1] / "src" / "onprem_ai_kit" / "data"


def test_json_catalogs_match_yaml() -> None:
    for stem in ("models", "gpus"):
        yml = yaml.safe_load((DATA / f"{stem}.yaml").read_text(encoding="utf-8"))
        js = json.loads((DATA / f"{stem}.json").read_text(encoding="utf-8"))
        assert yml == js
