#!/usr/bin/env python3
"""Copy the static demo and Python package into a GitHub Pages directory."""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
PKG = ROOT / "src" / "onprem_ai_kit"
OUT = ROOT / "_site"


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    for item in WEB.iterdir():
        dest = OUT / item.name
        if item.is_dir():
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)
    shutil.copytree(PKG, OUT / "onprem_ai_kit")
    print(f"assembled {OUT}")


if __name__ == "__main__":
    main()
