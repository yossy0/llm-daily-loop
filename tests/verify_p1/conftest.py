"""独立検証のパス設定。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(os.environ["VERIFY_CODE_ROOT"]).resolve() if os.environ.get("VERIFY_CODE_ROOT") else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("VERIFY_BRANCH_ROOT", str(Path(__file__).resolve().parents[2]))
