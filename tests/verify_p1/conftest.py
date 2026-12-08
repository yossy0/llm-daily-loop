"""独立検証のパス。本番モジュールは import するだけ。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["VERIFY_BRANCH_ROOT"] = str(ROOT)
