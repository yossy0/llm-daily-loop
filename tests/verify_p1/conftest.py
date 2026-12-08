"""独立検証のパス設定。本番コードは import するだけで変更しない。"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pytest

# VERIFY_CODE_ROOT を置くと、同じテストを別 SHA のコードに対して実行できる。
ROOT = Path(os.environ["VERIFY_CODE_ROOT"]).resolve() if os.environ.get("VERIFY_CODE_ROOT") else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("VERIFY_BRANCH_ROOT", str(Path(__file__).resolve().parents[2]))

# 名前のある帳簿は、ファイルが無くても開始と終了で比べる。docs/ の他の csv も対象。
_LEDGER_NAMES = ("predictions_log.csv", "arm_runs.csv")
_ledger_before: dict[str, str | None] | None = None


def _ledger_snapshot(root: Path) -> dict[str, str | None]:
    docs = root / "docs"
    found: dict[str, str | None] = {}
    if docs.is_dir():
        for path in sorted(docs.glob("*.csv")):
            rel = path.relative_to(root).as_posix()
            found[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in _LEDGER_NAMES:
        found.setdefault(f"docs/{name}", None)
    return found


def pytest_configure(config):
    """収集時点の帳簿ハッシュ。VERIFY_CODE_ROOT の解決は変えない。"""
    global _ledger_before
    _ledger_before = _ledger_snapshot(ROOT)


@pytest.fixture(scope="session", autouse=True)
def verify_docs_ledgers_unchanged():
    """session の開始時と終了時で、docs/ の帳簿が同じバイト列であることを確かめる。"""
    before = _ledger_before if _ledger_before is not None else _ledger_snapshot(ROOT)
    yield
    after = _ledger_snapshot(ROOT)
    changed = [
        name for name in sorted(set(before) | set(after))
        if before.get(name) != after.get(name)
    ]
    assert not changed, (
        "docs の帳簿がテスト中に変わった: "
        + ", ".join(f"{name} {before.get(name)} -> {after.get(name)}" for name in changed)
    )
