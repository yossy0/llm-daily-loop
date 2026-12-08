"""docs/index.html の t 表示と重複排除。空白トリムは #6 の対象外。"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

BRANCH = Path(os.environ.get("VERIFY_BRANCH_ROOT", Path(__file__).resolve().parents[2]))
CODE = Path(os.environ["VERIFY_CODE_ROOT"]).resolve() if os.environ.get("VERIFY_CODE_ROOT") else BRANCH
HTML = CODE / "docs" / "index.html"
NODE = shutil.which("node") or "/exec-daemon/node"

JS = r"""
const fs = require('fs');
const html = fs.readFileSync(process.env.HTML, 'utf8');
const blocks = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const src = blocks.find(s => s.includes('function tstat'));
if (!src) {
  console.log(JSON.stringify({error: 'no tstat script'}));
  process.exit(0);
}
const cut = src.split(/\nfetch\(/)[0];
const api = new Function(cut + `
  return {
    tstat, 
    tstatOrNone: typeof tstatOrNone === 'function' ? tstatOrNone : null,
    fmtT: typeof fmtT === 'function' ? fmtT : null,
    dedupeRows: typeof dedupeRows === 'function' ? dedupeRows : null,
    armDiffLine: typeof armDiffLine === 'function' ? armDiffLine : null,
    armList: typeof armList === 'function' ? armList : null,
    tagOf: typeof tagOf === 'function' ? tagOf : null,
    setData(d) { DATA = d; },
  };
`);
const apiObj = api();
const near = [1, 1 + 1e-15, 1 - 1e-15];
const out = {
  tstat_const: apiObj.tstat([2, 2, 2]),
  tstat_near: apiObj.tstat(near),
  has_or_none: apiObj.tstatOrNone !== null,
  or_none_near: apiObj.tstatOrNone ? apiObj.tstatOrNone(near) : 'missing',
  or_none_normal: apiObj.tstatOrNone ? apiObj.tstatOrNone([1, 2, 4]) : 'missing',
  fmt_near: apiObj.fmtT ? apiObj.fmtT(near) : 'missing',
};
if (apiObj.dedupeRows) {
  const rows = [];
  for (const tag of ['llm_catalyst', 'grok_catalyst']) {
    for (const net of ['+1.00', '+99.00', '+99.00']) {
      rows.push({pred_id: '2026-07-16-AAA-1d', strategy_tag: tag, horizon: '1d',
        direction: 'up', lean: 'up', net_return_pct: net, score: '0.70', raw_return_pct: '+1'});
    }
  }
  const d = apiObj.dedupeRows(rows);
  out.dropped = d.dropped;
  out.kept_nets = d.kept.map(r => r.strategy_tag + ':' + r.net_return_pct);
}
const days = ['2026-07-16', '2026-07-17', '2026-07-20'];
const data = [];
days.forEach((day, i) => {
  const llm = 1 + i * 2;
  const grok = llm + 1 + (i === 1 ? 1e-15 : i === 2 ? -1e-15 : 0);
  data.push({session_date: day, pred_id: day + '-A-1d', strategy_tag: 'llm_catalyst', horizon: '1d',
    ticker: 'AAA', direction: 'up', lean: 'up', score: '0.7', net_return_pct: String(llm),
    raw_return_pct: '2', return_pct: String(llm), hit: 'TRUE'});
  data.push({session_date: day, pred_id: day + '-A-1d-g', strategy_tag: 'grok_catalyst', horizon: '1d',
    ticker: 'AAA', direction: 'up', lean: 'up', score: '0.7', net_return_pct: String(grok),
    raw_return_pct: '8', return_pct: String(grok), hit: 'TRUE'});
});
if (apiObj.armDiffLine) {
  apiObj.setData(data);
  out.arm_line = apiObj.armDiffLine('1d', '主検定');
}
const spaced = [{session_date: '2026-07-16', pred_id: 'p', strategy_tag: ' grok_catalyst ', horizon: '1d',
  ticker: 'AAA', direction: 'up', lean: 'up', score: '0.8', net_return_pct: '+1.00', raw_return_pct: '+1'}];
if (apiObj.armList) {
  apiObj.setData(spaced);
  const arms = apiObj.armList();
  const arm = arms[0] || '';
  const tag = apiObj.tagOf || (r => (r.strategy_tag || ''));
  const matched = spaced.filter(r => tag(r) === arm);
  out.ws_arms = arms;
  out.ws_matched = matched.length;
  out.ws_raw_tag = spaced[0].strategy_tag;
}
console.log(JSON.stringify(out));
"""


def _js():
    proc = subprocess.run(
        [NODE, "-e", JS],
        capture_output=True, text=True, check=False,
        env={**os.environ, "HTML": str(HTML)},
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_js_tstat_and_arm_diff_and_dedup():
    got = _js()
    assert got.get("error") is None
    assert got["tstat_const"] == 0
    assert got["has_or_none"] is True
    assert got["or_none_near"] is None
    assert isinstance(got["or_none_normal"], float)
    assert "計算不能" in str(got["fmt_near"])
    assert got["fmt_near"] not in ("0", "0.00", "+0.00")
    line = got.get("arm_line") or ""
    assert "計算不能" in line
    assert "t=0.00" not in line and "t=+0.00" not in line
    assert "e+" not in line.lower()
    assert got["dropped"] == 4
    assert got["kept_nets"] == ["llm_catalyst:+1.00", "grok_catalyst:+1.00"]


def test_strategy_tag_whitespace_collapses_in_the_dashboard():
    """前後空白のタグは armList でも行フィルタでも同じアームになる。"""
    got = _js()
    assert got["ws_arms"] == ["grok_catalyst"]
    assert got["ws_matched"] == 1
