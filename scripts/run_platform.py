"""Run the paper platform on bhavcopies already saved on disk.

This does not download and it does not place an order. Pass --start and --end
as YYYYMMDD. The default is the last 80 saved NSE sessions, so a five-year
folder is not loaded by accident.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from india_qlib.bhav import from_bhav
from india_qlib.workflow import run_workflow

RAW = ROOT / "data" / "india_qlib" / "raw"


def _files(start: str | None, end: str | None) -> list[Path]:
    paths = sorted(RAW.glob("nse_*.csv"))
    if start:
        paths = [path for path in paths if path.stem.split("_")[1] >= start]
    if end:
        paths = [path for path in paths if path.stem.split("_")[1] <= end]
    if not start and not end:
        paths = paths[-80:]
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--n-drop", type=int, default=5)
    args = parser.parse_args()
    paths = _files(args.start, args.end)
    if not paths:
        raise SystemExit("no saved NSE bhavcopies in that window")
    frames = [from_bhav(pd.read_csv(path), "NSE") for path in paths]
    panel = pd.concat(frames, ignore_index=True)
    result = run_workflow(panel, topk=args.topk, n_drop=args.n_drop)
    out = ROOT / "data" / "india_qlib" / "platform_report.json"
    payload = {
        "files": len(paths),
        "first": paths[0].name,
        "last": paths[-1].name,
        "sample_rows": result["sample_rows"],
        "report": result["report"],
        "note": "Paper path on saved prints. Not an order and not a forecast.",
    }
    out.write_text(json.dumps(payload, indent=2))
    result["path"].to_csv(ROOT / "data" / "india_qlib" / "platform_path.csv", index=False)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
