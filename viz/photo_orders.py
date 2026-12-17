"""Run a GeoJSON tasking order or photo batch without modifying desktop run history."""
import argparse
import json
from pathlib import Path

from viz.photo_batch import run_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("输出文件不能覆盖输入请求")
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8-sig"))
        summary, _ = run_batch(payload, include_replay=False)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("order_counts", "counts", "audit", "total_wall_s")
                      if key in summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
