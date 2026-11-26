"""Rebuild summary.json and summary.csv from completed episode results."""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.robotwin.eval.results import summarize


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--watch", type=float, metavar="SECONDS",
                        help="Read-only progress, refreshed every N seconds")
    args = parser.parse_args(argv)
    if args.watch:
        try:
            while True:
                summary = summarize(args.output, write=False)
                phases = ", ".join(f"{name}: {value['successes']}/{value['completed']}"
                                   for name, value in summary["phases"].items())
                print(f"{summary['completed']}/{summary['expected']} episodes | {phases}", flush=True)
                if summary["complete"]:
                    return
                time.sleep(args.watch)
        except KeyboardInterrupt:
            return
    summary = summarize(args.output)
    print(json.dumps({key: value for key, value in summary.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
