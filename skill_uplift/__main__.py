"""Usage: python3 -m skill_uplift report jobs/<run-folder> [--out report.md]"""

import argparse
from pathlib import Path

from skill_uplift.report import render


def main() -> None:
    parser = argparse.ArgumentParser(prog="skill_uplift")
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("report", help="Compare baseline and with-skills arms of a run folder")
    report.add_argument("run_dir", type=Path)
    report.add_argument("--out", type=Path, help="Write markdown here (default: <run_dir>/report.md)")
    args = parser.parse_args()

    text = render(args.run_dir)
    out = args.out or args.run_dir / "report.md"
    out.write_text(text)
    print(text)
    print(f"Written to {out}")


if __name__ == "__main__":
    main()
