"""Command line.

  python3 -m skill_uplift prepare --sdk NAME [--ref REF] [--sdk-repo PATH]
  python3 -m skill_uplift report jobs/<run-folder> [--out report.md]
  python3 -m skill_uplift info --sdk NAME        (used by bin/run.sh)
"""

import argparse
import json
from pathlib import Path

from skill_uplift.report import render
from skill_uplift.sdk import current_dir, load_profile, prepare


def main() -> None:
    parser = argparse.ArgumentParser(prog="skill_uplift")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="Build or collect an SDK's wheels and skills; stage its tasks")
    p.add_argument("--sdk", default="nvflare")
    p.add_argument("--ref", help="Git ref for source.type = 'repo' (default: profile default_ref)")
    p.add_argument("--sdk-repo", help="SDK checkout (default: SDK_REPO or profile source.repo)")

    r = sub.add_parser("report", help="Compare baseline and with-skills arms of a run folder")
    r.add_argument("run_dir", type=Path)
    r.add_argument("--out", type=Path, help="Write markdown here (default: <run_dir>/report.md)")

    i = sub.add_parser("info", help="Print an SDK's prepared paths and default task as JSON")
    i.add_argument("--sdk", default="nvflare")

    args = parser.parse_args()
    if args.command == "prepare":
        lock = prepare(args.sdk, ref=args.ref, repo=args.sdk_repo)
        print(json.dumps(lock, indent=2))
        print(f"Skills: {current_dir(args.sdk) / 'skills'}")
    elif args.command == "report":
        text = render(args.run_dir)
        out = args.out or args.run_dir / "report.md"
        out.write_text(text)
        print(text)
        print(f"Written to {out}")
    elif args.command == "info":
        profile = load_profile(args.sdk)
        print(
            json.dumps(
                {
                    "sdk": profile.name,
                    "default_task": profile.default_task,
                    "tasks_dir": str(profile.tasks_dir),
                    "prepared": str(current_dir(profile.name)),
                }
            )
        )


if __name__ == "__main__":
    main()
