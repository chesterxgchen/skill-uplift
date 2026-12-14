"""Command line (bin/run.sh and bin/prepare-sdk.sh wrap these).

  python3 -m skill_uplift prepare --sdk NAME [--ref REF] [--sdk-repo PATH]
  python3 -m skill_uplift materialize --run-dir DIR (--task TASK_DIR | --sdk NAME --prompt FILE --job DIR [--template T])
                                      [--check KEY=VALUE ...] [--ref REF] [--sdk-repo PATH]
  python3 -m skill_uplift report RUN_DIR [--out report.md]
  python3 -m skill_uplift diagnose RUN_DIR [--agent claude|codex]
"""

import argparse
import json
from pathlib import Path

from skill_uplift.report import render
from skill_uplift.sdk import prepare
from skill_uplift.task import adhoc_task_input, load_task_input, materialize


def _parse_checks(items: list[str]) -> dict:
    checks = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--check expects KEY=VALUE, got {item!r}")
        try:
            checks[key] = json.loads(value)
        except json.JSONDecodeError:
            checks[key] = value
    return checks


def _write_bench_report(run_dir: Path) -> None:
    """Full agent-skills-bench report from the run's Harbor trials (Claude and Codex runs)."""
    try:
        from skill_uplift.adapters.bench import build_result_root, has_agent_events
    except ModuleNotFoundError as error:  # run outside `uv run`, without PyYAML
        print(f"Full report: skipped ({error}; run with `uplift report RUN`)")
        return
    if not has_agent_events(run_dir):
        print("Full report: skipped (no Claude or Codex agent events in this run)")
        return
    root = build_result_root(run_dir)
    for name in ("benchmark_insights.md", "metrics_report.md", "metrics_report.html", "reports/scenario_report.md"):
        if (root / name).is_file():
            print(f"Full report: {root / name}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="skill_uplift")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", prog="uplift sdk prepare", help="Build or collect an SDK's wheels and skills into the cache")
    p.add_argument("--sdk", default="nvflare")
    p.add_argument("--ref", help="Git ref for source.type = 'repo' (default: the latest release if the profile sets release_package, else default_ref)")
    p.add_argument("--sdk-repo", help="SDK checkout (default: SDK_REPO or profile source.repo)")

    m = sub.add_parser("materialize", help="Generate a run's Harbor task from a task input and the SDK template")
    m.add_argument("--run-dir", type=Path, required=True)
    m.add_argument("--task", type=Path, help="Task input folder (task.toml + prompt.md)")
    m.add_argument("--sdk", help="Ad hoc pair: SDK plugin name")
    m.add_argument("--prompt", type=Path, help="Ad hoc pair: prompt file")
    m.add_argument("--job", type=Path, help="Ad hoc pair: starting job folder")
    m.add_argument("--template", help="Ad hoc pair: SDK template (default: the profile's default_template)")
    m.add_argument("--check", action="append", help="Override a check setting, e.g. --check sites=3")
    m.add_argument("--ref")
    m.add_argument("--sdk-repo")

    r = sub.add_parser("report", help="Compare baseline and with-skills arms of a run folder")
    r.add_argument("run_dir", type=Path)
    r.add_argument("--out", type=Path, help="Write the short summary here (default: <run_dir>/report.md)")
    r.add_argument(
        "--no-bench",
        action="store_true",
        help="Skip the full agent-skills-bench report (<run_dir>/bench/), written by default for Claude and Codex runs",
    )
    s = sub.add_parser("summary", help="One effectiveness and efficiency table across run folders")
    s.add_argument("run_dirs", type=Path, nargs="*", help="Run folders (default: every run under --jobs-dir)")
    s.add_argument("--jobs-dir", type=Path, default=Path("jobs"))
    s.add_argument("--commit", help="Only runs whose SDK commit starts with this (e.g. 8587f97)")
    s.add_argument("--agent", help="Only runs by this agent (e.g. codex)")
    s.add_argument("--out", type=Path, help="Also write the table to this file")
    s.add_argument("--issues-from", type=Path, help="The summary whose judge merge to reuse (default: --out); "
                                                    "for a rebuild of a sweep written elsewhere")
    me = sub.add_parser(
        "evaluate-models",
        help="Model quality on the host, in a clean container from the task image (RUN_DIR/model_quality.json)",
    )
    me.add_argument("run_dir", type=Path)
    sg = sub.add_parser(
        "skill-gates",
        help="SkillEvaluator Tier-1 static checks on the run's skills, in a pinned container (RUN_DIR/skill_gates.json)",
    )
    sg_target = sg.add_mutually_exclusive_group(required=True)
    sg_target.add_argument("run_dir", type=Path, nargs="?")
    sg_target.add_argument(
        "--skills", type=Path,
        help="Scan a prepared skills folder into the cache only (bin/sweep.sh, once before its tasks)",
    )
    sg.add_argument("--out", type=Path, help="With --skills: write the result here (bin/sweep.sh's preflight)")
    sg.add_argument(
        "--from", dest="preflight", type=Path,
        help="With RUN_DIR: take the results from this preflight file instead of scanning (bin/run.sh in a sweep)",
    )
    sg.add_argument(
        "--reuse", action="store_true",
        help="Use today's cached result for the same skills (bin/run.sh and bin/sweep.sh). Default: scan again",
    )
    cr = sub.add_parser("review-code", help="Blind agent review of each trial's code (RUN_DIR/code_review.json)")
    cr.add_argument("run_dir", type=Path)
    from skill_uplift import judge as judges

    def judge_options(p, what: str) -> None:
        p.add_argument("--judge", default=judges.DEFAULT_JUDGE, choices=list(judges.CHOICES),
                       help=f"Judge that receives {what}: auto = the run's own agent and model; claude or codex = "
                            "that judge for every agent (default: %(default)s)")
        p.add_argument("--judge-model", help="The judge's model (default: the run's model for auto; "
                                             "claude-opus-5-5 for claude; the CLI's for codex)")

    judge_options(cr, "the task prompt and every trial's code")
    cr.add_argument("--seed", type=int, help="Shuffle seed (default: random, recorded)")
    mi = sub.add_parser("merge-issues", help="The judge merges the runs' suggested fixes into the summary's "
                                             "issues (<summary>.issues.json), then rewrites the summary")
    mi.add_argument("run_dirs", nargs="+", type=Path)
    mi.add_argument("--out", type=Path, required=True, help="The summary file (the merge is saved beside it, "
                                                             "as <summary>.issues.json)")
    judge_options(mi, "every run's suggested fixes")
    sf = sub.add_parser("suggest-fixes", help="The judge's suggested fixes for the Why (RUN_DIR/why_judge.json), then report.md")
    sf.add_argument("run_dir", type=Path)
    judge_options(sf, "why.json, the task prompt and the run's skills")
    d = sub.add_parser(
        "diagnose",
        help="Agent-driven root-cause analysis and code-quality evaluation for a run's full report (RUN_DIR/bench/)",
    )
    d.add_argument("run_dir", type=Path)
    d.add_argument("--agent", default="claude", choices=["claude", "codex"], help="Investigator agent (default: claude)")

    args = parser.parse_args()
    if args.command == "prepare":
        prepared = prepare(args.sdk, ref=args.ref, repo=args.sdk_repo)
        print((prepared / "lock.json").read_text())
        print(f"Skills: {prepared / 'skills'}")
    elif args.command == "materialize":
        if args.task:
            task = load_task_input(args.task)
        elif args.sdk and args.prompt and args.job:
            task = adhoc_task_input(args.sdk, args.prompt, args.job, template=args.template)
        else:
            raise SystemExit("Give --task TASK_DIR, or --sdk, --prompt, and --job for an ad hoc pair")
        overrides = _parse_checks(args.check)
        if overrides:
            task = type(task)(**{**task.__dict__, "checks": {**task.checks, **overrides}})
        task_dir, skills_dir = materialize(task, None, args.run_dir, ref=args.ref, sdk_repo=args.sdk_repo)
        lock = json.loads((Path(args.run_dir) / "sdk.lock.json").read_text())
        print(json.dumps({
            "sdk": task.sdk, "name": task.name, "task_dir": str(task_dir), "skills": str(skills_dir),
            "sdk_source": lock["source"]["type"],  # release, repo, or wheels
        }))
    elif args.command == "report":
        out = args.out or args.run_dir / "report.md"
        # Any run's full report folder (RUN/bench/, known by the run layout even while
        # it is being built) is managed under the run lock: the summary never goes there.
        from skill_uplift.runlock import managed_run_dir, refuse_lock_file

        refuse_lock_file(out)
        managed = managed_run_dir(out)
        if managed is not None:
            raise SystemExit(f"--out must not be inside {managed / 'bench'}: that full report is managed by skill-uplift")
        # The engine records come first: scoring reads commands and retries from them.
        # If they cannot be built, the short report is still written, with commands
        # and retries unavailable.
        if not args.no_bench:
            try:
                _write_bench_report(args.run_dir)
            except (Exception, SystemExit) as error:  # noqa: BLE001 - the short report must not depend on it
                # build_result_root exits (SystemExit) on a malformed run folder.
                print(f"Full report: failed ({type(error).__name__}: {error}); commands and retries are unavailable")
        # Why the arms differ: from the same engine records (reported, never scored).
        from skill_uplift import why

        current = None
        try:
            current = why.write(args.run_dir)
        except (Exception, SystemExit) as error:  # noqa: BLE001 - the short report must not depend on it
            print(f"Why: failed ({type(error).__name__}: {error})")
        text = render(args.run_dir, why_current=current is not None)
        out.write_text(text)
        print(text)
        print(f"Summary: {out}")
    elif args.command == "summary":
        from skill_uplift import summary

        runs = args.run_dirs or summary.find_runs(args.jobs_dir, commit=args.commit, agent=args.agent)
        tasks = summary.collect(runs)
        from skill_uplift import issues

        source = args.issues_from or args.out
        merged = issues.merge_file(source) if source else None
        text = summary.render(runs, tasks, args.out.parent if args.out else None, merged)
        if args.out:
            args.out.write_text(text)
            if tasks:
                from skill_uplift.summary_html import render_html

                page = args.out.with_suffix(".html")
                page.write_text(render_html(tasks, page.parent.resolve(), merged))
                args.out.with_suffix(".json").write_text(summary.to_json(tasks))
                # The terminal gets the headline; the details are in the files.
                print(summary.console(tasks))
                print(f"Summary: {args.out}\nHTML summary: {page}")
        if not args.out or not tasks:
            print(text)
        if text.startswith("No runs"):
            raise SystemExit(1)
    elif args.command == "evaluate-models":
        from skill_uplift.model_eval import evaluate_run

        print(f"Model quality: {evaluate_run(args.run_dir)}")
    elif args.command == "skill-gates":
        from skill_uplift.skill_gates import adopt, failed, gate_run, load, scan_stoppable

        if args.skills:
            data, out = scan_stoppable(args.skills, reuse=args.reuse), args.skills
            if args.out:
                args.out.write_text(json.dumps(data, indent=2) + "\n")
                out = args.out
        elif args.preflight:
            out = adopt(args.run_dir, args.preflight)
            if out is None:
                raise SystemExit(f"Skill gates: no preflight result in {args.preflight}; not run for this run")
            data = load(args.run_dir)
        else:
            out = gate_run(args.run_dir, reuse=args.reuse)
            data = load(args.run_dir)
        bad = failed(data)
        print(f"Skill gates: {out} ({len(bad)} skill(s) did not pass)" if bad else f"Skill gates: {out} (all passed)")
    elif args.command == "review-code":
        from skill_uplift.code_review import review_run

        print(f"Code review: {review_run(args.run_dir, reviewer=args.judge, seed=args.seed, model=args.judge_model)}")
    elif args.command == "merge-issues":
        from skill_uplift import issues, summary

        tasks = summary.collect(args.run_dirs)
        merged = issues.merge_file(args.out)
        done = issues.merge(tasks, merged, args.judge, args.judge_model)
        args.out.write_text(summary.render(args.run_dirs, tasks, args.out.parent, merged))
        if tasks:
            from skill_uplift.summary_html import render_html

            page = args.out.with_suffix(".html")
            page.write_text(render_html(tasks, page.parent.resolve(), merged))
        print(f"Issues: merged by the judge into {done}; refreshed {args.out}" if done
              else "Issues: no suggested fixes to merge")
    elif args.command == "suggest-fixes":
        from skill_uplift import why_judge

        try:
            done = why_judge.judge(args.run_dir, args.judge, args.judge_model)
        except Exception as error:  # noqa: BLE001 - a failed rebuild: no judge call was made
            raise SystemExit(f"Suggested fixes: could not rebuild the breakdown ({type(error).__name__}: {error})")
        if done is None:
            raise SystemExit(f"Suggested fixes: no breakdown for {args.run_dir} (no engine records for both arms)")
        out = args.run_dir / "report.md"
        out.write_text(render(args.run_dir, why_current=True))
        print(f"Suggested fixes: {done}; refreshed {out}")
    elif args.command == "diagnose":
        from skill_uplift.diagnostics import diagnose

        root = diagnose(args.run_dir, agent=args.agent)
        print(f"Diagnostics: done; reports refreshed under {root}")


if __name__ == "__main__":
    main()
