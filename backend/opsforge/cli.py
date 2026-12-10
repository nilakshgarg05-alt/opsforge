"""
Command line interface.

    opsforge run --model qwen2.5:7b --tasks 10 --trials 2
    opsforge run --agent oracle --trials 1        # pipeline check, no LLM (should be 100%)
    opsforge run --agent noop --trials 1          # pipeline check, no LLM (should be 0%)
    opsforge runs                                 # list stored runs
    opsforge report 3                             # metrics of run 3
    opsforge serve                                # start the API on http://127.0.0.1:8000
    opsforge run --tasks 5 --variants paraphrase,distractor,tool_order   # robustness
    opsforge analyse                              # which tasks separate models?
    opsforge export 1 --kind trajectories --only-success --out run1.jsonl
    opsforge rescore 1                            # re-judge run 1 with the current task versions
    opsforge compare 3 2                          # paired comparison of two runs

(PowerShell: run as .\\.venv\\Scripts\\opsforge ... or activate the venv first.)
"""

from __future__ import annotations

import argparse
import asyncio

from sqlalchemy import select

from opsforge.agents.ollama_agent import OllamaUnavailable, check_ollama
from opsforge.bench.analysis import analyse_tasks
from opsforge.bench.compare import compare_runs
from opsforge.bench.export import KINDS, export_jsonl
from opsforge.bench.metrics import compute_metrics, format_report
from opsforge.bench.rescore import rescore_run
from opsforge.bench.runner import EpisodeResult
from opsforge.bench.service import RunConfig, execute_run, prepare_run, select_tasks  # noqa: F401
from opsforge.store import db
from opsforge.store.models import Run
from opsforge.tasks.spec import TaskSpec


def cmd_run(args: argparse.Namespace) -> None:
    cfg = RunConfig(agent=args.agent, model=args.model, task_filter=args.filter,
                    n_tasks=args.tasks, trials=args.trials, concurrency=args.concurrency,
                    timeout_s=args.timeout, base_seed=args.seed, temperature=args.temperature,
                    num_ctx=args.num_ctx, ollama_url=args.ollama_url,
                    only_approved=args.only_approved,
                    variants=["base"] + (args.variants.split(",") if args.variants else []))
    if cfg.agent == "ollama":
        try:
            asyncio.run(check_ollama(cfg.model, cfg.ollama_url))
        except OllamaUnavailable as exc:
            raise SystemExit(str(exc))

    Session = db.make_sessionmaker()
    session = Session()
    print("Checking tasks (new versions are validated, which takes a moment) ...")
    prepared = prepare_run(session, cfg)
    for reason in prepared.skipped:
        print(f"  skipped {reason}")
    if not prepared.specs:
        raise SystemExit("No runnable tasks.")
    total = len(prepared.specs) * cfg.trials * len(cfg.variants)
    print(f"Run {prepared.run_id}: {cfg.model_name}, {len(prepared.specs)} tasks x {cfg.trials} "
          f"trials x {len(cfg.variants)} variants ({', '.join(cfg.variants)}) = {total} episodes, "
          f"concurrency {cfg.concurrency}")

    done = 0

    def on_episode(spec: TaskSpec, result: EpisodeResult) -> None:
        nonlocal done
        done += 1
        outcome = ("ERROR " + result.error if result.error else
                   "PASS" if result.success else f"FAIL {result.failure_tag}")
        variant = "" if result.variant == "base" else f" [{result.variant}]"
        print(f"  [{done}/{total}] {spec.id}{variant} trial {result.trial_idx}: {outcome} "
              f"({len(result.trajectory)} steps, {result.latency_ms / 1000:.1f} s)", flush=True)

    try:
        status = asyncio.run(execute_run(Session, prepared, cfg, on_episode))
    except KeyboardInterrupt:
        status = "interrupted"
        print("\nInterrupted: finished episodes are saved.")
    print()
    print(format_report(compute_metrics(db.run_records(session, prepared.run_id)),
                        f"Run {prepared.run_id} ({cfg.model_name}) {status}"))


def cmd_report(args: argparse.Namespace) -> None:
    session = db.make_sessionmaker()()
    run = session.get(Run, args.run_id)
    if run is None:
        raise SystemExit(f"No run {args.run_id}")
    print(format_report(compute_metrics(db.run_records(session, run.id)),
                        f"Run {run.id} ({run.model.name}) {run.status}"))


def cmd_runs(args: argparse.Namespace) -> None:
    session = db.make_sessionmaker()()
    print(f"{'run':>4}  {'model':<16} {'status':<12} {'episodes':>8}  {'success':>8}  started")
    for run in session.scalars(select(Run).order_by(Run.id)):
        n = len(run.episodes)
        ok = sum(e.success for e in run.episodes if not e.error)
        rate = f"{ok / n:.1%}" if n else "-"
        print(f"{run.id:>4}  {run.model.name:<16} {run.status:<12} {n:>8}  {rate:>8}  "
              f"{run.started_at:%Y-%m-%d %H:%M}")


def cmd_analyse(args: argparse.Namespace) -> None:
    report = analyse_tasks(db.analysis_records(db.make_sessionmaker()()))
    if not report["tasks"]:
        raise SystemExit("No LLM episodes stored yet: run a benchmark first.")
    print("Model ability (Rasch, logit scale):")
    for m in report["models"]:
        print(f"  {m['model']:<20} {m['ability']:>7.2f}   ({m['episodes']} episodes)")
    if report["note"]:
        print(f"Note: {report['note']}")
    print(f"\n{'task':<46} {'success':>8} {'spread':>7} {'difficulty':>10}  flag")
    for t in report["tasks"]:
        print(f"{t['task_id']:<46} {t['success_rate']:>8.1%} {t['spread']:>7.2f} "
              f"{t['difficulty']:>10.2f}  {t['flag'] or ''}")
    print("\nFlags: " + ", ".join(f"{k}={v}" for k, v in report["flag_counts"].items()))


def cmd_export(args: argparse.Namespace) -> None:
    session = db.make_sessionmaker()()
    for run_id in args.run_ids:
        if session.get(Run, run_id) is None:
            raise SystemExit(f"No run {run_id}")
    text = export_jsonl(session, args.run_ids, args.kind, args.only_success)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"Wrote {text.count(chr(10))} {args.kind} lines to {args.out}")


def cmd_rescore(args: argparse.Namespace) -> None:
    session = db.make_sessionmaker()()
    print(f"Replaying run {args.run_id} against the current task versions ...")
    new_id, changed = rescore_run(session, args.run_id)
    print(f"Every stored step replayed identically. New run {new_id}; "
          f"{len(changed)} verdict(s) changed:")
    for c in changed:
        print(f"  episode {c['episode']} {c['task_id']} trial {c['trial_idx']}: "
              f"{c['before']}  ->  {c['after']}")
    print()
    run = session.get(Run, new_id)
    print(format_report(compute_metrics(db.run_records(session, new_id)),
                        f"Run {new_id} ({run.model.name}, re-scored from run {args.run_id})"))


def cmd_compare(args: argparse.Namespace) -> None:
    session = db.make_sessionmaker()()
    runs = [session.get(Run, i) for i in (args.a, args.b)]
    if None in runs:
        raise SystemExit("Unknown run id")
    c = compare_runs(db.run_records(session, args.a), db.run_records(session, args.b))
    if not c["shared_tasks"]:
        raise SystemExit("The two runs share no tasks.")
    a, b = runs
    print(f"A = run {a.id} ({a.model.name})   B = run {b.id} ({b.model.name})")
    print(f"{'task':<46} {'A':>6} {'B':>6}")
    for t in c["per_task"]:
        print(f"{t['task_id']:<46} {t['a']:>6.0%} {t['b']:>6.0%}")
    lo, hi = c["ci95"]
    print(f"\nMean difference A - B over {c['shared_tasks']} shared tasks: "
          f"{c['mean_difference']:+.1%}  (95% bootstrap CI {lo:+.1%} to {hi:+.1%})")
    print(f"A better on {c['a_better']}, B better on {c['b_better']}, ties {c['ties']}. "
          + ("Significant." if c["significant"] else "Not significant: the interval includes 0."))


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn  # imported here so other commands don't need it loaded

    uvicorn.run("opsforge.api.main:app", host=args.host, port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="opsforge")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a benchmark")
    run.add_argument("--agent", choices=["ollama", "oracle", "noop"], default="ollama")
    run.add_argument("--model", default="qwen2.5:7b")
    run.add_argument("--tasks", type=int, default=None, help="number of tasks (spread over families)")
    run.add_argument("--filter", default="*", help="task file pattern, e.g. 'double-charge*'")
    run.add_argument("--trials", type=int, default=1)
    run.add_argument("--concurrency", type=int, default=1)
    run.add_argument("--timeout", type=float, default=900, help="seconds per episode")
    run.add_argument("--seed", type=int, default=0, help="base sampling seed")
    run.add_argument("--temperature", type=float, default=0.7)
    run.add_argument("--num-ctx", type=int, default=8192)
    run.add_argument("--ollama-url", default="http://localhost:11434")
    run.add_argument("--only-approved", action="store_true", help="only human-approved tasks")
    run.add_argument("--variants", default="",
                     help="robustness variants besides base, comma-separated: "
                          "paraphrase,distractor,tool_order")
    run.set_defaults(func=cmd_run)

    report = sub.add_parser("report", help="show metrics of a stored run")
    report.add_argument("run_id", type=int)
    report.set_defaults(func=cmd_report)

    runs = sub.add_parser("runs", help="list stored runs")
    runs.set_defaults(func=cmd_runs)

    analyse = sub.add_parser("analyse", help="task difficulty and discrimination across models")
    analyse.set_defaults(func=cmd_analyse)

    export = sub.add_parser("export", help="export episodes as JSONL training data")
    export.add_argument("run_ids", type=int, nargs="+")
    export.add_argument("--kind", choices=KINDS, default="trajectories")
    export.add_argument("--only-success", action="store_true",
                        help="trajectories with reward 1 only (rejection sampling)")
    export.add_argument("--out", default="episodes.jsonl")
    export.set_defaults(func=cmd_export)

    rescore = sub.add_parser("rescore", help="re-judge a stored run with the current task versions")
    rescore.add_argument("run_id", type=int)
    rescore.set_defaults(func=cmd_rescore)

    compare = sub.add_parser("compare", help="paired comparison of two runs")
    compare.add_argument("a", type=int)
    compare.add_argument("b", type=int)
    compare.set_defaults(func=cmd_compare)

    serve = sub.add_parser("serve", help="start the REST API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
