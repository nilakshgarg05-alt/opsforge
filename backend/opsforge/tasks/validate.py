"""
The task-validity gate. A task is valid only if:
  1. the oracle (reference solution) PASSES  -> the task is solvable;
  2. the no-op agent FAILS                   -> the task needs real work;
  3. every mutant FAILS (score >= threshold) -> the checks can't be fooled.
(Human review comes after this, in the platform: Phase 5/6.)

Usage (PowerShell, from backend/):
    .\\.venv\\Scripts\\python -m opsforge.tasks.validate
    .\\.venv\\Scripts\\python -m opsforge.tasks.validate --tasks "double-charge*" -v
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

from opsforge.agents.base import Agent, play_episode
from opsforge.agents.noop import NoopAgent
from opsforge.agents.oracle import OracleAgent, ScriptedAgent
from opsforge.env.core import OpsforgeEnv
from opsforge.env.snapshot import load_world
from opsforge.tasks.loader import load_tasks
from opsforge.tasks.mutate import Mutant, make_mutants
from opsforge.tasks.spec import TaskSpec
from opsforge.tasks.verifier import Verdict, verify


def run_and_verify(spec: TaskSpec, agent: Agent) -> Verdict:
    env = OpsforgeEnv(spec.world_seed, spec.n_customers, spec.max_steps)
    play_episode(env, agent, spec.ticket_id)
    return verify(spec, env.initial_conn, env.conn, env.trajectory, env.termination_reason)


@dataclass
class ValidationReport:
    spec: TaskSpec
    oracle: Verdict
    noop: Verdict
    mutants: list[tuple[Mutant, Verdict]]

    @property
    def survivors(self) -> list[Mutant]:
        return [m for m, v in self.mutants if v.passed]

    @property
    def mutation_score(self) -> float:
        return 1 - len(self.survivors) / len(self.mutants) if self.mutants else 0.0

    def gate_passed(self, min_score: float = 1.0) -> bool:
        return self.oracle.passed and not self.noop.passed and self.mutation_score >= min_score


def validate_task(spec: TaskSpec) -> ValidationReport:
    world = load_world(spec.world_seed, spec.n_customers)
    mutants = make_mutants(spec, world)
    return ValidationReport(
        spec=spec,
        oracle=run_and_verify(spec, OracleAgent(spec)),
        noop=run_and_verify(spec, NoopAgent()),
        mutants=[(m, run_and_verify(spec, ScriptedAgent(m.actions))) for m in mutants],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the task-validity gate.")
    parser.add_argument("--tasks", default="*", help="file-name pattern, e.g. 'double-charge*'")
    parser.add_argument("--min-score", type=float, default=1.0)
    parser.add_argument("-v", "--verbose", action="store_true", help="show how each mutant died")
    args = parser.parse_args()

    specs = load_tasks(pattern=args.tasks)
    if not specs:
        sys.exit("No task files found. Run: python -m opsforge.tasks.generate")

    print(f"{'task':<46} {'oracle':<7} {'noop':<7} {'mutants killed':<15} gate")
    failures = 0
    for spec in specs:
        r = validate_task(spec)
        ok = r.gate_passed(args.min_score)
        failures += not ok
        killed = len(r.mutants) - len(r.survivors)
        print(f"{spec.id:<46} {'PASS' if r.oracle.passed else 'FAIL':<7} "
              f"{'PASS' if r.noop.passed else 'FAIL':<7} "
              f"{f'{killed}/{len(r.mutants)}':<15} {'ok' if ok else 'REJECTED'}")
        if not r.oracle.passed:
            for c in r.oracle.failed_checks():
                print(f"    oracle failed: [{c.group}] {c.name} {c.detail}")
        for m in r.survivors:
            print(f"    SURVIVED: {m.name}")
        if args.verbose:
            for m, v in r.mutants:
                if not v.passed:
                    print(f"    killed: {m.name:<45} -> {v.failure_tag}")

    print(f"\n{len(specs) - failures}/{len(specs)} tasks pass the gate")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
