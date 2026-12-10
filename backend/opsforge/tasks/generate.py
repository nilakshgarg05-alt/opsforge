"""
Generate task files from the planted edge cases of one or more worlds.

Usage (PowerShell, from backend/):
    .\\.venv\\Scripts\\python -m opsforge.tasks.generate --seeds 4417
Then validate them:
    .\\.venv\\Scripts\\python -m opsforge.tasks.validate
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from opsforge.env.snapshot import load_world, world_fingerprint
from opsforge.tasks.families import FAMILIES, FamilyContext
from opsforge.tasks.loader import TASKS_DIR, save_task
from opsforge.tasks.spec import TaskSpec
from opsforge.world.generator import generate_world


def tasks_for_seed(seed: int, n_customers: int = 50) -> list[TaskSpec]:
    _, manifest = generate_world(seed, n_customers)
    ctx = FamilyContext(load_world(seed, n_customers), seed, n_customers,
                        world_fingerprint(seed, n_customers))
    return [FAMILIES[case["kind"]](ctx, case) for case in manifest["edge_cases"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Opsforge task files.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[4417])
    parser.add_argument("--customers", type=int, default=50)
    parser.add_argument("--out", type=Path, default=TASKS_DIR)
    args = parser.parse_args()

    specs = [spec for seed in args.seeds for spec in tasks_for_seed(seed, args.customers)]
    for spec in specs:
        save_task(spec, args.out)

    print(f"Wrote {len(specs)} task files to {args.out}")
    for (family, difficulty), n in sorted(Counter((s.family, s.difficulty) for s in specs).items()):
        print(f"  {family:<28} {difficulty:<7} {n}")


if __name__ == "__main__":
    main()
