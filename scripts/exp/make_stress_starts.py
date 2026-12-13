"""Write the stress-test start list of the cutlery task (docs/TODO_eval.md, "Evaluation sets").

    python3 scripts/exp/make_stress_starts.py [--seed 0] [--out exp/stress/cutlery_arrangement.jsonl]

The list is committed and fixed, so every candidate is tested on the same starts. Regenerate it only when
the recording range changes (the stress test must stay outside it): edit CUTLERY_STRESS in
packages/simulator/src/simulator/utils/eval_starts.py first.
"""

import argparse
import importlib.util
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _eval_starts():
    # Loaded by path: the simulator package is installed only in the Isaac Sim environment.
    path = ROOT / "packages" / "simulator" / "src" / "simulator" / "utils" / "eval_starts.py"
    spec = importlib.util.spec_from_file_location("eval_starts", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "exp" / "stress" / "cutlery_arrangement.jsonl"))
    a = p.parse_args()
    es = _eval_starts()
    starts = es.stress_starts(es.CUTLERY_STRESS, seed=a.seed)
    es.write_starts(a.out, starts)
    counts = Counter(s["beyond"] for s in starts)
    print(f"{len(starts)} starts -> {a.out}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
