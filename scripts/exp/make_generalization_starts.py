"""Write the generalization-test start list of the cutlery task.

    python3 scripts/exp/make_generalization_starts.py [--seed 0] [--out exp/generalization/cutlery_arrangement.jsonl]

The groups are CUTLERY_GENERALIZATION in packages/simulator/src/simulator/utils/eval_starts.py: each start
moves one condition (an object's position near or far beyond its recording range, the lighting, or the
knife/fork layout) beyond the recording range. The list is committed and fixed, so every policy is tested
on the same starts: run it with scripts/exp/eval.sh --gen. Never record data in these ranges.
"""

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_stress_starts import ROOT, _eval_starts  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "exp" / "generalization" / "cutlery_arrangement.jsonl"))
    a = p.parse_args()
    es = _eval_starts()
    cfg = es.CUTLERY_STRESS
    starts = es.generalization_starts(cfg, seed=a.seed)
    es.write_starts(a.out, starts)
    print(f"{len(starts)} starts -> {a.out}")
    for name, n in Counter(s["beyond"] for s in starts).items():
        group = [s for s in starts if s["beyond"] == name]
        xs = {o: [s["object_position"][o] for s in group] for o in ("knife", "fork")}
        reach = max(math.dist(xy, cfg.robot_base_xy) for v in xs.values() for xy in v)
        rng = ", ".join(f"{o} x {min(p[0] for p in v):.3f}-{max(p[0] for p in v):.3f} "
                        f"y {min(p[1] for p in v):.3f}-{max(p[1] for p in v):.3f}" for o, v in xs.items())
        print(f"  {name}: {n}  ({rng}; farthest {reach:.3f} m)")


if __name__ == "__main__":
    main()
