"""Object Orientation axis: episodes per yaw bin, and which bins the rollout runs started in.

Each requirement splits [yawMin, yawMax] into numBinsYaw bins with the edge rule
of ``grid.py``. A bin is covered when at least minEpisodesPerCell dataset
episodes started with the object's yaw inside it. A rollout run is covered on
this axis when, for every requirement, its object's start yaw falls in a covered
bin. The comparison also counts the successes per bin.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal

from rdflib import RDF, XSD, Graph, Literal, URIRef

from ...graph import CP, decimal_literal, index_literal
from ...grid import cell_edge, dec, lattice_index
from ...verifier import AxisCheck, AxisComparison, Finding, ReportTable, pct, rate

REQUIREMENTS_QUERY = """
SELECT ?req ?name ?y0 ?y1 ?n ?min WHERE {
    ?dataset cp:hasGeneralizationAxis ?axis .
    ?axis cp:hasRequirement ?req .
    ?req a cp:OrientationRequirement ; cp:hasTaskObject ?obj ;
         cp:yawMin ?y0 ; cp:yawMax ?y1 ; cp:numBinsYaw ?n ; cp:minEpisodesPerCell ?min .
    ?obj cp:name ?name .
}
"""

# Start yaws of the finished runs of ?rollout (bound by the caller).
RUN_YAWS_QUERY = """
SELECT ?run ?index ?status ?name ?y WHERE {
    ?rollout cp:hasRun ?run .
    ?run cp:index ?index ; cp:status ?status ; cp:hasObjectYaw ?yaw .
    FILTER (?status IN ("succeeded", "failed"))
    ?yaw cp:name ?name ; cp:yawDeg ?y .
}
"""


@dataclass
class Requirement:
    iri: URIRef
    obj: str
    y0: Decimal
    y1: Decimal
    n: int
    min_episodes: int

    @property
    def valid(self) -> bool:
        return self.y0 < self.y1 and self.n >= 1

    def bin(self, yaw: Decimal) -> int:
        return lattice_index(yaw, self.y0, self.y1, self.n)

    def inside(self, i: int) -> bool:
        return 0 <= i < self.n

    def bounds(self, i: int) -> tuple[float, float]:
        return float(cell_edge(self.y0, self.y1, self.n, i)), float(cell_edge(self.y0, self.y1, self.n, i + 1))

    def label(self, i: int) -> str:
        if i < 0:
            return f"below {float(self.y0):g}"
        if i >= self.n:
            return f"above {float(self.y1):g}"
        lo, hi = self.bounds(i)
        return f"{lo:g} to {hi:g}"

    def cell_iri(self, i: int) -> URIRef:
        return URIRef(f"{self.iri}/cell/{i}")


def requirements(graph: Graph, dataset: URIRef) -> list[Requirement]:
    rows = graph.query(REQUIREMENTS_QUERY, initNs={"cp": CP}, initBindings={"dataset": dataset})
    result = [Requirement(row.req, str(row.name), dec(row.y0), dec(row.y1), int(row.n), int(row["min"])) for row in rows]
    return sorted(result, key=lambda r: r.obj)


def required_objects(graph: Graph, dataset: URIRef) -> set[str]:
    return {r.obj for r in requirements(graph, dataset)}


def episode_yaws(graph: Graph, dataset: URIRef) -> dict[str, dict[int, Decimal]]:
    """object name -> episode index -> start yaw in degrees."""
    yaws: dict[str, dict[int, Decimal]] = {}
    for episode in graph.objects(dataset, CP.hasEpisode):
        index = int(graph.value(episode, CP["index"]))
        for yaw in graph.objects(episode, CP.hasObjectYaw):
            value = graph.value(yaw, CP.yawDeg)
            if value is not None:
                yaws.setdefault(str(graph.value(yaw, CP.name)), {})[index] = dec(value)
    return yaws


def bin_counts(req: Requirement, yaws: dict[int, Decimal]) -> Counter:
    """Bin index -> number of episodes in it."""
    counts: Counter = Counter()
    if not req.valid:
        return counts
    for yaw in yaws.values():
        i = req.bin(yaw)
        if req.inside(i):
            counts[i] += 1
    return counts


# ---- Dataset check -----------------------------------------------------------


@dataclass
class ObjectYawCoverage:
    req: Requirement
    counts: list[int]

    @property
    def bins_covered(self) -> int:
        return sum(n >= self.req.min_episodes for n in self.counts)


@dataclass
class OrientationCheck(AxisCheck):
    coverage: list[ObjectYawCoverage] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = []
        for c in self.coverage:
            r = c.req
            lines.append(
                f"[{r.obj}] yaw={float(r.y0):g}..{float(r.y1):g} deg  covered {c.bins_covered}/{r.n} bins (>= {r.min_episodes} each)"
            )
            for i, n in enumerate(c.counts):
                lines.append(f"  {r.label(i):>14} deg  {n:3d} episodes  {'ok' if n >= r.min_episodes else 'uncovered'}")
            lines.append("")
        return lines

    def tables(self) -> list[ReportTable]:
        tables = []
        for c in self.coverage:
            r = c.req
            rows = [[r.label(i), str(n), "ok" if n >= r.min_episodes else "uncovered"] for i, n in enumerate(c.counts)]
            notes = [f"{c.bins_covered}/{r.n} bins covered, each needs >= {r.min_episodes} episodes"]
            tables.append(ReportTable(f"Object Orientation: start yaw of '{r.obj}'", ["Yaw (deg)", "Episodes", "Status"], rows, notes))
        return tables


def check_orientation(graph: Graph, dataset: URIRef, axis: str) -> OrientationCheck:
    """Episodes per bin; a Violation per bin below the minimum; the bins as derived nodes."""
    result = OrientationCheck(axis)
    yaws = episode_yaws(graph, dataset)
    for req in requirements(graph, dataset):
        if not req.valid:
            continue  # the SHACL requirement shape reports it
        counts = bin_counts(req, yaws.get(req.obj, {}))
        result.coverage.append(ObjectYawCoverage(req, [counts[i] for i in range(req.n)]))
        for i in range(req.n):
            lo, hi = req.bounds(i)
            cell = req.cell_iri(i)
            for p, o in (
                (RDF.type, CP.OrientationCell), (CP.ofRequirement, req.iri), (CP["index"], index_literal(i)),
                (CP.cellI, Literal(i, datatype=XSD.integer)),
                (CP.cellYawMin, decimal_literal(lo)), (CP.cellYawMax, decimal_literal(hi)),
                (CP.episodeCount, index_literal(counts[i])),
            ):
                result.derived.add((cell, p, o))
            if counts[i] < req.min_episodes:
                result.findings.append(
                    Finding(
                        "Violation",
                        f"'{req.obj}' yaw bin {req.label(i)} deg has {counts[i]} episode(s); needs at least {req.min_episodes}",
                        [str(cell)],
                        axis,
                    )
                )
    return result


# ---- Rollout comparison ------------------------------------------------------


@dataclass
class YawRunBin:
    i: int
    inside: bool
    episodes: int
    covered: bool
    runs: int = 0
    successes: int = 0


@dataclass
class ObjectYawComparison:
    req: Requirement
    bins: dict[int, YawRunBin] = field(default_factory=dict)
    """Lattice bins that runs started in."""

    @property
    def runs(self) -> int:
        return sum(b.runs for b in self.bins.values())

    @property
    def runs_covered(self) -> int:
        return sum(b.runs for b in self.bins.values() if b.covered)

    @property
    def successes_covered(self) -> int:
        return sum(b.successes for b in self.bins.values() if b.covered)

    @property
    def successes_not_covered(self) -> int:
        return sum(b.successes for b in self.bins.values() if not b.covered)


@dataclass
class OrientationComparison(AxisComparison):
    objects: list[ObjectYawComparison] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = []
        for c in self.objects:
            r = c.req
            lines.append(f"[{r.obj}] yaw={float(r.y0):g}..{float(r.y1):g} deg, {r.n} bins, >= {r.min_episodes} episodes each")
            for b in sorted(c.bins.values(), key=lambda b: b.i):
                where = f"{r.label(b.i)} deg"
                lines.append(f"  {where:>18}  {b.episodes:3d} episodes  success {rate(b.successes, b.runs)}")
            not_covered = c.runs - c.runs_covered
            lines.append(
                f"  covered: {c.runs_covered}/{c.runs} runs ({pct(c.runs_covered, c.runs)})\n"
                f"  success: {rate(c.successes_covered, c.runs_covered)} covered vs {rate(c.successes_not_covered, not_covered)} not covered"
            )
            lines.append("")
        return lines

    def tables(self) -> list[ReportTable]:
        tables = []
        for c in self.objects:
            r = c.req
            rows = [
                [
                    r.label(b.i),
                    str(b.episodes),
                    "ok" if b.covered else "uncovered",
                    rate(b.successes, b.runs),
                    pct(b.successes, b.runs),
                ]
                for b in sorted(c.bins.values(), key=lambda b: b.i)
            ]
            notes = [
                f"success {rate(c.successes_covered, c.runs_covered)} in covered bins vs "
                f"{rate(c.successes_not_covered, c.runs - c.runs_covered)} in uncovered bins"
            ]
            columns = ["Yaw (deg)", "Episodes", "Status", "Success", "Rate"]
            tables.append(ReportTable(f"Object Orientation: rollout runs by start yaw of '{r.obj}'", columns, rows, notes))
        return tables

    def hint_lines(self) -> list[str]:
        lines = []
        for c in self.objects:
            r = c.req
            for b in sorted(c.bins.values(), key=lambda b: (-(b.runs - b.successes), b.i)):
                if b.covered:
                    continue
                if b.inside:
                    lines.append(
                        f"  {r.obj}: record more episodes with a start yaw of {r.label(b.i)} deg "
                        f"(has {b.episodes}, needs {r.min_episodes}; {b.runs} run(s), {b.runs - b.successes} failed)"
                    )
                else:
                    lines.append(
                        f"  {r.obj}: {b.runs} run(s) started at a yaw {r.label(b.i)} deg; widen the range in the spec "
                        "and in the task's randomization"
                    )
        return (["Orientation: where to record more episodes:", *lines, ""]) if lines else []


def compare_orientation(graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef, axis: str) -> OrientationComparison:
    result = OrientationComparison(axis, {})
    reqs = [r for r in requirements(graph, dataset) if r.valid]
    if not reqs:
        result.errors.append("The spec has no valid orientation requirement; nothing to compare")
        return result
    yaws = episode_yaws(graph, dataset)
    runs: dict[str, dict[int, Decimal]] = {}
    outcome: dict[int, bool] = {}
    nodes: dict[int, URIRef] = {}
    for row in graph.query(RUN_YAWS_QUERY, initNs={"cp": CP}, initBindings={"rollout": rollout}):
        index = int(row["index"])
        outcome[index], nodes[index] = str(row.status) == "succeeded", row.run
        runs.setdefault(str(row.name), {})[index] = dec(row.y)
    result.run_covered = {index: True for index in outcome}
    for req in reqs:
        counts = bin_counts(req, yaws.get(req.obj, {}))
        comparison_obj = ObjectYawComparison(req)
        for index, yaw in sorted(runs.get(req.obj, {}).items()):
            i = req.bin(yaw)
            inside = req.inside(i)
            episodes = counts[i] if inside else 0
            b = comparison_obj.bins.setdefault(i, YawRunBin(i, inside, episodes, inside and episodes >= req.min_episodes))
            b.runs += 1
            b.successes += outcome[index]
            if not b.covered:
                result.run_covered[index] = False
            placement = URIRef(f"{comparison}/orientation/{nodes[index].rsplit('/', 1)[-1]}/{req.obj}")
            result.derived.add((comparison, CP.hasPlacement, placement))
            for p, o in (
                (RDF.type, CP.OrientationPlacement), (CP.ofRun, nodes[index]), (CP.ofRequirement, req.iri),
                (CP.cellI, Literal(i, datatype=XSD.integer)), (CP.covered, Literal(b.covered)),
            ):
                result.derived.add((placement, p, o))
            if inside:
                result.derived.add((placement, CP.inOrientationCell, req.cell_iri(i)))
        result.objects.append(comparison_obj)
        not_covered = [b for b in comparison_obj.bins.values() if not b.covered]
        if not_covered:
            n = sum(b.runs for b in not_covered)
            result.findings.append(
                Finding(
                    "Warning",
                    f"'{req.obj}': {n} run(s) started at a yaw the dataset does not cover "
                    f"({n - sum(b.successes for b in not_covered)} failed)",
                    [f"{req.obj}/yaw/{req.label(b.i)}" for b in not_covered],
                    axis,
                )
            )
    return result
