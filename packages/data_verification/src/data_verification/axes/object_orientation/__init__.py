"""Object Orientation axis (STAR-Gen VB-POSE, orientation): is each object's start yaw spread over the range the spec requires?

Files:
  ontology.ttl        ObjectOrientationAxis, its requirement, object yaws, yaw bins, run placements
  shapes.ttl          SHACL rules on the dataset (every episode has the yaw, spec well-formed)
  rollout_shapes.ttl  SHACL rules on a rollout (every finished run has the yaw)
  coverage.py         episodes per yaw bin (verify) and runs and successes per bin (compare)
"""

from __future__ import annotations

import math
from pathlib import Path

from rdflib import Graph, Literal, URIRef

from ...dataset import OBJECT_YAW_KEY_PREFIX, OBJECT_YAW_NAMES, read_first_frame_vectors
from ...graph import CP, add_object_yaw
from ...rollout_log import RolloutLog
from ...spec_template import number, todo_fields, value_type_errors
from ...verifier import AxisCheck, AxisComparison, Verifier
from .coverage import check_orientation, compare_orientation, required_objects

_NUMBER_FIELDS = [CP.yawMin, CP.yawMax]
_WHOLE_FIELDS = [CP.numBinsYaw, CP.minEpisodesPerCell]


def _owner(spec: Graph, node) -> str | None:
    obj = spec.value(node, CP.hasTaskObject)
    name = spec.value(obj, CP.name) if obj is not None else None
    return str(name) if name is not None else None


class ObjectOrientationVerifier(Verifier):
    name = "object_orientation"
    axis_class = CP.ObjectOrientationAxis
    package = __name__

    def recorded_names(self, graph: Graph, dataset: URIRef) -> list[str]:
        return sorted(str(n) for n in graph.objects(dataset, CP.recordedYawObject))

    def ingest_dataset(self, root: Path, graph: Graph, dataset: URIRef) -> list[str]:
        values = read_first_frame_vectors(root, OBJECT_YAW_KEY_PREFIX, len(OBJECT_YAW_NAMES))
        errors = []
        for obj, episodes in sorted(values.items()):
            graph.add((dataset, CP.recordedYawObject, Literal(obj)))
            for episode_index, (yaw,) in sorted(episodes.items()):
                if not math.isfinite(yaw):
                    errors.append(f"Episode {episode_index}: non-finite yaw for '{obj}'")
                    continue
                add_object_yaw(graph, URIRef(f"{dataset}/episode/{episode_index}"), obj, yaw)
        return errors

    def ingest_rollout(self, log: RolloutLog, graph: Graph, rollout: URIRef) -> list[str]:
        for run in log.runs:
            for obj, yaw in run.object_yaws.items():
                add_object_yaw(graph, URIRef(f"{rollout}/run/{run.index}"), obj, yaw)
        return []

    def spec_errors(self, spec: Graph) -> list[str]:
        if not any(spec.subjects(None, CP.ObjectOrientationAxis)):
            return []
        todo = todo_fields(spec, lambda n: _owner(spec, n))
        if todo:
            return ["Spec still has TODO values: " + ", ".join(todo)]
        errors = value_type_errors(spec, _NUMBER_FIELDS, _WHOLE_FIELDS, lambda n: _owner(spec, n))
        if errors:
            return errors
        for req in spec.subjects(None, CP.OrientationRequirement):
            name = _owner(spec, req) or req
            y0, y1 = (number(spec, req, p) for p in _NUMBER_FIELDS)
            if None not in (y0, y1) and not -180 <= y0 < y1 <= 180:
                errors.append(f"{name}: need -180 <= yawMin < yawMax <= 180, got {y0:g}..{y1:g}")
            for field in _WHOLE_FIELDS:
                value = number(spec, req, field)
                if value is not None and value < 1:
                    errors.append(f"{name}: {field.split('#')[-1]} must be at least 1, got {value:g}")
        if not errors and not any(spec.subjects(None, CP.OrientationRequirement)):
            errors.append("Spec declares no cp:OrientationRequirement; nothing to check")
        return sorted(errors)

    def dataset_errors(self, graph: Graph, dataset: URIRef) -> list[str]:
        recorded = set(self.recorded_names(graph, dataset))
        return [
            f"Dataset has no '{OBJECT_YAW_KEY_PREFIX}{name}' column, which the spec requires "
            "(record with the repository recorder and a task that lists it in recorded_yaw_names)"
            for name in sorted(required_objects(graph, dataset) - recorded)
        ]

    def check(self, graph: Graph, dataset: URIRef) -> AxisCheck:
        return check_orientation(graph, dataset, self.name)

    def compare(self, graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef) -> AxisComparison:
        return compare_orientation(graph, rollout, dataset, comparison, self.name)
