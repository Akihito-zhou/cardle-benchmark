"""Regression harness for the symbolic intervention engine refactor.

Usage:
    PYTHONPATH=src python tests/regression/test_intervention_regression.py capture
    PYTHONPATH=src python tests/regression/test_intervention_regression.py verify

Captures the CURRENT engine outputs over branch-covering synthetic graph records
into a golden JSON, then verifies the refactored engine reproduces them exactly.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

from cardle.definitions.schemas import CausalGraphRecord
from cardle.interventions import build_intervention_engine

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "intervention_golden.json"


def rec(sample_id: str, primary_factors: List[str], variable_state: Dict[str, object]) -> CausalGraphRecord:
    return CausalGraphRecord(
        sample_id=sample_id,
        split="test",
        scene_name="synthetic",
        variable_state=dict(variable_state),
        nodes=[],
        edges=[],
        suggested_action="stop",
        primary_factors=list(primary_factors),
        contextual_factors=[],
        candidate_interventions=[],
    )


# Branch-covering fixtures.
FIXTURES = [
    rec("R1_ped_crossing", ["pedestrian_crossing_status"], {"pedestrian_crossing_status": "crossing"}),
    rec("R2_ped_presence", ["pedestrian_presence"], {"pedestrian_presence": True}),
    rec("R3_ped_both_elif", ["pedestrian_crossing_status", "pedestrian_presence"], {}),
    rec("R4_obstacle", ["front_obstacle_presence"], {}),
    rec("R5_lane", ["adjacent_lane_blocked"], {}),
    rec("R6_density_high", ["vehicle_density"], {"vehicle_density": "high"}),
    rec("R6b_density_low_nofire", ["vehicle_density"], {"vehicle_density": "low"}),
    rec("R7_light_red", ["traffic_light_state"], {"traffic_light_state": "red"}),
    rec("R7b_light_yellow", ["traffic_light_state"], {"traffic_light_state": "yellow"}),
    rec("R8_sign_stop", ["traffic_sign_state"], {"traffic_sign_state": "stop"}),
    rec("R9_only_no_hazard", ["no_active_hazard"], {}),
    rec("R10_empty_fallback", [], {}),
    rec(
        "R11_many_truncate",
        [
            "pedestrian_crossing_status",
            "front_obstacle_presence",
            "adjacent_lane_blocked",
            "vehicle_density",
            "traffic_light_state",
        ],
        {"vehicle_density": "high", "traffic_light_state": "red"},
    ),
]


def run_engine() -> Dict[str, List[dict]]:
    engine = build_intervention_engine({"type": "symbolic_rule_engine"})
    out: Dict[str, List[dict]] = {}
    for r in FIXTURES:
        specs = engine.generate(sample=None, graph_record=r)  # generate() ignores `sample`
        out[r.sample_id] = [s.to_dict() for s in specs]
    return out


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "verify"
    current = run_engine()
    if mode == "capture":
        GOLDEN.write_text(json.dumps(current, indent=2, sort_keys=True), encoding="utf-8")
        print(f"captured {len(current)} fixtures -> {GOLDEN.name}")
        return 0
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    if golden == current:
        print(f"OK: refactored engine matches golden on all {len(current)} fixtures.")
        return 0
    print("MISMATCH:")
    for k in sorted(set(golden) | set(current)):
        if golden.get(k) != current.get(k):
            print(f"  [{k}]\n    golden : {golden.get(k)}\n    current: {current.get(k)}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
