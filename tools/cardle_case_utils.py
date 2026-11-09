"""Shared helpers for assembling self-contained CARDLE case records.

A CARDLE "case" joins one counterfactual input record (state, masking maps,
intervention, expected answer) with one or more model predictions and the
derived audit verdict, into a single inspectable JSON object.  No nuScenes
pixels are touched: front-camera frames are referenced by sample token only and
resolved against a local nuScenes installation at render time.

Used by ``export_cases.py`` (build the JSONs) and ``render_case.py`` /
``build_examples_gallery.py`` (draw them).  Pure standard library.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

CASE_SCHEMA = "cardle_case_v1"
FRONT_CAMERAS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def index_predictions(path: str | Path) -> Dict[str, Dict[str, Any]]:
    """Map record_id -> prediction row for one model's predictions_*.jsonl."""
    out: Dict[str, Dict[str, Any]] = {}
    for row in read_jsonl(path):
        rid = row.get("record_id")
        if rid is not None:
            out[rid] = row
    return out


# --------------------------------------------------------------------------- #
# De-masking
# --------------------------------------------------------------------------- #
def _invert(mapping: Dict[str, str]) -> Dict[str, str]:
    return {v: k for k, v in mapping.items()}


def build_demasker(masking: Optional[Dict[str, Any]]):
    """Return a ``demask`` dict of helpers for one record's masking block.

    ``masking`` may be ``None`` for an un-masked (semantic) record, in which
    case the identity transforms are returned.
    """
    masking = masking or {}
    var_map = masking.get("variable_map", {})          # semantic -> masked (v7)
    value_maps = masking.get("value_maps", {})         # semantic_var -> {sem_val: masked_val}
    action_map = masking.get("action_map", {})         # semantic_action -> masked_action

    masked2var = _invert(var_map)                      # v7 -> adjacent_lane_blocked
    masked2action = _invert(action_map)                # act_3 -> go
    # per semantic-var inverse value map: masked_val -> sem_val
    masked2val: Dict[str, Dict[str, str]] = {
        sem_var: _invert(vmap) for sem_var, vmap in value_maps.items()
    }

    def var_name(token: str) -> str:
        return masked2var.get(token, token)

    def action_name(token: Any) -> Any:
        return masked2action.get(token, token)

    def value_name(masked_var_token: str, value: Any) -> Any:
        if not isinstance(value, str) or not value.startswith("val_"):
            return value
        sem_var = masked2var.get(masked_var_token)
        if sem_var and sem_var in masked2val:
            return masked2val[sem_var].get(value, value)
        return value

    return {
        "var_name": var_name,
        "action_name": action_name,
        "value_name": value_name,
        "has_masking": bool(var_map),
    }


# --------------------------------------------------------------------------- #
# Case assembly
# --------------------------------------------------------------------------- #
_LIST_STATE_KEYS = {"contextual_factors", "primary_factors"}


def _semantic_state(source_state: Dict[str, Any], dm) -> Dict[str, Any]:
    """Translate a masked source_state into semantic variable -> value."""
    out: Dict[str, Any] = {}
    for key, value in source_state.items():
        if key in _LIST_STATE_KEYS:
            continue
        if key == "ego_action":
            out["ego_action"] = dm["action_name"](value)
            continue
        sem_var = dm["var_name"](key)
        out[sem_var] = dm["value_name"](key, value)
    return out


def _audit(expected: Dict[str, Any], pred: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not pred:
        return {"available": False}
    parse_error = bool(pred.get("parse_error"))
    action_ok = pred.get("pred_cf_action") == expected.get("cf_action")
    effect_ok = pred.get("pred_effect") == expected.get("effect")
    exp_changed = set(expected.get("changed_factors") or [])
    got_changed = set(pred.get("changed_factors") or [])
    factors_ok = exp_changed == got_changed if exp_changed else None
    return {
        "available": True,
        "parse_error": parse_error,
        "action_correct": bool(action_ok),
        "effect_correct": bool(effect_ok),
        "factors_correct": (None if factors_ok is None else bool(factors_ok)),
        "overall_correct": bool(action_ok and effect_ok and not parse_error),
    }


def build_case(
    record: Dict[str, Any],
    predictions: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Assemble one self-contained case dict.

    ``predictions`` maps model_key -> the prediction row for this record_id
    (already looked up by the caller).
    """
    dm = build_demasker(record.get("masking"))
    source_state = record.get("source_state", {}) or {}
    interv = record.get("intervention", {}) or {}
    coupled = interv.get("coupled_updates", {}) or {}

    expected = {
        "cf_action": record.get("expected_cf_action"),
        "semantic_cf_action": dm["action_name"](record.get("expected_cf_action")),
        "effect": record.get("expected_effect"),
        "changed_factors": record.get("expected_changed_factors"),
        "preserved_factors": record.get("expected_preserved_factors"),
        "graph_gate": record.get("expected_graph_gate"),
    }

    model_outputs: Dict[str, Any] = {}
    audit: Dict[str, Any] = {}
    for model_key, prow in predictions.items():
        pred = (prow or {}).get("prediction", {}) or {}
        model_outputs[model_key] = {
            "pred_cf_action": pred.get("pred_cf_action"),
            "semantic_pred_cf_action": dm["action_name"](pred.get("pred_cf_action")),
            "pred_effect": pred.get("pred_effect"),
            "changed_factors": pred.get("changed_factors"),
            "used_graph_gate": pred.get("used_graph_gate"),
            "rationale": pred.get("rationale"),
            "parse_error": bool(pred.get("parse_error")),
        }
        audit[model_key] = _audit(expected, pred)

    case = {
        "schema": CASE_SCHEMA,
        "record_id": record.get("record_id"),
        "sample_id": record.get("sample_id"),
        "scene_name": record.get("scene_name"),
        "condition_id": record.get("condition_id"),
        "is_masked": dm["has_masking"],
        "front_images": {
            "resolve_by_sample_token": (record.get("sample_id") or "").split(":")[-1],
            "cameras": list(FRONT_CAMERAS),
            "note": "Frames are NOT shipped; resolve against a local nuScenes "
                    "installation by sample token.",
        },
        "factual_action": record.get("factual_action"),
        "semantic_factual_action": dm["action_name"](record.get("factual_action")),
        "masked_state": {k: v for k, v in source_state.items()
                         if k not in _LIST_STATE_KEYS},
        "semantic_state": _semantic_state(source_state, dm),
        "roles": {
            "primary_factors": source_state.get("primary_factors", []),
            "contextual_factors": source_state.get("contextual_factors", []),
        },
        "intervention": {
            "variable": interv.get("variable_name"),
            "semantic_variable": dm["var_name"](interv.get("variable_name")),
            "source_value": interv.get("source_value"),
            "target_value": interv.get("target_value"),
            "coupled_updates": coupled,
            "id": interv.get("id"),
        },
        "expected": expected,
        "model_outputs": model_outputs,
        "audit": audit,
    }
    return case


def discover_models(run_dir: str | Path) -> List[str]:
    """List model keys from predictions_<model>.jsonl in a condition run dir."""
    run = Path(run_dir)
    models = []
    for p in sorted(run.glob("predictions_*.jsonl")):
        models.append(p.name[len("predictions_"):-len(".jsonl")])
    return models
