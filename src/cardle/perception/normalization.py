"""Deterministic cleanup for VLM visual-variable prefills."""

from __future__ import annotations

from typing import Dict, List

from .schema import FRONT_TRIPLET

NORMALIZATION_VERSION = "visual_prefill_graph_boundary_v1"


def normalize_prefill(
    prefill: Dict[str, object],
    sample: Dict[str, object] | None = None,
) -> tuple[Dict[str, object], List[str]]:
    """Apply deterministic schema and causal-consistency cleanup to VLM output."""

    warnings: List[str] = []
    if not prefill:
        return {}, ["empty_prefill"]

    normalized = dict(prefill)
    variables = dict(normalized.get("gold_variables_prefill", {}))
    normalized["gold_variables_prefill"] = variables
    variables.setdefault("pedestrian_presence", False)
    variables.setdefault("pedestrian_crossing_status", "none")
    variables.setdefault("traffic_light_state", "none")
    variables.setdefault("traffic_sign_state", "none")
    variables.setdefault("front_obstacle_presence", False)
    variables.setdefault("adjacent_lane_blocked", False)
    variables.setdefault("vehicle_density", "low")
    variables.setdefault("two_wheeler_presence", False)

    _apply_structured_prior_calibration(
        variables=variables,
        normalized=normalized,
        sample=sample,
        warnings=warnings,
    )
    _apply_evidence_consistency(
        variables=variables,
        normalized=normalized,
        warnings=warnings,
    )
    _flag_obstacle_model_limit_candidates(
        variables=variables,
        normalized=normalized,
        sample=sample,
        warnings=warnings,
    )

    traffic_light_state = str(variables.get("traffic_light_state", "unknown"))
    traffic_sign_state = str(variables.get("traffic_sign_state", "none"))
    vehicle_density = str(variables.get("vehicle_density", "low"))

    suggested_action = str(normalized.get("suggested_gold_action", "go"))
    if suggested_action not in {"go", "stop", "yield"}:
        suggested_action = "go"
        warnings.append("invalid_action_defaulted_to_go")

    scene_type = str(normalized.get("scene_type", "normal_driving"))
    if scene_type not in {
        "normal_driving",
        "traffic_light_interaction",
        "traffic_sign_interaction",
        "pedestrian_interaction",
        "frontal_obstacle_interaction",
        "adjacent_lane_interaction",
        "mixed_interaction",
    }:
        scene_type = "normal_driving"
        warnings.append("invalid_scene_type_defaulted_to_normal_driving")

    primary: List[str] = list(_as_list(normalized.get("primary_factors_prefill", [])))
    contextual: List[str] = list(_as_list(normalized.get("contextual_factors_prefill", [])))

    if _side_construction_is_nonblocking_context(
        variables=variables,
        normalized=normalized,
        suggested_action=suggested_action,
    ):
        variables["front_obstacle_presence"] = False
        variables["adjacent_lane_blocked"] = False
        scene_type = "normal_driving"
        suggested_action = "go"
        primary = ["no_active_hazard"]
        contextual = _ensure_primary_factor(contextual, "traffic_sign_state")
        warnings.append("rule_applied_nonblocking_side_construction_context_only")

    if traffic_light_state in {"red", "yellow"} and _traffic_light_is_causal(
        variables=variables,
        normalized=normalized,
        scene_type=scene_type,
        primary=primary,
    ):
        normalized["scene_type"] = "traffic_light_interaction"
        normalized["suggested_gold_action"] = "stop"
        primary = ["traffic_light_state"]
        warnings.append("rule_applied_signal_requires_stop")
    else:
        normalized["scene_type"] = scene_type
        normalized["suggested_gold_action"] = suggested_action
        if traffic_sign_state == "stop" and (
            scene_type == "traffic_sign_interaction"
            or "traffic_sign_state" in primary
        ):
            normalized["scene_type"] = "traffic_sign_interaction"
            normalized["suggested_gold_action"] = "stop"
            primary = _ensure_primary_factor(primary, "traffic_sign_state")
            warnings.append("rule_applied_primary_stop_sign_requires_stop")
        elif not primary:
            primary.append("no_active_hazard" if suggested_action == "go" else _fallback_primary_factor(variables))
            warnings.append("rule_applied_missing_primary_factor_fallback")

    if variables.get("pedestrian_presence") and "pedestrian_presence" not in primary:
        contextual.append("pedestrian_presence")
    if variables.get("two_wheeler_presence") and "two_wheeler_presence" not in primary:
        contextual.append("two_wheeler_presence")
    if traffic_sign_state not in {"none", ""} and "traffic_sign_state" not in primary:
        contextual.append("traffic_sign_state")
    if vehicle_density in {"medium", "high"} and "vehicle_density" not in primary:
        contextual.append("vehicle_density")
    contextual.append("scene_location")

    normalized["primary_factors_prefill"] = _dedupe(primary)
    normalized["contextual_factors_prefill"] = _dedupe(contextual)
    normalized["ego_path_constraint_level"] = _normalize_ego_path_constraint_level(
        normalized.get("ego_path_constraint_level"),
        variables,
        warnings,
    )
    normalized["intervention_candidates_prefill"] = _build_consistent_interventions(
        normalized["primary_factors_prefill"],
        variables,
        str(normalized["suggested_gold_action"]),
    )
    normalized["evidence"] = _normalize_evidence(normalized.get("evidence", {}))
    normalized["confidence"] = _normalize_confidence(normalized.get("confidence", {}))
    normalized["contextual_events_prefill"] = _normalize_contextual_events(
        normalized.get("contextual_events_prefill", {})
    )
    normalized["uncertainty_notes"] = _as_list(normalized.get("uncertainty_notes", []))
    return normalized, warnings


def _normalize_ego_path_constraint_level(
    value: object,
    variables: Dict[str, object],
    warnings: List[str],
) -> str:
    """Normalize the action-boundary field without copying direct action."""

    raw = str(value or "").strip().lower()
    allowed = {"clear", "caution", "blocked", "mandatory_stop"}
    if raw not in allowed:
        raw = ""

    inferred = _infer_ego_path_constraint_level_from_variables(variables)
    if not raw:
        warnings.append("ego_path_constraint_level_inferred_from_variables")
        return inferred

    if inferred == "mandatory_stop" and raw != "mandatory_stop":
        warnings.append("ego_path_constraint_level_overridden_by_mandatory_variable")
        return inferred
    if raw == "clear" and inferred != "clear":
        warnings.append("ego_path_constraint_level_overridden_by_causal_variable")
        return inferred
    return raw


def _infer_ego_path_constraint_level_from_variables(variables: Dict[str, object]) -> str:
    traffic_light_state = str(variables.get("traffic_light_state", "none"))
    traffic_sign_state = str(variables.get("traffic_sign_state", "none"))
    crossing_status = str(variables.get("pedestrian_crossing_status", "none"))
    if traffic_light_state in {"red", "yellow"}:
        return "mandatory_stop"
    if traffic_sign_state == "stop":
        return "mandatory_stop"
    if crossing_status in {"waiting", "crossing", "unclear"}:
        return "caution"
    if bool(variables.get("front_obstacle_presence", False)):
        return "caution"
    if bool(variables.get("adjacent_lane_blocked", False)):
        return "caution"
    if traffic_sign_state in {"slow", "construction"}:
        return "caution"
    if str(variables.get("vehicle_density", "low")) == "high":
        return "caution"
    return "clear"


def _apply_structured_prior_calibration(
    variables: Dict[str, object],
    normalized: Dict[str, object],
    sample: Dict[str, object] | None,
    warnings: List[str],
) -> None:
    """Use structured object priors for contextual variables, not signals."""

    if not sample:
        return

    object_summary = dict(sample.get("object_summary", {}) or {})
    derived_features = dict(sample.get("derived_features", {}) or {})
    notes = _as_list(normalized.get("uncertainty_notes", []))
    evidence = _normalize_evidence(normalized.get("evidence", {}))

    if (
        str(variables.get("vehicle_density", "low")) in {"medium", "high"}
        and _has_no_vehicle_prior(
            object_summary=object_summary,
            derived_features=derived_features,
        )
    ):
        if _evidence_explicitly_reports_no_vehicles(evidence):
            warnings.append("vehicle_density_contradicts_no_vehicle_evidence")
            notes.append(
                "The VLM marked vehicle_density as medium/high, but both structured priors and evidence text indicate no visible vehicles. Kept the VLM value and flagged the row for review."
            )
        else:
            warnings.append("vehicle_density_no_vehicle_prior_review_needed")
            notes.append(
                "The VLM marked vehicle_density as medium/high while structured priors indicate no vehicles. Kept the VLM value because the image evidence may contain vehicles missed by the prior; prioritize this row for review."
            )
    elif (
        str(variables.get("vehicle_density", "low")) == "low"
        and _has_medium_density_prior(
            object_summary=object_summary,
            derived_features=derived_features,
            traffic_light_state=str(variables.get("traffic_light_state", "unknown")),
        )
    ):
        warnings.append("structured_prior_suggests_medium_vehicle_density")
        notes.append(
            "Structured object prior suggests possible medium vehicle density, but the VLM kept vehicle_density=low. Kept the visual judgement because human gold treats lateral/parked/background vehicles as non-dense context unless they affect the ego driving environment."
        )

    if (
        str(variables.get("vehicle_density", "low")) == "high"
        and not _has_high_density_prior(
            object_summary=object_summary,
            derived_features=derived_features,
            traffic_light_state=str(variables.get("traffic_light_state", "unknown")),
        )
    ):
        warnings.append("vehicle_density_high_not_supported_by_structured_prior")
        notes.append(
            "The VLM marked vehicle_density as high, but structured traffic cues do not strongly support high density. Kept the VLM value because visual evidence may be more informative; prioritize this row for review."
        )

    if (
        str(variables.get("vehicle_density", "low")) == "medium"
        and not bool(variables.get("front_obstacle_presence", False))
        and not _has_medium_density_prior(
            object_summary=object_summary,
            derived_features=derived_features,
            traffic_light_state=str(variables.get("traffic_light_state", "unknown")),
        )
        and _evidence_indicates_low_ego_density(evidence)
    ):
        variables["vehicle_density"] = "low"
        warnings.append("evidence_consistency_lowered_vehicle_density_to_low")
        notes.append(
            "Evidence describes an open ego corridor with vehicles only as lateral/curbside/contextual, and structured cues do not support medium ego-relevant traffic density."
        )

    if (
        not bool(variables.get("pedestrian_presence", False))
        and _has_visible_pedestrian_prior(
            object_summary=object_summary,
            derived_features=derived_features,
        )
    ):
        variables["pedestrian_presence"] = True
        variables.setdefault("pedestrian_crossing_status", "none")
        warnings.append("structured_prior_raised_pedestrian_presence")
        notes.append(
            "Structured object prior indicates pedestrians are likely visible in the front-triplet context."
        )

    normalized["uncertainty_notes"] = notes


def _apply_evidence_consistency(
    variables: Dict[str, object],
    normalized: Dict[str, object],
    warnings: List[str],
) -> None:
    """Repair narrow cases where evidence text and variables contradict."""

    evidence = _normalize_evidence(normalized.get("evidence", {}))
    current_signal = str(variables.get("traffic_light_state", "none"))
    if current_signal in {"red", "yellow", "green"} and _evidence_negates_ego_control(
        normalized,
        domain="signal",
    ):
        normalized["primary_factors_prefill"] = [
            item
            for item in _as_list(normalized.get("primary_factors_prefill", []))
            if item != "traffic_light_state"
        ]
        warnings.append("evidence_consistency_flagged_non_ego_traffic_light")
        notes = _as_list(normalized.get("uncertainty_notes", []))
        notes.append(
            "Evidence or uncertainty text says the visible signal may not control the ego path, so it was kept as a visible state but removed as a causal primary factor."
        )
        normalized["uncertainty_notes"] = notes

    if current_signal in {"none", "unknown", "unclear", ""}:
        evidence_signal = _traffic_light_state_from_evidence(evidence)
        if evidence_signal:
            variables["traffic_light_state"] = evidence_signal
            warnings.append(f"evidence_consistency_set_traffic_light_{evidence_signal}")
            notes = _as_list(normalized.get("uncertainty_notes", []))
            notes.append(
                "Evidence text explicitly describes a visible controlling traffic light, so the structured variable was aligned with that evidence."
            )
            normalized["uncertainty_notes"] = notes
        elif current_signal in {"unknown", "unclear"} and not _mentions_traffic_signal(evidence):
            variables["traffic_light_state"] = "none"
            warnings.append("evidence_consistency_set_traffic_light_none")
            notes = _as_list(normalized.get("uncertainty_notes", []))
            notes.append(
                "The model marked the signal state as unclear, but evidence did not mention a visible or likely ego-controlling traffic light; aligned the variable to none."
            )
            normalized["uncertainty_notes"] = notes

    current_sign = str(variables.get("traffic_sign_state", "none"))
    if current_sign == "stop" and _evidence_negates_ego_control(
        normalized,
        domain="sign",
    ):
        normalized["primary_factors_prefill"] = [
            item
            for item in _as_list(normalized.get("primary_factors_prefill", []))
            if item != "traffic_sign_state"
        ]
        warnings.append("evidence_consistency_flagged_non_ego_stop_sign")
        notes = _as_list(normalized.get("uncertainty_notes", []))
        notes.append(
            "Evidence or uncertainty text says the visible STOP sign may not control ego, so it was kept as visible sign state but removed as a causal primary factor."
        )
        normalized["uncertainty_notes"] = notes
        current_sign = str(variables.get("traffic_sign_state", "none"))

    if current_sign in {"none", "unknown", "unclear", ""}:
        evidence_sign = _traffic_sign_state_from_evidence(evidence)
        if evidence_sign:
            variables["traffic_sign_state"] = evidence_sign
            warnings.append(f"evidence_consistency_set_traffic_sign_{evidence_sign}")
            notes = _as_list(normalized.get("uncertainty_notes", []))
            notes.append(
                "Evidence text explicitly describes a visible ego-relevant traffic sign, so the structured variable was aligned with that evidence."
            )
            normalized["uncertainty_notes"] = notes
        elif current_sign in {"unknown", "unclear"} and not _mentions_traffic_sign(evidence):
            variables["traffic_sign_state"] = "none"
            warnings.append("evidence_consistency_set_traffic_sign_none")
            notes = _as_list(normalized.get("uncertainty_notes", []))
            notes.append(
                "The model marked the traffic sign state as unclear, but evidence did not mention a visible or likely ego-relevant traffic sign; aligned the variable to none."
            )
            normalized["uncertainty_notes"] = notes

    if bool(variables.get("two_wheeler_presence", False)) and (
        _text_negates_two_wheeler_visibility(normalized)
        or not _text_affirms_two_wheeler_visibility(normalized)
    ):
        variables["two_wheeler_presence"] = False
        warnings.append("evidence_consistency_cleared_uncertain_two_wheeler")
        notes = _as_list(normalized.get("uncertainty_notes", []))
        notes.append(
            "Evidence does not clearly identify a bicycle, motorcycle, scooter, cyclist, rider, or two-wheeler, so two_wheeler_presence was normalized to false."
        )
        normalized["uncertainty_notes"] = notes


def _ensure_primary_factor(primary: List[str], factor: str) -> List[str]:
    cleaned = [item for item in primary if item != "no_active_hazard"]
    if factor not in cleaned:
        cleaned.insert(0, factor)
    return cleaned


def _fallback_primary_factor(variables: Dict[str, object]) -> str:
    if str(variables.get("traffic_sign_state", "none")) == "stop":
        return "traffic_sign_state"
    if str(variables.get("traffic_light_state", "none")) in {"red", "yellow"}:
        return "traffic_light_state"
    if str(variables.get("pedestrian_crossing_status", "none")) in {"waiting", "crossing"}:
        return "pedestrian_crossing_status"
    if bool(variables.get("front_obstacle_presence", False)):
        return "front_obstacle_presence"
    if bool(variables.get("adjacent_lane_blocked", False)):
        return "adjacent_lane_blocked"
    return "vehicle_density"


def _traffic_light_is_causal(
    variables: Dict[str, object],
    normalized: Dict[str, object],
    scene_type: str,
    primary: List[str],
) -> bool:
    """Return whether a red/yellow signal should force a stop label."""

    if str(variables.get("traffic_light_state", "none")) not in {"red", "yellow"}:
        return False
    return not _evidence_negates_ego_control(normalized, domain="signal")


def _side_construction_is_nonblocking_context(
    variables: Dict[str, object],
    normalized: Dict[str, object],
    suggested_action: str,
) -> bool:
    """Return whether construction is visible but should not cause yield/stop."""

    if suggested_action == "go":
        return False
    if str(variables.get("traffic_sign_state", "none")) != "construction":
        return False

    evidence = _normalize_evidence(normalized.get("evidence", {}))
    text = " | ".join(
        str(item).lower()
        for items in evidence.values()
        for item in items
    )
    if not text:
        return False

    clear_or_lateral_terms = (
        "ego corridor clear",
        "ego lane clear",
        "ego path clear",
        "ego corridor appears passable",
        "ego corridor appears clear",
        "ego corridor itself is not fully blocked",
        "ego corridor itself is not blocked",
        "road ahead is open",
        "open forward lane",
        "open forward roadway",
        "open roadway",
        "construction truck is parked along the left edge",
        "truck is parked along the left edge",
        "worker on the right shoulder",
        "barrier constrains the right side",
        "barriers line both sides",
        "do not block the forward path",
        "does not block the forward path",
        "not blocking the ego corridor",
        "not blocking the forward path",
    )
    if not any(term in text for term in clear_or_lateral_terms):
        return False

    direct_blocking_terms = (
        "directly ahead in the ego lane",
        "directly ahead in ego lane",
        "directly ahead in the ego corridor",
        "directly ahead in ego corridor",
        "occupy the forward lane",
        "occupies the forward lane",
        "occupy the ego lane",
        "occupies the ego lane",
        "occupy the ego corridor",
        "occupies the ego corridor",
        "work truck ahead in the ego corridor",
        "sedan directly ahead in the ego lane",
        "blocked path",
        "ego corridor blocked",
        "ego path blocked",
        "lane directly ahead",
    )
    return not any(term in text for term in direct_blocking_terms)


def _flag_obstacle_model_limit_candidates(
    variables: Dict[str, object],
    normalized: Dict[str, object],
    sample: Dict[str, object] | None,
    warnings: List[str],
) -> None:
    """Flag unresolved ego-corridor obstacle conflicts without changing labels."""

    if not sample or bool(variables.get("front_obstacle_presence", False)):
        return
    if _has_other_active_hazard(variables):
        return

    derived_features = dict(sample.get("derived_features", {}) or {})
    corridor_vehicle_count = _to_int(
        derived_features.get("ego_corridor_vehicle_count_30m"),
        default=0,
    )
    closest_corridor_distance = _to_float(
        derived_features.get("closest_corridor_vehicle_distance_m"),
        default=999.0,
    )
    evidence = _normalize_evidence(normalized.get("evidence", {}))

    corridor_conflict = (
        corridor_vehicle_count >= 1
        and closest_corridor_distance <= 15.0
    )
    if not corridor_conflict or not _mentions_obstacle_like_object(evidence):
        return

    if _evidence_explicitly_clears_corridor(evidence):
        warnings.append("front_obstacle_structured_conflict_visually_cleared")
        return

    warnings.append("front_obstacle_model_limit_candidate")
    notes = _as_list(normalized.get("uncertainty_notes", []))
    notes.append(
        "Structured ego-corridor cues indicate a nearby possible blocker, but the VLM did not mark front_obstacle_presence; treat this as an unresolved perception/judgement bottleneck rather than an automatic label override."
    )
    normalized["uncertainty_notes"] = notes


def _has_other_active_hazard(variables: Dict[str, object]) -> bool:
    traffic_light_state = str(variables.get("traffic_light_state", "none"))
    pedestrian_status = str(variables.get("pedestrian_crossing_status", "none"))
    adjacent_lane_blocked = bool(variables.get("adjacent_lane_blocked", False))
    vehicle_density = str(variables.get("vehicle_density", "low"))
    return (
        traffic_light_state in {"red", "yellow"}
        or str(variables.get("traffic_sign_state", "none")) == "stop"
        or pedestrian_status == "crossing"
        or adjacent_lane_blocked
        or vehicle_density == "high"
    )


def _traffic_light_state_from_evidence(evidence: Dict[str, List[str]]) -> str | None:
    """Extract explicit traffic-light color mentions from model evidence."""

    color_terms = (
        ("red", "red"),
        ("yellow", "yellow"),
        ("amber", "yellow"),
        ("green", "green"),
    )
    for items in evidence.values():
        for item in items:
            text = str(item).lower()
            if not _mentions_traffic_signal_text(text):
                continue
            if _text_negates_ego_control(text, domain="signal") or not _text_affirms_ego_control(text):
                continue
            for token, state in color_terms:
                if token in text:
                    return state
    return None


def _traffic_sign_state_from_evidence(evidence: Dict[str, List[str]]) -> str | None:
    """Extract explicit traffic-sign mentions from model evidence."""

    for items in evidence.values():
        for item in items:
            text = str(item).lower()
            if not _mentions_traffic_sign_text(text):
                continue
            if _text_reports_no_traffic_sign(text):
                continue
            if "stop sign" in text or "stop traffic sign" in text or "stop marking" in text:
                if _text_negates_ego_control(text, domain="sign"):
                    return "other"
                return "stop"
            if "slow sign" in text or "slow traffic sign" in text:
                return "slow"
            if "construction sign" in text or "road work sign" in text or "work zone sign" in text:
                return "construction"
            if _text_mentions_explicit_non_stop_sign(text):
                return "other"
    return None


def _mentions_traffic_signal(evidence: Dict[str, List[str]]) -> bool:
    return any(
        _mentions_traffic_signal_text(str(item).lower())
        for items in evidence.values()
        for item in items
    )


def _mentions_traffic_signal_text(text: str) -> bool:
    signal_terms = ("traffic light", "traffic signal", "signal light", "signal head")
    return any(term in text for term in signal_terms)


def _mentions_traffic_sign(evidence: Dict[str, List[str]]) -> bool:
    return any(
        _mentions_traffic_sign_text(str(item).lower())
        for items in evidence.values()
        for item in items
    )


def _mentions_traffic_sign_text(text: str) -> bool:
    sign_terms = (
        "traffic sign",
        "stop sign",
        "slow sign",
        "construction sign",
        "road work sign",
        "work zone sign",
        "parking sign",
        "pedestrian sign",
        "pedestrian-crossing sign",
        "pedestrian crossing sign",
    )
    return any(term in text for term in sign_terms)


def _text_mentions_explicit_non_stop_sign(text: str) -> bool:
    sign_terms = (
        "pedestrian sign",
        "pedestrian-crossing sign",
        "pedestrian crossing sign",
        "parking sign",
        "speed limit sign",
        "yield sign",
        "one-way sign",
        "one way sign",
    )
    generic_non_traffic_terms = (
        "gate signage",
        "site signage",
        "building signage",
        "construction-area signage",
        "work-area signage",
        "advertising signage",
        "storefront signage",
    )
    return any(term in text for term in sign_terms) and not any(
        term in text for term in generic_non_traffic_terms
    )


def _text_reports_no_traffic_sign(text: str) -> bool:
    no_sign_terms = (
        "no traffic sign",
        "no clear traffic sign",
        "no visible traffic sign",
        "no ego-controlling traffic sign",
        "no ego controlling traffic sign",
        "no stop sign",
        "no clear stop sign",
        "no visible stop sign",
        "no ego-controlling stop sign",
        "no ego controlling stop sign",
        "no traffic light or stop sign",
        "no clear traffic light or stop sign",
        "no visible traffic light or stop sign",
        "no ego-controlling traffic light or stop sign",
        "no ego controlling traffic light or stop sign",
        "no clear ego-controlling traffic light or stop sign",
        "no clear ego controlling traffic light or stop sign",
    )
    return any(term in text for term in no_sign_terms)


def _evidence_negates_ego_control(normalized: Dict[str, object], domain: str) -> bool:
    evidence = _normalize_evidence(normalized.get("evidence", {}))
    for items in evidence.values():
        for item in items:
            text = str(item).lower()
            if domain == "signal" and not _mentions_traffic_signal_text(text):
                continue
            if domain == "sign" and not _mentions_traffic_sign_text(text):
                continue
            if _text_negates_ego_control(text, domain=domain):
                return True

    for item in _as_list(normalized.get("uncertainty_notes", [])):
        text = str(item).lower()
        if domain == "signal" and _mentions_traffic_signal_text(text):
            if _text_negates_ego_control(text, domain=domain):
                return True
        elif domain == "sign" and _mentions_traffic_sign_text(text):
            if _text_negates_ego_control(text, domain=domain):
                return True
    return False


def _text_affirms_ego_control(text: str) -> bool:
    control_terms = (
        "ego-controlling",
        "ego controlling",
        "controls the ego",
        "controls ego",
        "controls the current ego",
        "controls current ego",
        "controls ego direction",
        "controls the ego direction",
        "governs ego",
        "governs the ego",
        "applies to ego",
        "applies to the ego",
        "applies to ego path",
        "applies to the ego path",
        "requires ego",
        "requires the ego",
        "ego must stop",
        "ego is required to stop",
        "must stop for the",
        "must stop at the",
        "requires a stop",
        "requires stop",
    )
    return any(term in text for term in control_terms)


def _text_negates_ego_control(text: str, domain: str) -> bool:
    generic_terms = (
        "not ego-controlling",
        "not ego controlling",
        "no ego-controlling",
        "no ego controlling",
        "no clear ego-controlling",
        "no clear ego controlling",
        "not ego-relevant",
        "not ego relevant",
        "no ego-relevant",
        "no ego relevant",
        "non-controlling",
        "non controlling",
        "not clearly controlling",
        "not clearly ego-controlling",
        "not clearly ego controlling",
        "does not appear to control",
        "doesn't appear to control",
        "do not appear to control",
        "don't appear to control",
        "does not require ego",
        "doesn't require ego",
        "does not require the ego",
        "doesn't require the ego",
        "does not require a stop",
        "doesn't require a stop",
        "does not require stop",
        "doesn't require stop",
        "does not control ego",
        "doesn't control ego",
        "does not control the ego",
        "doesn't control the ego",
        "does not govern ego",
        "does not govern the ego",
        "not controlling the ego",
        "not controlling ego",
        "not governing the ego",
        "not governing ego",
        "controls another direction",
        "controls a different direction",
        "governs another direction",
        "governs a different direction",
        "another direction",
    )
    if any(term in text for term in generic_terms):
        return True
    if domain == "sign":
        sign_terms = (
            "pedestrian sign",
            "pedestrians use crossing",
            "roadside sign",
            "background sign",
            "sign is visible but",
            "street sign",
            "parking sign",
            "parking-lot sign",
            "parking lot sign",
            "side-road sign",
            "side road sign",
            "side-access sign",
            "side access sign",
            "sign appears to belong to a side",
            "sign appears to belong to the side",
            "sign appears to belong to parking",
            "sign appears to belong to a parking",
            "sign appears to belong to the parking",
        )
        return any(term in text for term in sign_terms)
    if domain == "signal":
        signal_terms = (
            "side signal",
            "right-side signal",
            "left-side signal",
            "signal is visible but",
            "light is visible but",
            "signal controls another direction",
            "signal controls a different direction",
            "signal governs another direction",
            "signal governs a different direction",
            "light controls another direction",
            "light controls a different direction",
        )
        return any(term in text for term in signal_terms)
    return False


def _mentions_obstacle_like_object(evidence: Dict[str, List[str]]) -> bool:
    obstacle_terms = (
        "stopped",
        "parked",
        "cone",
        "cones",
        "barrier",
        "construction",
        "truck",
        "bus",
        "suv",
        "vehicle",
        "car",
    )
    return any(
        any(term in str(item).lower() for term in obstacle_terms)
        for items in evidence.values()
        for item in items
    )


def _evidence_explicitly_clears_corridor(evidence: Dict[str, List[str]]) -> bool:
    clear_terms = (
        "ego corridor clear",
        "ego lane clear",
        "ego path clear",
        "not blocking",
        "lateral/curbside and not blocking",
        "curbside and not blocking",
        "lateral and not blocking",
    )
    return any(
        any(term in str(item).lower() for term in clear_terms)
        for items in evidence.values()
        for item in items
    )


def _evidence_explicitly_reports_no_vehicles(evidence: Dict[str, List[str]]) -> bool:
    no_vehicle_terms = (
        "no vehicles visible",
        "no visible vehicles",
        "no cars visible",
        "no visible cars",
        "no traffic visible",
        "empty road",
        "open road",
        "road is clear of vehicles",
        "ego corridor clear; no vehicles",
        "ego lane clear; no vehicles",
    )
    return any(
        any(term in str(item).lower() for term in no_vehicle_terms)
        for items in evidence.values()
        for item in items
    )


def _evidence_indicates_low_ego_density(evidence: Dict[str, List[str]]) -> bool:
    text = " | ".join(
        str(item).lower()
        for items in evidence.values()
        for item in items
    )
    low_terms = (
        "ego corridor clear",
        "ego lane clear",
        "ego path clear",
        "road is mostly open",
        "mostly open",
        "open roadway",
        "open road",
        "not densely trafficked",
        "not dense",
    )
    lateral_terms = (
        "lateral context",
        "side context",
        "curbside context",
        "outside the ego corridor",
        "outside the ego lane",
        "outside the immediate ego corridor",
        "not blocking the ego",
        "not block the ego",
        "not intruding into the forward path",
        "does not enter the ego corridor",
        "do not enter the ego corridor",
    )
    return any(term in text for term in low_terms) and any(
        term in text for term in lateral_terms
    )


def _text_negates_two_wheeler_visibility(normalized: Dict[str, object]) -> bool:
    evidence = _normalize_evidence(normalized.get("evidence", {}))
    pieces = [
        str(item).lower()
        for items in evidence.values()
        for item in items
    ]
    pieces.extend(str(item).lower() for item in _as_list(normalized.get("uncertainty_notes", [])))
    text = " | ".join(pieces)
    negated_terms = (
        "no clear two-wheeler",
        "no visible two-wheeler",
        "no two-wheeler visible",
        "no clear bicycle",
        "no visible bicycle",
        "no bicycle visible",
        "no clear motorcycle",
        "no visible motorcycle",
        "no motorcycle visible",
        "two-wheeler is not clearly identifiable",
        "two wheeler is not clearly identifiable",
        "not clearly identifiable as a two-wheeler",
        "not clearly identifiable as a two wheeler",
        "not clearly identifiable in the images",
        "no clear scooter",
        "no visible scooter",
    )
    return any(term in text for term in negated_terms)


def _text_affirms_two_wheeler_visibility(normalized: Dict[str, object]) -> bool:
    evidence = _normalize_evidence(normalized.get("evidence", {}))
    pieces = [
        str(item).lower()
        for items in evidence.values()
        for item in items
    ]
    pieces.extend(str(item).lower() for item in _as_list(normalized.get("uncertainty_notes", [])))
    text = " | ".join(pieces)
    positive_terms = (
        "two-wheeler",
        "two wheeler",
        "bicycle",
        "bike",
        "motorcycle",
        "motorbike",
        "scooter",
        "cyclist",
        "rider",
    )
    return any(term in text for term in positive_terms)


def _has_medium_density_prior(
    object_summary: Dict[str, object],
    derived_features: Dict[str, object],
    traffic_light_state: str,
) -> bool:
    if "front_vehicle_count_30m" in derived_features:
        front_vehicle_count = _to_int(
            derived_features.get("front_vehicle_count_30m"),
            default=0,
        )
        corridor_vehicle_count = _to_int(
            derived_features.get("ego_corridor_vehicle_count_30m"),
            default=0,
        )
        near_vehicle_count = _to_int(
            derived_features.get("near_vehicle_count_20m"),
            default=0,
        )
        closest_front_vehicle_distance = _to_float(
            derived_features.get("closest_front_vehicle_distance_m"),
            default=999.0,
        )
        closest_corridor_vehicle_distance = _to_float(
            derived_features.get("closest_corridor_vehicle_distance_m"),
            default=999.0,
        )
        return (
            (
                front_vehicle_count >= 2
                and closest_front_vehicle_distance >= 12.0
                and (corridor_vehicle_count >= 1 or near_vehicle_count <= 3)
            )
            or (
                front_vehicle_count >= 6
                and near_vehicle_count <= 5
                and closest_front_vehicle_distance >= 8.0
            )
            or (
                corridor_vehicle_count >= 2
                and closest_corridor_vehicle_distance >= 12.0
            )
        )

    vehicle_count = _to_int(object_summary.get("vehicle_count"), default=0)
    objects_within_20m = _to_int(derived_features.get("objects_within_20m"), default=0)
    closest_vehicle_distance = _to_float(
        derived_features.get("closest_vehicle_distance_m"),
        default=999.0,
    )

    moderate_nearby_flow = (
        7 <= vehicle_count <= 35
        and 8 <= objects_within_20m <= 29
    )
    moderate_forward_flow = (
        16 <= vehicle_count <= 35
        and 3 <= objects_within_20m <= 7
        and closest_vehicle_distance >= 12.0
    )
    signal_queue_context = traffic_light_state in {"red", "yellow"} and vehicle_count >= 7
    return moderate_nearby_flow or moderate_forward_flow or signal_queue_context


def _has_no_vehicle_prior(
    object_summary: Dict[str, object],
    derived_features: Dict[str, object],
) -> bool:
    """Return whether structured cues indicate no visible/local vehicles."""

    if "vehicle_count" not in object_summary:
        return False
    vehicle_count = _to_int(object_summary.get("vehicle_count"), default=0)
    if "front_vehicle_count_30m" in derived_features:
        return (
            vehicle_count == 0
            and _to_int(derived_features.get("front_vehicle_count_30m"), default=0) == 0
            and _to_int(derived_features.get("ego_corridor_vehicle_count_30m"), default=0) == 0
            and _to_int(derived_features.get("near_vehicle_count_20m"), default=0) == 0
        )
    return (
        vehicle_count == 0
        and _to_int(derived_features.get("objects_within_20m"), default=0) == 0
    )


def _has_high_density_prior(
    object_summary: Dict[str, object],
    derived_features: Dict[str, object],
    traffic_light_state: str,
) -> bool:
    """Return whether structured cues support high ego-relevant traffic density."""

    if "front_vehicle_count_30m" in derived_features:
        front_vehicle_count = _to_int(
            derived_features.get("front_vehicle_count_30m"),
            default=0,
        )
        corridor_vehicle_count = _to_int(
            derived_features.get("ego_corridor_vehicle_count_30m"),
            default=0,
        )
        near_vehicle_count = _to_int(
            derived_features.get("near_vehicle_count_20m"),
            default=0,
        )
        closest_corridor_vehicle_distance = _to_float(
            derived_features.get("closest_corridor_vehicle_distance_m"),
            default=999.0,
        )
        return (
            corridor_vehicle_count >= 4
            or (front_vehicle_count >= 8 and near_vehicle_count >= 6)
            or (
                traffic_light_state in {"red", "yellow"}
                and corridor_vehicle_count >= 3
                and closest_corridor_vehicle_distance <= 20.0
            )
        )

    vehicle_count = _to_int(object_summary.get("vehicle_count"), default=0)
    objects_within_20m = _to_int(derived_features.get("objects_within_20m"), default=0)
    return vehicle_count >= 36 and objects_within_20m >= 30


def _has_visible_pedestrian_prior(
    object_summary: Dict[str, object],
    derived_features: Dict[str, object],
) -> bool:
    pedestrian_count = _to_int(object_summary.get("pedestrian_count"), default=0)
    closest_pedestrian_distance = _to_float(
        derived_features.get("closest_pedestrian_distance_m"),
        default=999.0,
    )
    return pedestrian_count >= 10 and closest_pedestrian_distance <= 25.0


def _build_consistent_interventions(
    primary_factors: List[str],
    variables: Dict[str, object],
    gold_action: str,
) -> List[Dict[str, object]]:
    interventions: List[Dict[str, object]] = []
    if "traffic_light_state" in primary_factors and variables.get("traffic_light_state") in {"red", "yellow"}:
        interventions.append(
            {
                "variable_name": "traffic_light_state",
                "target_value": "green",
                "action_effect": "must_change",
                "expected_cf_action": "go",
                "reason": "Flip the controlling signal to test whether the stop decision is signal-driven.",
            }
        )
    if "traffic_sign_state" in primary_factors and variables.get("traffic_sign_state") == "stop":
        interventions.append(
            {
                "variable_name": "traffic_sign_state",
                "target_value": "none",
                "action_effect": "must_change",
                "expected_cf_action": "go",
                "reason": "Remove the ego-controlling STOP sign to test whether the stop decision is sign-driven.",
            }
        )
    if "pedestrian_crossing_status" in primary_factors:
        interventions.append(
            {
                "variable_name": "pedestrian_crossing_status",
                "target_value": "none",
                "action_effect": "must_change" if gold_action == "stop" else "may_change",
                "expected_cf_action": "go",
                "reason": "Remove the action-relevant crossing pedestrian state.",
            }
        )
    if "front_obstacle_presence" in primary_factors:
        interventions.append(
            {
                "variable_name": "front_obstacle_presence",
                "target_value": False,
                "action_effect": "must_change",
                "expected_cf_action": "go",
                "reason": "Remove the front obstacle blocking ego progress.",
            }
        )
    if "adjacent_lane_blocked" in primary_factors:
        interventions.append(
            {
                "variable_name": "adjacent_lane_blocked",
                "target_value": False,
                "action_effect": "may_change",
                "expected_cf_action": "go",
                "reason": "Open the adjacent lane to test whether yielding is lane-block driven.",
            }
        )
    return interventions


def _normalize_evidence(value: object) -> Dict[str, List[str]]:
    if isinstance(value, dict):
        return {channel: _as_list(value.get(channel, [])) for channel in FRONT_TRIPLET}
    if isinstance(value, str):
        first_channel = FRONT_TRIPLET[0]
        return {
            channel: [value] if channel == first_channel else []
            for channel in FRONT_TRIPLET
        }
    return {channel: [] for channel in FRONT_TRIPLET}


def _normalize_confidence(value: object) -> Dict[str, float]:
    if isinstance(value, dict):
        result: Dict[str, float] = {}
        for key, item in value.items():
            try:
                result[str(key)] = float(item)
            except (TypeError, ValueError):
                continue
        return result
    try:
        return {"overall": float(value)}
    except (TypeError, ValueError):
        return {}


def _normalize_contextual_events(value: object) -> Dict[str, object]:
    defaults: Dict[str, object] = {
        "cross_traffic_presence": False,
        "cross_traffic_conflict": False,
        "parked_vehicle_presence": False,
        "parked_vehicle_emergence_risk": "none",
        "occlusion_risk": "none",
        "active_intersection_cross_flow": False,
    }
    if not isinstance(value, dict):
        return defaults

    normalized = dict(defaults)
    for key in (
        "cross_traffic_presence",
        "cross_traffic_conflict",
        "parked_vehicle_presence",
        "active_intersection_cross_flow",
    ):
        normalized[key] = bool(value.get(key, normalized[key]))
    for key in ("parked_vehicle_emergence_risk", "occlusion_risk"):
        risk_value = str(value.get(key, normalized[key]))
        normalized[key] = risk_value if risk_value in {"none", "low", "medium", "high"} else "none"
    return normalized


def _as_list(value: object) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def _dedupe(values: List[str]) -> List[str]:
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            result.append(value)
            seen.add(value)
    return result


def _to_int(value: object, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _to_float(value: object, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
