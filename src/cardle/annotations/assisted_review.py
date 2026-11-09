"""Generate VLM-assisted candidate annotations from draft prefills."""

from __future__ import annotations

import csv
import hashlib
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from cardle.utils.io_utils import read_json, read_jsonl, write_json


NO_ACTIVE_HAZARD = "no_active_hazard"
CORE_VARIABLES = [
    "pedestrian_presence",
    "pedestrian_crossing_status",
    "traffic_light_state",
    "traffic_sign_state",
    "front_obstacle_presence",
    "adjacent_lane_blocked",
    "vehicle_density",
    "two_wheeler_presence",
]


def generate_assisted_review_candidates(
    drafts_dir: Path,
    output_dir: Path,
    report_csv: Path,
    summary_path: Path,
    review_plan_csv: Path | None = None,
    vlm_predictions_path: Path | None = None,
    target_human_gold_count: int = 1200,
    auto_pass_audit_rate: float = 0.10,
    minor_conflict_review_rate: float = 0.35,
    pending_vlm_review_rate: float = 0.0,
    selection_seed: int = 2026,
    overwrite: bool = False,
) -> Dict[str, object]:
    """Create candidate annotations with safe automatic fixes and review flags."""

    draft_paths = sorted(drafts_dir.glob("*.json"))
    if not draft_paths:
        raise ValueError(f"No draft annotation files found under {drafts_dir}")
    if output_dir.exists() and any(output_dir.glob("*.json")):
        if not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing candidates: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    vlm_by_sample = _load_vlm_predictions(vlm_predictions_path) if vlm_predictions_path else {}
    rows: List[Dict[str, object]] = []
    for draft_path in draft_paths:
        annotation = read_json(draft_path)
        candidate, row = _build_candidate(annotation, draft_path, output_dir, vlm_by_sample)
        destination = output_dir / draft_path.name
        write_json(destination, candidate)
        row["candidate_path"] = str(destination)
        rows.append(row)

    _write_report_csv(report_csv, rows)
    review_plan_rows = _build_human_review_plan(
        rows=rows,
        target_human_gold_count=target_human_gold_count,
        auto_pass_audit_rate=auto_pass_audit_rate,
        minor_conflict_review_rate=minor_conflict_review_rate,
        pending_vlm_review_rate=pending_vlm_review_rate,
        selection_seed=selection_seed,
    )
    if review_plan_csv is not None:
        _write_report_csv(review_plan_csv, review_plan_rows)

    summary = _summarize(
        rows=rows,
        review_plan_rows=review_plan_rows,
        drafts_dir=drafts_dir,
        output_dir=output_dir,
        report_csv=report_csv,
        summary_path=summary_path,
        review_plan_csv=review_plan_csv,
        vlm_predictions_path=vlm_predictions_path,
        target_human_gold_count=target_human_gold_count,
        auto_pass_audit_rate=auto_pass_audit_rate,
        minor_conflict_review_rate=minor_conflict_review_rate,
        pending_vlm_review_rate=pending_vlm_review_rate,
        selection_seed=selection_seed,
    )
    write_json(summary_path, summary)
    return summary


def _build_candidate(
    annotation: Dict[str, object],
    draft_path: Path,
    output_dir: Path,
    vlm_by_sample: Dict[str, Dict[str, object]],
) -> tuple[Dict[str, object], Dict[str, object]]:
    candidate = dict(annotation)
    candidate["gold_variables"] = dict(annotation.get("gold_variables", {}) or {})
    candidate["primary_factors"] = list(annotation.get("primary_factors", []) or [])
    candidate["contextual_factors"] = list(annotation.get("contextual_factors", []) or [])
    candidate["interventions"] = list(annotation.get("interventions", []) or [])
    candidate["annotation_metadata"] = dict(annotation.get("annotation_metadata", {}) or {})
    candidate["sampling_metadata"] = dict(annotation.get("sampling_metadata", {}) or {})

    fixes: List[str] = []
    conflict_reasons: List[str] = []
    sample_id = str(candidate.get("sample_id", ""))
    vlm_record = vlm_by_sample.get(sample_id)
    vlm_normalized = dict(vlm_record.get("normalized_prefill", {}) or {}) if vlm_record else {}

    if not candidate["primary_factors"] and candidate.get("gold_action") == "go":
        candidate["primary_factors"] = [NO_ACTIVE_HAZARD]
        fixes.append("primary_factors_empty_go_to_no_active_hazard")

    if vlm_record is not None:
        conflict_reasons.extend(_vlm_conflicts(candidate, vlm_normalized))

    triage = _classify_triage(vlm_record, conflict_reasons)
    needs_human = triage["triage_category"] in {
        "minor_conflict",
        "major_conflict",
        "unusable_ambiguous",
    }
    metadata = candidate["annotation_metadata"]
    metadata["annotator_id"] = "auto_vlm_structured_v1"
    metadata["review_status"] = "auto_reviewed"
    metadata["adjudication_status"] = triage["candidate_adjudication_status"]
    metadata["annotation_notes"] = _append_note(
        str(metadata.get("annotation_notes", "")),
        fixes=fixes,
        conflict_reasons=conflict_reasons,
    )

    candidate["auto_review_metadata"] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_draft_path": str(draft_path),
        "vlm_prediction_available": vlm_record is not None,
        "vlm_backend": str(vlm_record.get("backend", "")) if vlm_record else "",
        "vlm_model_name": str(vlm_record.get("model_name", "")) if vlm_record else "",
        "safe_fixes": fixes,
        "needs_human_confirmation": needs_human,
        "conflict_reasons": conflict_reasons,
        "triage_category": triage["triage_category"],
        "conflict_severity": triage["conflict_severity"],
        "recommended_review_action": triage["recommended_review_action"],
        "candidate_policy": (
            "Auto-reviewed candidates are not human gold. Promote to reviewed only "
            "after human confirmation or an explicitly documented silver-label policy."
        ),
    }

    row = {
        "sample_id": sample_id,
        "scene_name": str(candidate.get("scene_name", "")),
        "split": str(candidate.get("split", "")),
        "scene_type": str(candidate.get("scene_type", "")),
        "gold_action": str(candidate.get("gold_action", "")),
        "primary_factors": "|".join(candidate["primary_factors"]),
        "source_review_status": str(annotation.get("annotation_metadata", {}).get("review_status", "")),
        "candidate_review_status": metadata["review_status"],
        "candidate_adjudication_status": metadata["adjudication_status"],
        "vlm_prediction_available": vlm_record is not None,
        "safe_fix_count": len(fixes),
        "safe_fixes": "|".join(fixes),
        "needs_human_confirmation": needs_human,
        "triage_category": triage["triage_category"],
        "conflict_severity": triage["conflict_severity"],
        "recommended_review_action": triage["recommended_review_action"],
        "conflict_count": len(conflict_reasons),
        "conflict_reasons": "|".join(conflict_reasons),
        "draft_path": str(draft_path),
    }
    return candidate, row


def _vlm_conflicts(
    candidate: Dict[str, object],
    vlm_normalized: Dict[str, object],
) -> List[str]:
    conflicts: List[str] = []
    vlm_action = str(vlm_normalized.get("suggested_gold_action", ""))
    if vlm_action and vlm_action != str(candidate.get("gold_action", "")):
        conflicts.append(f"action:{candidate.get('gold_action')}!=vlm:{vlm_action}")

    candidate_variables = dict(candidate.get("gold_variables", {}) or {})
    vlm_variables = dict(vlm_normalized.get("gold_variables_prefill", {}) or {})
    for variable in CORE_VARIABLES:
        if variable not in vlm_variables or variable not in candidate_variables:
            continue
        if vlm_variables[variable] != candidate_variables[variable] and _should_keep_variable_conflict(
            variable=variable,
            candidate_value=candidate_variables[variable],
            vlm_value=vlm_variables[variable],
            candidate_action=str(candidate.get("gold_action", "")),
            vlm_action=vlm_action,
        ):
            conflicts.append(
                f"variable:{variable}:{candidate_variables[variable]}!=vlm:{vlm_variables[variable]}"
            )

    candidate_primary = set(str(item) for item in candidate.get("primary_factors", []) or [])
    vlm_primary = set(str(item) for item in vlm_normalized.get("primary_factors_prefill", []) or [])
    if (
        vlm_primary
        and candidate_primary != vlm_primary
        and _should_keep_primary_conflict(
            candidate_primary=candidate_primary,
            vlm_primary=vlm_primary,
            candidate_action=str(candidate.get("gold_action", "")),
            vlm_action=vlm_action,
        )
    ):
        conflicts.append(
            "primary_factors:"
            + ",".join(sorted(candidate_primary))
            + "!=vlm:"
            + ",".join(sorted(vlm_primary))
        )
    return conflicts


def _should_keep_variable_conflict(
    variable: str,
    candidate_value: object,
    vlm_value: object,
    candidate_action: str,
    vlm_action: str,
) -> bool:
    candidate_text = str(candidate_value)
    vlm_text = str(vlm_value)

    if variable == "traffic_light_state":
        if candidate_text == "unknown" and vlm_text in {"none", "unknown"}:
            return False
        return candidate_text in {"red", "yellow", "green"} or vlm_text in {"red", "yellow", "green"}

    if variable == "traffic_sign_state":
        if candidate_text == "unknown" and vlm_text in {"none", "unknown"}:
            return False
        return candidate_text in {"stop", "slow", "construction"} or vlm_text in {
            "stop",
            "slow",
            "construction",
        }

    if variable == "pedestrian_crossing_status":
        if candidate_text == "unclear" and vlm_text == "none":
            return False
        return vlm_text in {"crossing", "waiting"} or candidate_text in {"crossing", "waiting"}

    if variable == "vehicle_density":
        return candidate_action != vlm_action and "high" in {candidate_text, vlm_text}

    if variable in {"pedestrian_presence", "two_wheeler_presence"}:
        return candidate_action != vlm_action

    return True


def _should_keep_primary_conflict(
    candidate_primary: set[str],
    vlm_primary: set[str],
    candidate_action: str,
    vlm_action: str,
) -> bool:
    if candidate_action == vlm_action:
        action_critical = {
            "traffic_light_state",
            "front_obstacle_presence",
            "pedestrian_crossing_status",
            "adjacent_lane_blocked",
        }
        return bool((candidate_primary | vlm_primary) & action_critical)
    return True


def _classify_triage(
    vlm_record: Dict[str, object] | None,
    conflict_reasons: List[str],
) -> Dict[str, str]:
    if vlm_record is None:
        return {
            "triage_category": "pending_vlm",
            "conflict_severity": "pending",
            "candidate_adjudication_status": "pending_vlm_audit",
            "recommended_review_action": "wait_for_vlm_before_human_review",
        }
    if str(vlm_record.get("parse_error", "")):
        return {
            "triage_category": "unusable_ambiguous",
            "conflict_severity": "critical",
            "candidate_adjudication_status": "needs_human_confirmation",
            "recommended_review_action": "human_review_or_drop",
        }
    if not conflict_reasons:
        return {
            "triage_category": "auto_pass",
            "conflict_severity": "none",
            "candidate_adjudication_status": "auto_passed",
            "recommended_review_action": "audit_sample_only",
        }

    if any(_is_major_conflict(reason) for reason in conflict_reasons):
        return {
            "triage_category": "major_conflict",
            "conflict_severity": "major",
            "candidate_adjudication_status": "needs_human_confirmation",
            "recommended_review_action": "human_review_required",
        }
    return {
        "triage_category": "minor_conflict",
        "conflict_severity": "minor",
        "candidate_adjudication_status": "needs_human_confirmation",
        "recommended_review_action": "sample_or_batch_fix",
    }


def _is_major_conflict(reason: str) -> bool:
    if reason.startswith("action:"):
        return True
    if reason.startswith("primary_factors:"):
        return any(
            factor in reason
            for factor in (
                "traffic_light_state",
                "front_obstacle_presence",
                "pedestrian_crossing_status",
                "adjacent_lane_blocked",
            )
        )
    if reason.startswith("variable:front_obstacle_presence:"):
        return True
    if reason.startswith("variable:adjacent_lane_blocked:"):
        return True
    if reason.startswith("variable:traffic_light_state:"):
        lhs_rhs = reason.split(":", 2)[-1]
        active_states = {"red", "yellow", "green"}
        return any(f":{state}" in reason or f"vlm:{state}" in reason for state in active_states) or any(
            state in lhs_rhs.split("!=") for state in active_states
        )
    if reason.startswith("variable:pedestrian_crossing_status:"):
        return any(state in reason for state in ("crossing", "waiting"))
    return False


def _append_note(existing_note: str, fixes: List[str], conflict_reasons: List[str]) -> str:
    parts = [existing_note] if existing_note else []
    if fixes:
        parts.append("auto_safe_fixes=" + ",".join(fixes))
    if conflict_reasons:
        parts.append("auto_review_conflicts=" + ",".join(conflict_reasons[:8]))
    return " | ".join(parts)


def _load_vlm_predictions(path: Path | None) -> Dict[str, Dict[str, object]]:
    if path is None or not path.exists():
        return {}
    records = read_jsonl(path)
    return {str(record["sample_id"]): record for record in records}


def _write_report_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        if not rows:
            handle.write("")
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _build_human_review_plan(
    rows: List[Dict[str, object]],
    target_human_gold_count: int,
    auto_pass_audit_rate: float,
    minor_conflict_review_rate: float,
    pending_vlm_review_rate: float,
    selection_seed: int,
) -> List[Dict[str, object]]:
    selected_rows: List[Dict[str, object]] = []
    for row in rows:
        category = str(row["triage_category"])
        if category in {"major_conflict", "unusable_ambiguous"}:
            selected_rows.append(_mark_plan_row(row, "required_conflict_review"))
        elif category == "minor_conflict" and _stable_fraction(row, selection_seed) < minor_conflict_review_rate:
            selected_rows.append(_mark_plan_row(row, "minor_conflict_sample"))
        elif category == "auto_pass" and _stable_fraction(row, selection_seed) < auto_pass_audit_rate:
            selected_rows.append(_mark_plan_row(row, "auto_pass_audit_sample"))
        elif category == "pending_vlm" and _stable_fraction(row, selection_seed) < pending_vlm_review_rate:
            selected_rows.append(_mark_plan_row(row, "pending_vlm_sample"))

    if len(selected_rows) < target_human_gold_count:
        selected_ids = {str(row["sample_id"]) for row in selected_rows}
        eligible = [
            row
            for row in rows
            if str(row["sample_id"]) not in selected_ids
            and str(row["triage_category"]) in {"minor_conflict", "auto_pass"}
        ]
        eligible = sorted(eligible, key=lambda row: _stable_fraction(row, selection_seed + 17))
        needed = target_human_gold_count - len(selected_rows)
        selected_rows.extend(
            _mark_plan_row(row, "target_gold_topup") for row in eligible[:needed]
        )

    return sorted(
        selected_rows,
        key=lambda row: (
            _review_priority(str(row["triage_category"])),
            str(row["scene_name"]),
            str(row["sample_id"]),
        ),
    )


def _mark_plan_row(row: Dict[str, object], reason: str) -> Dict[str, object]:
    plan_row = dict(row)
    plan_row["review_plan_reason"] = reason
    plan_row["human_review_status"] = "todo"
    plan_row["promote_to_human_gold"] = ""
    plan_row["human_notes"] = ""
    return plan_row


def _stable_fraction(row: Dict[str, object], seed: int) -> float:
    key = f"{seed}:{row['sample_id']}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def _review_priority(category: str) -> int:
    return {
        "unusable_ambiguous": 0,
        "major_conflict": 1,
        "minor_conflict": 2,
        "auto_pass": 3,
        "pending_vlm": 4,
    }.get(category, 9)


def _summarize(
    rows: List[Dict[str, object]],
    review_plan_rows: List[Dict[str, object]],
    drafts_dir: Path,
    output_dir: Path,
    report_csv: Path,
    summary_path: Path,
    review_plan_csv: Path | None,
    vlm_predictions_path: Path | None,
    target_human_gold_count: int,
    auto_pass_audit_rate: float,
    minor_conflict_review_rate: float,
    pending_vlm_review_rate: float,
    selection_seed: int,
) -> Dict[str, object]:
    return {
        "sample_count": len(rows),
        "candidate_count": len(rows),
        "auto_passed_count": sum(1 for row in rows if row["triage_category"] == "auto_pass"),
        "needs_human_confirmation_count": sum(
            1 for row in rows if row["needs_human_confirmation"]
        ),
        "pending_vlm_count": sum(1 for row in rows if row["triage_category"] == "pending_vlm"),
        "human_review_plan_count": len(review_plan_rows),
        "target_human_gold_count": target_human_gold_count,
        "review_plan_reason_counts": dict(
            Counter(str(row.get("review_plan_reason", "")) for row in review_plan_rows)
        ),
        "vlm_prediction_available_count": sum(
            1 for row in rows if row["vlm_prediction_available"]
        ),
        "safe_fix_count": sum(int(row["safe_fix_count"]) for row in rows),
        "triage_category_counts": dict(Counter(str(row["triage_category"]) for row in rows)),
        "conflict_severity_counts": dict(Counter(str(row["conflict_severity"]) for row in rows)),
        "candidate_adjudication_status_counts": dict(
            Counter(str(row["candidate_adjudication_status"]) for row in rows)
        ),
        "conflict_count_distribution": dict(Counter(str(row["conflict_count"]) for row in rows)),
        "selection_policy": {
            "auto_pass_audit_rate": auto_pass_audit_rate,
            "minor_conflict_review_rate": minor_conflict_review_rate,
            "pending_vlm_review_rate": pending_vlm_review_rate,
            "selection_seed": selection_seed,
            "policy_note": (
                "Main paper metrics should use human-confirmed rows from the review plan. "
                "All 5000 candidates remain a VLM-assisted silver-scale diagnostic set."
            ),
        },
        "drafts_dir": str(drafts_dir),
        "output_dir": str(output_dir),
        "report_csv": str(report_csv),
        "summary_path": str(summary_path),
        "review_plan_csv": str(review_plan_csv) if review_plan_csv is not None else "",
        "vlm_predictions_path": str(vlm_predictions_path) if vlm_predictions_path else "",
    }
