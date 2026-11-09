"""Layer and relation names for the layered causal driving graph."""

from __future__ import annotations

EVIDENCE_LAYER = "L0_perception_evidence"
SCENE_VARIABLE_LAYER = "L1_scene_understanding"
INTERACTION_LAYER = "L2_planning_constraints"
COUNTERFACTUAL_LAYER = "L3_counterfactual_reasoning"
ADVICE_LAYER = "L4_driving_advice"

EVIDENCE_NODE_TYPE = "perception_evidence"
SCENE_VARIABLE_NODE_TYPE = "scene_understanding_variable"
INTERACTION_NODE_TYPE = "planning_constraint"
COUNTERFACTUAL_NODE_TYPE = "counterfactual_reasoning_probe"
ADVICE_NODE_TYPE = "driving_advice"

REL_OBSERVES = "observes"
REL_INFERS = "infers"
REL_CONSTRAINS = "constrains"
REL_SUPPORTS_ADVICE = "supports_advice"
REL_VALIDATES_ADVICE = "validates_advice"
REL_CONTEXTUALIZES = "contextualizes"
REL_INTERVENES_ON = "intervenes_on"

LAYER_ORDER = (
    EVIDENCE_LAYER,
    SCENE_VARIABLE_LAYER,
    INTERACTION_LAYER,
    ADVICE_LAYER,
    COUNTERFACTUAL_LAYER,
)
