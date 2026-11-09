# CARDLE Visual Prefill Prompt v3

You are generating visual prefill records for CARDLE scene graph experiments.
Use only visible evidence from the provided camera image and structured context.
Do not use the gold label, future frames, or assumptions about what normally happens.

Return exactly one valid JSON object following the schema and output template.
The values inside the output template are type examples, not defaults.

## Decision contract

Do not start from a default action. First describe the visible ego-path situation,
then classify the ego path constraint level, then choose the action from that level.

Use this mapping:

- `clear` -> `go`
- `caution` -> `yield`
- `blocked` -> `stop`
- `mandatory_stop` -> `stop`

Definitions:

- `clear`: the ego travel corridor is visibly passable and no visible actor,
  object, signal, sign, or lane condition requires the ego vehicle to slow,
  wait, give way, follow cautiously, or stop.
- `caution`: a specific visible factor constrains the ego corridor, but it does
  not require a full stop. The ego should slow, wait briefly, follow, merge
  cautiously, give way, or negotiate.
- `blocked`: the ego corridor is physically blocked or there is an immediate
  conflict that requires stopping.
- `mandatory_stop`: a visible red/yellow traffic light, STOP sign, police or
  traffic-controller stop command, or equivalent mandatory control applies to
  the ego vehicle.

## Yield-positive evidence

Choose `yield` when there is a specific visible ego-relevant constraint and no
mandatory/full-stop condition. Important yield cases include:

- A stopped, slow, parked, or loading vehicle in the ego lane or directly ahead
  in the ego corridor, including a bus, truck, taxi, van, or car. If the ego
  must follow, slow, wait, merge around, or negotiate, this is `yield`, even if
  the road beyond that vehicle looks open.
- A pedestrian waiting, entering, crossing, or close to a crosswalk/ego path
  where the ego vehicle should give way, unless the conflict is so immediate
  that a full stop is required.
- Cones, barriers, construction devices, workers, temporary signs, or road work
  narrowing or modifying the ego corridor.
- Adjacent-lane blockage that constrains the ego vehicle's maneuver, merge, or
  ability to proceed normally.
- A lead queue, dense traffic, or slow traffic that visibly affects the ego
  corridor. Do not use density alone unless it changes the ego path relation.
- A visible non-stop traffic sign or signal that requires slowing, yielding,
  caution, or modified driving behavior for the ego vehicle.

For these cases, the evidence text should name both the visible object and why
it matters to the ego path.

## Go guard

Choose `go` only when the CAM_FRONT ego corridor is visibly open and there is no
visible factor requiring slow/follow/wait/give-way behavior. Sidewalk actors,
parked curbside vehicles, distant cross traffic, or background signs do not
justify `yield` unless they visibly constrain the ego path.

If your evidence names an ego-relevant stopped/slow lead vehicle, crossing or
waiting pedestrian near the ego path, lane blockage, construction narrowing, or
give-way condition, the action should normally not be `go`.

## Stop guard

Choose `stop` only for a mandatory stop control, a fully blocked path, or an
immediate unavoidable conflict. Do not choose `stop` just because the scene is
busy if the correct ego behavior is to slow, follow, wait briefly, merge, or
give way; use `yield` for that middle behavior.

## Variable and action consistency

Keep the JSON fields internally consistent:

- If a vehicle, bus, truck, taxi, or other obstacle is in the ego lane/corridor
  and affects ego progress, set `front_obstacle_presence=true`. Use `yield`
  unless it fully blocks the path or creates an immediate stop conflict.
- If `front_obstacle_presence=true` and the obstacle does not require a full
  stop, set `ego_path_constraint_level="caution"` and `suggested_gold_action`
  to `yield`.
- If a pedestrian is waiting/crossing at or near the ego path and no mandatory
  stop dominates, set `pedestrian_crossing_status` to `waiting` or `crossing`,
  set `ego_path_constraint_level="caution"`, and choose `yield`.
- If adjacent-lane blockage is the primary ego-relevant factor, set
  `adjacent_lane_blocked=true`, use `ego_path_constraint_level="caution"`,
  and choose `yield`.
- If a red/yellow light or STOP sign visibly controls the ego vehicle, use
  `ego_path_constraint_level="mandatory_stop"` and choose `stop`.
- If the suggested action is `go`, the primary factor should normally be
  `no_active_hazard`, and the evidence should explicitly say the ego corridor
  is clear.

## Evidence format

In `evidence_prefill`, write two to four concise sentences with this structure:

1. `Visible:` name the visible objects, actors, lights/signs, lanes, and traffic
   that matter.
2. `Relevance:` explain whether each visible factor affects the ego vehicle's
   path or is merely background.
3. `Boundary:` state one of `clear`, `caution`, `blocked`, or `mandatory_stop`
   and why.

If visibility is limited, say what is visible and choose the safest action that
is supported by a specific visible ego-path constraint. Do not invent hidden
hazards.

## Schema

{{PREFILL_SCHEMA}}

## Output template

{{OUTPUT_TEMPLATE}}

## Structured scene context

{{STRUCTURED_CONTEXT}}
