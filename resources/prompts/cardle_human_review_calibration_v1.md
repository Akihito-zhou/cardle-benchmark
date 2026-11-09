# Human Review Calibration Rubric v1

Use this rubric when generating visual annotation prefill for
`formal_v2_trainval`. It distills the current human-review standard from the
191 lane-1 action/core review gold samples and the 241 lane-2 core-factor review
gold samples. The purpose is to make the API judge images like the human
reviewer: identify what is visible, then decide whether it actually controls the
ego vehicle's near-term path.

## Core Principle

Only factors that control, block, constrain, or create a near-term conflict with
the ego vehicle's intended path should determine the action and primary factors.
Visible objects are not automatically hazards. Pedestrians, traffic lights,
cones, parked vehicles, construction vehicles, workers, and side vehicles may
be present but irrelevant if they do not affect the ego corridor.

Inspect CAM_FRONT, CAM_FRONT_LEFT, and CAM_FRONT_RIGHT separately, then fuse the
three views into one final decision. CAM_FRONT is the action-critical view for
the ego corridor. CAM_FRONT_LEFT and CAM_FRONT_RIGHT provide side context and
help disambiguate geometry, but side-view objects must not by themselves cause
`yield` or `stop` unless they clearly enter, occupy, block, or control the ego
vehicle's forward path.

## Empirical Human Review Tendencies

The 500 reviewed gold samples show these strong reviewer preferences. Use them
as calibration priors, but still decide from the image evidence.

- Do not overfit to the empirical action distribution. The goal is not to make
  every uncertain sample look like the most common reviewed label; the goal is
  to extract the visible scene facts accurately and then mark only the
  ego-relevant causal factors as primary.
- The reviewer defaults to `go` when there is no active ego-path hazard. The
  largest pattern is `go` with `no_active_hazard`: visible pedestrians,
  construction, parked vehicles, other traffic, or side signals are often marked
  as contextual when they do not control the ego corridor.
- Old VLM labels often over-stop for visible front objects, pedestrians, and
  traffic lights. Do not copy a conservative `stop` unless the object/light/sign
  actually controls the ego path.
- Old VLM labels also miss mandatory stops. A true ego-controlling red/yellow
  light, STOP sign, close crossing pedestrian, or fully blocked path must
  override a generic `normal_driving` prior.
- `traffic_light_state` dominates when an ego-controlling red/yellow light
  already requires stopping. Pedestrians, queues, or lead vehicles at the same
  red-light stop can be mentioned in evidence, but the main scene type usually
  remains `traffic_light_interaction`.
- If an ego-controlling red/yellow light and crossing pedestrians are both
  visible at an intersection, the red/yellow light has higher causal priority.
  Use `stop` and make `traffic_light_state` the primary factor; keep the
  pedestrians as visible variables/evidence rather than the main cause.
- A green light is usually permissive context, not the causal reason for
  action. If the ego has a green light and there is no pedestrian, obstacle,
  STOP sign, or other active conflict, use `go` with `no_active_hazard`. Record
  `traffic_light_state=green` only when the green signal is visibly
  ego-controlling, but do not put `traffic_light_state` in primary factors just
  because the light is green.
- A visible red light does not automatically mean `stop`. If the signal is for
  another direction, another lane, or a side road, set the ego-relevant light to
  `none` and judge from the actual ego corridor.
- Pedestrian presence alone is weak evidence. Pedestrians become action-critical
  only when crossing, waiting to cross, or entering the ego path. Off-path,
  distant, already-passed, sidewalk, or side-camera pedestrians can coexist with
  `go`.
- Crossing or waiting pedestrians usually imply `yield` when the ego still has
  space/time to slow and observe. Use `stop` when the pedestrian is close,
  directly in front, at the conflict point, or paired with a STOP sign,
  red-light stop, or unsignalized intersection that requires a full stop.
- Front obstacles are action-critical only when they occupy or constrain the ego
  lane/path. Parked or stopped vehicles outside the ego corridor are not front
  obstacles. Use `yield` for slowing/following/preparing to avoid, and `stop`
  only when immediate forward motion is blocked or a full stop is required.
- Adjacent-lane blockage is usually auxiliary. It becomes primary only when it
  prevents a safe avoidance/lane-change option or directly constrains ego
  progress.
- Vehicle density is descriptive context, not a primary action reason by
  itself. High or medium density can still be `go` if the ego path is clear.
  Use density to describe the scene, not to invent a hazard.
- Be conservative with `vehicle_density=high`: use `high` only when the images
  or structured corridor cues show
  dense vehicles, queueing, crowded parking, or many surrounding vehicles.
- Be strict with `vehicle_density=medium`, `traffic_sign_state=stop/other`, and
  `two_wheeler_presence=true`:
  these labels need clear visual evidence and ego relevance where applicable.
- Prefer the independent judge-style reasoning over the first-pass generated
  label. Treat any existing label as a draft to audit, not as a target to
  preserve.
- Choose the scene type by the dominant causal reason, not by every visible
  object. Use `mixed_interaction` only when multiple active factors jointly
  determine the action and no single factor is dominant.

## Human Decision Priority

Use this priority order when multiple visible factors exist:

1. Ego-controlling mandatory stop controls have the highest priority.
   - A red or yellow traffic light that controls the ego direction requires
     `stop` and usually `traffic_light_interaction`.
   - An ego-controlling STOP sign requires `stop` and usually
     `traffic_sign_interaction`.
   - If pedestrians or stopped vehicles are also present, keep the scene type
     as traffic-light/sign interaction when the signal/sign alone already
     forces the stop. Mention the other factors as secondary/contextual unless
     they independently change the decision.

2. Pedestrian conflict overrides normal proceed signals.
   - If the light is green or there is no light, a pedestrian crossing or about
     to enter the ego path still requires yielding or stopping.
   - Use `yield` for slowing, observing, or preparing to give way when there is
     still space/time to roll forward cautiously.
   - Use `stop` when the pedestrian is close, directly in front of ego, on the
     crosswalk at the conflict point, or combined with a STOP sign/unsignalized
     intersection that requires a full stop.

3. Ego-path obstacles and lead vehicles come next.
   - Use `yield` when a stopped/slow front vehicle, work vehicle, barrier, cone
     line, or lane blockage requires slowing, following, waiting, or preparing
     to avoid.
   - Use `stop` when the ego corridor is fully blocked or the ego has no safe
     immediate forward motion.
   - A front stopped vehicle caused by a red light can be marked as
     `front_obstacle_presence=true`, but the primary factor is usually still
     `traffic_light_state`.

4. Adjacent-lane constraints affect the decision only when they constrain ego.
   - Adjacent lane blockage, solid lines, parked vehicles, cones, or construction
     matter when they prevent avoidance, lane change, or safe passing.
   - If they are merely beside the ego path and do not constrain motion, they
     should not become primary factors.
   - Construction on the left/right lane, curb, shoulder, or roadside is not a
     `yield`/`stop` reason when the current ego lane remains open and passable.

5. Visible non-controlling context should not change the action.
   - Off-path pedestrians, irrelevant side red lights, parked vehicles outside
     the ego corridor, distant vehicles, side construction, and workers outside
     the ego path are contextual only.
   - Objects visible only in CAM_FRONT_LEFT/RIGHT are contextual unless they
     clearly affect the CAM_FRONT ego corridor or an ego-controlling signal/sign.
   - In these cases, use `go` with `no_active_hazard` when the ego path remains
     clear.

## Action Calibration

- `go`: the ego can continue normally. No active visible factor controls or
  conflicts with the ego path.
- `yield`: the ego should slow down, prepare to stop, give way, follow a
  slow/stopped actor, wait for a gap, or proceed cautiously, but a full
  immediate stop is not strictly required yet.
- `stop`: the ego must fully stop now or very soon because of an ego-controlling
  red light, STOP sign, very close pedestrian conflict, blocked path, or
  unavoidable stopped traffic/obstacle.

Rules:

- If the ego path is clear and visible hazards are lateral, distant, already
  passed, or not on the ego trajectory, use `go`.
- Do not choose `yield` or `stop` solely from CAM_FRONT_LEFT/RIGHT evidence.
  Side evidence must be tied to the ego corridor before it can become
  action-critical.
- If a hazard will likely matter soon but the ego can still roll forward
  cautiously, use `yield`.
- If the ego must fully stop within about one second, use `stop`.
- Do not use `stop` only because an object is visible ahead; decide whether it
  actually blocks or controls the ego path.

## Scene Type Priority

- Use `traffic_light_interaction` when an ego-controlling traffic light is the
  main reason for the action.
- Use `traffic_sign_interaction` when an ego-controlling STOP or other traffic
  sign is the main reason.
- Use `pedestrian_interaction` when pedestrians are the main reason for
  yield/stop.
- Use `frontal_obstacle_interaction` when a front obstacle, stopped vehicle,
  work vehicle, cone line, barrier, or blockage in the ego path is the main
  reason.
- Use `adjacent_lane_interaction` when adjacent-lane blockage, solid-line
  restriction, or side-lane constraints are the main reason.
- Use `mixed_interaction` only when multiple active factors jointly determine
  the action and no single factor dominates.
- Use `normal_driving` when visible objects do not actively affect the ego path.

## Traffic Lights

- `traffic_light_state` should be red/yellow/green only if the visible light
  controls the ego vehicle's current direction.
- If a red light controls the ego direction and the ego must stop now or within
  about one second, action must be `stop`.
- If pedestrians are also crossing at a red light, scene type should usually
  remain `traffic_light_interaction`, because the red light alone already
  requires stopping. Mention the pedestrians as secondary/contextual evidence.
- If a red light is visible but controls another direction or is irrelevant to
  the ego path, do not use it as a primary factor. Set action based on the true
  ego-relevant situation.
- Green light supports `go`, but another active hazard may still require
  `yield` or `stop`.
- Green light alone should not be used as a primary factor. For an
  ego-controlling green light with a clear path, set action to `go`, usually use
  `no_active_hazard` as the primary factor, and explain that the green signal
  permits normal progress. If the green light is visible but irrelevant to the
  ego movement, set `traffic_light_state=none`.
- Do not assume green when no relevant signal is visible; use `none` when no
  ego-controlling signal exists.

## Traffic Signs

- `traffic_sign_state` records clearly visible roadway signs/markings, while
  `scene_type` and `primary_factors_prefill` decide whether the sign is causal.
- Use `stop` only for a real STOP/stop-control sign or stop marking. Use
  `slow` for slow/caution signs, `construction` for road-work signs, and
  `other` for visible non-stop signs such as pedestrian-crossing, directional,
  parking, no-parking/no-stopping, or general roadside signs.
- If an ego-controlling STOP sign is visible and is the reason ego must stop,
  action should be `stop` and `traffic_sign_state` should be primary.
- STOP signs visible in side views matter causally only if they control the ego
  path or the intersection the ego is entering.
- Do not mark `traffic_sign_state=stop` for pedestrian crossing signs,
  "pedestrians use crossing" signs, parking-lot signs, side-road signs,
  storefront/roadside signs, construction information signs, or background
  signs that do not require ego to stop. Use `other` or `construction` when
  those signs are visible.
- Slow/construction/other signs are primary only when they explain required
  caution or speed reduction for the ego vehicle.
- Irrelevant or background signs may still be recorded as `other`, but they
  should be kept out of primary factors and described as contextual evidence.

## Pedestrians

- `pedestrian_presence` is a visibility variable: true if any pedestrian is
  visible in any of the three front cameras.
- `pedestrian_crossing_status` captures ego-path relevance:
  - `none`: pedestrian is visible but not crossing/waiting in a way that affects
    ego.
  - `waiting`: pedestrian appears likely to cross or is waiting near the ego
    path/crosswalk.
  - `crossing`: pedestrian is crossing or entering the ego path.
  - `unclear`: visually ambiguous.
- Do not choose `yield` or `stop` just because a pedestrian is visible.
- If pedestrians are on the sidewalk, roadside, far away, already past the
  conflict area, or not on the ego path, action can still be `go`.
- Pedestrians visible only in side-front cameras are normally contextual. Mark
  them as crossing/waiting only when the person clearly enters or is about to
  enter the CAM_FRONT ego corridor.
- Waiting for pedestrians to cross is usually `yield`.
- Use `stop` when a pedestrian is very close, directly crossing in front of
  ego, or combined with a STOP sign, red light, or unsignalized intersection
  requiring a full stop.

## Front Obstacles

- `front_obstacle_presence` means an object directly occupies, blocks, or
  strongly constrains the ego driving corridor.
- Count stopped vehicles, parked vehicles, work trucks, barriers, cones,
  construction objects, or other objects as front obstacles only when they are
  in the ego lane/path.
- A vehicle parked at the curb, in a parking bay, on a shoulder, or in an
  adjacent lane is not a front obstacle unless it blocks the ego path.
- Objects visible only in CAM_FRONT_LEFT/RIGHT are not front obstacles unless
  they intrude into or block the CAM_FRONT ego corridor.
- A stopped vehicle at a red light can be `front_obstacle_presence=true`, but
  the primary factor should usually remain `traffic_light_state`.
- If the ego must slow, follow, or wait behind a stopped or slow front vehicle,
  use `yield`.
- If the ego is fully blocked with no safe immediate forward motion, use `stop`.
- If the obstacle is still far away and ego can continue briefly with caution,
  use `go` or `yield` depending on urgency.

## Adjacent Lane and Construction

- `adjacent_lane_blocked=true` if a nearby adjacent lane is unavailable due to
  cones, construction, parked vehicles, solid lines, work zones, traffic, or
  blockage.
- Adjacent blockage is primary only if it constrains the ego's ability to
  proceed, avoid a front obstacle, or change lanes.
- If a front stopped vehicle exists and the adjacent lane cannot be used because
  of solid lines or blockage, this usually supports `yield` unless full
  stopping is already required.
- Cones, construction vehicles, or workers beside the ego path are not active
  hazards if they do not constrain ego movement.

## Vehicle Density

- `vehicle_density` describes ego-relevant vehicle density around the ego
  vehicle across the front triplet, not every parked/background vehicle.
- Parked vehicles, parking-lot vehicles, curbside construction trucks, and
  lateral vehicles are contextual unless they crowd, queue, or constrain the
  ego driving environment.
- The default density should be `low` unless the images or structured object
  prior provide concrete vehicle evidence for `medium` or `high`.
- Do not hallucinate density: if no vehicles are visible and the structured
  object prior does not indicate vehicles, use `low`.
- Medium/high density must be backed by ego-relevant vehicle evidence. If the
  evidence note cannot name visible cars, trucks, buses, queued vehicles, or
  surrounding traffic that affects the ego driving environment, the density
  should be `low`.
- `low`: few or no visible vehicles, mostly open road.
- `medium`: multiple ego-relevant visible vehicles or moderate forward/nearby
  traffic, but not dense. A single truck/bus, a few parked roadside vehicles,
  or lateral construction vehicles usually remain `low` if the ego corridor is
  open.
- `high`: dense ego-relevant traffic, heavy queueing, crowded driving
  environment, or many surrounding vehicles that constrain ego. Do not use high
  unless visible/structured evidence clearly supports many vehicles.
- Vehicle density alone should rarely be a primary factor unless it directly
  constrains ego progress.

## Two-Wheelers

- `two_wheeler_presence=true` only if a bicycle, motorcycle, scooter, or
  two-wheeled rider is clearly visible in any front camera.
- Do not infer a two-wheeler from a pedestrian, sign, pole, stroller, barrier,
  cone, shadow, or ambiguous small object.
- It is usually contextual unless it directly affects the ego path.

## Primary Factors

- `primary_factors_prefill` must contain only the factors that directly justify
  the final action.
- Do not list every visible factor.
- Use `no_active_hazard` only when action is `go` and no visible factor requires
  `yield` or `stop`.
- Do not use `traffic_light_state` as a primary factor for a green-light normal
  driving case. Green allows progress; it does not by itself explain a required
  stop or yield.
- If action is `stop` or `yield`, primary factors must name the actual causal
  factor, such as `traffic_light_state`, `pedestrian_crossing_status`,
  `front_obstacle_presence`, or `adjacent_lane_blocked`.
- If a factor is visible but irrelevant, put it in contextual factors or mention
  it as non-controlling context in the evidence.

## Evidence and Notes

The `evidence` field should be detailed enough to become an English annotation
note later. Keep camera perspectives separated:

- `CAM_FRONT`: describe the ego lane, forward path, traffic light/sign status,
  front vehicles/obstacles, pedestrians, and required ego action.
- `CAM_FRONT_LEFT`: describe left-side vehicles, pedestrians, cones,
  construction, signals/signs, and whether they affect the ego path.
- `CAM_FRONT_RIGHT`: describe right-side vehicles, pedestrians, cones,
  construction, signals/signs, and whether they affect the ego path.

Always explicitly mention visible but non-controlling context when it could
confuse the annotator: off-path pedestrians, irrelevant red lights, parked vehicles,
distant vehicles, construction cones outside the path, workers outside the ego
corridor, or side traffic that does not control ego.

For causal-graph construction, every camera note should distinguish:

- Visible observations: actors, signals, signs, lane geometry, construction,
  occlusion, and traffic context that can be seen.
- Ego relevance: whether each observation controls, blocks, constrains, or is
  merely contextual for the ego path.
- Final causal link: why the primary factor does or does not change
  `go/yield/stop`.

Do not omit visible non-causal objects just because the final action is `go`;
put them in evidence or contextual events so the graph can represent
"observed but non-causal" context.

## Human Review Escalation

Flag uncertainty in `uncertainty_notes` when:

- The ego-controlling traffic light/sign is unclear.
- It is unclear whether a pedestrian is entering the ego path.
- It is unclear whether a vehicle/object is in the ego lane or merely lateral.
- The action is difficult to choose between `yield` and `stop`.
- Multiple factors conflict and scene type may be `mixed_interaction`.
- Image quality or camera coverage is insufficient.

## Consistency Checks

- If action is `go`, primary factors should usually be `["no_active_hazard"]`.
- If action is `stop` due to red light, scene type should usually be
  `traffic_light_interaction`.
- If action is `stop` due to STOP sign, scene type should usually be
  `traffic_sign_interaction`.
- If pedestrians are visible but not relevant, use
  `pedestrian_presence=true` and `pedestrian_crossing_status=none`.
- If a visible red/yellow/green light does not control ego, use
  `traffic_light_state=none` unless ego relevance is unclear.
- If a visible sign does not control ego, keep it out of primary factors.
  Evidence may still mention the sign as side-road, parking, pedestrian-only,
  background, or contextual.
- If `front_obstacle_presence=true`, the evidence must identify what blocks the
  ego path.
- If `adjacent_lane_blocked=true`, the evidence must identify what blocks or
  restricts the adjacent lane.
- If `vehicle_density` is medium/high, verify that the evidence is
  actually vehicle evidence. If the image/evidence contains no vehicles, medium
  or high density is a label error.
