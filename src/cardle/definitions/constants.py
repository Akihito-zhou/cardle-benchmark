"""Global definitions shared across adapters, models, and evaluators."""

ACTION_LABELS = ("go", "stop", "yield")
INTERVENTION_EFFECTS = ("must_change", "may_change", "no_change")
TRAFFIC_LIGHT_STATES = ("red", "yellow", "green", "unknown")
RISK_LEVELS = ("low", "medium", "high")
DECISION_NODE = "ego_action"

CORE_CAUSAL_VARIABLES = (
    "pedestrian_presence",
    "vehicle_density",
    "traffic_light_state",
    "traffic_sign_state",
    "front_obstacle_presence",
    "scene_location",
    "two_wheeler_presence",
    "drivable_space_risk",
)

PRIMARY_FACTOR_KEYS = ("ped", "veh", "tl_red", "tl_yellow", "obs")

DEFAULT_SENSOR_CHANNELS = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "LIDAR_TOP",
)

FRONT_CAMERA_CHANNELS = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
)

PREFILL_VARIABLE_KEYS = (
    "pedestrian_presence",
    "pedestrian_crossing_status",
    "traffic_light_state",
    "traffic_sign_state",
    "front_obstacle_presence",
    "adjacent_lane_blocked",
    "vehicle_density",
    "two_wheeler_presence",
)

PEDESTRIAN_PREFIX = "human.pedestrian"
VEHICLE_PREFIX = "vehicle."
BICYCLE_PREFIX = "vehicle.bicycle"
MOTORCYCLE_PREFIX = "vehicle.motorcycle"
BARRIER_PREFIX = "movable_object.barrier"
