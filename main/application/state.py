"""Column layouts shared by the simulator (torch) and the learner (JAX)."""

# One rover's compact state: everything the actor and critic inputs are rebuilt from.
# pose = x, y (m, arena frame), yaw; vel = forward, lateral (m/s, body frame), yaw rate (rad/s);
# rssi = the last N readings, oldest first; count = how many of them are filled.


def state_slices(history, beams):
    out, start = {}, 0
    for name, width in (
        ("pose", 3),
        ("vel", 3),
        ("scan", beams),
        ("rssi", history),
        ("count", 1),
        ("layout", 1),
        ("goal", 1),
        ("base", 1),
        ("friction", 1),
    ):
        out[name] = slice(start, start + width)
        start += width
    return out, start


# One rover's log line per control step (before any reset).
RECORD = (
    "x",
    "y",
    "yaw",
    "v",
    "v_side",
    "w",
    "v_cmd",
    "w_cmd",
    "tilt",
    "rssi_true",
    "rssi",
    "distance",
    "force",
    "r_goal",
    "r_progress",
    "r_time",
    "r_outage",
    "r_collision",
    "success",
    "collision",
    "timeout",
    "t",
    "layout",
    "goal",
    "start",
    "base",
    "friction",
)
REWARD_TERMS = ("r_goal", "r_progress", "r_time", "r_outage", "r_collision")
COL = {name: i for i, name in enumerate(RECORD)}

# One episode's start conditions, drawn by the learner's random streams.
EPISODE = ("layout", "goal", "start", "base", "yaw", "friction")
