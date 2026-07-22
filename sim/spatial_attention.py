"""Target-relative neck animation overlays for spatially aware actions.

The BVH files stay unchanged. Confirmed frame windows provide a smooth attention
weight, and the authored fixed look direction is replaced with the current 3D
face target. Pitch/roll/yaw expression residuals and all ear channels remain.
"""

import math

import numpy as np

try:
    from sim.bvh_motion import JOINT_LIMITS, JOINT_NAMES
except ImportError:
    from bvh_motion import JOINT_LIMITS, JOINT_NAMES


PITCH_INDEX = JOINT_NAMES.index("pitch_link")
YAW_INDEX = JOINT_NAMES.index("yaw_link")
QUIET_COMPANION_CODE = "M4U0I1E1"

TARGET_FILTER_SECONDS = 0.35
MAX_TARGET_PITCH_DEG = 22.0
MAX_TARGET_YAW_DEG = 25.0
SEARCH_CENTER_EPSILON_DEG = 3.0
SEARCH_FALLBACK_AWAY_YAW_DEG = 10.0

# The fixed target direction authored into each BVH. The runtime look direction
# replaces this baseline while the frame mask is active.
AUTHORED_TARGET_YAW_DEG = {
    "M1U0I1E1": -10.0,
    # M1U0I1E0 aliases the M2U0I0E0 BVH in action_motion_library.py.
    "M1U0I1E0": -10.0,
    "M2U0I0E0": -10.0,
    "M2U0I0E1": -10.0,
    "M2U0I1E0": -10.0,
    "M2U0I1E1": 0.0,
    "M2U1I1E0": -10.0,
    "M2U1I1E1": -10.0,
    "M4U1I1E0": -10.0,
    "M4U0I1E0": 10.0,
    QUIET_COMPANION_CODE: 0.0,
}

# These are source-animation directions, not robot calibration offsets. Most
# clips begin at the BVH reference yaw (~0.25 deg). The guarded-peek clip turns
# away to ~5.25 deg before making smaller looks back toward the authored target.
SOURCE_NEUTRAL_YAW_DEG = 0.25
GUARDED_PEEK_AWAY_YAW_DEG = 5.25

SOURCE_TURN_RANGES = {
    ("M1U0I1E1", "single"): (
        (10.0, 27.0),
        (103.0, 120.0),
        (130.0, 147.0),
        (223.0, 240.0),
    ),
    ("M2U0I0E0", "single"): ((80.0, 95.0), (125.0, 140.0)),
    ("M2U0I0E1", "single"): ((80.0, 100.0), (130.0, 171.0)),
    ("M2U1I1E1", "single"): ((0.0, 9.0), (116.0, 137.0)),
    ("M4U1I1E0", "single"): ((106.0, 152.0), (316.0, 459.0)),
}


def _bezier_alpha(value):
    value = min(max(float(value), 0.0), 1.0)
    return value * value * (3.0 - 2.0 * value)


def _ramp(frame, start, end):
    if end <= start:
        return 1.0 if frame >= end else 0.0
    return _bezier_alpha((frame - start) / (end - start))


def _window_weight(frame, enter_start, enter_end, exit_start, exit_end):
    if frame < enter_start or frame > exit_end:
        return 0.0
    if frame <= enter_end:
        return _ramp(frame, enter_start, enter_end)
    if frame < exit_start:
        return 1.0
    return 1.0 - _ramp(frame, exit_start, exit_end)


def _segment_fade_out(frame, frame_count):
    if frame_count <= 1:
        return 0.0
    return 1.0 - _bezier_alpha(frame / (frame_count - 1))


def _in_any_range(frame, ranges):
    return any(start <= frame <= end for start, end in ranges)


def _source_yaw_engagement(source_yaw, code, away_yaw_deg=SOURCE_NEUTRAL_YAW_DEG):
    """Amount of the source yaw currently devoted to looking at its target."""
    source_yaw_deg = float(np.rad2deg(source_yaw))
    target_yaw_deg = AUTHORED_TARGET_YAW_DEG[code]
    span = away_yaw_deg - target_yaw_deg
    if abs(span) < 1e-9:
        return 1.0
    return float(np.clip((away_yaw_deg - source_yaw_deg) / span, 0.0, 1.0))


def attention_weight_for_context(context):
    """Return the confirmed target-alignment weight for a playback context."""
    if not context:
        return 0.0
    code = context.get("code")
    phase = context.get("phase")
    frame = context.get("frame")
    frame_count = int(context.get("frame_count") or 0)
    if frame is None or code not in AUTHORED_TARGET_YAW_DEG:
        return 0.0
    frame = float(frame)

    if code == "M1U0I1E1" and phase == "single":
        # The second invitation beat repeats the confirmed first beat +120 frames.
        return max(
            _window_weight(frame, 10.0, 27.0, 103.0, 120.0),
            _window_weight(frame, 130.0, 147.0, 223.0, 240.0),
        )
    # 温和找人由控制器按“背向扫描 -> 转向 -> 锁定人脸 -> 回正”的帧段
    # 重定向，不能把整段一律替换成人脸朝向。
    if code == "M1U0I1E0" and phase == "single":
        return 0.0
    if code == "M2U0I0E0" and phase == "single":
        return _window_weight(frame, 80.0, 95.0, 125.0, 140.0)
    if code == "M2U0I0E1" and phase == "single":
        return _window_weight(frame, 80.0, 100.0, 130.0, 171.0)
    if code == "M2U0I1E0" and phase == "single":
        # 原BVH的41~64帧把头从中性转到约-10°的侧倾朝向，64~145帧
        # 保持该朝向，146~194帧回正。把这条固定朝向重定向到实时人脸
        # 目标，进出都沿原有节奏平滑混合，耳朵和侧倾表达保持不变。
        return _window_weight(frame, 40.0, 64.0, 145.0, 194.0)
    if code == "M2U0I1E1":
        if phase in ("entry", "loop"):
            return 1.0
        if phase == "exit":
            return _segment_fade_out(frame, frame_count)
    if code == "M2U1I1E0":
        if phase == "entry":
            return max(
                _window_weight(frame, 0.0, 13.0, 31.0, 36.0),
                _window_weight(frame, 48.0, 48.0, 68.0, 72.0),
                _ramp(frame, 87.0, max(frame_count - 1, 87.0)),
            )
        if phase == "loop":
            return 1.0
        if phase == "exit":
            return _segment_fade_out(frame, frame_count)
    if code == "M2U1I1E1" and phase == "single":
        return _window_weight(frame, 0.0, 9.0, 116.0, 137.0)
    if code == "M4U1I1E0" and phase == "single":
        return max(
            _window_weight(frame, 106.0, 115.0, 116.0, 152.0),
            _window_weight(frame, 316.0, 325.0, 326.0, 459.0),
        )
    if code == "M4U0I1E0" and phase == "exit":
        return _window_weight(frame, 43.0, 48.0, 55.0, 67.0)
    if code == QUIET_COMPANION_CODE:
        if phase in ("entry", "loop"):
            return 1.0
        if phase == "exit":
            return _segment_fade_out(frame, frame_count)
    return 0.0


def _pose_attention_weight(context, source_yaw):
    """Resolve a task mask into the exact source-animation turn progress.

    Frame boundaries decide which motion is task-oriented. Inside turn/turn-away
    intervals, source yaw supplies the progress, so an authored turn-away is not
    accidentally translated as if it were still locked on the target.
    """
    nominal = attention_weight_for_context(context)
    if not context or context.get("frame") is None:
        return nominal

    code = context.get("code")
    phase = context.get("phase")
    frame = float(context["frame"])

    if code == "M2U1I1E0":
        if phase == "entry":
            if 0.0 <= frame <= 13.0 or 31.0 < frame <= 36.0:
                return _source_yaw_engagement(source_yaw, code)
            if 13.0 < frame <= 31.0:
                return 1.0
            if 48.0 <= frame <= 72.0 or frame >= 87.0:
                return _source_yaw_engagement(
                    source_yaw, code, GUARDED_PEEK_AWAY_YAW_DEG
                )
            return 0.0
        if phase == "loop":
            return _source_yaw_engagement(
                source_yaw, code, GUARDED_PEEK_AWAY_YAW_DEG
            )
        if phase == "exit":
            return nominal * _source_yaw_engagement(
                source_yaw, code, GUARDED_PEEK_AWAY_YAW_DEG
            )
        return 0.0

    ranges = SOURCE_TURN_RANGES.get((code, phase), ())
    if _in_any_range(frame, ranges):
        return _source_yaw_engagement(source_yaw, code)
    return nominal


def look_angles_from_vector(relative_position):
    """Convert a target vector in robot-base coordinates to pitch/yaw joints.

    Robot forward is +X. The URDF pitch axis is -Y (positive looks up), and the
    yaw axis is -Z (positive turns toward -Y).
    """
    x, y, z = (float(value) for value in relative_position)
    horizontal = math.hypot(x, y)
    if horizontal < 1e-9 and abs(z) < 1e-9:
        return 0.0, 0.0
    pitch = math.atan2(z, max(horizontal, 1e-9))
    yaw = -math.atan2(y, x)
    pitch = float(np.clip(pitch, np.deg2rad(-MAX_TARGET_PITCH_DEG),
                          np.deg2rad(MAX_TARGET_PITCH_DEG)))
    yaw = float(np.clip(yaw, np.deg2rad(-MAX_TARGET_YAW_DEG),
                        np.deg2rad(MAX_TARGET_YAW_DEG)))
    return pitch, yaw


class SpatialAttentionController:
    """Smooths a 3D face target and overlays it on confirmed action windows."""

    def __init__(self, enabled=True, random_seed=7):
        self.enabled = bool(enabled)
        self._rng = np.random.default_rng(random_seed)
        self._target_pitch = 0.0
        self._target_yaw = 0.0
        self._filtered_pitch = 0.0
        self._filtered_yaw = 0.0
        self._last_target_time = None
        self._last_code = None
        self._quiet_phase = "face"
        self._quiet_phase_start = 0.0
        self._quiet_phase_duration = 0.0
        self._quiet_offset = np.zeros(2, dtype=np.float64)
        self._last_debug = {
            "enabled": self.enabled,
            "mode": "off",
            "weight": 0.0,
            "frame": None,
            "pitch_deg": 0.0,
            "yaw_deg": 0.0,
        }

    def update_target_vector(self, relative_position, now):
        pitch, yaw = look_angles_from_vector(relative_position)
        self._target_pitch = pitch
        self._target_yaw = yaw
        if self._last_target_time is None:
            self._filtered_pitch = pitch
            self._filtered_yaw = yaw
            self._last_target_time = float(now)
            return
        dt = max(float(now) - self._last_target_time, 0.0)
        self._last_target_time = float(now)
        alpha = 1.0 - math.exp(-dt / TARGET_FILTER_SECONDS) if dt > 0.0 else 0.0
        self._filtered_pitch += alpha * (pitch - self._filtered_pitch)
        self._filtered_yaw += alpha * (yaw - self._filtered_yaw)

    def _start_quiet_phase(self, phase, now):
        self._quiet_phase = phase
        self._quiet_phase_start = float(now)
        if phase == "face":
            self._quiet_phase_duration = float(self._rng.uniform(4.0, 8.0))
            self._quiet_offset[:] = 0.0
        elif phase == "drift_away":
            self._quiet_phase_duration = float(self._rng.uniform(2.5, 4.0))
            yaw_mag = float(self._rng.uniform(8.0, 15.0))
            yaw_sign = -1.0 if self._rng.random() < 0.5 else 1.0
            self._quiet_offset = np.deg2rad([
                float(self._rng.uniform(-6.0, 6.0)), yaw_sign * yaw_mag
            ])
        elif phase == "away":
            self._quiet_phase_duration = float(self._rng.uniform(3.0, 7.0))
        else:
            self._quiet_phase_duration = float(self._rng.uniform(2.5, 4.0))

    def _quiet_attention_offset(self, now):
        now = float(now)
        while now - self._quiet_phase_start >= self._quiet_phase_duration:
            transition_time = self._quiet_phase_start + self._quiet_phase_duration
            next_phase = {
                "face": "drift_away",
                "drift_away": "away",
                "away": "drift_back",
                "drift_back": "face",
            }[self._quiet_phase]
            self._start_quiet_phase(next_phase, transition_time)

        elapsed = now - self._quiet_phase_start
        u = elapsed / max(self._quiet_phase_duration, 1e-9)
        if self._quiet_phase == "face":
            return np.zeros(2, dtype=np.float64)
        if self._quiet_phase == "drift_away":
            return _bezier_alpha(u) * self._quiet_offset
        if self._quiet_phase == "away":
            return self._quiet_offset.copy()
        return (1.0 - _bezier_alpha(u)) * self._quiet_offset

    def _modify_gentle_search_pose(self, targets, context):
        """Retarget 温和找人 while keeping its authored ear/tilt performance.

        The source clip scans its first side, turns across while briefly
        listening, then observes the other side.  Runtime target direction
        assigns the first scan to the side opposite the face and the second
        observation to the face itself.
        """
        frame = float(context["frame"])
        source_pitch = float(targets[PITCH_INDEX])
        source_yaw = float(targets[YAW_INDEX])
        face_pitch = self._filtered_pitch
        face_yaw = self._filtered_yaw
        if abs(face_yaw) < np.deg2rad(SEARCH_CENTER_EPSILON_DEG):
            away_yaw = np.deg2rad(SEARCH_FALLBACK_AWAY_YAW_DEG)
        else:
            away_yaw = -face_yaw

        if frame <= 32.0:
            # Start from the source pose, then settle on the face-opposite
            # side before the authored listening beat begins.
            weight = _ramp(frame, 0.0, 24.0)
            targets[YAW_INDEX] = (1.0 - weight) * source_yaw + weight * away_yaw
            pitch_weight = 0.0
            mode = "search-away"
        elif frame <= 51.0:
            # The closed-eye/listening beat is the deliberate reorientation.
            weight = _ramp(frame, 33.0, 51.0)
            targets[YAW_INDEX] = (1.0 - weight) * away_yaw + weight * face_yaw
            pitch_weight = weight
            mode = "search-turn-to-face"
        elif frame <= 112.0:
            targets[YAW_INDEX] = face_yaw
            pitch_weight = 1.0
            mode = "search-face-lock"
        else:
            # Preserve the authored return-to-neutral ending.
            release = _ramp(frame, 112.0, 141.0)
            targets[YAW_INDEX] = (1.0 - release) * face_yaw + release * source_yaw
            pitch_weight = 1.0 - release
            mode = "search-release"

        targets[PITCH_INDEX] = source_pitch + pitch_weight * face_pitch
        lowers = np.array([JOINT_LIMITS[name][0] for name in JOINT_NAMES])
        uppers = np.array([JOINT_LIMITS[name][1] for name in JOINT_NAMES])
        targets = np.clip(targets, lowers, uppers)
        self._last_debug = {
            "enabled": self.enabled,
            "mode": mode,
            "weight": float(pitch_weight),
            "frame": context.get("frame"),
            "phase": context.get("phase"),
            "pitch_deg": float(np.rad2deg(face_pitch)),
            "yaw_deg": float(np.rad2deg(face_yaw)),
        }
        return targets

    def modify_pose(self, targets, context, now):
        targets = np.asarray(targets, dtype=np.float64).copy()
        code = context.get("code") if context else None
        if code != self._last_code:
            if code == QUIET_COMPANION_CODE:
                self._start_quiet_phase("face", now)
            self._last_code = code

        if (
            self.enabled
            and code == "M1U0I1E0"
            and context.get("phase") == "single"
            and context.get("frame") is not None
        ):
            return self._modify_gentle_search_pose(targets, context)

        weight = (
            _pose_attention_weight(context, targets[YAW_INDEX])
            if self.enabled else 0.0
        )
        offset = np.zeros(2, dtype=np.float64)
        mode = "off"
        if weight > 0.0:
            mode = "track"
            if code == QUIET_COMPANION_CODE:
                offset = self._quiet_attention_offset(now)
                mode = self._quiet_phase

            authored_yaw = np.deg2rad(AUTHORED_TARGET_YAW_DEG[code])
            desired_pitch = self._filtered_pitch + offset[0]
            desired_yaw = self._filtered_yaw + offset[1]
            targets[PITCH_INDEX] += weight * desired_pitch
            targets[YAW_INDEX] += weight * (desired_yaw - authored_yaw)

        lowers = np.array([JOINT_LIMITS[name][0] for name in JOINT_NAMES])
        uppers = np.array([JOINT_LIMITS[name][1] for name in JOINT_NAMES])
        targets = np.clip(targets, lowers, uppers)
        self._last_debug = {
            "enabled": self.enabled,
            "mode": mode,
            "weight": float(weight),
            "frame": context.get("frame") if context else None,
            "phase": context.get("phase") if context else None,
            "pitch_deg": float(np.rad2deg(self._filtered_pitch + offset[0])),
            "yaw_deg": float(np.rad2deg(self._filtered_yaw + offset[1])),
        }
        return targets

    def debug_state(self):
        return dict(self._last_debug)
