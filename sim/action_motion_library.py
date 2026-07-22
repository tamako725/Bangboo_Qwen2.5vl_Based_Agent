"""
动作库：把 decision_engine 输出的 action_code 映射成7关节目标轨迹（纯numpy，无Isaac依赖）。

当前动画映射（assets/motion/动画/）：
    三段式：M4U0I0E1 待机       M4U0I0E0 睡觉        M4U0I1E0 半梦半醒
           M4U0I1E1 安静陪伴
           M2U0I1E1 开心撒娇热烈欢迎  M2U1I0E1 受惊生气抗议
           M2U1I1E0 戒备偷看
    连贯动画：M1U0I1E0 温和找人  M1U0I1E1 主动邀请关注  M2U0I0E0 低强度接收
             M2U0I0E1 短促确认      M2U1I1E1 害羞慌张
             M4U1I1E0 装睡偷看
    每组动画 = 渐入(entry) + 循环(loop) + 渐出(exit) 三段，相位状态机：
        切入 -> 播一遍渐入 -> 无缝进入循环（资产的段边界帧是连续的）
        循环 -> 在loop段内部裁切出首尾闭合周期播放，避免回绕跳变
        连贯动画 -> 播完整段后自动贝塞尔切回待机；同一个外部动作码保持不变时不会重复触发
        切出 -> 先播完渐出，再混合到下一个动作（这段等待里如果决策又变了，
               以最新的目标为准）
        任意动作 -> 半梦半醒 使用5s贝塞尔收束：从切换瞬间的当前轨迹连续采样，
               逐步收小旧动作幅度，同时叠加半梦半醒渐入。
        SAFETY_OVERRIDE/COMMAND_STOP 是打断语义，跳过渐出立即切换(0.15s快速混合)
    所有BVH段的相对旋转都以"待机渐入第0帧"为全局静止基准（循环/渐出段的
    第0帧在动作中段，不能各用各的，见bvh_motion.load_reference）。

其余 19 种动作母型 + 2个特殊通道：固定姿态占位，按 M/E/U/I 语义规则生成
（见 _generate_pose），POSE_OVERRIDES 可逐个精调。有新动画资产后往
MOTION_GROUPS 或 SINGLE_MOTIONS 里加一个条目即可接入。

切换混合：任何切换都从"切换瞬间正在输出的目标"做三次贝塞尔缓动到新目标
（默认0.4s，紧急通道0.15s），保证目标序列无跳变；entry->loop 通常
靠资产本身的帧连续性衔接，若loop裁切起点不在原始第0帧则加0.15s短混合。

自检：python sim/action_motion_library.py
"""

import os

import numpy as np

try:
    from sim.bvh_motion import (JOINT_NAMES, JOINT_LIMITS, JOINT_NEUTRAL, NEUTRAL_POSE,
                                MOTION_DIR, REFERENCE_BVH, load_bvh_motion, load_reference)
except ImportError:
    from bvh_motion import (JOINT_NAMES, JOINT_LIMITS, JOINT_NEUTRAL, NEUTRAL_POSE,
                            MOTION_DIR, REFERENCE_BVH, load_bvh_motion, load_reference)

DEFAULT_BLEND_SECONDS = 0.4
URGENT_BLEND_SECONDS = 0.15
MAX_JOINT_SPEED_DEG_PER_SEC = 120.0
# 用户要求逐帧保持原始 BVH 的动作。此列表中的动作仍在切入时使用既有混合，
# 但进入动作后不再经过速度限制器，确保源帧节奏和幅度原样保留。
RAW_BVH_CODES = ("M2U0I1E0",)
URGENT_CODES = ("SAFETY_OVERRIDE", "COMMAND_STOP")
LOOP_CROP_SEAM_THRESHOLD_DEG = 0.05
LOOP_CROP_MIN_SECONDS = 0.8
LOOP_ENTRY_BLEND_THRESHOLD_DEG = 0.5
LOOP_ENTRY_BLEND_SECONDS = 0.15
BLEND_BEZIER_P1 = 0.0
BLEND_BEZIER_P2 = 1.0
SLEEP_CODE = "M4U0I0E0"
HALF_AWAKE_CODE = "M4U0I1E0"
TO_HALF_AWAKE_SECONDS = 5.0
TO_HALF_AWAKE_PHASE = "to_half_awake"
AUTO_IDLE_CODE = "M4U0I0E1"

# 三段式动画资产目录（相对MOTION_DIR）：code -> (目录, 渐入, 循环, 渐出)
MOTION_GROUPS = {
    "M4U0I0E1": ("M4-U0-I0-E1 常态待机循环",
                 "邦布M4-U0-I0-E1待机渐入状态0~5帧.bvh",
                 "邦布M4-U0-I0-E1待机循环状态5~117帧.bvh",
                 "邦布M4-U0-I0-E1待机渐出状态117~122帧.bvh"),
    "M4U0I0E0": ("M4-U0-I0-E0 睡觉",
                 "邦布M4-I0-U0-E0动画第0~22帧（改过）.bvh",
                 "邦布M4-I0-U0-E0动画第22~208帧（改过）.bvh",
                 "邦布M4-I0-U0-E0动画第208~240帧（改过）.bvh"),
    "M4U0I1E0": ("M4-U0-I1-E0 半梦半醒",
                 "邦布M4-U0-I1-E0动画0~110帧.bvh",
                 "邦布M4-U0-I1-E0动画110~287帧.bvh",
                 "邦布M4-U0-I1-E0动画287~354帧.bvh"),
    "M4U0I1E1": ("M4-U0-I1-E1 小幅度待机循环",
                 "邦布M4-U0-I1-E1动画0~10帧.bvh",
                 "邦布M4-U0-I1-E1动画10~150帧.bvh",
                 "邦布M4-U0-I1-E1动画150~160帧.bvh"),
    "M2U0I1E1": ("M2-U0-I1-E1 开心撒娇、热烈欢迎",
                 "邦布M2-U0-I1-E1动画0~20帧.bvh",
                 "邦布M2-U0-I1-E1动画20~72帧.bvh",
                 "邦布M2-U0-I1-E1动画72~91帧.bvh"),
    "M2U1I0E1": ("M2-U1-I0-E1 受到惊吓、生气抗议",
                 "邦布M2-U1-I0-E1渐入动画0~50帧.bvh",
                 "邦布M2-U1-I0-E1循环动画50~86帧.bvh",
                 "邦布M2-U1-I0-E1渐出动画86~115帧.bvh"),
    "M2U1I1E0": ("M2-U1-I1-E0 戒备偷看",
                 "邦布M2-U1-I1-E0渐入动画0~113帧.bvh",
                 "邦布M2-U1-I1-E0循环动画113~173帧.bvh",
                 "邦布M2-U1-I1-E0渐出动画173~203帧.bvh"),
}

# 单段连贯动画：code -> (目录, 文件)。播放完整段后自动回到待机，不做loop回绕。
SINGLE_MOTIONS = {
    "M1U0I1E1": ("M1-U0-I1-E1 主动邀请关注", "邦布M1-U0-I1-E1动画.bvh"),
    "M2U0I0E0": ("M2-U0-I0-E0 低强度接收", "邦布M2-U0-I0-E0动画.bvh"),
    "M2U0I0E1": ("M2-U0-I0-E1 短促确认", "邦布M2-U0-I0-E1动画.bvh"),
    "M2U0I1E0": ("M2-U0-I1-E0 温柔回应", "邦布M2-U0-I1-E0动画.bvh"),
    "M2U1I1E1": ("M2-U1-I1-E1 害羞慌张", "邦布M2-U1-I1-E1动画.bvh"),
    "M4U1I1E0": ("M4-U1-I1-E0 装睡偷看", "邦布M4-U1-I1-E0动画.bvh"),
}

# 单段动画的有效表演帧。M1U0I1E0 的源 BVH 共251帧，但第142帧之后已经是零位
# 静止填充；只播放0~141帧，保证其本体动作和屏幕表情帧表严格同步。
TRIMMED_SINGLE_MOTIONS = {
    "M1U0I1E0": ("M1-U0-I1-E0 温和找人", "邦布M1-U0-I1-E0动画.bvh", 142),  # end-exclusive
}

# 为后续确实存在“原始单 BVH 内部已划分循环段”的动作预留扩展点。温柔回应
# 必须完整播放交付 BVH，不能在此切帧或重新编排。
SPLIT_SINGLE_MOTIONS = {}

# 没有专属 BVH 的动作使用经语义复核的同类已接入动画，避免在查看器中退化为
# 固定姿态。M1U1I1E0 的“害羞偷看”复用 M2U1I1E0 的“戒备偷看”循环资产。
MOTION_ALIASES = {"M1U1I1E0": "M2U1I1E0"}

# 姿态用5个"语义角度"描述（度）：[头pitch, 头roll, 头yaw, 耳pitch, 耳roll]
# 头部三项就是脖子关节角(中性位=0)；耳朵两项是基于URDF零位的左耳语义偏移，
# ±45度对应当前方向的可用限位余量，右耳自动按镜像限位取反。
# 想精调某个动作，在这里加条目。
POSE_OVERRIDES = {
    # 安全事件：头回中低下，耳朵完全垂下（"瘫软保护"姿态）
    "SAFETY_OVERRIDE": [20.0, 0.0, 0.0, -45.0, -20.0],
    # 语音喊停：立正回中，耳朵竖直（"收到指令"姿态）
    "COMMAND_STOP": [0.0, 0.0, 0.0, 25.0, 10.0],
}

# 耳朵语义方向的全局符号：+1表示"语义正=关节角在中性位以上(朝限位upper)"。
# 仿真里如果发现"竖起/垂下"整体反了，把它改成-1即可。
EAR_POSE_SIGN = 1.0
EAR_SEMANTIC_FULL_DEG = 45.0  # 语义耳朵角度±45度 <-> 当前方向可用限位余量满幅


def _generate_pose(code):
    """
    按 M/E/U/I 语义生成一个固定姿态（5个语义角度，度，见POSE_OVERRIDES注释）。
    规则（每一项都能在切换时产生可见差异）：
        M通道 -> 头部基调:
            M1(环境探索): 头微抬+侧转(找东西的样子)
            M2(直接互动): 头抬起正对前方(看用户)
            M3(接触反馈): 头侧倾(蹭的样子)
            M4(空闲):     头下垂
        U位(不安=1): 头往下缩一点 + 耳朵向后压
        E位(高唤醒=1): 耳朵竖起; E=0耳朵放松下垂
        I位(意愿=1): 头部动作幅度加大(更投入); I=0幅度减半(收着)
    """
    m = code[1]          # '1'~'4'
    u = code[3] == "1"
    i = code[5] == "1"
    e = code[7] == "1"

    pitch, roll, yaw = 0.0, 0.0, 0.0
    if m == "1":
        pitch, yaw = -8.0, 25.0
    elif m == "2":
        pitch, yaw = -15.0, 0.0
    elif m == "3":
        pitch, roll = -5.0, 18.0
    elif m == "4":
        pitch = 15.0

    if u:
        pitch += 12.0   # 缩头(往下收)
        yaw *= 0.5

    scale = 1.0 if i else 0.55
    pitch, roll, yaw = pitch * scale, roll * scale, yaw * scale

    if i:
        roll += 8.0  # 意愿位=1：轻微歪头，"感兴趣/投入"的可见标记

    # 耳朵：E位决定竖起/下垂，U位向后压
    if e:
        ear_pitch = 20.0
        ear_roll = 8.0
    else:
        ear_pitch = -15.0
        ear_roll = -5.0
    if u:
        ear_pitch -= 25.0

    return [pitch, roll, yaw, ear_pitch, ear_roll]


def _all_action_codes():
    codes = []
    for m in "1234":
        for u in "01":
            for i in "01":
                for e in "01":
                    codes.append(f"M{m}U{u}I{i}E{e}")
    return codes + list(URGENT_CODES)


def _semantic_to_joints(deg5):
    """5个语义角度(度) -> 7个关节角(弧度)。
    耳朵：URDF零位 + 语义偏移按当前方向可用限位余量缩放，右耳=-左耳。"""
    head = np.deg2rad(np.array(deg5[:3], dtype=np.float64))
    ear_pitch_frac = EAR_POSE_SIGN * deg5[3] / EAR_SEMANTIC_FULL_DEG
    ear_roll_frac = EAR_POSE_SIGN * deg5[4] / EAR_SEMANTIC_FULL_DEG

    joints = np.zeros(len(JOINT_NAMES))
    joints[:3] = head
    for idx, name, frac, mirror in (
        (3, "leftear_pitch_link", ear_pitch_frac, 1.0),
        (4, "leftear_roll_link", ear_roll_frac, 1.0),
        (5, "rightear_pitch_link", ear_pitch_frac, -1.0),
        (6, "rightear_roll_link", ear_roll_frac, -1.0),
    ):
        lo, hi = JOINT_LIMITS[name]
        neutral = JOINT_NEUTRAL[name]
        signed_frac = mirror * frac
        span = (hi - neutral) if signed_frac >= 0.0 else (neutral - lo)
        joints[idx] = neutral + signed_frac * span
    return joints


def _bezier_blend_alpha(u):
    """三次贝塞尔权重，P0=0, P1=0, P2=1, P3=1。"""
    u = min(max(float(u), 0.0), 1.0)
    omt = 1.0 - u
    return (3.0 * omt * omt * u * BLEND_BEZIER_P1
            + 3.0 * omt * u * u * BLEND_BEZIER_P2
            + u * u * u)


def _build_pose_table():
    lowers = np.array([JOINT_LIMITS[nm][0] for nm in JOINT_NAMES])
    uppers = np.array([JOINT_LIMITS[nm][1] for nm in JOINT_NAMES])
    table = {}
    for code in _all_action_codes():
        deg5 = POSE_OVERRIDES.get(code) or _generate_pose(code)
        table[code] = np.clip(_semantic_to_joints(deg5), lowers, uppers)
    return table


class _Segment:
    """一段BVH轨迹，支持按时刻采样(帧间线性插值)"""

    def __init__(self, motion):
        self.frames = motion["targets"]     # (N,7)
        self.fps = motion["fps"]
        self.n = self.frames.shape[0]
        self.duration = motion["duration"]
        self.source_loop_seam_deg = 0.0
        self.loop_crop_start = 0
        self.loop_crop_end = max(0, self.n - 1)
        self.loop_seam_deg = 0.0
        self.loop_period = self.duration
        if self.n > 1:
            self.source_loop_seam_deg = self._seam_deg(0, self.n - 1)
            self.loop_crop_start, self.loop_crop_end, self.loop_seam_deg = self._find_loop_crop()
            self.loop_period = (self.loop_crop_end - self.loop_crop_start) / self.fps
        if self.loop_crop_end > self.loop_crop_start:
            loop_frames = self.frames[self.loop_crop_start:self.loop_crop_end]
        else:
            loop_frames = self.frames[self.loop_crop_start:self.loop_crop_start + 1]
        self.loop_center = loop_frames.mean(axis=0)

    @property
    def uses_loop_crop(self):
        return self.loop_crop_start != 0 or self.loop_crop_end != self.n - 1

    def _seam_deg(self, i, j):
        return float(np.rad2deg(np.abs(self.frames[j] - self.frames[i]).max()))

    def _find_loop_crop(self):
        if self.n <= 1:
            return 0, 0, 0.0
        full = (0, self.n - 1, self.source_loop_seam_deg)
        if self.source_loop_seam_deg <= LOOP_CROP_SEAM_THRESHOLD_DEG:
            return full

        min_sep = min(self.n - 1, max(2, int(LOOP_CROP_MIN_SECONDS * self.fps)))
        candidates = []
        for start in range(0, self.n - 1):
            for end in range(start + min_sep, self.n):
                seam = self._seam_deg(start, end)
                if seam <= LOOP_CROP_SEAM_THRESHOLD_DEG:
                    candidates.append((-(end - start), start, seam, end))
        if candidates:
            neg_len, start, seam, end = min(candidates)
            return start, end, seam

        best = None
        for start in range(0, self.n - 1):
            for end in range(start + min_sep, self.n):
                seam = self._seam_deg(start, end)
                key = (seam, -(end - start), start, end)
                if best is None or key < best:
                    best = key
        if best is None:
            return full
        seam, neg_len, start, end = best
        return start, end, seam

    def _sample_pos(self, pos):
        if self.n <= 1:
            return self.frames[0]
        pos = min(max(pos, 0.0), self.n - 1)
        f0 = int(pos)
        f1 = min(f0 + 1, self.n - 1)
        alpha = pos - f0
        return (1 - alpha) * self.frames[f0] + alpha * self.frames[f1]

    def sample(self, t, loop=False):
        if self.n <= 1:
            return self.frames[0]

        return self._sample_pos(self.frame_position(t, loop=loop))

    def frame_position(self, t, loop=False):
        """Return the local floating-point frame used by sample()."""
        if self.n <= 1:
            return 0.0

        pos = max(float(t), 0.0) * self.fps
        if not loop:
            return min(pos, self.n - 1)
        period_frames = self.loop_crop_end - self.loop_crop_start
        if period_frames <= 0:
            return float(self.loop_crop_start)
        return float(self.loop_crop_start + (pos % period_frames))


class _AnimatedMotion:
    def __init__(self, entry, loop, exit_, kind="loop", has_exit=True):
        self.entry = _Segment(entry)
        self.loop = _Segment(loop)
        self.exit = _Segment(exit_)
        self.kind = kind
        self.has_exit = has_exit
        self.entry_loop_gap_deg = float(
            np.rad2deg(np.abs(self.loop.sample(0.0, loop=True) - self.entry.frames[-1]).max())
        )
        self.needs_entry_loop_blend = self.entry_loop_gap_deg > LOOP_ENTRY_BLEND_THRESHOLD_DEG

    @property
    def is_single(self):
        return self.kind == "single"

    @classmethod
    def single(cls, motion):
        hold = {
            "targets": motion["targets"][-1:].copy(),
            "fps": motion["fps"],
            "duration": 0.0,
            "clipped_frames": 0,
        }
        return cls(motion, hold, hold, kind="single", has_exit=False)


def _load_motion_groups():
    ref = load_reference(REFERENCE_BVH)
    motions = {}
    for code, (folder, entry_f, loop_f, exit_f) in MOTION_GROUPS.items():
        base = os.path.join(MOTION_DIR, folder)
        motions[code] = _AnimatedMotion(
            load_bvh_motion(os.path.join(base, entry_f), reference=ref),
            load_bvh_motion(os.path.join(base, loop_f), reference=ref),
            load_bvh_motion(os.path.join(base, exit_f), reference=ref),
        )
    for code, (folder, file_name) in SINGLE_MOTIONS.items():
        base = os.path.join(MOTION_DIR, folder)
        motions[code] = _AnimatedMotion.single(
            load_bvh_motion(os.path.join(base, file_name), reference=ref)
        )
    for code, (folder, file_name, end_frame) in TRIMMED_SINGLE_MOTIONS.items():
        base = os.path.join(MOTION_DIR, folder)
        full_motion = load_bvh_motion(os.path.join(base, file_name), reference=ref)
        if not 1 < end_frame <= len(full_motion["targets"]):
            raise ValueError(f"{code} 的有效表演帧范围无效")
        trimmed_motion = dict(full_motion)
        trimmed_motion["targets"] = full_motion["targets"][:end_frame].copy()
        trimmed_motion["duration"] = len(trimmed_motion["targets"]) / trimmed_motion["fps"]
        motions[code] = _AnimatedMotion.single(trimmed_motion)
    for code, (folder, file_name, entry_end_frame, loop_start_frame, loop_end_frame, exit_end_frame) in SPLIT_SINGLE_MOTIONS.items():
        base = os.path.join(MOTION_DIR, folder)
        full_motion = load_bvh_motion(os.path.join(base, file_name), reference=ref)
        frames = full_motion["targets"]
        if not 0 < entry_end_frame <= loop_start_frame < loop_end_frame < exit_end_frame < len(frames):
            raise ValueError(f"{code} 的运行时切分帧范围无效")

        def segment(start_frame, end_frame):
            targets = frames[start_frame:end_frame + 1].copy()
            return {
                "targets": targets,
                "fps": full_motion["fps"],
                "duration": len(targets) / full_motion["fps"],
                "clipped_frames": 0,
            }

        motions[code] = _AnimatedMotion(
            segment(0, entry_end_frame),
            segment(loop_start_frame, loop_end_frame),
            segment(loop_end_frame, exit_end_frame),
        )
    for alias, target in MOTION_ALIASES.items():
        motions[alias] = motions[target]
    return motions


class ActionMotionLibrary:
    """
    用法（仿真主循环里每步调用）：
        lib = ActionMotionLibrary()
        targets = lib.get_targets(action_code, t)   # t=仿真时刻(秒)，返回(7,)弧度
    切换检测、渐入/循环/渐出相位、混合全部在内部完成，
    调用方只需要持续传当前决策的action_code。
    """

    def __init__(self, blend_seconds=DEFAULT_BLEND_SECONDS):
        self._motions = _load_motion_groups()
        self._pose_table = _build_pose_table()
        self._blend_seconds = blend_seconds

        self._target_code = None      # 决策层最新想要的动作
        self._active_code = None      # 当前正在播放的动作
        self._input_code = None       # 外部原始动作码，用于识别一次性单动作是否已重新触发
        self._suppressed_single_code = None
        self._phase = "static"        # entry / single / loop / exit / static / to_half_awake
        self._phase_start = 0.0
        self._transition = None

        self._blend_from = NEUTRAL_POSE.copy()
        self._blend_start = -1e9
        self._blend_dur = blend_seconds
        self._last_targets = NEUTRAL_POSE.copy()
        self._last_output_time = None

    def known_codes(self):
        return sorted(self._pose_table.keys())

    def animated_codes(self):
        return sorted(self._motions.keys())

    PHASE_NAMES_CN = {
        "entry": "渐入",
        "single": "连贯动画",
        "loop": "循环",
        "exit": "渐出",
        "static": "固定姿态",
        TO_HALF_AWAKE_PHASE: "收束至半梦半醒",
    }

    @property
    def active_code(self):
        """当前实际播放的动作码(渐出期间与决策下发的目标码可能不同)"""
        return self._active_code

    @property
    def target_code(self):
        """动作库当前有效目标码；单动作播完后的同码抑制会把它改为待机。"""
        return self._target_code

    @property
    def phase(self):
        return self._phase

    @property
    def phase_cn(self):
        return self.PHASE_NAMES_CN.get(self._phase, self._phase)

    def motion_kind_cn(self, code=None):
        code = self._active_code if code is None else code
        if code is None:
            return "未开始"
        if code in URGENT_CODES:
            return "特殊通道"
        motion = self._motions.get(code)
        if motion is None:
            return "固定姿态"
        if code in MOTION_ALIASES:
            return "复用连贯动画" if motion.is_single else "复用三段式动画"
        return "连贯动画" if motion.is_single else "三段式动画"

    def playback_context(self, t):
        """Current action phase and local BVH frame for spatial overlays/HUD."""
        context = {
            "code": self._active_code,
            "phase": self._phase,
            "frame": None,
            "frame_count": 0,
            "fps": 0.0,
            "transition_progress": None,
        }
        motion = self._motions.get(self._active_code)
        if self._phase == TO_HALF_AWAKE_PHASE:
            transition = self._transition
            duration = max(float(transition["duration"]), 1e-9)
            context.update({
                "code": HALF_AWAKE_CODE,
                "transition_progress": min(
                    max((float(t) - transition["start"]) / duration, 0.0), 1.0
                ),
            })
            return context
        if motion is None:
            return context

        elapsed = max(float(t) - self._phase_start, 0.0)
        if self._phase in ("entry", "single"):
            segment = motion.entry
            loop = False
        elif self._phase == "loop":
            segment = motion.loop
            loop = True
        elif self._phase == "exit":
            segment = motion.exit
            loop = False
        else:
            return context
        context.update({
            "frame": segment.frame_position(elapsed, loop=loop),
            "frame_count": segment.n,
            "fps": segment.fps,
        })
        return context

    # ---------- 相位/切换控制 ----------

    def _begin_blend(self, t, duration):
        self._blend_from = self._last_targets.copy()
        self._blend_start = t
        self._blend_dur = duration

    def _limit_joint_speed(self, targets, t):
        """Smooth discontinuous source BVH frames without changing their ordering.

        A few delivered BVHs contain single-frame ear jumps around 10 degrees.
        The viewer samples at 60 Hz, so cap per-joint angular velocity and let
        the following samples catch up over a short, visually continuous span.
        """
        if self._active_code in RAW_BVH_CODES:
            self._last_output_time = float(t)
            return targets
        if self._last_output_time is None:
            self._last_output_time = float(t)
            return targets
        dt = max(float(t) - self._last_output_time, 0.0)
        self._last_output_time = float(t)
        if dt <= 0.0:
            return self._last_targets.copy()
        max_delta = np.deg2rad(MAX_JOINT_SPEED_DEG_PER_SEC) * min(dt, 1.0 / 30.0)
        return self._last_targets + np.clip(targets - self._last_targets, -max_delta, max_delta)

    def _sample_motion_elapsed(self, code, phase, elapsed):
        motion = self._motions[code]
        elapsed = max(elapsed, 0.0)
        if phase in ("entry", "single"):
            if elapsed < motion.entry.duration:
                return motion.entry.sample(elapsed)
            return motion.loop.sample(elapsed - motion.entry.duration, loop=True)
        if phase == "exit":
            if elapsed < motion.exit.duration:
                return motion.exit.sample(elapsed)
            return motion.exit.frames[-1]
        return motion.loop.sample(elapsed, loop=True)

    def _transition_center(self, code):
        """返回动作幅度收束时的中心姿态。"""
        motion = self._motions.get(code)
        if motion is not None and not motion.is_single:
            return motion.loop.loop_center
        return NEUTRAL_POSE

    def _begin_to_half_awake(self, t):
        """从当前轨迹平静收束到半梦半醒，始终保持切换瞬间的姿态连续。"""
        source_motion = self._motions.get(self._active_code)
        from_phase = self._phase
        from_elapsed = max(t - self._phase_start, 0.0)
        if source_motion is not None:
            # _last_targets may include a caller-side overlay (for example
            # spatial face attention), whereas this sampler is the unmodified
            # BVH trajectory.  Preserve that displayed-pose difference as a
            # decaying transition offset so the first to_half_awake frame is
            # exactly continuous with the pose that was just rendered.
            source_pose_at_start = self._sample_motion_elapsed(
                self._active_code, from_phase, from_elapsed
            )
        else:
            source_pose_at_start = self._last_targets.copy()
        self._transition = {
            "from_code": self._active_code,
            "from_pose": self._last_targets.copy(),
            "from_phase": from_phase,
            "from_elapsed": from_elapsed,
            "center": self._transition_center(self._active_code),
            "source_motion": source_motion,
            "source_display_offset": self._last_targets - source_pose_at_start,
            "start": t,
            "duration": TO_HALF_AWAKE_SECONDS,
        }
        self._phase = TO_HALF_AWAKE_PHASE

    def _finish_to_half_awake(self, t):
        self._transition = None
        self._active_code = HALF_AWAKE_CODE
        self._phase = "loop"
        self._phase_start = t
        motion = self._motions[HALF_AWAKE_CODE]
        if motion.needs_entry_loop_blend:
            self._begin_blend(t, LOOP_ENTRY_BLEND_SECONDS)
        return motion.loop.sample(0.0, loop=True)

    def _to_half_awake_output(self, t):
        transition = self._transition
        dt = max(t - transition["start"], 0.0)
        duration = transition["duration"]
        if dt >= duration:
            return self._finish_to_half_awake(t)

        # 同一条三次贝塞尔曲线同时控制旧动作收束和新动作渐入。旧动作从
        # 切换瞬间正在播放的段连续采样，而不是跳到其渐出段第0帧。
        u = dt / duration
        alpha = _bezier_blend_alpha(u)
        source_motion = transition["source_motion"]
        if source_motion is not None:
            source_pose = self._sample_motion_elapsed(
                transition["from_code"],
                transition["from_phase"],
                transition["from_elapsed"] + dt,
            )
        else:
            source_pose = transition["from_pose"]
        # The sampling above is raw BVH, but the last rendered source pose can
        # contain a spatial-attention overlay.  Fade that visual correction
        # with the source action instead of dropping it at the phase boundary.
        source_pose = source_pose + (1.0 - alpha) * transition["source_display_offset"]
        source_quiet = transition["center"] + (1.0 - alpha) * (
            source_pose - transition["center"]
        )
        half_awake_motion = self._motions[HALF_AWAKE_CODE]
        half_awake_entry = half_awake_motion.entry.sample(
            min(dt, half_awake_motion.entry.duration)
        )
        return (1.0 - alpha) * source_quiet + alpha * half_awake_entry

    def _start_action(self, code, t):
        blend = URGENT_BLEND_SECONDS if code in URGENT_CODES else self._blend_seconds
        self._begin_blend(t, blend)
        self._active_code = code
        motion = self._motions.get(code)
        if motion is None:
            self._phase = "static"
        else:
            self._phase = "single" if motion.is_single else "entry"
        self._phase_start = t
        self._transition = None

    def _begin_half_awake_to_sleep_loop(self, t):
        """从睡觉 loop 中选择与当前头部 pitch 最接近的帧直接切入。"""
        sleep_motion = self._motions[SLEEP_CODE]
        sleep_loop = sleep_motion.loop
        current_pitch = self._last_targets[0]
        start = sleep_loop.loop_crop_start
        end = sleep_loop.loop_crop_end
        candidates = sleep_loop.frames[start:end]
        if len(candidates) == 0:
            candidates = sleep_loop.frames[start:start + 1]
        frame_offset = int(np.argmin(np.abs(candidates[:, 0] - current_pitch)))
        matched_frame = start + frame_offset

        # loop.sample() 的 t=0 从 loop_crop_start 开始；反推 phase_start，
        # 使本次调用从匹配帧开始，而不是重播睡觉渐入。
        elapsed = (matched_frame - start) / sleep_loop.fps
        self._begin_blend(t, self._blend_seconds)
        self._active_code = SLEEP_CODE
        self._phase = "loop"
        self._phase_start = t - elapsed
        self._transition = None

    def _finish_single_and_return_idle(self, t):
        self._suppressed_single_code = self._active_code
        self._target_code = AUTO_IDLE_CODE
        self._start_action(AUTO_IDLE_CODE, t)
        return self._phase_output(t)

    def _on_new_target(self, t):
        code = self._target_code
        if self._phase == TO_HALF_AWAKE_PHASE:
            if code == HALF_AWAKE_CODE:
                return
            if code == SLEEP_CODE:
                self._begin_half_awake_to_sleep_loop(t)
                return
            if code == AUTO_IDLE_CODE:
                # 半梦半醒已经开始时，待机不能直接打断它。丢弃尚未完成的
                # 收束混合，改为完整播放半梦半醒渐出；渐出结束后再进待机。
                self._transition = None
                self._active_code = HALF_AWAKE_CODE
                self._begin_blend(t, URGENT_BLEND_SECONDS)
                self._phase = "exit"
                self._phase_start = t
                return
            self._start_action(code, t)
            return
        if code == self._active_code:
            if self._phase == "exit":
                # 渐出到一半决策又变回来了：取消渐出，重新渐入
                self._start_action(code, t)
            return
        if code == HALF_AWAKE_CODE:
            self._begin_to_half_awake(t)
            return
        if self._phase == "exit":
            return  # 已在渐出，播完后会切到最新的_target_code
        if self._active_code == HALF_AWAKE_CODE and code == SLEEP_CODE:
            # 半梦半醒收尾不播自身渐出，也不重播睡觉渐入；从睡觉循环里
            # 选择当前头部 pitch 最接近的帧切入。
            self._begin_half_awake_to_sleep_loop(t)
            return
        motion = self._motions.get(self._active_code)
        if motion is not None and code not in URGENT_CODES and motion.has_exit:
            # 当前动作有渐出段：先播完渐出再切换。
            # 渐出从头播，而循环可能停在任意相位，接缝用短混合抹平
            self._begin_blend(t, URGENT_BLEND_SECONDS)
            self._phase = "exit"
            self._phase_start = t
        else:
            self._start_action(code, t)

    def _phase_output(self, t):
        if self._phase == "static":
            pose = self._pose_table.get(self._active_code)
            return pose if pose is not None else NEUTRAL_POSE.copy()

        if self._phase == TO_HALF_AWAKE_PHASE:
            return self._to_half_awake_output(t)

        motion = self._motions[self._active_code]
        dt = t - self._phase_start

        if self._phase in ("entry", "single"):
            if dt < motion.entry.duration:
                return motion.entry.sample(dt)
            if self._phase == "single":
                return self._finish_single_and_return_idle(t)
            # 渐入播完 -> 进入循环，把溢出时间带过去
            self._phase = "loop"
            self._phase_start = t - (dt - motion.entry.duration)
            dt = t - self._phase_start
            if motion.needs_entry_loop_blend and not motion.is_single:
                self._begin_blend(t, LOOP_ENTRY_BLEND_SECONDS)

        if self._phase == "loop":
            return motion.loop.sample(dt, loop=True)

        # exit相位
        if dt < motion.exit.duration:
            return motion.exit.sample(dt)
        # 渐出播完 -> 正式切到最新目标
        self._start_action(self._target_code, t)
        return self._phase_output(t)

    def get_targets(self, code, t, pose_modifier=None):
        if code != self._input_code:
            self._input_code = code
            if code != self._suppressed_single_code:
                self._suppressed_single_code = None

        effective_code = AUTO_IDLE_CODE if code == self._suppressed_single_code else code

        if effective_code != self._target_code:
            self._target_code = effective_code
            if self._active_code is None:
                self._start_action(effective_code, t)
            else:
                self._on_new_target(t)

        raw = self._phase_output(t)
        if pose_modifier is not None:
            raw = pose_modifier(raw, self.playback_context(t), t)

        # 切换/接缝混合：三次贝塞尔缓动，一阶导数在两端为0，起停柔和
        bt = t - self._blend_start
        if 0.0 <= bt < self._blend_dur:
            alpha = _bezier_blend_alpha(bt / self._blend_dur)
            targets = (1 - alpha) * self._blend_from + alpha * raw
        else:
            targets = raw

        targets = self._limit_joint_speed(targets, t)
        self._last_targets = targets
        return targets


if __name__ == "__main__":
    lib = ActionMotionLibrary()
    print(f"动作码总数: {len(lib.known_codes())} (32母型+2特殊通道)")
    print(f"已接入动画的动作码: {lib.animated_codes()}")
    for code in MOTION_GROUPS:
        m = lib._motions[code]
        loop_mode = "crop" if m.loop.uses_loop_crop else "full"
        print(f"  {code}: 渐入{m.entry.duration:.2f}s + 循环{m.loop.duration:.2f}s"
              f"({loop_mode}, frames={m.loop.loop_crop_start}->{m.loop.loop_crop_end}, "
              f"source_seam={m.loop.source_loop_seam_deg:.2f}deg, "
              f"crop_seam={m.loop.loop_seam_deg:.2f}deg, period={m.loop.loop_period:.2f}s, "
              f"entry_gap={m.entry_loop_gap_deg:.2f}deg)"
              f" + 渐出{m.exit.duration:.2f}s")
    for code in (*SINGLE_MOTIONS, *TRIMMED_SINGLE_MOTIONS):
        m = lib._motions[code]
        print(f"  {code}: 连贯动画{m.entry.duration:.2f}s + 自动回待机")

    # 连续性检查：跑一遍覆盖 动画->动画 / 动画->姿态 / 姿态->动画 / 紧急打断 的序列，
    # 目标序列不能瞬移（跳变会是两位数度/步）
    dt = 1 / 120.0
    sequence = [(0.0, "M4U0I0E1"), (6.0, "M2U0I1E1"), (12.0, "M1U0I1E1"),
                (16.0, "M2U1I0E1"), (22.0, "SAFETY_OVERRIDE"), (25.0, "M4U0I0E0")]
    t, prev = 0.0, None
    max_step_normal, max_step_urgent = 0.0, 0.0
    seen_phases = set()
    while t < 32.0:
        code = [c for start, c in sequence if t >= start][-1]
        tg = lib.get_targets(code, t)
        seen_phases.add(lib._phase)
        if prev is not None:
            step = np.rad2deg(np.abs(tg - prev).max())
            # 22.0~22.5s是SAFETY_OVERRIDE的0.15s急停混合窗口，允许更快但不许瞬移
            if 22.0 <= t <= 22.5:
                max_step_urgent = max(max_step_urgent, step)
            else:
                max_step_normal = max(max_step_normal, step)
        prev = tg.copy()
        t += dt
    # 基准：动画资产本身的最大帧间变化(换算到120Hz步长)。
    # 受惊抗议这类动作本身就含设计好的快动作(~630度/秒)，切换混合不应比它更快——
    # 超过这个基准+余量才是真正的切换瞬移
    anim_baseline = 0.0
    for m in {id(v): v for v in lib._motions.values()}.values():
        for seg in (m.entry, m.loop, m.exit):
            if seg.n > 1:
                step = np.rad2deg(np.abs(np.diff(seg.frames, axis=0)).max()) * seg.fps / 120.0
                anim_baseline = max(anim_baseline, step)
    print(f"覆盖到的相位: {sorted(seen_phases)}")
    print(f"动画资产本身最大步长: {anim_baseline:.3f}度/步")
    print(f"普通切换单步最大目标变化: {max_step_normal:.3f}度/步 "
          f"(峰值角速度约{max_step_normal * 120:.0f}度/秒)")
    print(f"急停打断单步最大目标变化: {max_step_urgent:.3f}度/步 "
          f"(峰值角速度约{max_step_urgent * 120:.0f}度/秒)")
    max_loop_boundary_gap = 0.0
    for code, m in {code: lib._motions[code] for code in MOTION_GROUPS}.items():
        before_wrap = m.loop.sample(max(m.loop.loop_period - 1e-6, 0.0), loop=True)
        at_wrap = m.loop.sample(0.0, loop=True)
        gap = float(np.rad2deg(np.abs(before_wrap - at_wrap).max()))
        max_loop_boundary_gap = max(max_loop_boundary_gap, gap)
        print(f"{code} loop播放边界位置差: {gap:.4f}度")
    assert {"entry", "loop", "exit", "static"} <= seen_phases, "相位覆盖不全"
    assert max_loop_boundary_gap < 0.05, "loop回绕边界仍存在位置跳变"
    assert max_step_normal <= anim_baseline + 1.0, "普通切换存在超出动画本身速度的目标跳变"
    assert max_step_urgent <= max(anim_baseline, 12.0), "急停打断存在目标瞬移"

    # 单段连贯动画：播完后自动回待机；外部仍保持同一个动作码时不应反复重播。
    for single_code in (*SINGLE_MOTIONS, *TRIMMED_SINGLE_MOTIONS):
        lib_single = ActionMotionLibrary()
        single_duration = lib_single._motions[single_code].entry.duration
        t, prev = 0.0, None
        max_single_return_step = 0.0
        saw_auto_idle = False
        while t < single_duration + 2.0:
            tg = lib_single.get_targets(single_code, t)
            if t > single_duration and lib_single.active_code == AUTO_IDLE_CODE:
                saw_auto_idle = True
            if prev is not None:
                max_single_return_step = max(
                    max_single_return_step,
                    np.rad2deg(np.abs(tg - prev).max()),
                )
            prev = tg.copy()
            t += dt

        assert saw_auto_idle, f"{single_code} 播完后没有自动回待机"
        assert lib_single.active_code == AUTO_IDLE_CODE, f"{single_code} 回待机后又被同码重播"
        assert lib_single._suppressed_single_code == single_code, f"{single_code} 没有进入同码抑制"

        for _ in range(int(1.0 / dt)):
            lib_single.get_targets(single_code, t)
            t += dt
        assert lib_single.active_code == AUTO_IDLE_CODE, f"{single_code} 外部同码保持时被重复触发"

        lib_single.get_targets(AUTO_IDLE_CODE, t)
        t += dt
        retriggered = False
        deadline = t + 1.0
        while t < deadline:
            lib_single.get_targets(single_code, t)
            if lib_single.active_code == single_code and lib_single.phase == "single":
                retriggered = True
                break
            t += dt
        assert retriggered, f"{single_code} 切走再切回后没有重新触发"
        print(f"{single_code} 单动作自动回待机: max_step={max_single_return_step:.3f}度/步")
        assert max_single_return_step <= anim_baseline + 1.0, f"{single_code} 自动回待机存在目标跳变"

    # 待机->半梦半醒：5秒内从当前待机loop连续收束，同时叠加半梦半醒渐入。
    lib_half_awake = ActionMotionLibrary()
    t, prev = 0.0, None
    seen_half_awake_transition = False
    half_awake_loop_at = None
    max_half_awake_transition_step = 0.0
    while t < 12.0:
        code = "M4U0I0E1" if t < 4.0 else HALF_AWAKE_CODE
        tg = lib_half_awake.get_targets(code, t)
        if lib_half_awake.phase == TO_HALF_AWAKE_PHASE:
            seen_half_awake_transition = True
        if (t >= 4.0 and lib_half_awake.active_code == HALF_AWAKE_CODE
                and lib_half_awake.phase == "loop" and half_awake_loop_at is None):
            half_awake_loop_at = t
        if prev is not None and t >= 4.0:
            max_half_awake_transition_step = max(
                max_half_awake_transition_step, np.rad2deg(np.abs(tg - prev).max())
            )
        prev = tg.copy()
        t += dt
    print(f"待机->半梦半醒收束: seen={seen_half_awake_transition}, "
          f"loop_at={half_awake_loop_at:.2f}s, "
          f"max_step={max_half_awake_transition_step:.3f}度/步")
    assert seen_half_awake_transition, "待机->半梦半醒没有走收束过渡"
    assert 8.95 <= half_awake_loop_at <= 9.10, "半梦半醒收束时长不是约5s"
    assert max_half_awake_transition_step <= anim_baseline + 1.0, "待机->半梦半醒存在目标跳变"

    # 睡觉保持：持续输入睡觉动作码时，只允许一次渐入，然后长期停在睡觉loop。
    # 不能自动回到entry或exit；exit只能由外部目标动作变化触发。
    lib_sleep_hold = ActionMotionLibrary()
    t = 0.0
    sleep_loop_seen = False
    entry_after_sleep_loop = False
    exit_without_interrupt = False
    while t < 80.0:
        code = "M4U0I0E1" if t < 4.0 else SLEEP_CODE
        lib_sleep_hold.get_targets(code, t)
        if lib_sleep_hold.active_code == SLEEP_CODE and lib_sleep_hold.phase == "loop":
            sleep_loop_seen = True
        elif sleep_loop_seen and lib_sleep_hold.active_code == SLEEP_CODE and lib_sleep_hold.phase == "entry":
            entry_after_sleep_loop = True
        elif sleep_loop_seen and lib_sleep_hold.active_code == SLEEP_CODE and lib_sleep_hold.phase == "exit":
            exit_without_interrupt = True
        t += dt
    assert sleep_loop_seen, "睡觉没有进入loop保持态"
    assert not entry_after_sleep_loop, "睡觉保持期间重新播放了渐入"
    assert not exit_without_interrupt, "睡觉保持期间未被打断却播放了渐出"

    lib_sleep_hold.get_targets("M2U0I1E1", t)
    print(f"睡觉保持80s后打断: phase={lib_sleep_hold.phase}")
    assert lib_sleep_hold.phase == "exit", "睡觉被新动作打断时没有先播放渐出"

    # 紧急打断时效检查：切SAFETY_OVERRIDE后0.5s内必须到位(不允许被渐出拖延)
    lib2 = ActionMotionLibrary()
    for k in range(int(2.0 / dt)):
        lib2.get_targets("M2U1I0E1", k * dt)   # 先进入一个有渐出段的动画动作
    safety_pose = lib2._pose_table["SAFETY_OVERRIDE"]
    tg = None
    for k in range(int(0.5 / dt)):
        tg = lib2.get_targets("SAFETY_OVERRIDE", 2.0 + k * dt)
    err = np.rad2deg(np.abs(tg - safety_pose).max())
    print(f"SAFETY_OVERRIDE切换0.5s后与目标姿态偏差: {err:.2f}度")
    assert err < 1.0, "紧急打断被渐出拖延了"
    print("自检通过")
