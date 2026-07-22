"""
BVH -> 机器人关节目标 转换模块（纯numpy，不依赖Isaac，可单独运行自检）。

输入：Blender导出的BVH（默认约定 +Y forward, +Z up）。
输出：按 JOINT_NAMES 顺序排列的关节目标序列 (frames, 7)，弧度，已裁剪到URDF限位。

坐标转换沿用本机之前在旧3自由度脖子上视觉验证过的一套参数：
    1. Blender->Isaac 基变换 C = [[0,1,0],[-1,0,0],[0,0,1]]，R_isaac = C @ R_blender @ C.T
    2. 相对参考帧(第0帧)：R_rel = R_frame_isaac @ R_ref_isaac^T
    3. 额外绕Isaac Z轴+90度共轭：R_rot = Rz(+90) @ R_rel @ Rz(-90)
    4. 取旋转向量的 X/Y/Z 分量作为 roll/pitch/yaw
    5. 脖子符号映射：pitch_link <- -pitch, roll_link <- -roll, yaw_link <- +yaw

耳朵映射(本仓库新增，`邦布脑袋待机动画.bvh`里 Bone.002/Bone.003 是左右耳下段骨骼，
各自的 *_end 子骨骼是上段弹性观察骨骼，不参与机器人耳朵控制目标)：
    新URDF的初始零位已修正，所以耳朵目标 = URDF零位(0)
    + 符号 * BVH相对量。符号常量在下方配置区，如果仿真里耳朵动向反了，
    直接改常量即可，不用动逻辑。

自检：python sim/bvh_motion.py   （打印各关节的运动范围，应无NaN且在限位内）
"""

import os
import re

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOTION_DIR = os.path.join(REPO_ROOT, "sim", "assets", "motion")
# 全局静止基准：待机渐入的第0帧(已验证是单位旋转，即真正的rest pose)
REFERENCE_BVH = os.path.join(
    MOTION_DIR, "M4-U0-I0-E1 常态待机循环", "邦布M4-U0-I0-E1待机渐入状态0~5帧.bvh")

# 全部下游代码统一使用这个关节顺序（与 small_head_ear URDF 关节名一致）
JOINT_NAMES = [
    "pitch_link",
    "roll_link",
    "yaw_link",
    "leftear_pitch_link",
    "leftear_roll_link",
    "rightear_pitch_link",
    "rightear_roll_link",
]

# URDF限位 (lower, upper)，与 small_head_ear.urdf 保持一致
JOINT_LIMITS = {
    "pitch_link": (-0.5235987755982988, 0.7853981633974483),
    "roll_link": (-0.5235987755982988, 0.5235987755982988),
    "yaw_link": (-0.7853981633974483, 0.7853981633974483),
    "leftear_pitch_link": (-0.6108652381980153, 0.8726646259971648),
    "leftear_roll_link": (-0.3490658503988659, 1.3089969389957472),
    "rightear_pitch_link": (-0.8726646259971648, 0.6108652381980153),
    "rightear_roll_link": (-1.3089969389957472, 0.3490658503988659),
}

# 中性位：新URDF的初始姿态和动作零位一致，所有关节都直接以0为动作零点。
JOINT_NEUTRAL = {name: 0.0 for name in JOINT_NAMES}
NEUTRAL_POSE = None  # 在文件末尾初始化为numpy数组

# ---------- 已验证的脖子映射参数 ----------
NECK_MOTION_Z_ROTATION_DEG = 90.0
NECK_PITCH_SIGN = -1.0
NECK_ROLL_SIGN = -1.0
NECK_YAW_SIGN = 1.0

# ---------- 耳朵映射参数（未经视觉标定的初值，方向反了改这里） ----------
# small_head_ear URDF 的左右耳关节轴是斜轴且互为反向/镜像(限位也镜像)，
# 左右符号分开配。初值按"右耳偏移=-左耳偏移"的镜像假设给出
# (BVH里Bone.002/003的数据本身就是镜像的)，仿真里哪边反了就单独改哪边。
LEFT_EAR_BONE = "Bone.002"
RIGHT_EAR_BONE = "Bone.003"
LEFT_EAR_PITCH_SIGN = -1.0
LEFT_EAR_ROLL_SIGN = 1.0
RIGHT_EAR_PITCH_SIGN = 1.0
RIGHT_EAR_ROLL_SIGN = 1.0
# BVH里耳朵待机摆动幅度可按需放大，让表现更明显（1.0=原始幅度）
EAR_AMPLITUDE_SCALE = 1.0
NECK_AMPLITUDE_SCALE = 1.0

_C = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


_ROT_FUNCS = {"Xrotation": _rot_x, "Yrotation": _rot_y, "Zrotation": _rot_z}


def _rotvec_from_matrix(R):
    """旋转矩阵 -> 旋转向量(axis*angle)，小角度安全"""
    cos_angle = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos_angle)
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        # 180度附近的退化情况，取对角线方案
        diag = np.clip((np.diag(R) + 1.0) / 2.0, 0.0, 1.0)
        axis = np.sqrt(diag)
        return axis / max(np.linalg.norm(axis), 1e-12) * angle
    return axis / norm * angle


class _BvhJoint:
    def __init__(self, name):
        self.name = name
        self.channels = []       # 通道名列表，按文件顺序
        self.channel_offset = 0  # 在每帧数据里的起始下标
        self.children = []
        self.parent = None


def _parse_bvh(path):
    """极简BVH解析：返回 (joints字典, frames数组(N,通道总数), frame_time)"""
    with open(path, encoding="utf-8", errors="replace") as f:
        tokens = f.read().split()

    joints = {}
    stack = []
    channel_count = 0
    i = 0
    frames = None
    frame_time = 1.0 / 30.0

    while i < len(tokens):
        tok = tokens[i]
        if tok in ("ROOT", "JOINT"):
            joint = _BvhJoint(tokens[i + 1])
            if stack:
                joint.parent = stack[-1]
                stack[-1].children.append(joint)
            joints[joint.name] = joint
            stack.append(joint)
            i += 2
        elif tok == "End":
            stack.append(_BvhJoint(stack[-1].name + "__EndSite"))
            i += 2
        elif tok == "CHANNELS":
            n = int(tokens[i + 1])
            joint = stack[-1]
            joint.channels = tokens[i + 2 : i + 2 + n]
            joint.channel_offset = channel_count
            channel_count += n
            i += 2 + n
        elif tok == "}":
            stack.pop()
            i += 1
        elif tok == "Frames:":
            n_frames = int(tokens[i + 1])
            i += 2
        elif tok == "Frame" and tokens[i + 1] == "Time:":
            frame_time = float(tokens[i + 2])
            i += 3
            data = np.array([float(t) for t in tokens[i:]], dtype=np.float64)
            frames = data.reshape(n_frames, channel_count)
            break
        else:
            i += 1

    return joints, frames, frame_time


def _local_rotation(joint, frame_values):
    """按BVH通道顺序合成该关节这一帧的局部旋转矩阵（旋转按通道出现顺序依次右乘）"""
    R = np.eye(3)
    for k, ch in enumerate(joint.channels):
        if ch.endswith("rotation"):
            angle = np.deg2rad(frame_values[joint.channel_offset + k])
            R = R @ _ROT_FUNCS[ch](angle)
    return R


def _to_isaac_components(R_frame, R_ref, z_rotation_deg=NECK_MOTION_Z_ROTATION_DEG):
    """Blender局部旋转 -> Isaac相对旋转 -> (roll, pitch, yaw)分量"""
    Ri_frame = _C @ R_frame @ _C.T
    Ri_ref = _C @ R_ref @ _C.T
    R_rel = Ri_frame @ Ri_ref.T
    Rz = _rot_z(np.deg2rad(z_rotation_deg))
    R_rot = Rz @ R_rel @ Rz.T
    vec = _rotvec_from_matrix(R_rot)
    return vec[0], vec[1], vec[2]  # roll(X), pitch(Y), yaw(Z)


def load_reference(path):
    """取某个BVH第0帧的各骨骼旋转作为全局静止基准。

    动画资产被切成渐入/循环/渐出多段BVH，只有"渐入"段的第0帧是真正的静止姿态
    (已验证各组渐入第0帧都是单位旋转)，循环/渐出段的第0帧在动作中段——
    所以所有段的相对旋转都必须相对同一个全局基准计算，不能各用各的第0帧。
    """
    joints, frames, _ = _parse_bvh(path)
    root_name = next(name for name, j in joints.items() if j.parent is None)
    root = joints[root_name]
    left_ear = joints.get(LEFT_EAR_BONE)
    right_ear = joints.get(RIGHT_EAR_BONE)
    return {
        "root": _local_rotation(root, frames[0]),
        "left": _local_rotation(left_ear, frames[0]) if left_ear else None,
        "right": _local_rotation(right_ear, frames[0]) if right_ear else None,
    }


def load_bvh_motion(path, reference=None):
    """
    读取一段BVH，返回 dict:
        targets: (frames, 7) 关节目标(弧度，JOINT_NAMES顺序，已裁剪限位)
        fps: 帧率
        duration: 时长(秒)
        clipped_frames: 被限位裁剪过的帧数
    reference: load_reference()的返回值；None时用本文件第0帧(仅适用于
               第0帧就是静止姿态的独立动画)。
    """
    joints, frames, frame_time = _parse_bvh(path)

    root_name = next(name for name, j in joints.items() if j.parent is None)
    root = joints[root_name]
    left_ear = joints.get(LEFT_EAR_BONE)
    right_ear = joints.get(RIGHT_EAR_BONE)

    n = frames.shape[0]
    targets = np.zeros((n, len(JOINT_NAMES)))

    if reference is not None:
        ref_root, ref_left, ref_right = reference["root"], reference["left"], reference["right"]
    else:
        ref_root = _local_rotation(root, frames[0])
        ref_left = _local_rotation(left_ear, frames[0]) if left_ear else None
        ref_right = _local_rotation(right_ear, frames[0]) if right_ear else None

    for f in range(n):
        # 脖子：验证过的映射（中性位=0，直接就是关节角）
        roll, pitch, yaw = _to_isaac_components(_local_rotation(root, frames[f]), ref_root)
        targets[f, 0] = NECK_PITCH_SIGN * pitch * NECK_AMPLITUDE_SCALE   # pitch_link
        targets[f, 1] = NECK_ROLL_SIGN * roll * NECK_AMPLITUDE_SCALE     # roll_link
        targets[f, 2] = NECK_YAW_SIGN * yaw * NECK_AMPLITUDE_SCALE       # yaw_link

        # 耳朵：只取连接脖子的下段骨骼；*_end 上段只用于动画里的弹性观察。
        # BVH相对量叠加在URDF零位上；限位只用于最后裁剪，不再参与零点对齐。
        if left_ear is not None:
            roll, pitch, _ = _to_isaac_components(_local_rotation(left_ear, frames[f]), ref_left)
            targets[f, 3] = JOINT_NEUTRAL["leftear_pitch_link"] + \
                LEFT_EAR_PITCH_SIGN * pitch * EAR_AMPLITUDE_SCALE
            targets[f, 4] = JOINT_NEUTRAL["leftear_roll_link"] + \
                LEFT_EAR_ROLL_SIGN * roll * EAR_AMPLITUDE_SCALE
        if right_ear is not None:
            roll, pitch, _ = _to_isaac_components(_local_rotation(right_ear, frames[f]), ref_right)
            targets[f, 5] = JOINT_NEUTRAL["rightear_pitch_link"] + \
                RIGHT_EAR_PITCH_SIGN * pitch * EAR_AMPLITUDE_SCALE
            targets[f, 6] = JOINT_NEUTRAL["rightear_roll_link"] + \
                RIGHT_EAR_ROLL_SIGN * roll * EAR_AMPLITUDE_SCALE

    lowers = np.array([JOINT_LIMITS[name][0] for name in JOINT_NAMES])
    uppers = np.array([JOINT_LIMITS[name][1] for name in JOINT_NAMES])
    clipped = np.clip(targets, lowers, uppers)
    n_clipped_frames = int(np.any(clipped != targets, axis=1).sum())

    return {
        "targets": clipped,
        "fps": 1.0 / frame_time,
        "duration": n * frame_time,
        "clipped_frames": n_clipped_frames,
    }


NEUTRAL_POSE = np.array([JOINT_NEUTRAL[name] for name in JOINT_NAMES])


if __name__ == "__main__":
    import glob

    ref = load_reference(REFERENCE_BVH)
    files = sorted(glob.glob(os.path.join(MOTION_DIR, "*", "*.bvh")))
    print(f"共 {len(files)} 个BVH文件，统一基准: {os.path.basename(REFERENCE_BVH)}")
    total_clipped = 0
    for p in files:
        motion = load_bvh_motion(p, reference=ref)
        t = motion["targets"]
        assert not np.isnan(t).any(), f"{p} 存在NaN"
        total_clipped += motion["clipped_frames"]
        span = np.rad2deg(t.max(axis=0) - t.min(axis=0)).max()
        print(f"{os.path.basename(p):<42} 帧数={t.shape[0]:>4} 时长={motion['duration']:5.2f}s "
              f"最大关节行程={span:6.1f}度 裁剪帧={motion['clipped_frames']}")
    print(f"总裁剪帧数: {total_clipped}")
    print("自检通过")
