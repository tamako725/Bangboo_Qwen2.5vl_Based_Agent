"""
回放驱动：不需要摄像头/麦克风/硬件，用预设的感知状态序列实时喂 decision_engine，
把决策结果写进 bombu_decision_state.json，驱动浏览器查看器里的机器人。

四种模式：
    1. 剧本模式(默认)：按SCENARIO里的时间轴播放一段"用户来访"完整剧情，
       覆盖 M4->M1->M2->M3->SAFETY_OVERRIDE->COMMAND_STOP->M4 的主要切换路径，
       决策引擎真实参与(EUI平滑/迟滞/切换确认延迟都是真的)，所以看到的切换
       时机和实机联调完全同源。
        python sim/replay_decision_driver.py
        python sim/replay_decision_driver.py --loop        # 播完从头再来
        python sim/replay_decision_driver.py --speed 2.0   # 2倍速

    2. 手动模式：绕过决策引擎，直接指定动作码序列（逗号分隔，每个播N秒），
       用于定点检查任意两个动作之间的切换表现。
        python sim/replay_decision_driver.py --codes M4U0I0E1,M2U1I1E1,M3U0I1E1 --hold 4

    3. 命名互动剧本：按设计好的阶段、时长和调试说明回放，用于动作验收。
        python sim/replay_decision_driver.py --story 轻声唤醒

    4. 交互式剧本：用单键启动、切换或停止七条唤醒剧本，不需要按回车。
        python sim/replay_decision_driver.py --interactive

    "现场人脸注视互动"记录了 2026-07-14 的一段实际实时联调轨迹。它除了
    写动作码外，还会写入可选的人脸目标坐标，以便查看器复现靠近和横向移动。
        python sim/replay_decision_driver.py --story 现场人脸注视互动

配合网页查看器使用（另开一个终端）：
    python sim/robot_viewer_server.py
"""

import argparse
import os
import select
import sys
import termios
import time
import tty

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decision_engine import ACTION_NAMES, RuleBasedDecisionEngine  # noqa: E402
from sim.decision_command_io import DecisionReader, write_decision, DECISION_STATE_PATH  # noqa: E402

TICK_SECONDS = 0.1  # 决策引擎更新周期，和实机~30Hz量级一致即可
INTER_STORY_IDLE_SECONDS = 5.0

# 每条剧本结束后统一回落：先给观众一个明确的待机落点，再安静到半梦半醒，
# 最后进入睡觉。半梦半醒 -> 睡觉的动画切换由动作库直接播放睡觉渐入，
# 不播放半梦半醒的渐出段。
STORY_CLOSING_STAGES = [
    ("M4U0I0E1", 8.0, "return to idle", "回到待机"),
    ("M4U0I1E0", 8.0, "settle half awake", "渐入半梦半醒"),
    ("M4U0I0E0", 8.0, "sleep entry", "渐入睡觉"),
]


STORIES = {
    "自然苏醒": [
        ("M4U0I0E0", 10.0, "sleep", "睡觉"),
        ("M4U0I1E0", 8.0, "half awake", "半梦半醒"),
        ("M4U0I0E1", 8.0, "idle", "待机"),
    ],
    "轻声唤醒": [
        ("M4U0I0E0", 10.0, "sleep", "睡觉"),
        ("M4U0I1E0", 8.0, "half awake", "半梦半醒"),
        ("M1U0I1E0", 4.0, "gentle search", "温和找人"),
        ("M1U0I1E1", 10.4, "invite attention", "主动邀请关注"),
        ("M2U0I1E0", 10.4, "gentle response", "温柔回应"),
        ("M2U0I1E1", 8.0, "positive response", "积极回应"),
    ],
    "摸摸唤醒": [
        ("M4U0I0E0", 10.0, "sleep", "睡觉"),
        ("M3U0I0E0", 4.0, "accept touch", "接受触碰"),
        ("M3U0I0E1", 4.0, "touch confirmation", "被碰确认"),
        ("M3U0I1E0", 4.0, "petting melt", "抚摸融化"),
        ("M3U0I1E1", 8.0, "enjoy interaction", "享受互动"),
    ],
    "巨响惊醒": [
        ("M4U0I0E0", 10.0, "sleep", "睡觉"),
        ("M1U1I0E0", 4.0, "cautious environment check", "谨慎环境确认"),
        ("M1U1I0E1", 4.0, "tense source check", "紧张确认来源"),
        ("M4U1I0E1", 4.0, "uneasy idle", "不安待机"),
        ("M4U0I0E1", 8.0, "idle", "待机"),
    ],
    "突然靠近": [
        ("M4U0I0E0", 10.0, "sleep", "睡觉"),
        ("M1U1I0E0", 4.0, "cautious environment check", "谨慎环境确认"),
        ("M1U1I1E0", 4.0, "shy peek", "害羞偷看"),
        ("M2U1I1E0", 8.0, "cautious response", "谨慎但想回应"),
    ],
    "抱起晃动": [
        ("M4U0I0E0", 10.0, "sleep", "睡觉"),
        ("M3U0I0E0", 4.0, "accept body interaction", "接受身体互动"),
        ("M3U1I1E0", 4.0, "shy acceptance", "害羞接受"),
        ("M3U1I0E0", 4.0, "uncomfortable shrink", "不舒服收缩"),
        ("M3U1I0E1", 6.0, "brief avoidance", "短促回避"),
    ],
    "安全自护": [
        ("M4U0I0E0", 10.0, "sleep", "睡觉"),
        ("SAFETY_OVERRIDE", 1.5, "safety override", "安全保护"),
        ("M1U1I0E0", 4.0, "cautious environment check", "谨慎环境确认"),
        ("M4U1I0E1", 4.0, "uneasy idle", "不安待机"),
        ("M4U0I0E1", 8.0, "idle", "待机"),
    ],
    # 由 2026-07-14 的实时联调终端轨迹整理而来。原日志未记录每次切换的
    # 精确时刻，连续的重复切换在这里合并成可复现的行为阶段。
    # 可选第五项为人脸目标的 (x, y, z) 米坐标；Isaac 读取后会限制在安全边界内。
    "现场人脸注视互动": [
        # 温柔回应严格播放原始 251 帧 BVH（10.46 秒）；前三段总计 10 秒，
        # 可完整展示人脸目标移动，同时不会在原动作结束后自动回待机。
        ("M2U0I1E0", 4.0, "gentle response at initial target", "温柔回应，注视来访者", (0.65, 0.00, 0.48)),
        ("M2U0I1E0", 3.0, "target approaches center", "温柔回应，目标靠近", (0.40, 0.00, 0.48)),
        ("M2U0I1E0", 3.0, "target moves to left", "温柔回应，目标移向左侧", (0.40, 0.15, 0.48)),
        ("M2U1I1E0", 6.0, "cautious response", "谨慎但想回应", (0.40, -0.20, 0.48)),
        ("M1U1I1E0", 4.0, "shy peek", "害羞偷看", (0.40, -0.20, 0.48)),
        ("M2U1I1E0", 5.0, "cautious response resumes", "谨慎但想回应", (0.40, -0.40, 0.48)),
        ("M1U0I1E0", 6.0, "gentle search tracks face", "温和找人，持续追踪", (0.40, -0.40, 0.48)),
        ("M2U0I1E0", 6.0, "gentle response tracks face", "温柔回应，持续追踪", (0.40, -0.40, 0.48)),
        ("M1U0I1E0", 5.0, "gentle search repeats", "温和找人，再次确认", (0.40, -0.25, 0.48)),
        ("M2U0I1E0", 5.0, "gentle response settles", "温柔回应，安定注视", (0.40, -0.25, 0.48)),
        ("M4U0I1E0", 8.0, "half awake", "半梦半醒", (0.40, -0.25, 0.48)),
        ("M4U0I0E0", 8.0, "sleep", "睡觉", (0.40, -0.25, 0.48)),
    ],
}

# 命名剧本与交互式剧本共用相同收尾，避免某条路径结束后停在高兴奋动作。
# 现场记录本身已经以睡觉结束，不能再次把它拉回待机再入睡。
STORIES_WITH_RECORDED_ENDING = {"现场人脸注视互动"}
for _story_name, _story_stages in STORIES.items():
    if _story_name not in STORIES_WITH_RECORDED_ENDING:
        _story_stages.extend(STORY_CLOSING_STAGES)

STORY_DESCRIPTIONS = {
    "自然苏醒": "自然醒来；收尾：待机 -> 半梦半醒 -> 睡觉",
    "轻声唤醒": "轻声呼叫/缓慢靠近；收尾：待机 -> 半梦半醒 -> 睡觉",
    "摸摸唤醒": "轻柔触摸唤醒；收尾：待机 -> 半梦半醒 -> 睡觉",
    "巨响惊醒": "巨响后确认安全；收尾：待机 -> 半梦半醒 -> 睡觉",
    "突然靠近": "用户突然贴近；收尾：待机 -> 半梦半醒 -> 睡觉",
    "抱起晃动": "抱起/晃动后的自护；收尾：待机 -> 半梦半醒 -> 睡觉",
    "安全自护": "安全强制唤醒和恢复；收尾：待机 -> 半梦半醒 -> 睡觉",
    "现场人脸注视互动": "实测注视轨迹：靠近、横向移动、谨慎回应、找人/回应，最终入睡",
}

STORY_ALIASES = {
    # 旧命令保留为兼容别名，新的剧本名直接说明触发场景。
    "wake-natural": "自然苏醒",
    "wake-peaceful": "轻声唤醒",
    "wake-positive": "轻声唤醒",
    "wake-touch": "摸摸唤醒",
    "wake-startle-noise": "巨响惊醒",
    "wake-startle-approach": "突然靠近",
    "wake-physical": "抱起晃动",
    "wake-safety": "安全自护",
}

STORY_KEY_BINDINGS = {
    "1": "自然苏醒",
    "2": "轻声唤醒",
    "3": "摸摸唤醒",
    "4": "巨响惊醒",
    "5": "突然靠近",
    "6": "抱起晃动",
    "7": "安全自护",
}


def _base_vision():
    return {
        "person_present": False,
        "primary_user_detected": False,
        "face_emotion": "unknown",
        "eye_contact": False,
        "gesture": "none",
        "distance_trend": "unknown",
        "distance_level": "unknown",
    }


def _base_audio():
    return {
        "speech_detected": False,
        "speech_directed_to_robot": "unknown",
        "asr_text": "",
        "speech_emotion": "unknown",
        "keyword": "none",
        "beat_detected": False,
        "semantic_intent": "unknown",
        "semantic_intent_confidence": 0.0,
    }


def _base_touch():
    return {"touch_detected": False, "touch_type": "none", "touch_area": "unknown", "duration_ms": 0}


def _base_physical():
    return {"being_moved": False, "shake_detected": False, "body_posture": "upright",
            "fall_detected": False, "physical_state": "idle"}


# 剧本：每段=(起始秒, 说明, 修改函数)。修改函数往(vision, audio, touch, physical, safety, events)上打补丁。
def _seg_idle(v, a, t, p, s, e):
    pass


def _seg_person_approach(v, a, t, p, s, e):
    v["person_present"] = True
    v["distance_trend"] = "approaching"


def _seg_primary_user_keyword(v, a, t, p, s, e, first_tick=False):
    v["person_present"] = True
    v["primary_user_detected"] = True
    v["eye_contact"] = True
    a["keyword"] = "邦布"
    a["speech_detected"] = True
    a["speech_emotion"] = "happy"
    if first_tick:
        e["keyword_just_detected"] = True


def _seg_praise(v, a, t, p, s, e, first_tick=False):
    v["person_present"] = True
    v["primary_user_detected"] = True
    v["eye_contact"] = True
    v["face_emotion"] = "happy"
    a["semantic_intent"] = "praise"
    a["semantic_intent_confidence"] = 0.9


def _seg_head_pat(v, a, t, p, s, e):
    v["person_present"] = True
    v["primary_user_detected"] = True
    t["touch_detected"] = True
    t["touch_type"] = "pat"
    t["touch_area"] = "head"
    t["duration_ms"] = 900


def _seg_fall(v, a, t, p, s, e):
    p["fall_detected"] = True
    p["body_posture"] = "fallen_or_lying"
    p["physical_state"] = "fallen"
    s["is_triggered"] = True


def _seg_command_stop(v, a, t, p, s, e, first_tick=False):
    v["person_present"] = True
    v["primary_user_detected"] = True
    a["speech_detected"] = True
    a["asr_text"] = "别动了"
    a["semantic_intent"] = "command_stop"
    a["semantic_intent_confidence"] = 0.95
    if first_tick:
        e["command_stop_just_detected"] = True


SCENARIO_NAME = "来访互动全流程"

SCENARIO = [
    (0.0,  "空场待机(应停在M4)", _seg_idle),
    (6.0,  "有人靠近(应切M1环境探索)", _seg_person_approach),
    (14.0, "成为主用户+喊'邦布'(应切M2直接互动)", _seg_primary_user_keyword),
    (22.0, "夸奖互动(保持M2, EUI情绪抬升)", _seg_praise),
    (30.0, "摸头连拍(应切M3接触反馈)", _seg_head_pat),
    (38.0, "跌落!(应立即SAFETY_OVERRIDE)", _seg_fall),
    (44.0, "语音喊停(应切COMMAND_STOP)", _seg_command_stop),
    (50.0, "恢复空场并回到待机", _seg_idle),
    (60.0, None, None),  # 决策链路结束；随后播放统一收尾
]


def run_scenario(loop, speed):
    engine = RuleBasedDecisionEngine()
    print(f"[回放] 剧本模式：{SCENARIO_NAME}，命令文件: {os.path.abspath(DECISION_STATE_PATH)}  速度x{speed}")
    while True:
        start = time.time()
        seg_idx = 0
        announced = -1
        last_seg_idx = -1
        while True:
            t_script = (time.time() - start) * speed
            if t_script >= SCENARIO[-1][0]:
                break
            while seg_idx + 1 < len(SCENARIO) - 1 and t_script >= SCENARIO[seg_idx + 1][0]:
                seg_idx += 1
            seg_start, desc, patch = SCENARIO[seg_idx]
            if announced != seg_idx:
                announced = seg_idx
                print(f"[回放] t={seg_start:.0f}s  {desc}")

            v, a, t, p = _base_vision(), _base_audio(), _base_touch(), _base_physical()
            s = {"is_triggered": False}
            e = {}
            first_tick = seg_idx != last_seg_idx
            last_seg_idx = seg_idx
            try:
                patch(v, a, t, p, s, e, first_tick=first_tick)
            except TypeError:
                patch(v, a, t, p, s, e)

            decision = engine.update(v, a, touch_state=t, safety_state=s,
                                     physical_state=p, events=e, now=time.time())
            write_decision(decision)
            time.sleep(TICK_SECONDS / speed)

        _play_closing_stages(SCENARIO_NAME, speed)

        if not loop:
            break
        print("[回放] 剧本播完，重新开始(--loop)")
        engine = RuleBasedDecisionEngine()
    print("[回放] 剧本结束")


def run_manual(codes, hold):
    """手动模式：直接下发动作码，不经过决策引擎"""
    print(f"[回放] 手动模式，命令文件: {os.path.abspath(DECISION_STATE_PATH)}")
    for code in codes:
        name = ACTION_NAMES.get(code, code)
        print(f"[回放] 下发 {code}({name})，保持{hold}s")
        deadline = time.time() + hold
        while time.time() < deadline:
            write_decision({
                "action_code": code, "action_name": name,
                "M": code[:2] if code.startswith("M") else code,
                "E": 0.0, "U": 0.0, "I": 0.0, "E_bit": 0, "U_bit": 0, "I_bit": 0,
            })
            time.sleep(TICK_SECONDS)
    print("[回放] 手动序列播完")


def _decision_for_story_stage(
        story_name, code, stage_index, stage_count, label_ascii, label_cn, hold,
        face_target=None):
    if code.startswith("M"):
        m, bits = code.split("U", 1)
        u_text, bits = bits.split("I", 1)
        i_text, e_text = bits.split("E", 1)
        u_bit, i_bit, e_bit = int(u_text), int(i_text), int(e_text)
    elif code in ("SAFETY_OVERRIDE", "COMMAND_STOP"):
        m = code
        u_bit = i_bit = e_bit = 0
    else:
        raise ValueError(f"互动剧本收到未知动作码: {code}")

    decision = {
        "action_code": code,
        "action_name": ACTION_NAMES.get(code, label_cn),
        "M": m,
        "E": 60.0 if e_bit else 30.0,
        "U": 60.0 if u_bit else 15.0,
        "I": 65.0 if i_bit else 40.0,
        "E_bit": e_bit,
        "U_bit": u_bit,
        "I_bit": i_bit,
        "debug": {
            "source": f"script: {story_name}",
            "vision": f"stage {stage_index}/{stage_count}: {label_ascii}",
            "audio": f"scripted hold={hold:.1f}s",
            "asr": {"text": "", "text_len": 0},
            "touch": "none",
            "events": "scripted interaction stage",
        },
    }
    if face_target is not None:
        if len(face_target) != 3:
            raise ValueError(f"互动剧本人脸目标必须是3个坐标: {face_target!r}")
        decision["face_target"] = [float(value) for value in face_target]
    return decision


def _play_closing_stages(story_name, speed):
    """直接下发统一收尾动作，保证各剧本最终在稳定睡觉状态结束。"""
    stage_count = len(STORY_CLOSING_STAGES)
    print(f"[回放] {story_name}：开始收尾（待机 -> 半梦半醒 -> 睡觉）")
    for stage_index, (code, hold, label_ascii, label_cn) in enumerate(
            STORY_CLOSING_STAGES, start=1):
        decision = _decision_for_story_stage(
            story_name, code, stage_index, stage_count, label_ascii, label_cn, hold
        )
        print(
            f"[回放] 收尾 {stage_index}/{stage_count}: "
            f"{code} {decision['action_name']}，保持{hold / speed:.1f}s"
        )
        deadline = time.monotonic() + hold / speed
        while time.monotonic() < deadline:
            write_decision(decision)
            time.sleep(TICK_SECONDS / speed)


def run_story(story_name, speed):
    canonical_name = STORY_ALIASES.get(story_name, story_name)
    stages = STORIES[canonical_name]
    stage_count = len(stages)
    print(
        f"[回放] 互动剧本: {canonical_name}，"
        f"命令文件: {os.path.abspath(DECISION_STATE_PATH)}  速度x{speed}"
    )
    for stage_index, stage in enumerate(stages, start=1):
        code, hold, label_ascii, label_cn = stage[:4]
        face_target = stage[4] if len(stage) > 4 else None
        decision = _decision_for_story_stage(
            canonical_name, code, stage_index, stage_count, label_ascii, label_cn, hold,
            face_target=face_target,
        )
        target_text = ""
        if face_target is not None:
            target_text = "，人脸目标=(%.2f, %.2f, %.2f)m" % tuple(face_target)
        print(
            f"[回放] 阶段 {stage_index}/{stage_count}: "
            f"{code} {decision['action_name']}，保持{hold / speed:.1f}s{target_text}"
        )
        deadline = time.monotonic() + hold / speed
        while time.monotonic() < deadline:
            write_decision(decision)
            time.sleep(TICK_SECONDS / speed)

    final_code = stages[-1][0]
    print(f"[回放] 剧本结束，仿真保持最终动作: {final_code} {ACTION_NAMES.get(final_code, final_code)}")


def print_story_list():
    print("可用唤醒剧本:")
    for story_name, description in STORY_DESCRIPTIONS.items():
        print(f"  {story_name:<24} {description}")
    print("\n兼容别名:")
    for alias, target in STORY_ALIASES.items():
        print(f"  {alias:<24} -> {target}")


class _SingleKeyReader:
    """把终端切成cbreak模式，并支持带超时的单键读取。"""

    def __init__(self):
        if not sys.stdin.isatty():
            raise RuntimeError("交互式剧本需要在可输入按键的终端中运行")
        self._fd = sys.stdin.fileno()
        self._old_settings = None

    def __enter__(self):
        self._old_settings = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        return self

    def __exit__(self, *args):
        if self._old_settings is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)

    def read(self, timeout):
        try:
            ready, _, _ = select.select([sys.stdin], [], [], timeout)
        except KeyboardInterrupt:
            return "q"
        if not ready:
            return None
        key = sys.stdin.read(1)
        return "q" if key == "\x03" else key.lower()


def _print_interactive_story_help(speed):
    print("\n邦布唤醒剧本交互控制（按键后无需回车）")
    print(f"命令文件: {os.path.abspath(DECISION_STATE_PATH)}  速度x{speed}")
    for key, story_name in STORY_KEY_BINDINGS.items():
        print(f"  {key}  {STORY_DESCRIPTIONS[story_name]}")
    print("  0  中止当前剧本并回到待机")
    print("  r  重播上次选择的剧本")
    print("  h  重新显示帮助")
    print("  q  退出驱动并保留仿真当前动作")


def _interactive_idle_decision():
    return _decision_for_story_stage(
        "interactive", "M4U0I0E1", 0, 0, "operator standby", "待机", 0.0
    )


def _is_high_excitation(decision):
    return bool(decision and decision.get("E_bit") == 1 and decision.get("I_bit") == 1)


def run_interactive_stories(speed):
    """在一个非阻塞事件循环中播放剧本，使按键能随时打断当前阶段。"""
    _print_interactive_story_help(speed)
    active_story = None
    active_stages = None
    stage_index = 0
    stage_deadline = 0.0
    current_decision = DecisionReader().read()
    last_story = None
    settle_until = 0.0
    tick_timeout = min(0.1, max(0.01, TICK_SECONDS / speed))

    def start_story(story_name, now):
        nonlocal active_story, active_stages, stage_index, stage_deadline
        nonlocal current_decision, last_story, settle_until
        active_story = STORY_ALIASES.get(story_name, story_name)
        if _is_high_excitation(current_decision):
            settle_until = max(settle_until, now + INTER_STORY_IDLE_SECONDS / speed)
        settle_seconds = max(0.0, settle_until - now) * speed
        active_stages = list(STORIES[active_story])
        if settle_seconds > 0.0:
            active_stages.insert(
                0,
                ("M4U0I0E1", settle_seconds, "settle before sleep", "待机过渡"),
            )
        stage_index = 0
        last_story = active_story
        code, hold, label_ascii, label_cn = active_stages[stage_index]
        current_decision = _decision_for_story_stage(
            active_story, code, 1, len(active_stages), label_ascii, label_cn, hold
        )
        stage_deadline = now + hold / speed
        print(f"\n[按键] 启动 {active_story}: {STORY_DESCRIPTIONS[active_story]}")
        if settle_seconds > 0.0:
            print(
                f"[规则] 当前或刚才处于E1+I1，先待机{settle_seconds / speed:.1f}s，"
                "再进入睡觉"
            )
        print(
            f"[回放] 阶段 1/{len(active_stages)}: "
            f"{code} {current_decision['action_name']}，保持{hold / speed:.1f}s"
        )
        write_decision(current_decision)

    try:
        with _SingleKeyReader() as keyboard:
            while True:
                key = keyboard.read(tick_timeout if active_story else 0.2)
                now = time.monotonic()

                if key == "q":
                    print("\n[按键] 已退出，仿真保持当前动作")
                    return
                if key == "h":
                    _print_interactive_story_help(speed)
                elif key == "0":
                    if _is_high_excitation(current_decision):
                        settle_until = max(
                            settle_until, now + INTER_STORY_IDLE_SECONDS / speed
                        )
                    active_story = None
                    active_stages = None
                    current_decision = _interactive_idle_decision()
                    write_decision(current_decision)
                    print("\n[按键] 已中止当前剧本并回到 M4U0I0E1 待机")
                elif key == "r":
                    if last_story is None:
                        print("\n[按键] 尚未选择剧本，请先按 1-7")
                    else:
                        start_story(last_story, now)
                elif key in STORY_KEY_BINDINGS:
                    start_story(STORY_KEY_BINDINGS[key], now)

                if active_story is None:
                    continue

                while active_story is not None and now >= stage_deadline:
                    stage_index += 1
                    if stage_index >= len(active_stages):
                        final_code = active_stages[-1][0]
                        print(
                            f"[回放] {active_story} 结束，仿真保持最终动作: "
                            f"{final_code} {ACTION_NAMES.get(final_code, final_code)}"
                        )
                        active_story = None
                        active_stages = None
                        break

                    code, hold, label_ascii, label_cn = active_stages[stage_index]
                    current_decision = _decision_for_story_stage(
                        active_story, code, stage_index + 1, len(active_stages),
                        label_ascii, label_cn, hold
                    )
                    stage_deadline += hold / speed
                    print(
                        f"[回放] 阶段 {stage_index + 1}/{len(active_stages)}: "
                        f"{code} {current_decision['action_name']}，保持{hold / speed:.1f}s"
                    )
                    write_decision(current_decision)

                if active_story is not None:
                    write_decision(current_decision)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--loop", action="store_true", help="剧本循环播放")
    parser.add_argument("--speed", type=float, default=1.0, help="剧本播放速度倍率")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--codes", type=str, default=None,
                      help="手动模式：逗号分隔的动作码序列，如 M4U0I0E1,M2U1I1E1")
    parser.add_argument("--hold", type=float, default=5.0, help="手动模式每个动作保持秒数")
    story_choices = sorted(set(STORIES) | set(STORY_ALIASES))
    mode.add_argument("--story", choices=story_choices, default=None,
                      help="命名互动剧本，如 轻声唤醒")
    mode.add_argument("--interactive", action="store_true",
                      help="用1-7单键交互调用七条唤醒剧本")
    mode.add_argument("--list-stories", action="store_true", help="列出全部唤醒剧本")
    args = parser.parse_args()

    if args.speed <= 0:
        parser.error("--speed必须大于0")

    if args.interactive:
        if args.loop:
            parser.error("交互式剧本不使用--loop；可按r重播上次剧本")
        run_interactive_stories(args.speed)
    elif args.list_stories:
        print_story_list()
    elif args.story:
        if args.loop:
            parser.error("命名互动剧本不支持--loop，避免积极回应直接跳回睡觉")
        run_story(args.story, args.speed)
    elif args.codes:
        run_manual([c.strip() for c in args.codes.split(",") if c.strip()], args.hold)
    else:
        run_scenario(args.loop, args.speed)


if __name__ == "__main__":
    main()
