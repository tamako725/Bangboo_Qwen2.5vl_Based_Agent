"""
交互式键盘驱动：在终端里按键切换动作，写入 bombu_decision_state.json 驱动网页查看器。

配合网页查看器（另开终端）：
    python sim/robot_viewer_server.py
    python sim/interactive_driver.py

两种模式：
    直接模式(默认)：按键 = 指定 action_code，立即下发给查看器（绕过决策引擎，
        最适合观察任意两个动作之间的切换/渐出/渐入表现）。
        python sim/interactive_driver.py

    引擎模式：按键 = 模拟一条感知输入，经 decision_engine 真实决策后再下发
        （EUI 平滑、迟滞、切换确认延迟都会参与，和实机联调同源）。
        python sim/interactive_driver.py --engine

按键说明（直接模式）见运行后屏幕上的帮助；按 h 重绘帮助，按 q 退出。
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
from sim.decision_command_io import DECISION_STATE_PATH, write_decision  # noqa: E402
from sim.action_motion_library import MOTION_GROUPS, MOTION_ALIASES, SINGLE_MOTIONS  # noqa: E402

SPECIAL_NAMES = {
    "SAFETY_OVERRIDE": "安全保护（跌落等）",
    "COMMAND_STOP": "语音急停",
}

ANIMATED_PRESETS = [
    ("1", "M4U0I0E1", "待机"),
    ("2", "M4U0I0E0", "睡觉"),
    ("3", "M2U0I1E1", "积极回应"),
    ("4", "M2U1I0E1", "紧张确认来源"),
    ("5", "M2U1I1E0", "戒备偷看"),
    ("6", "M1U0I1E1", "主动邀请关注"),
    ("7", "M2U0I0E0", "低强度接收"),
    ("8", "M2U0I0E1", "短促确认"),
    ("9", "M2U0I1E0", "温柔回应"),
]

M_PRESETS = [
    ("a", "M1U0I1E1", "主动邀请关注"),
    ("s", "M2U0I1E1", "积极回应"),
    ("d", "M3U0I1E1", "享受互动"),
    ("f", "M4U0I0E1", "待机"),
]

SPECIAL_PRESETS = [
    ("z", "SAFETY_OVERRIDE", SPECIAL_NAMES["SAFETY_OVERRIDE"]),
    ("x", "COMMAND_STOP", SPECIAL_NAMES["COMMAND_STOP"]),
]

ENGINE_TRIGGERS = [
    ("a", "有人靠近", "approach"),
    ("s", "喊邦布+主用户", "keyword"),
    ("d", "摸头连拍", "touch"),
    ("p", "夸奖", "praise"),
    ("!", "跌落", "fall"),
    ("x", "语音喊停", "stop"),
    ("f", "空场", "idle"),
]

# 决策引擎定义的全部 M/E/U/I 动作码。动作库中没有专属 BVH 的组合也要显示，
# 这类动作由 action_motion_library 按语义姿态生成。
ALL_ACTION_CODES = sorted(code for code in ACTION_NAMES if code.startswith("M"))


def action_name(code):
    return ACTION_NAMES.get(code) or SPECIAL_NAMES.get(code, code)


ALL_ACTION_PRESETS = [(code, code, action_name(code)) for code in ALL_ACTION_CODES]

# 32 个动作全部可用单键触发。常用动作沿用原来的数字/字母键，剩余动作从
# 未占用字母和分号中顺序分配；q/h/x/z/0 保留给退出、帮助、特殊通道和复位。
_PREFERRED_ACTION_KEYS = {
    "M4U0I0E1": "1", "M4U0I0E0": "2", "M2U0I1E1": "3",
    "M2U1I0E1": "4", "M2U1I1E0": "5", "M1U0I1E1": "6",
    "M2U0I0E0": "7", "M2U0I0E1": "8", "M2U0I1E0": "9",
    "M3U0I1E1": "d",
}
_ACTION_KEY_POOL = list("abcdefghijklmnopqrstuvwxyz") + [";"]
_ACTION_KEY_POOL = [key for key in _ACTION_KEY_POOL if key not in {"q", "h", "x", "z", "d"}]
ACTION_KEYS = dict(_PREFERRED_ACTION_KEYS)
for _code in ALL_ACTION_CODES:
    if _code not in ACTION_KEYS:
        ACTION_KEYS[_code] = _ACTION_KEY_POOL.pop(0)
ACTION_CODES_BY_KEY = {key: code for code, key in ACTION_KEYS.items()}


def _empty_states():
    vision = {
        "person_present": False,
        "primary_user_detected": False,
        "face_emotion": "unknown",
        "eye_contact": False,
        "gesture": "none",
        "distance_trend": "unknown",
        "distance_level": "unknown",
    }
    audio = {
        "speech_detected": False,
        "speech_directed_to_robot": "unknown",
        "asr_text": "",
        "speech_emotion": "unknown",
        "keyword": "none",
        "beat_detected": False,
        "semantic_intent": "unknown",
        "semantic_intent_confidence": 0.0,
    }
    touch = {"touch_detected": False, "touch_type": "none", "touch_area": "unknown", "duration_ms": 0}
    physical = {
        "being_moved": False, "shake_detected": False, "body_posture": "upright",
        "fall_detected": False, "physical_state": "idle",
    }
    safety = {"is_triggered": False}
    events = {}
    return vision, audio, touch, physical, safety, events


def _apply_engine_trigger(trigger, first_tick=False):
    v, a, t, p, s, e = _empty_states()
    if trigger == "approach":
        v["person_present"] = True
        v["distance_trend"] = "approaching"
    elif trigger == "keyword":
        v["person_present"] = True
        v["primary_user_detected"] = True
        v["eye_contact"] = True
        a["keyword"] = "邦布"
        a["speech_detected"] = True
        if first_tick:
            e["keyword_just_detected"] = True
    elif trigger == "touch":
        v["person_present"] = True
        v["primary_user_detected"] = True
        t["touch_detected"] = True
        t["touch_type"] = "pat"
        t["touch_area"] = "head"
        t["duration_ms"] = 900
    elif trigger == "praise":
        v["person_present"] = True
        v["primary_user_detected"] = True
        v["eye_contact"] = True
        v["face_emotion"] = "happy"
        a["semantic_intent"] = "praise"
        a["semantic_intent_confidence"] = 0.9
    elif trigger == "fall":
        p["fall_detected"] = True
        p["body_posture"] = "fallen_or_lying"
        p["physical_state"] = "fallen"
        s["is_triggered"] = True
    elif trigger == "stop":
        v["person_present"] = True
        v["primary_user_detected"] = True
        a["speech_detected"] = True
        a["semantic_intent"] = "command_stop"
        a["semantic_intent_confidence"] = 0.95
        if first_tick:
            e["command_stop_just_detected"] = True
    return v, a, t, p, s, e


class TerminalUI:
    """单键读取；界面只在启动/按键/状态变化时刷新，空等时不刷屏。"""

    def __init__(self):
        self._fd = sys.stdin.fileno()
        self._old = termios.tcgetattr(self._fd)

    def __enter__(self):
        tty.setcbreak(self._fd)
        return self

    def __exit__(self, *args):
        termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)
        sys.stdout.write("\033[?25h\n")
        sys.stdout.flush()

    def read_key(self, timeout=0.2):
        try:
            ready, _, _ = select.select([sys.stdin], [], [], timeout)
        except KeyboardInterrupt:
            return "QUIT"
        if not ready:
            return None
        ch = sys.stdin.read(1)
        if ch == "\x03":  # Ctrl+C
            return "QUIT"
        if ch != "\x1b":
            return ch
        if not select.select([sys.stdin], [], [], 0.01)[0]:
            return ch
        seq = sys.stdin.read(2)
        if seq == "[A":
            return "UP"
        if seq == "[B":
            return "DOWN"
        if seq == "[C":
            return "RIGHT"
        if seq == "[D":
            return "LEFT"
        return ch

    @staticmethod
    def clear():
        sys.stdout.write("\033[2J\033[H\033[?25l")
        sys.stdout.flush()

    @staticmethod
    def write_at(row, text):
        sys.stdout.write(f"\033[{row};1H\033[K{text}")
        sys.stdout.flush()


class DirectScreen:
    """直接模式：静态帮助画一次，动态区按行局部更新。"""

    # 动态区起始行（1-based，与 _draw_static 布局一致）
    ROW_CURRENT = 5
    ROW_LAST = 6
    ROW_ANIM_START = 9

    def __init__(self, animated_set):
        self._animated_set = animated_set
        self._draw_static()

    def _draw_static(self):
        TerminalUI.clear()
        lines = [
            "邦布仿真 · 交互式动作驱动（直接模式）",
            f"命令文件: {os.path.abspath(DECISION_STATE_PATH)}",
            "=" * 56,
            "",  # row 4 spacer -> ROW_CURRENT=5
            "",  # row 5 current -> filled by update
            "",  # row 6 last op
            "-" * 56,
            "【动作状态】[有动画]：已接入 BVH；[固定姿态]：语义姿态生成",
        ]
        for i, text in enumerate(lines, start=1):
            TerminalUI.write_at(i, text)
        self._row_all = self.ROW_ANIM_START + 1
        TerminalUI.write_at(
            self.ROW_ANIM_START,
            "【全部动作清单】（* 当前；[有动画] 已接入 BVH；[固定姿态] 语义姿态）",
        )
        for index, (_, code, label) in enumerate(ALL_ACTION_PRESETS):
            key = ACTION_KEYS[code]
            animation_status = "[有动画]" if code in self._animated_set else "[固定姿态]"
            TerminalUI.write_at(
                self._row_all + index,
                f"  {key:>2}  {code}  {label:<12} {animation_status}",
            )
        row = self._row_all + len(ALL_ACTION_PRESETS)
        TerminalUI.write_at(row, "【特殊通道】")
        row += 1
        self._row_special = row
        for key, code, label in SPECIAL_PRESETS:
            TerminalUI.write_at(row, f"  {key}   {code}  {label}")
            row += 1
        TerminalUI.write_at(row, "【自定义 EUI】（在当前码上微调，立即生效）")
        row += 1
        TerminalUI.write_at(row, "  ←/→  M通道减/增(1~4)    E  切换E位    U  切换U位    I  切换I位")
        row += 1
        TerminalUI.write_at(row, "  0    重置为 M4U0I0E1 待机")
        row += 1
        TerminalUI.write_at(row, "-" * 56)
        row += 1
        TerminalUI.write_at(row, "  h  重绘帮助    q  退出    （等待按键，界面不会自动刷新）")

    def update(self, current_code, last_msg):
        name = action_name(current_code)
        anim_tag = " [有动画]" if current_code in self._animated_set else ""
        TerminalUI.write_at(self.ROW_CURRENT, f"当前动作: {current_code}  {name}{anim_tag}")
        TerminalUI.write_at(self.ROW_LAST, f"上次操作: {last_msg}")

        for index, (_, code, label) in enumerate(ALL_ACTION_PRESETS):
            key = ACTION_KEYS[code]
            mark = "*" if code == current_code else " "
            animation_status = "[有动画]" if code in self._animated_set else "[固定姿态]"
            TerminalUI.write_at(
                self._row_all + index,
                f"  {key:>2} {mark} {code}  {label:<12} {animation_status}",
            )
        row = self._row_special
        for key, code, label in SPECIAL_PRESETS:
            mark = "*" if code == current_code else " "
            TerminalUI.write_at(row, f"  {key} {mark} {code}  {label}")
            row += 1

    def redraw(self):
        self._draw_static()


class EngineScreen:
    """引擎模式：帮助画一次；决策/EUI 变化时才刷新状态行。"""

    ROW_CURRENT = 5
    ROW_TRIGGER = 6
    ROW_LAST = 7
    ROW_EUI = 8

    def __init__(self):
        self._draw_static()

    def _draw_static(self):
        TerminalUI.clear()
        TerminalUI.write_at(1, "邦布仿真 · 交互式动作驱动（引擎模式）")
        TerminalUI.write_at(2, f"命令文件: {os.path.abspath(DECISION_STATE_PATH)}")
        TerminalUI.write_at(3, "=" * 56)
        TerminalUI.write_at(10, "-" * 56)
        TerminalUI.write_at(11, "【模拟感知输入 → decision_engine → 仿真】")
        row = 12
        for key, label, _ in ENGINE_TRIGGERS:
            TerminalUI.write_at(row, f"  {key}  {label}")
            row += 1
        TerminalUI.write_at(row, "-" * 56)
        row += 1
        TerminalUI.write_at(row, "  r  重置引擎    h  重绘帮助    q  退出")

    def update(self, decision, trigger_label, last_msg):
        code = decision["action_code"]
        name = action_name(code)
        TerminalUI.write_at(self.ROW_CURRENT, f"当前决策: {code}  {name}")
        TerminalUI.write_at(self.ROW_TRIGGER, f"持续触发: {trigger_label or '（无，空场）'}")
        TerminalUI.write_at(self.ROW_LAST, f"上次操作: {last_msg or '—'}")
        TerminalUI.write_at(
            self.ROW_EUI,
            f"M={decision.get('M', '?')}   "
            f"E={decision.get('E', 0):.1f}({decision.get('E_bit', 0)})   "
            f"U={decision.get('U', 0):.1f}({decision.get('U_bit', 0)})   "
            f"I={decision.get('I', 0):.1f}({decision.get('I_bit', 0)})",
        )

    def redraw(self):
        self._draw_static()


def _toggle_bit(code, bit_char):
    idx = {"E": 7, "U": 3, "I": 5}[bit_char]
    new_bit = "0" if code[idx] == "1" else "1"
    return code[:idx] + new_bit + code[idx + 1:]


def _shift_m(code, delta):
    m = int(code[1])
    m = (m - 1 + delta) % 4 + 1
    return f"M{m}" + code[2:]


def _emit_direct(code, msg=""):
    payload = {
        "action_code": code,
        "action_name": action_name(code),
        "M": code[:2] if code.startswith("M") else code,
        "E": 36.0, "U": 15.0, "I": 40.0,
        "E_bit": int(code[7]) if len(code) >= 8 and code[0] == "M" else 0,
        "U_bit": int(code[3]) if len(code) >= 4 and code[0] == "M" else 0,
        "I_bit": int(code[5]) if len(code) >= 6 and code[0] == "M" else 0,
    }
    write_decision(payload)
    return f"{msg}{code} {action_name(code)}"


def run_direct():
    animated_set = set(MOTION_GROUPS.keys()) | set(SINGLE_MOTIONS.keys()) | set(MOTION_ALIASES.keys())
    current = "M4U0I0E1"
    last_msg = _emit_direct(current, "初始 → ")
    key_map = {key: (code, action_name(code)) for code, key in ACTION_KEYS.items()}
    for key, code, label in SPECIAL_PRESETS:
        key_map[key] = (code, label)

    with TerminalUI() as ui:
        screen = DirectScreen(animated_set)
        screen.update(current, last_msg)

        while True:
            key = ui.read_key(timeout=0.2)
            if key is None:
                continue
            if key in ("q", "QUIT"):
                break
            if key == "h":
                screen.redraw()
                screen.update(current, last_msg)
                continue
            if key == "0":
                current = "M4U0I0E1"
                last_msg = _emit_direct(current, "重置 → ")
                screen.update(current, last_msg)
                continue
            if key in key_map:
                current, label = key_map[key]
                last_msg = _emit_direct(current, f"[{key}] {label} → ")
                screen.update(current, last_msg)
                continue
            if key == "LEFT":
                current = _shift_m(current, -1)
                last_msg = _emit_direct(current, "M- → ")
                screen.update(current, last_msg)
            elif key == "RIGHT":
                current = _shift_m(current, +1)
                last_msg = _emit_direct(current, "M+ → ")
                screen.update(current, last_msg)
            elif key == "E" and current.startswith("M"):
                current = _toggle_bit(current, "E")
                last_msg = _emit_direct(current, "E切换 → ")
                screen.update(current, last_msg)
            elif key == "U" and current.startswith("M"):
                current = _toggle_bit(current, "U")
                last_msg = _emit_direct(current, "U切换 → ")
                screen.update(current, last_msg)
            elif key == "I" and current.startswith("M"):
                current = _toggle_bit(current, "I")
                last_msg = _emit_direct(current, "I切换 → ")
                screen.update(current, last_msg)


def run_engine():
    engine = RuleBasedDecisionEngine()
    trigger_label = "空场"
    last_msg = ""
    key_map = {key: (label, tid) for key, label, tid in ENGINE_TRIGGERS}
    active_trigger = "idle"
    first_tick = True
    last_code = None
    last_draw = 0.0

    with TerminalUI() as ui:
        screen = EngineScreen()

        while True:
            v, a, t, p, s, e = _apply_engine_trigger(active_trigger, first_tick=first_tick)
            first_tick = False
            now = time.time()
            decision = engine.update(v, a, touch_state=t, safety_state=s,
                                     physical_state=p, events=e, now=now)
            write_decision(decision)

            code = decision["action_code"]
            if code != last_code or now - last_draw >= 0.5:
                screen.update(decision, trigger_label, last_msg)
                last_code = code
                last_draw = now

            key = ui.read_key(timeout=0.05)
            if key is None:
                continue
            if key in ("q", "QUIT"):
                break
            if key == "h":
                screen.redraw()
                screen.update(decision, trigger_label, last_msg)
                continue
            if key == "r":
                engine = RuleBasedDecisionEngine()
                active_trigger = "idle"
                trigger_label = "空场（引擎已重置）"
                first_tick = True
                last_code = None
                last_msg = "决策引擎已重置"
                continue
            if key in key_map:
                trigger_label, active_trigger = key_map[key]
                first_tick = True
                last_msg = f"[{key}] 触发: {trigger_label}"
                last_code = None


def main():
    if not sys.stdin.isatty():
        print("错误: 交互驱动需要在真实终端里运行（stdin 必须是 TTY）。", file=sys.stderr)
        print("用法: python sim/interactive_driver.py", file=sys.stderr)
        sys.exit(1)

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", action="store_true",
                        help="引擎模式：按键模拟感知输入，经 decision_engine 决策")
    args = parser.parse_args()
    try:
        if args.engine:
            run_engine()
        else:
            run_direct()
    except KeyboardInterrupt:
        pass
    finally:
        print("已退出交互驱动。")


if __name__ == "__main__":
    main()
