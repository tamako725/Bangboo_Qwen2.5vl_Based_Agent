"""
决策结果 -> 运动查看器的 JSON 命令桥（写端/读端共用，纯标准库）。

沿用本仓库既有的跨进程模式（audio_process_worker那套）：写端原子写JSON文件
（临时文件+os.replace），读端轮询，读失败沿用上一次的值。

写端有两个：bombu_live_demo.py(实时模式) 和 sim/replay_decision_driver.py(回放模式)；
读端为 sim/robot_viewer_server.py。两种模式写的是同一种文件，查看器无需区分。

文件路径用环境变量 BOMBU_DECISION_STATE_PATH 指定，默认 bombu_decision_state.json
（相对当前工作目录——实时/回放驱动和查看器要么在同一目录启动，要么都显式设这个环境变量）。
"""

import json
import os
import tempfile
import time

DECISION_STATE_PATH = os.environ.get("BOMBU_DECISION_STATE_PATH", "bombu_decision_state.json")

DEFAULT_DECISION = {
    "action_code": "M4U0I0E1",   # 与decision_engine.ActionSelector的初始默认一致
    "action_name": "待机",
    "M": "M4",
    "E": 36.0, "U": 15.0, "I": 40.0,
    "E_bit": 1, "U_bit": 0, "I_bit": 0,
    "debug": {},
    "timestamp": 0.0,
}


def write_decision(decision, path=DECISION_STATE_PATH):
    """把decision_engine.update()的返回值写成命令文件（原子写）"""
    payload = {
        "action_code": decision["action_code"],
        "action_name": decision.get("action_name", ""),
        "M": decision.get("M", ""),
        "E": decision.get("E", 0.0), "U": decision.get("U", 0.0), "I": decision.get("I", 0.0),
        "E_bit": decision.get("E_bit", 0), "U_bit": decision.get("U_bit", 0),
        "I_bit": decision.get("I_bit", 0),
        "debug": decision.get("debug", {}),
        "timestamp": time.time(),
    }
    # 回放剧本可选地携带仿真人脸目标坐标。实时决策没有该字段，因而不会
    # 覆盖操作者在 Isaac 窗口内通过键盘调整的目标位置。
    if decision.get("face_target") is not None:
        payload["face_target"] = decision["face_target"]
    dir_name = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp_path = tempfile.mkstemp(dir=dir_name, prefix=".bombu_decision_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


class DecisionReader:
    """仿真端轮询读取。文件缺失/写到一半时沿用上次的值，永不抛异常。"""

    def __init__(self, path=DECISION_STATE_PATH):
        self._path = path
        self._last = dict(DEFAULT_DECISION)

    def read(self):
        try:
            with open(self._path, "r") as f:
                payload = json.load(f)
            if "action_code" in payload:
                self._last = payload
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            pass
        return dict(self._last)
