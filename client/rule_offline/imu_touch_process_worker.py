"""
D线独立进程worker。

只import line_d_dev，完全不碰line_b_dev/line_c_dev/cv2/mediapipe/torch，
作为一个真正独立的操作系统进程运行(由bombu_live_demo.py用subprocess启动)。

为什么要用独立进程：跟C线接入时发现的问题同一个道理——不同的原生库(这次是
pyserial跟mediapipe/torch)同进程里共存有潜在的ABI冲突风险，用独立进程彻底
隔离最省心，风险最低，也是这套系统目前已经验证过、稳定跑得动的架构模式。

跟主进程的通信方式：写本地JSON文件(BOMBU_DLINE_STATE_PATH)，"写临时文件+
原子rename"，跟audio_process_worker.py的做法完全一致。

一次性事件(触觉tap/pat/hold、跌落)的处理：不用计数器方案(C线那种)，而是让
worker自己维护"事件发生后维持一段展示时长，然后自动衰减回中性值"——原因是
decision_engine这边对touch_state/safety_state都是按"当前是不是True"直接判断
(不像C线的command_stop需要精确的"只触发一次"语义)，所以只要保证状态在事件发生
后能被主进程稳定读到一段时间、之后又能恢复正常，就足够了，不需要额外的计数器
去重机制，实现更简单。

运行方式：
    python imu_touch_process_worker.py
    (一般不需要手动运行，由bombu_live_demo.py自动用subprocess拉起)

    如果自动检测串口不对，可以用环境变量指定：
    BOMBU_D_LINE_PORT=/dev/cu.usbmodem1101 python imu_touch_process_worker.py
"""

import json
import os
import tempfile
import time

import line_d_dev as ld

STATE_FILE_PATH = os.environ.get("BOMBU_DLINE_STATE_PATH", "bombu_dline_state.json")
SERIAL_PORT_OVERRIDE = os.environ.get("BOMBU_D_LINE_PORT")  # 不设置就自动检测

# 触觉事件(tap/pat/hold)触发后，touch_detected维持True展示多久，之后自动衰减回中性值。
# 这个值只影响主进程能"看多久"这次触摸，不影响识别本身的判定逻辑(那部分在line_d_dev.py里)。
TOUCH_DISPLAY_HOLD_SECONDS = 1.0

# fall_detected触发后，safety_state.is_triggered维持True多久，再自动清除。
# 直接决定decision_engine那边SAFETY_OVERRIDE这个动作大概会播多久——太短可能还没让人
# 反应过来就结束了，太长又会让机器人卡在这个状态出不来，1.5秒是个占位起点，需要实测调整。
SAFETY_HOLD_SECONDS = 1.5

NO_TOUCH_STATE = {
    "touch_detected": False,
    "touch_type": "none",
    "touch_area": "unknown",
    "duration_ms": 0,
}

DEFAULT_PHYSICAL_STATE = {
    "being_moved": False,
    "shake_detected": False,
    "body_posture": "unknown",
    "fall_detected": False,
    "physical_state": "idle",
    "shake_trigger_count": 0,
    "shake_intensity_active": False,
}

DEFAULT_SAFETY_STATE = {"is_triggered": False}


def _atomic_write_json(path, data):
    """写临时文件再rename，避免读者读到写了一半的文件，跟audio_process_worker.py的做法一致"""
    dir_name = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp_path = tempfile.mkstemp(dir=dir_name, prefix=".bombu_dline_state_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


class _StateWriter:
    """
    维护touch_state/physical_state/safety_state三块状态，每次有更新就整体写一次JSON。
    touch_state和safety_state各自带一个"展示到期时间"，到期后自动衰减回中性值，
    不需要主进程做任何额外的去重/计数器处理，直接读当前值就行。
    """

    def __init__(self, path):
        self._path = path
        self._touch_state = dict(NO_TOUCH_STATE)
        self._touch_expires_at = None
        self._physical_state = dict(DEFAULT_PHYSICAL_STATE)
        self._safety_state = dict(DEFAULT_SAFETY_STATE)
        self._safety_expires_at = None
        self._flush()

    def set_touch_event(self, touch_body_state: dict, now: float):
        self._touch_state = touch_body_state
        self._touch_expires_at = now + TOUCH_DISPLAY_HOLD_SECONDS
        self._flush()

    def set_physical_state(self, physical_state: dict):
        self._physical_state = physical_state
        self._flush()

    def set_fall_detected(self, now: float):
        self._safety_state = {"is_triggered": True}
        self._safety_expires_at = now + SAFETY_HOLD_SECONDS
        self._flush()

    def maybe_decay(self, now: float):
        """检查touch_state/safety_state是否到了该自动衰减回中性值的时候，有变化才写文件"""
        changed = False
        if self._touch_expires_at is not None and now >= self._touch_expires_at:
            self._touch_state = dict(NO_TOUCH_STATE)
            self._touch_expires_at = None
            changed = True
        if self._safety_expires_at is not None and now >= self._safety_expires_at:
            self._safety_state = dict(DEFAULT_SAFETY_STATE)
            self._safety_expires_at = None
            changed = True
        if changed:
            self._flush()

    def _flush(self):
        payload = {
            "touch_state": self._touch_state,
            "physical_state": self._physical_state,
            "safety_state": self._safety_state,
            "written_at": time.time(),
        }
        _atomic_write_json(self._path, payload)


def main():
    print(f"[D线进程] 状态文件路径: {os.path.abspath(STATE_FILE_PATH)}")

    writer = _StateWriter(STATE_FILE_PATH)
    touch_recognizer = ld.TouchPatternRecognizer()
    physical_tracker = ld.PhysicalStateTracker()

    try:
        conn = ld.open_serial_connection(SERIAL_PORT_OVERRIDE)
    except Exception as exc:
        print(f"[D线进程] 串口连接失败，D线数据将保持默认占位值: {exc}")
        # 串口连不上也不让整个进程崩溃退出——保持进程存活、状态文件维持默认值，
        # 主进程那边该怎么跑还怎么跑，只是touch/safety这两块拿到的永远是空数据。
        # 这样不会因为D线硬件没接/接错端口就影响B+C线的联调。
        while True:
            time.sleep(5)
        return

    print("[D线进程] 串口已连接，开始监听触觉+姿态数据\n")

    import serial

    try:
        while True:
            try:
                raw_line = conn.readline()
            except (serial.serialutil.SerialException, OSError) as exc:
                # 串口意外断开(USB线松动/设备拔出/被其他程序抢占等)，不让整个子进程
                # 崩溃退出——跟line_d_dev.py独立运行时的处理方式一致，见
                # ld.reconnect_serial_with_retry()的说明。
                print(f"[{time.strftime('%H:%M:%S')}] [D线进程] 串口读取出错(设备可能被"
                      f"拔出/线松了/被其他程序占用): {exc}")
                try:
                    conn.close()
                except Exception:
                    pass
                conn = ld.reconnect_serial_with_retry(SERIAL_PORT_OVERRIDE)
                continue
            now = time.monotonic()

            if raw_line:
                try:
                    line = raw_line.decode("utf-8", errors="ignore")
                except Exception:
                    line = ""

                sensor_states = ld.parse_pressure_line(line)
                if sensor_states is not None:
                    events = touch_recognizer.update(sensor_states, t=now)
                    for ev in events:
                        body_state = ld.build_touch_body_state(ev)
                        print(f"[{time.strftime('%H:%M:%S')}] [D线-触觉] {body_state}  "
                              f"(repeat_count={ev.repeat_count})")
                        writer.set_touch_event(body_state, now)

                else:
                    imu_reading = ld.parse_imu_line(line)
                    if imu_reading is not None:
                        physical_state = physical_tracker.update(imu_reading, t=now)
                        writer.set_physical_state(physical_state)
                        if physical_state["fall_detected"]:
                            print(f"[{time.strftime('%H:%M:%S')}] [D线-姿态] !! 检测到跌落 !!  "
                                  f"{physical_state}")
                            writer.set_fall_detected(now)
                        elif physical_state["shake_detected"]:
                            print(f"[{time.strftime('%H:%M:%S')}] [D线-姿态] 检测到晃动  "
                                  f"{physical_state}")

            # 不管这一轮readline有没有读到新数据，都要检查一下是否该自动衰减回中性值了
            writer.maybe_decay(now)

    except KeyboardInterrupt:
        pass
    finally:
        conn.close()
        print("[D线进程] 已退出")


if __name__ == "__main__":
    main()
