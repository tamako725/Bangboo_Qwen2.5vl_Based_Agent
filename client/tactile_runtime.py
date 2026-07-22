"""Local serial runtime for the existing D-line touch and IMU recognizers."""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time


DEFAULT_LINE_D_PATH = os.path.expanduser(
    os.environ.get(
        "BOMB_LINE_D_PATH",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "bundled_line_d.py"),
    )
)


def load_line_d(path=DEFAULT_LINE_D_PATH):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"触觉感知文件不存在: {path}")
    spec = importlib.util.spec_from_file_location("bangboo_line_d_dev", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载触觉感知模块: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TactileRuntime:
    def __init__(self, on_state, on_status=None, port=None, reconnect_seconds=1.0,
                 max_reconnect_seconds=10.0):
        self.on_state = on_state
        self.on_status = on_status or (lambda _status: None)
        self.port = port or os.environ.get("BOMB_TACTILE_PORT") or None
        self.reconnect_seconds = reconnect_seconds
        self.max_reconnect_seconds = max_reconnect_seconds
        self.imu_enabled = os.environ.get("BOMB_IMU_ENABLED", "0").lower() in {
            "1", "true", "yes", "on"
        }
        self._stop = threading.Event()

    def start(self):
        thread = threading.Thread(target=self.run, daemon=True, name="tactile-serial")
        thread.start()
        return thread

    def stop(self):
        self._stop.set()

    def run(self):
        retry_seconds = self.reconnect_seconds
        while not self._stop.is_set():
            connection = None
            try:
                line_d = load_line_d()
                connection = line_d.open_serial_connection(self.port)
                touch_recognizer = line_d.TouchPatternRecognizer()
                physical_tracker = line_d.PhysicalStateTracker()
                self.on_status(f"connected:{connection.port}")
                retry_seconds = self.reconnect_seconds

                while not self._stop.is_set():
                    raw_line = connection.readline()
                    if not raw_line:
                        continue
                    line = raw_line.decode("utf-8", errors="ignore")
                    now = time.monotonic()

                    sensor_states = line_d.parse_pressure_line(line)
                    if sensor_states is not None:
                        for event in touch_recognizer.update(sensor_states, t=now):
                            self.on_state(
                                touch_state=line_d.build_touch_body_state(event),
                                physical_state=None,
                            )
                        continue

                    imu_reading = line_d.parse_imu_line(line)
                    if self.imu_enabled and imu_reading is not None:
                        physical_state = physical_tracker.update(imu_reading, t=now)
                        self.on_state(touch_state=None, physical_state=physical_state)
            except Exception as exc:
                self.on_status(
                    f"error:{type(exc).__name__}:{exc};retry_in={retry_seconds:.0f}s"
                )
                self._stop.wait(retry_seconds)
                retry_seconds = min(retry_seconds * 2, self.max_reconnect_seconds)
            finally:
                if connection is not None:
                    try:
                        connection.close()
                    except Exception:
                        pass
