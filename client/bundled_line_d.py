"""
邦布 D线开发文件 (line_d_dev.py)

对应硬件：ESP32-S3 N16R8 + 三片压敏电阻 + MPU6050（PressureSensors.ino），
串口协议见同工程README，摘要如下（跟固件代码对齐过）：

    波特率 115200
    固件周期性输出两类数据行：
        触觉(D.2用)：
            PRESSURE t=1234 stable_mask=5 raw_mask=5 1=1 2=0 3=1
            STATE    t=1234 stable_mask=5 raw_mask=5 1=1 2=0 3=1
            BOOT     t=0    stable_mask=0 raw_mask=0 1=0 2=0 3=0
        姿态(D.3用，默认每500ms一条，也可以用"imu"命令手动查询一次)：
            IMU t=1234 roll=1.23 pitch=4.56 yaw=7.89 ax=0.001 ay=0.002 az=0.998 gx=0.01 gy=0.02 gz=0.03
            roll/pitch已经在固件层面按安装方向做过轴交换和方向修正，ax/ay/az单位是g，
            gx/gy/gz单位是deg/s。yaw只由陀螺仪积分得到，没有磁力计校正，会缓慢漂移，
            这份代码不使用yaw做任何判断。
    这份代码直接解析对应字段，不依赖mask/其他内部字段。
    RAW/PINS/帮助文本/OK/ERR/IMU_CAL等非数据行会被直接忽略，不影响状态机。

功能范围（自包含单文件，直接运行，不依赖其他自定义模块，风格和line_b_dev.py一致）：

    1. D.2 触觉模式识别：3个位置(head头/hand手/belly肚子) x 3种时序模式
       (tap单击/pat连拍/hold长按) = 9类模式，只用二值触发信号的时序，不依赖力度
       （模拟压力分级还在to-do里）。

    2. D.3 姿态/运动感知（新增，基于MPU6050）：
        - body_posture：根据roll/pitch粗分为upright(直立)/tilted(倾斜)/
          fallen_or_lying(接近水平，可能倒地或被放平)
        - shake_detected：陀螺仪幅值突变检测，跟C.4巨响检测(LoudNoiseDetector)
          同一套"基线+突变倍数+冷却"设计思路
        - being_moved：陀螺仪幅值持续(不是瞬时)超过阈值一段时间，判断"正在被移动/搬动"，
          跟瞬时的shake区分开
        - fall_detected：经典三段式跌落检测——自由落体(加速度幅值骤降接近0g)
          -> 短时间窗口内的撞击尖峰(加速度幅值骤升) -> 撞击后姿态确认为非直立并保持一段时间，
          三个条件都满足才判定为真正跌落，避免"被人为快速移动"或"轻轻放下"被误判
        - physical_state：综合以上几个信号的粗粒度状态标签
          (fallen > shaking > being_carried > idle，按这个优先级取一个)
        fall_detected触发时同时给出一个safety_state风格的{"is_triggered": True}，
        可以直接喂给decision_engine.update()的safety_state参数，接上之前设计好的
        SAFETY_OVERRIDE打断机制。

    3. 串口自动读取：自动扫描并连接ESP32-S3的USB CDC串口，解析固件输出的两类数据行，
       分别喂给D.2和D.3的识别器，实时打印结果。

输出格式（对齐《邦布感知与决策三周开发方案》D.5节 TouchBodyState）：
    D.2部分覆盖touch相关的4个字段：
        touch_detected: bool / touch_type: str(tap/pat/hold三种子集) /
        touch_area: str(head/hand/belly) / duration_ms: int
    D.3部分覆盖剩下的IMU相关字段：
        being_moved: bool / shake_detected: bool / body_posture: str /
        fall_detected: bool / physical_state: str
    force_level依然没有(D线还是二值FSR，没有力度传感器)，safety_state单独通过
    build_safety_state()给出，不是TouchBodyState本身的字段，是给decision_engine用的。

运行方式：
    pip install pyserial
    python line_d_dev.py
        自动检测串口并开始实时识别(D.2+D.3都会跑)，Ctrl+C退出。

    python line_d_dev.py --port /dev/cu.usbmodem1101
        手动指定端口（自动检测失败或者接了多个设备时用这个）。

    python line_d_dev.py --selftest
        跑一遍不依赖硬件的时序状态机自测（回归测试用，不会尝试打开串口）。

给decision_engine接入的方式（跟B线"以模块方式导入，不改动原文件"的约定一致）：
    import line_d_dev as ld
    touch_recognizer = ld.TouchPatternRecognizer()
    physical_tracker = ld.PhysicalStateTracker()
    ...每帧调用 touch_recognizer.update(sensor_states, t) 拿到events，对每个event
    调用 ld.build_touch_body_state(event) 转成TouchBodyState风格的字典；
    每次收到IMU读数调用 physical_tracker.update(imu_reading, t) 拿到D.3那几个字段，
    fall_detected为True时用 ld.build_safety_state(True) 喂给decision_engine的
    safety_state参数。
    如果要连着串口一起跑，直接复用本文件里的open_serial_connection()、
    parse_pressure_line()、parse_imu_line()，不用重新写一遍解析逻辑。
"""

import argparse
import math
import re
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional


# ===========================================================================
# 第一部分：触觉模式识别
# ===========================================================================

# ---- 可调参数：时间阈值（单位：秒） ----
SHORT_PRESS_MAX = 0.30   # 低于此时长视为"短触发"，是tap/pat的候选
HOLD_MIN = 0.80          # 高于此时长直接判定为hold，不参与pat计数
PAT_WINDOW = 0.50        # 短触发计数窗口：窗口内>=2次短触发才算pat，否则算tap
                         # 这个值直接决定tap/pat判定的延迟：等这么久确认"没有第二次"才敢下结论
                         # 调小可以降低延迟，但要求两次拍打必须靠得更近才能被识别成pat
                         # 调大则相反：识别更宽容，但等待感更明显。按你反馈的延迟问题，
                         # 从1.5s调到0.5s（人正常连续拍打的间隔通常远小于0.5s，够用）

PARTS = ("head", "hand", "belly")

# 注意：这里用的是文档D.5里touch_type枚举(none/stroke/pat/tap/hold/hug/poke)的子集，
# 不是随便起的名字。当前硬件测不出滑动(stroke)、多点大面积同时触发(hug)、
# 力度达标的强触(poke)，所以只产出tap/pat/hold三种。
PATTERNS = ("tap", "pat", "hold")


@dataclass
class TouchEvent:
    part: str        # "head" / "hand" / "belly"
    pattern: str     # "tap" / "pat" / "hold"
    timestamp: float
    duration_ms: int = 0     # 这次手势的持续时间（tap/hold是单次按压时长；pat是从第一次到最后一次短触发的时间跨度）
    repeat_count: int = 1    # 仅pat有意义，记录本次窗口内实际短触发次数（>=2）

    @property
    def label(self) -> str:
        return f"{self.part}_{self.pattern}"


class _SinglePointTouchDetector:
    """单个FSR传感器（对应一个部位）的时序状态机，只依赖二值触发信号的上升/下降沿。"""

    def __init__(self, part: str,
                 short_press_max: float = SHORT_PRESS_MAX,
                 hold_min: float = HOLD_MIN,
                 pat_window: float = PAT_WINDOW):
        self.part = part
        self._short_press_max = short_press_max
        self._hold_min = hold_min
        self._pat_window = pat_window

        self._pressed = False
        self._press_start: Optional[float] = None

        # 短触发缓冲区：记录窗口内每次短触发的(开始时间, 结束时间)，用于pat计数和duration计算
        self._short_presses: List[tuple] = []
        self._decision_deadline: Optional[float] = None

    def update(self, raw_state: bool, t: float) -> Optional[TouchEvent]:
        event: Optional[TouchEvent] = None

        if not self._pressed and raw_state:
            self._pressed = True
            self._press_start = t

        elif self._pressed and not raw_state:
            self._pressed = False
            start_time = self._press_start if self._press_start is not None else t
            duration = t - start_time
            self._press_start = None

            if duration >= self._hold_min:
                # hold优先级最高，直接产出事件，同时清空短触发缓冲
                event = TouchEvent(part=self.part, pattern="hold", timestamp=t,
                                    duration_ms=int(round(duration * 1000)))
                self._short_presses.clear()
                self._decision_deadline = None
            else:
                self._short_presses.append((start_time, t))
                self._decision_deadline = t + self._pat_window

        if (event is None
                and self._decision_deadline is not None
                and t >= self._decision_deadline
                and not self._pressed):
            n = len(self._short_presses)
            if n >= 2:
                span_ms = int(round((self._short_presses[-1][1] - self._short_presses[0][0]) * 1000))
                event = TouchEvent(part=self.part, pattern="pat", timestamp=t,
                                    duration_ms=span_ms, repeat_count=n)
            elif n == 1:
                s, e = self._short_presses[0]
                event = TouchEvent(part=self.part, pattern="tap", timestamp=t,
                                    duration_ms=int(round((e - s) * 1000)))
            self._short_presses.clear()
            self._decision_deadline = None

        return event

    @property
    def is_pressed(self) -> bool:
        return self._pressed


class TouchPatternRecognizer:
    """
    汇总head/hand/belly三个位置的独立状态机。跨位置的组合模式
    （多点同时触发/顺序触发，对应文档里的hug/stroke）这次没做，按之前讨论先搁置。
    """

    def __init__(self):
        self._detectors: Dict[str, _SinglePointTouchDetector] = {
            part: _SinglePointTouchDetector(part) for part in PARTS
        }

    def update(self, sensor_states: Dict[str, bool], t: Optional[float] = None) -> List[TouchEvent]:
        if t is None:
            t = time.monotonic()

        events: List[TouchEvent] = []
        for part in PARTS:
            raw = bool(sensor_states.get(part, False))
            ev = self._detectors[part].update(raw, t)
            if ev is not None:
                events.append(ev)
        return events

    def currently_pressed(self) -> Dict[str, bool]:
        return {part: det.is_pressed for part, det in self._detectors.items()}


# ===========================================================================
# 输出格式：对齐开发文档D.5节的TouchBodyState（只有touch相关字段，没有EUI层）
# ===========================================================================

# 没有触摸时的默认状态，需要每tick都拿到一个有效TouchBodyState时可以用这个兜底
# （目前run_live()和自测都是事件触发时才输出，不强制每tick都emit这个默认值）
NO_TOUCH_STATE = {
    "touch_detected": False,
    "touch_type": "none",
    "touch_area": "unknown",
    "duration_ms": 0,
}


def build_touch_body_state(event: TouchEvent) -> dict:
    """
    把一个TouchEvent转换成对齐文档D.5节TouchBodyState结构的字典。

    只包含touch相关的4个字段（touch_detected/touch_type/touch_area/duration_ms），
    force_level现在没有力度传感器，这里不编造。D.3(IMU)相关的字段由
    PhysicalStateTracker另外产出，两部分在decision_engine那边合并使用即可，
    不需要在这里凑成一个大字典。
    """
    return {
        "touch_detected": True,
        "touch_type": event.pattern,   # tap / pat / hold
        "touch_area": event.part,      # head / hand / belly
        "duration_ms": event.duration_ms,
    }


# ===========================================================================
# 第二部分：D.3 姿态/运动感知（基于MPU6050）
# ===========================================================================

# ---- 可调参数：全部是占位值，需要真实摔落/搬动/晃动测试校准 ----

# 姿态分类：根据roll/pitch的绝对值粗分三档
POSTURE_UPRIGHT_MAX_DEG = 30.0   # roll和pitch都在这个范围内，判定为直立
POSTURE_TILTED_MAX_DEG = 60.0    # 超过直立范围但还在这个范围内，判定为倾斜
                                  # 再往上(比如被打翻/放平)判定为fallen_or_lying
                                  # 假设：MPU6050安装方向已经在固件层面校正过，
                                  # 直立静止时roll≈0°、pitch≈0°——这个假设需要你
                                  # 实际立起来测一下确认，如果偏了，调整上面两个阈值即可

# 晃动检测(shake_detected)：跟line_c_dev.py的LoudNoiseDetector同一套"基线+突变倍数+冷却"设计
#
# 实测反馈(务必看)：原先SHAKE_RATIO=3.0/SHAKE_ABS_MIN_DPS=80.0/SHAKE_COOLDOWN_SECONDS=1.0
# 这套参数下，实测"疯狂摇晃"大概率被判成being_carried而不是shaking——根源不只是阈值本身高，
# 而是被冷却期放大了：这三个参数联合划出一个"15~80 deg/s"的灰色地带(15是being_carried
# 判定"有明显转动"的下限BEING_CARRIED_PICKUP_GYRO_THRESHOLD_DPS)——晃动本身是振荡的，
# 瞬时幅值会在峰值和过零点之间来回摆动，加上触发一次shake之后有1秒冷却期不再重新判定，
# 这段时间里只要幅值还落在灰色地带(能满足being_carried的15，但摸不到shake的80)，
# MovementDetector的"拿起计时"(BEING_CARRIED_PICKUP_MIN_SECONDS=1.5秒)就会在背后
# 不受阻碍地累积，累积够了就直接判定成being_carried——即使整个过程里shake_detected
# 也曾经零星触发过几次。现在把三个阈值都调低，同时另外给MovementDetector加了
# "最近一段时间内有过shake就持续压住拿起计时"的逻辑(不再只看当前这一帧)，双管齐下。
SHAKE_WARMUP_SAMPLES = 20            # 用最初这么多个陀螺仪读数的均值初始化基线，
                                      # 原理跟LoudNoiseDetector的音频基线预热完全一样
SHAKE_RATIO = 2.0                    # 当前陀螺仪幅值超过基线这个倍数，判定为晃动(原3.0，调低)
SHAKE_ABS_MIN_DPS = 45.0             # 同时要求绝对值也超过这个下限(deg/s)，避免静止时
                                      # 基线本身很小，导致微小抖动也被判定成"超过基线倍数"
                                      # (原80.0，调低，缩小跟being_carried15deg/s之间的灰色地带)
SHAKE_COOLDOWN_SECONDS = 0.3         # 触发后的冷却时间，避免同一次晃动的余振被重复触发
                                      # (原1.0，调低，让持续晃动能更快重新触发，减少冷却期内
                                      # 被灰色地带幅值悄悄攒够being_carried拿起计时的窗口)
SHAKE_BASELINE_EMA_ALPHA = 0.05      # 基线的指数滑动平均系数，只在没有晃动时更新
SHAKE_BASELINE_FLOOR = 5.0           # 基线不会低于这个值，避免长时间静止后基线趋近0

# 晃动触发后，这么多秒内都持续压住MovementDetector的"拿起"计时(不只是触发的那一帧)，
# 避免晃动瞬时幅值在阈值上下振荡时，处在"灰色地带"的帧被误判成拿起。
# 占位值，跟BEING_CARRIED_PICKUP_MIN_SECONDS(1.5秒)同一数量级，需要实测校准。
SHAKE_SUPPRESSES_PICKUP_SECONDS = 1.5

# 持续移动检测(being_moved/物理上对应"正在被拿着/搬着")：分两套独立的判断依据。
#
# 进入条件：陀螺仪幅值持续超过阈值一段时间，判断"刚刚发生了拿起/搬动的动作"。
BEING_CARRIED_PICKUP_GYRO_THRESHOLD_DPS = 15.0   # 陀螺仪幅值超过这个值，算"有明显转动"
BEING_CARRIED_PICKUP_MIN_SECONDS = 1.5           # 要连续转动这么久才确认"确实是被拿起来了"

# 退出条件：不是"陀螺仪安静下来就退出"(那样会把"手很稳地举着"也判成放下了)，
# 而是逐步检查相邻两次姿态读数的变化幅度是否持续足够小——人手哪怕自认为"拿得很稳"，
# 也会有生理性震颤/姿势摇摆，相邻两次读数之间通常还是会有一点变化；只有这个变化幅度
# 持续维持在很小范围内一段时间，才认为"真的放稳了"。
# (注意：这里特意不用"回看一段历史窗口算标准差"的方案——那样在"刚从有波动过渡到
# 静止"的这段时间里，窗口里混杂着新旧数据，波动幅度会被平均掉、短暂显得比实际更小，
# 可能提前误判成"已经放稳"。逐步检查相邻差值不会有这个问题。)
BEING_CARRIED_STEP_DELTA_DEG = 0.15   # 相邻两次姿态读数的变化幅度(roll或pitch，取较大者)
                                       # 低于这个值(单位：度)，才算这一步"足够安静"
BEING_CARRIED_STILL_SECONDS = 2.5     # "足够安静"要连续维持这么久，才判定"真的放下了"

# 跌落检测(fall_detected)：经典三段式(自由落体->撞击->姿态确认)，三个条件都满足才判定
FALL_FREEFALL_MAX_G = 0.3        # 加速度幅值(单位g)低于这个值，判定为"接近自由落体"
                                  # (静止/正常持握时接近1g，自由落体时接近0g)
FALL_FREEFALL_MIN_SECONDS = 0.05  # 自由落体状态至少要持续这么久，太短的骤降可能只是噪声
FALL_IMPACT_MIN_G = 2.0          # 加速度幅值超过这个值(单位g)，判定为"撞击尖峰"
FALL_IMPACT_WINDOW_SECONDS = 1.0  # 自由落体确认后，要在这个时间窗口内等到撞击尖峰，
                                   # 超时没等到就放弃这次判断(可能是误判/被轻轻放下)
FALL_POSTURE_CONFIRM_SECONDS = 0.5  # 撞击之后，姿态要保持"非直立"这么久才最终确认跌落，
                                     # 避免"撞了一下但很快恢复正常姿态"(比如没有真的倒地)


def _magnitude(x: float, y: float, z: float) -> float:
    return math.sqrt(x * x + y * y + z * z)


def classify_posture(roll_deg: float, pitch_deg: float) -> str:
    """
    根据roll/pitch粗分三档姿态。假设直立静止时roll≈0°、pitch≈0°(见上方注释)，
    这个假设需要用真实硬件确认；如果实际偏移了，调整上面两个阈值常量即可，
    不用改这个函数本身的逻辑。
    """
    if abs(roll_deg) <= POSTURE_UPRIGHT_MAX_DEG and abs(pitch_deg) <= POSTURE_UPRIGHT_MAX_DEG:
        return "upright"
    if abs(roll_deg) <= POSTURE_TILTED_MAX_DEG and abs(pitch_deg) <= POSTURE_TILTED_MAX_DEG:
        return "tilted"
    return "fallen_or_lying"


class ShakeDetector:
    """
    晃动检测，用陀螺仪幅值(deg/s)的瞬时突变判断，架构跟line_c_dev.py的
    LoudNoiseDetector几乎一样(基线预热 + EMA更新 + 突变倍数 + 冷却)，
    只是这里监测的是角速度幅值而不是音频RMS。
    """

    def __init__(self):
        self._baseline: Optional[float] = None
        self._warmup_samples: List[float] = []
        self._last_trigger_time: Optional[float] = None
        # 单调递增计数器，每次真正触发(is_shake=True)就+1，绝不会因为外部轮询/读取
        # 的时机而丢失——跟"physical_state这一帧是不是shaking"这种电平信号不同，
        # decision_engine那边统计"2秒内多次晃动"时应该用这个计数器的差值(delta)，
        # 而不是靠label的上升沿去反推，否则D线数据经子进程JSON文件中转后，主进程
        # 轮询节奏跟IMU采样节奏不同步，很容易只读到连续的"shaking"快照、看不到
        # 中间跳回idle的间隙帧，导致上升沿几乎不会被观察到、次数被少算。
        self.trigger_count = 0
        # 幅值是否"当前"超过阈值的连续状态(不受SHAKE_COOLDOWN_SECONDS冷却门限影响，
        # 冷却只限制is_shake这个"触发事件"的输出频率，不代表幅值真的降下来了)。
        # decision_engine那边做"过去2秒内shaking比例"检测时要用这个，而不是is_shake：
        # is_shake是被冷却时间人为拉稀的脉冲信号(持续疯狂摇晃时最快也只能~3.3Hz)，
        # 用它去算"占比"，分母(主循环轮询次数，往往几十Hz)和分子(触发次数，被限制在几Hz)
        # 天然不在一个量级上，占比永远冲不到40%的阈值；而幅值本身在真实持续摇晃时
        # 是连续超阈值的，用这个字段算占比才能真实反映"是不是在剧烈晃"。
        self.intensity_active = False

    def update(self, gx: float, gy: float, gz: float, now: float) -> bool:
        magnitude = _magnitude(gx, gy, gz)

        if self._baseline is None:
            self._warmup_samples.append(magnitude)
            if len(self._warmup_samples) < SHAKE_WARMUP_SAMPLES:
                return False  # 预热中，不做判断
            self._baseline = max(sum(self._warmup_samples) / len(self._warmup_samples),
                                  SHAKE_BASELINE_FLOOR)
            self._warmup_samples = []

        # 注意：is_over_threshold(幅值本身是否够大)和in_cooldown(是否处于触发冷却期)
        # 必须分开判断——之前的bug是把两者合并成一个is_shake，导致冷却期内即使幅值依然
        # 很大也会被当成"非shake"去更新基线EMA，基线被持续摇晃的大幅值不断拉高，
        # 阈值(基线×SHAKE_RATIO)跟着水涨船高，最终追上摇晃幅值本身，导致持续摇晃时
        # 越摇越难触发。现在改为：基线更新只看幅值是否低于阈值，跟冷却期是否触发无关；
        # 冷却期只影响"这一帧要不要输出触发信号"，不影响基线。
        is_over_threshold = magnitude > max(self._baseline * SHAKE_RATIO, SHAKE_ABS_MIN_DPS)
        self.intensity_active = is_over_threshold

        in_cooldown = (
            self._last_trigger_time is not None
            and now - self._last_trigger_time < SHAKE_COOLDOWN_SECONDS
        )

        is_shake = is_over_threshold and not in_cooldown

        if is_shake:
            self._last_trigger_time = now
            self.trigger_count += 1

        if not is_over_threshold:
            alpha = SHAKE_BASELINE_EMA_ALPHA
            updated_baseline = (1 - alpha) * self._baseline + alpha * magnitude
            self._baseline = max(updated_baseline, SHAKE_BASELINE_FLOOR)

        return is_shake


class MovementDetector:
    """
    持续移动检测(being_moved，物理含义是"正在被拿着/搬着")，进入和退出用两套
    不同的判断依据，不是简单的"低于阈值就退出"：

    进入："陀螺仪幅值持续超过阈值一段时间"，说明刚刚发生了拿起/搬动的动作。
    但如果最近SHAKE_SUPPRESSES_PICKUP_SECONDS秒内出现过shake_detected(晃动)，
    会持续重置这个计时(不只是触发的那一帧)——晃动的判定门槛比这里高得多，触发晃动
    说明是剧烈的原地动作，不是搬运物体那种平缓持续的转动，不应该被当成"拿起来了"；
    用"最近一段时间"而不是"只看当前帧"，是因为晃动本身是振荡的，瞬时幅值会在峰值和
    过零点之间来回摆动，只看当前帧会漏掉大量"灰色地带"帧，让拿起计时在背后偷偷攒够。

    退出："相邻两次姿态(roll/pitch)读数的变化幅度持续维持在很小范围内一段时间"，
    说明真的已经放稳、静止了。不能只看陀螺仪瞬时数值是否安静下来——人即使自认为
    "拿得很稳"，手也会有生理性震颤/姿势摇摆，相邻两次读数之间通常还是会有一点变化；
    只有这个变化幅度持续够小、够久，才认为"真的放下了"，否则会把"稳稳地举着"
    误判成"已经放下"。

    这里特意用"逐步检查相邻差值"而不是"回看一段历史窗口算标准差"：后者在
    "刚从有波动过渡到静止"的这段时间里，窗口内混杂着新旧数据，波动幅度会被
    平均掉、短暂显得比实际更小，可能提前误判成"已经放稳"；逐步检查相邻差值
    不会有这个窗口边界的混合平均问题。
    """

    def __init__(self):
        self._being_carried = False
        self._pickup_since: Optional[float] = None  # 陀螺仪转动信号从什么时候开始持续满足进入条件
        self._last_shake_time: Optional[float] = None  # 最近一次shake_detected=True的时间点
        self._last_roll: Optional[float] = None
        self._last_pitch: Optional[float] = None
        self._quiet_since: Optional[float] = None    # 相邻姿态差值从什么时候开始持续足够小

    def update(self, gx: float, gy: float, gz: float,
               roll_deg: float, pitch_deg: float, shake_detected: bool, now: float) -> bool:
        magnitude = _magnitude(gx, gy, gz)
        is_active = magnitude > BEING_CARRIED_PICKUP_GYRO_THRESHOLD_DPS

        # ---- 进入条件 ----
        # shake_detected的判定门槛比这里"有没有明显转动"(15度/秒)高得多，能触发shake_detected
        # 说明这是一次剧烈的、原地的动作，不是搬运物体那种相对平缓持续的转动——所以要压住
        # "拿起来"的计时，避免原地晃一晃就被误判成"被拿走了"。
        #
        # 注意：这里不能只看"当前这一帧是不是shake_detected"——晃动本身是振荡的，瞬时幅值
        # 会在峰值和过零点之间来回摆动，很多帧的幅值会落在"能满足15deg/s但摸不到shake触发
        # 门槛"的灰色地带，如果只在shake_detected=True的那一帧重置计时，这些灰色地带帧会在
        # 后台悄悄把拿起计时攒够，最终还是会被误判成being_carried。所以改成"最近
        # SHAKE_SUPPRESSES_PICKUP_SECONDS秒内只要出现过shake_detected，就持续压住计时"，
        # 而不是只压住触发的那一帧。
        if shake_detected:
            self._last_shake_time = now
        recently_shaking = (
            self._last_shake_time is not None
            and now - self._last_shake_time < SHAKE_SUPPRESSES_PICKUP_SECONDS
        )

        if recently_shaking:
            self._pickup_since = None
        elif is_active:
            if self._pickup_since is None:
                self._pickup_since = now
            if now - self._pickup_since >= BEING_CARRIED_PICKUP_MIN_SECONDS:
                self._being_carried = True
        else:
            self._pickup_since = None

        # ---- 逐步检查相邻姿态差值，维护"安静了多久"这个计时 ----
        if self._last_roll is not None:
            delta = max(abs(roll_deg - self._last_roll), abs(pitch_deg - self._last_pitch))
            if delta < BEING_CARRIED_STEP_DELTA_DEG:
                if self._quiet_since is None:
                    self._quiet_since = now
            else:
                self._quiet_since = None
        self._last_roll = roll_deg
        self._last_pitch = pitch_deg

        # ---- 退出条件：只有已经处于"被拿着"状态、且"安静"已经持续够久，才退出 ----
        if (self._being_carried
                and self._quiet_since is not None
                and now - self._quiet_since >= BEING_CARRIED_STILL_SECONDS):
            self._being_carried = False

        return self._being_carried


class FallDetector:
    """
    跌落检测，经典三段式状态机：
        idle --加速度幅值骤降(接近0g)--> free_fall
        free_fall --自由落体持续够久--> waiting_impact
        waiting_impact --时间窗口内等到撞击尖峰(加速度骤升)--> confirming_posture
        confirming_posture --撞击后姿态保持非直立够久--> 判定为跌落，回到idle

    每一步都有退出条件(比如撞击后又恢复直立，说明是误判/被接住了，直接打回idle)，
    三个条件都满足才真正判定跌落，避免"被快速搬动"或"轻轻放下"被单独误判。
    """

    def __init__(self):
        self._state = "idle"
        self._free_fall_start: Optional[float] = None
        self._impact_time: Optional[float] = None

    def update(self, ax: float, ay: float, az: float,
               roll_deg: float, pitch_deg: float, now: float) -> bool:
        """返回这一刻是否"刚刚确认"跌落(一次性事件，只在确认的那一帧为True)"""
        accel_mag_g = _magnitude(ax, ay, az)
        fall_confirmed = False

        if self._state == "idle":
            if accel_mag_g < FALL_FREEFALL_MAX_G:
                self._state = "free_fall"
                self._free_fall_start = now

        elif self._state == "free_fall":
            if accel_mag_g < FALL_FREEFALL_MAX_G:
                if now - self._free_fall_start >= FALL_FREEFALL_MIN_SECONDS:
                    self._state = "waiting_impact"
            else:
                # 还没确认够久的自由落体就恢复了，大概率是噪声/正常操作，取消
                self._state = "idle"
                self._free_fall_start = None

        elif self._state == "waiting_impact":
            if accel_mag_g > FALL_IMPACT_MIN_G:
                self._state = "confirming_posture"
                self._impact_time = now
            elif now - self._free_fall_start > FALL_IMPACT_WINDOW_SECONDS:
                # 窗口内没等到撞击，放弃这次判断
                self._state = "idle"
                self._free_fall_start = None

        elif self._state == "confirming_posture":
            posture = classify_posture(roll_deg, pitch_deg)
            if posture != "upright":
                if now - self._impact_time >= FALL_POSTURE_CONFIRM_SECONDS:
                    fall_confirmed = True
                    self._state = "idle"
                    self._free_fall_start = None
                    self._impact_time = None
            else:
                # 撞击之后姿态又恢复直立了(比如被接住)，取消这次判断
                self._state = "idle"
                self._free_fall_start = None
                self._impact_time = None

        return fall_confirmed


def _resolve_physical_state(fall_detected: bool, shake_detected: bool, being_moved: bool) -> str:
    """综合几个D.3信号，给一个粗粒度的整体状态标签，按严重程度取优先级最高的一个"""
    if fall_detected:
        return "fallen"
    if shake_detected:
        return "shaking"
    if being_moved:
        return "being_carried"
    return "idle"


class PhysicalStateTracker:
    """
    D.3的汇总入口：喂入每一条IMU读数，内部维护ShakeDetector/MovementDetector/
    FallDetector三个独立检测器，返回对齐TouchBodyState剩余字段的结果字典。
    """

    def __init__(self):
        self._shake_detector = ShakeDetector()
        self._movement_detector = MovementDetector()
        self._fall_detector = FallDetector()

    def update(self, imu_reading: Dict[str, float], t: Optional[float] = None) -> dict:
        """
        imu_reading: {"roll":.., "pitch":.., "yaw":.., "ax":.., "ay":.., "az":..,
                       "gx":.., "gy":.., "gz":..}，跟parse_imu_line()的返回格式一致
        返回: {"being_moved": bool, "shake_detected": bool, "body_posture": str,
               "fall_detected": bool, "physical_state": str}
        """
        if t is None:
            t = time.monotonic()

        roll, pitch = imu_reading["roll"], imu_reading["pitch"]
        ax, ay, az = imu_reading["ax"], imu_reading["ay"], imu_reading["az"]
        gx, gy, gz = imu_reading["gx"], imu_reading["gy"], imu_reading["gz"]

        shake_detected = self._shake_detector.update(gx, gy, gz, t)
        being_moved = self._movement_detector.update(gx, gy, gz, roll, pitch, shake_detected, t)
        fall_detected = self._fall_detector.update(ax, ay, az, roll, pitch, t)
        posture = classify_posture(roll, pitch)
        physical_state = _resolve_physical_state(fall_detected, shake_detected, being_moved)

        return {
            "being_moved": being_moved,
            "shake_detected": shake_detected,
            "body_posture": posture,
            "fall_detected": fall_detected,
            "physical_state": physical_state,
            # 单调递增，记录真实触发次数(供需要精确计次的场景用，目前decision_engine没有再用它
            # 做比例判断，原因见ShakeDetector.trigger_count/intensity_active的说明)
            "shake_trigger_count": self._shake_detector.trigger_count,
            # 幅值是否"当前"超过晃动阈值的连续状态(不受冷却门限影响)，供decision_engine统计
            # "过去2秒内shaking比例"用，见ShakeDetector.intensity_active说明
            "shake_intensity_active": self._shake_detector.intensity_active,
        }


def build_safety_state(fall_detected: bool) -> dict:
    """
    把fall_detected转成decision_engine.update()的safety_state参数期望的格式
    ({"is_triggered": bool})，直接对接之前设计好的SAFETY_OVERRIDE打断机制。
    这不是TouchBodyState本身的字段，是单独给decision_engine用的。
    """
    return {"is_triggered": fall_detected}


# ===========================================================================
# 第二部分：串口自动检测与读取
# ===========================================================================

SERIAL_BAUD = 115200

# 固件里通道号("1"/"2"/"3") -> 身体部位的映射。
# 按你说的"三个传感器分别对应头/手/肚子"，先假设接线顺序是1→head，2→hand，3→belly。
# 如果实际对应关系不同，改这里就行，不用碰下面的解析/识别逻辑。
CHANNEL_TO_PART = {
    "1": "head",
    "2": "hand",
    "3": "belly",
}

# 匹配固件的PRESSURE/STATE/BOOT这三种数据行，RAW/PINS/帮助文本/OK/ERR等行不匹配，会被忽略。
_PRESSURE_LINE_RE = re.compile(
    r"^(?:PRESSURE|STATE|BOOT)\s+t=(?P<t>\d+)\s+stable_mask=(?P<mask>\d+)\s+"
    r"raw_mask=(?P<rawmask>\d+)\s+1=(?P<c1>[01])\s+2=(?P<c2>[01])\s+3=(?P<c3>[01])"
)

# 匹配固件的IMU数据行(D.3用)，形如：
# IMU t=1234 roll=1.23 pitch=4.56 yaw=7.89 ax=0.001 ay=0.002 az=0.998 gx=0.01 gy=0.02 gz=0.03
_IMU_LINE_RE = re.compile(
    r"^IMU\s+t=(?P<t>\d+)\s+roll=(?P<roll>-?\d+\.?\d*)\s+pitch=(?P<pitch>-?\d+\.?\d*)\s+"
    r"yaw=(?P<yaw>-?\d+\.?\d*)\s+ax=(?P<ax>-?\d+\.?\d*)\s+ay=(?P<ay>-?\d+\.?\d*)\s+"
    r"az=(?P<az>-?\d+\.?\d*)\s+gx=(?P<gx>-?\d+\.?\d*)\s+gy=(?P<gy>-?\d+\.?\d*)\s+gz=(?P<gz>-?\d+\.?\d*)"
)

# 常见ESP32-S3在macOS上USB CDC枚举出来的端口关键字，用来在自动扫描时优先排序
_PORT_KEYWORDS_PRIORITY = ("usbmodem", "usbserial", "wchusbserial", "slab_usbtouart")


def parse_pressure_line(line: str) -> Optional[Dict[str, bool]]:
    """
    解析固件输出的一行文本，命中PRESSURE/STATE/BOOT格式则返回
    {"head": bool, "hand": bool, "belly": bool}（已按CHANNEL_TO_PART映射好），
    不是数据行（PINS/帮助文本/OK/ERR/RAW/IMU等）则返回None，上层直接跳过即可。
    """
    m = _PRESSURE_LINE_RE.match(line.strip())
    if not m:
        return None

    channel_values = {"1": m.group("c1") == "1",
                       "2": m.group("c2") == "1",
                       "3": m.group("c3") == "1"}

    sensor_states = {}
    for channel, part in CHANNEL_TO_PART.items():
        sensor_states[part] = channel_values.get(channel, False)
    return sensor_states


def parse_imu_line(line: str) -> Optional[Dict[str, float]]:
    """
    解析固件输出的IMU数据行，命中则返回
    {"roll":float, "pitch":float, "yaw":float, "ax":float, "ay":float, "az":float,
     "gx":float, "gy":float, "gz":float}，不是IMU数据行则返回None。
    """
    m = _IMU_LINE_RE.match(line.strip())
    if not m:
        return None

    return {
        "roll": float(m.group("roll")),
        "pitch": float(m.group("pitch")),
        "yaw": float(m.group("yaw")),
        "ax": float(m.group("ax")),
        "ay": float(m.group("ay")),
        "az": float(m.group("az")),
        "gx": float(m.group("gx")),
        "gy": float(m.group("gy")),
        "gz": float(m.group("gz")),
    }


def list_candidate_ports():
    """列出当前系统上的串口设备，按ESP32常见USB CDC关键字优先排序。"""
    from serial.tools import list_ports

    ports = list(list_ports.comports())

    def score(p):
        device_lower = (p.device or "").lower()
        for rank, kw in enumerate(_PORT_KEYWORDS_PRIORITY):
            if kw in device_lower:
                return rank
        return len(_PORT_KEYWORDS_PRIORITY)

    ports.sort(key=score)
    return ports


def auto_detect_port() -> str:
    """
    自动挑选ESP32-S3的串口。
    只有一个候选：直接用。
    有多个候选：挑关键字命中优先级最高的那个，并打印一句提示，
    如果自动挑的不对，用 --port 手动指定即可。
    一个候选都没有：抛异常，提示先检查USB连接。
    """
    ports = list_candidate_ports()
    if not ports:
        raise RuntimeError(
            "没有检测到任何串口设备，先确认ESP32-S3已经用USB连到这台Mac上，"
            "并且没有被其他程序（比如arduino-cli monitor）占用。"
        )

    if len(ports) > 1:
        print("检测到多个串口设备，自动选择优先级最高的一个：")
        for p in ports:
            print(f"    {p.device}  ({p.description})")

    chosen = ports[0]
    print(f"-> 使用串口: {chosen.device}  ({chosen.description})")
    return chosen.device


def open_serial_connection(port: Optional[str] = None):
    """
    打开到ESP32-S3的串口连接。
    port为None时自动检测；指定了就直接用指定的，不做自动检测。
    """
    import serial

    if port is None:
        port = auto_detect_port()

    conn = serial.Serial(port=port, baudrate=SERIAL_BAUD, timeout=1.0)
    # 固件setup()里有delay(300)，刚打开串口时给板子一点时间完成启动打印，
    # 避免第一时间读到不完整的行。
    time.sleep(0.5)
    conn.reset_input_buffer()
    return conn


def reconnect_serial_with_retry(port: Optional[str] = None):
    """
    串口意外断开(USB线松动/设备被拔出/供电异常/被其他程序抢占端口等)后，不断尝试
    重新连接，而不是让调用方直接崩溃退出——实测中"摇一摇"这类测试很容易把USB线
    晃松，一次瞬时断连不该导致整个D线进程/脚本挂掉、需要人工重新启动。

    重试间隔指数退避(1s -> 2s -> 4s -> ... 封顶10s)，避免设备真的永久拔出时
    还在疯狂重试刷屏；重新连上后会打印一条明确提示。

    port为None时每次重试都会重新走一遍auto_detect_port()自动检测——如果设备是
    拔出后重新插回，系统分配的端口号有可能变化，不能死认着断连前那个端口号硬等。
    这个函数不会返回失败(只会不断重试)，只在收到KeyboardInterrupt时才会往外抛，
    交给调用方处理退出。
    """
    wait_seconds = 1.0
    while True:
        time.sleep(wait_seconds)
        try:
            conn = open_serial_connection(port)
            print(f"[{time.strftime('%H:%M:%S')}] 串口重连成功。\n")
            return conn
        except Exception as exc:
            print(f"[{time.strftime('%H:%M:%S')}] 串口重连失败({exc})，"
                  f"{wait_seconds:.0f}秒后重试...")
            wait_seconds = min(wait_seconds * 2, 10.0)


# ===========================================================================
# 第三部分：主循环——自动连接串口，实时识别，打印事件
# ===========================================================================

def run_live(port: Optional[str] = None):
    import serial

    conn = open_serial_connection(port)
    touch_recognizer = TouchPatternRecognizer()
    physical_tracker = PhysicalStateTracker()
    last_physical_print_time = 0.0

    print("已连接，开始实时读取触摸事件 + 姿态数据（Ctrl+C退出）...\n")

    try:
        while True:
            try:
                raw_line = conn.readline()
            except (serial.serialutil.SerialException, OSError) as exc:
                # 串口意外断开(USB线松动/设备拔出/被其他程序抢占等)，不直接崩溃退出，
                # 关掉旧连接后自动重连，见reconnect_serial_with_retry()的说明。
                print(f"\n[{time.strftime('%H:%M:%S')}] 串口读取出错(设备可能被拔出/"
                      f"线松了/被其他程序占用): {exc}")
                try:
                    conn.close()
                except Exception:
                    pass
                conn = reconnect_serial_with_retry(port)
                continue

            if not raw_line:
                # readline超时（1秒内没有新数据），正常情况，继续等
                continue

            try:
                line = raw_line.decode("utf-8", errors="ignore")
            except Exception:
                continue

            t = time.monotonic()

            sensor_states = parse_pressure_line(line)
            if sensor_states is not None:
                events = touch_recognizer.update(sensor_states, t=t)
                for ev in events:
                    body_state = build_touch_body_state(ev)
                    # repeat_count只是调试信息，不是TouchBodyState的字段，单独打印在后面
                    print(f"[{time.strftime('%H:%M:%S')}] {body_state}  "
                          f"(repeat_count={ev.repeat_count})")
                continue

            imu_reading = parse_imu_line(line)
            if imu_reading is not None:
                physical_state = physical_tracker.update(imu_reading, t=t)
                if physical_state["fall_detected"]:
                    print(f"[{time.strftime('%H:%M:%S')}] !! 检测到跌落 !!  {physical_state}")
                elif physical_state["shake_detected"]:
                    print(f"[{time.strftime('%H:%M:%S')}] 检测到晃动  {physical_state}")
                elif t - last_physical_print_time >= 1.0:
                    # posture/being_moved这些没有专门的事件提示，按1秒节流打印，避免刷屏
                    last_physical_print_time = t
                    print(f"[{time.strftime('%H:%M:%S')}] [physical_state] {physical_state}")
                continue

            # 既不是触觉数据行也不是IMU数据行(PINS/帮助文本/OK/ERR等)，跳过

    except KeyboardInterrupt:
        print("\n收到Ctrl+C，退出。")
    finally:
        conn.close()


# ===========================================================================
# 自测（不依赖真实硬件，用手写时间序列模拟三种模式）
# ===========================================================================

def _self_test():
    recognizer = TouchPatternRecognizer()
    all_events: List[TouchEvent] = []

    timeline = [
        (0.00, {"head": True}),
        (0.10, {"head": False}),
        (1.61, {}),

        (2.00, {"hand": True}),
        (2.10, {"hand": False}),
        (2.40, {"hand": True}),
        (2.50, {"hand": False}),
        (4.01, {}),

        (5.00, {"belly": True}),
        (5.90, {"belly": False}),
    ]

    for t, states in timeline:
        evs = recognizer.update(states, t=t)
        for ev in evs:
            print(f"t={t:.2f}  ->  {ev.label}  "
                  f"(duration_ms={ev.duration_ms}, repeat={ev.repeat_count})")
            all_events.append(ev)

    expected_labels = ["head_tap", "hand_pat", "belly_hold"]
    got_labels = [ev.label for ev in all_events]
    assert got_labels == expected_labels, f"自测失败: 期望{expected_labels}, 实际{got_labels}"
    print("\n状态机自测通过：", got_labels)

    # 顺带自测一下串口行解析（不需要真实硬件，纯字符串解析）
    sample_line = "PRESSURE t=1234 stable_mask=5 raw_mask=5 1=1 2=0 3=1\r\n"
    parsed = parse_pressure_line(sample_line)
    assert parsed == {"head": True, "hand": False, "belly": True}, f"解析失败: {parsed}"
    assert parse_pressure_line("PINS\r\n") is None
    assert parse_pressure_line("OK stream=on\r\n") is None
    print("串口行解析自测通过：", parsed)

    print("\nbuild_touch_body_state示例输出：")
    for ev in all_events:
        print(f"  {ev.label}: {build_touch_body_state(ev)}")

    # ---------- D.3自测：姿态分类 ----------
    assert classify_posture(0.0, 0.0) == "upright"
    assert classify_posture(45.0, 0.0) == "tilted"
    assert classify_posture(90.0, 0.0) == "fallen_or_lying"
    print("\n姿态分类自测通过：upright/tilted/fallen_or_lying 三档边界正确")

    # ---------- D.3自测：IMU行解析 ----------
    imu_line = ("IMU t=1234 roll=1.23 pitch=4.56 yaw=7.89 ax=0.010 ay=0.020 "
                "az=0.998 gx=0.50 gy=-0.30 gz=0.10\r\n")
    imu_parsed = parse_imu_line(imu_line)
    assert imu_parsed is not None and abs(imu_parsed["roll"] - 1.23) < 1e-6
    assert parse_imu_line("PINS\r\n") is None
    print("IMU行解析自测通过：", imu_parsed)

    # ---------- D.3自测：晃动检测(ShakeDetector) ----------
    # 先喂20帧静止读数(gx/gy/gz都很小)完成预热，再喂一帧幅值远超基线的读数，应该判定为晃动
    shake_detector = ShakeDetector()
    t = 0.0
    for _ in range(SHAKE_WARMUP_SAMPLES):
        result = shake_detector.update(0.5, 0.3, 0.2, t)
        t += 0.01
    assert result is False, "预热阶段不应该判定为晃动"
    shake_result = shake_detector.update(200.0, 0.0, 0.0, t)  # 幅值200 dps，远超基线*3和绝对下限80
    assert shake_result is True, "大幅值应该判定为晃动"
    print("晃动检测自测通过：预热后大幅值正确触发shake_detected")

    # ---------- D.3自测：持续移动检测(MovementDetector)，方案B ----------
    movement_detector = MovementDetector()
    t = 0.0

    # 瞬时超过阈值但立刻恢复，不应该判定为being_moved(没有持续够BEING_CARRIED_PICKUP_MIN_SECONDS)
    r1 = movement_detector.update(20.0, 0.0, 0.0, 0.0, 0.0, False, t)
    assert r1 is False
    t += 0.05
    r2 = movement_detector.update(0.0, 0.0, 0.0, 0.0, 0.0, False, t)
    assert r2 is False, "瞬时超过阈值不应该被判定为being_moved"

    # 持续转动够久，确认"拿起来了"
    t += 1.0
    for _ in range(10):
        result = movement_detector.update(20.0, 0.0, 0.0, 0.0, 0.0, False, t)
        t += 0.05
    assert result is True, "持续转动够久应该判定为being_moved"

    # 拿起来之后，即使陀螺仪立刻安静下来(手很稳地举着，roll/pitch纹丝不动)，
    # 在还没经过完整的BEING_CARRIED_STILL_SECONDS之前，不应该退出
    for _ in range(20):
        result = movement_detector.update(0.0, 0.0, 0.0, 5.0, 5.0, False, t)  # 姿态固定不变，陀螺仪归零
        t += 0.1
    assert result is True, "刚安静下来还没经过完整静止时长，不应该提前退出being_moved"

    # 手部生理性微颤：姿态相邻两次读数反复大幅跳变(远超BEING_CARRIED_STEP_DELTA_DEG)，
    # 即使已经过了很长时间，"安静计时"也会不断被打断重置，不应该退出——这正是方案B要解决的核心场景
    for i in range(40):
        wobble_roll = 5.0 + (0.8 if i % 2 == 0 else -0.8)  # 在5°附近±0.8°来回摆动，相邻差值达1.6°，远超阈值
        result = movement_detector.update(0.0, 0.0, 0.0, wobble_roll, 5.0, False, t)
        t += 0.1
    assert result is True, "手部微颤导致姿态持续跳变，不应该被误判成已经放下"

    # 真正放稳：姿态相邻读数完全不变，"安静计时"持续累积够久，应该退出being_moved
    for _ in range(40):
        result = movement_detector.update(0.0, 0.0, 0.0, 5.0, 5.0, False, t)  # 姿态完全不变
        t += 0.1
    assert result is False, "姿态相邻读数持续不变够久，应该判定为已经放下"

    print("持续移动检测自测通过(方案B)：进入靠瞬时转动，退出靠相邻姿态差值持续足够小，"
          "能区分手部微颤和真正放稳")

    # ---------- D.3自测：晃动不应该被误判成"被拿起"(shake_detected会否决being_moved的进入计时) ----------
    movement_detector2 = MovementDetector()
    t = 0.0
    # 模拟"原地晃了一下"：陀螺仪幅值持续超过阈值，但每一帧shake_detected都是True
    for _ in range(10):
        result = movement_detector2.update(200.0, 0.0, 0.0, 0.0, 0.0, True, t)
        t += 0.05
    assert result is False, "晃动(shake_detected=True)期间不应该被判定为being_moved"

    # 晃动结束、陀螺仪也立刻安静下来(没有后续的持续转动)，应该继续保持False
    t += 0.1
    result = movement_detector2.update(0.0, 0.0, 0.0, 0.0, 0.0, False, t)
    assert result is False, "晃动结束后没有持续转动，不应该被判定为being_moved"
    print("晃动不误判自测通过：原地晃动(shake_detected=True)不会被误判成being_carried")

    # ---------- D.3自测：跌落检测(FallDetector)三段式 ----------
    fall_detector = FallDetector()
    t = 0.0
    # 阶段1：正常静止(加速度幅值≈1g)
    r = fall_detector.update(0.0, 0.0, 1.0, 0.0, 0.0, t)
    assert r is False
    # 阶段2：自由落体(加速度幅值骤降接近0g)，持续超过FALL_FREEFALL_MIN_SECONDS
    t += 0.1
    r = fall_detector.update(0.05, 0.0, 0.05, 0.0, 0.0, t)
    t += FALL_FREEFALL_MIN_SECONDS + 0.02
    r = fall_detector.update(0.05, 0.0, 0.05, 0.0, 0.0, t)
    assert r is False, "自由落体阶段本身不应该直接判定为跌落"
    # 阶段3：撞击尖峰(加速度幅值骤升)
    t += 0.05
    r = fall_detector.update(2.5, 0.0, 0.0, 0.0, 0.0, t)
    assert r is False, "撞击瞬间不应该立刻判定为跌落，还要等姿态确认"
    # 阶段4：撞击后姿态保持非直立够久，最终确认跌落
    t += FALL_POSTURE_CONFIRM_SECONDS + 0.05
    r = fall_detector.update(0.0, 0.0, 1.0, 90.0, 0.0, t)  # roll=90°，明显非直立
    assert r is True, "自由落体+撞击+非直立姿态持续，应该最终确认跌落"
    print("跌落检测自测通过：三段式(自由落体->撞击->姿态确认)全部满足才判定跌落")

    # 反例：撞击之后姿态又恢复直立(比如被接住)，不应该判定为跌落
    fall_detector2 = FallDetector()
    t = 0.0
    fall_detector2.update(0.0, 0.0, 1.0, 0.0, 0.0, t)               # idle
    t += 0.1
    fall_detector2.update(0.05, 0.0, 0.05, 0.0, 0.0, t)             # idle -> free_fall
    t += FALL_FREEFALL_MIN_SECONDS + 0.02
    fall_detector2.update(0.05, 0.0, 0.05, 0.0, 0.0, t)             # free_fall -> waiting_impact
    t += 0.05
    fall_detector2.update(2.5, 0.0, 0.0, 0.0, 0.0, t)               # waiting_impact -> confirming_posture
    t += 0.05
    r = fall_detector2.update(0.0, 0.0, 1.0, 0.0, 0.0, t)  # 撞击后立刻恢复直立姿态
    assert r is False, "撞击后恢复直立姿态(比如被接住)不应该判定为跌落"
    print("跌落检测反例自测通过：撞击后恢复直立姿态不会误判成跌落")

    # ---------- D.3自测：build_safety_state ----------
    assert build_safety_state(True) == {"is_triggered": True}
    assert build_safety_state(False) == {"is_triggered": False}
    print("build_safety_state自测通过")


def main():
    parser = argparse.ArgumentParser(description="邦布D线：触觉模式识别 + 串口自动读取")
    parser.add_argument("--port", default=None,
                         help="手动指定串口设备路径（不传则自动检测）")
    parser.add_argument("--selftest", action="store_true",
                         help="只跑离线状态机自测，不连接串口")
    args = parser.parse_args()

    if args.selftest:
        _self_test()
        return

    try:
        run_live(port=args.port)
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
