"""
邦布完整链路联调：line_b_dev(视觉) + line_c_dev(听觉) + line_d_dev(触觉/姿态)
                  + decision_engine(决策)

不修改 line_b_dev.py / line_c_dev.py / line_d_dev.py / decision_engine.py，
全部以模块方式导入，复用它们已有的类和函数。这个文件本身只 import line_b_dev
+ decision_engine，完全不碰 line_c_dev/torch/funasr、也不碰 line_d_dev/pyserial——
C线和D线各自是用subprocess拉起的独立操作系统进程(audio_process_worker.py和
imu_touch_process_worker.py)，靠本地JSON文件交换数据。

为什么C线/D线都要用独立进程而不是同进程的线程/直接import：
    mediapipe(B线用)和torch/funasr(C线用)这两个库各自静态链接了自己的一套
    C++基础库实现，同一个进程里共存会导致底层mutex状态冲突，报
    "mutex lock failed: Invalid argument"直接abort整个进程——这是原生库
    ABI层面的冲突，不是Python代码能规避的问题，唯一可靠的解法是让它们分别
    跑在独立的操作系统进程里，进程各自有独立的地址空间，不会发生符号冲突。
    (这个结论是实测验证过的：单独跑line_c_dev.py正常，只有B+C同进程时才崩。)
    D线用到的pyserial理论上风险比torch/funasr小得多，但为了架构一致、
    也为了避免串口I/O阻塞主线程的视频循环，同样做成独立进程。

架构：
    - 主进程(这个文件)：摄像头视频循环 + decision_engine，只用到line_b_dev。
    - 子进程1(audio_process_worker.py)：完整的C线检测流程，只用到line_c_dev，
      结果写进本地JSON文件(BOMBU_AUDIO_STATE_PATH，默认bombu_audio_state.json)。
    - 子进程2(imu_touch_process_worker.py)：完整的D线检测流程(触觉+姿态)，
      只用到line_d_dev，结果写进本地JSON文件(BOMBU_DLINE_STATE_PATH，
      默认bombu_dline_state.json)。
    - 主进程每帧分别读一次这两个JSON文件：
        C线的一次性事件(keyword_just_detected等)用"计数器差值"方式还原
        (子进程只增不减地计数，主进程记"上次看到的计数器值"，变大了就代表
        这次读取间隔里发生过)。
        D线的touch_state/safety_state不需要计数器——子进程自己维护"事件发生后
        维持一段展示时长，然后自动衰减回中性值"，主进程直接读当前值即可，
        因为decision_engine对这两个字段本身就是按"当前是不是True"直接判断，
        不需要"只触发一次"的精确语义(不像C线的command_stop需要靠一次性事件
        触发M判断的切换)。

已知限制：
    C线的speech_directed_to_robot还是占位实现(见line_c_dev.py)，M2判断里
    继续靠keyword/gesture/command意图做强信号，speech_detected+eye_contact
    做弱信号顶替。
    D线的D.3(IMU姿态/跌落检测)里所有阈值都是占位值，没有拿真实摔落/搬动数据
    校准过，body_posture的"直立姿态基准"假设也还没有拿真实硬件确认过。
    D线串口如果连不上(硬件没接/端口不对)，子进程会打印错误但不会崩溃退出，
    touch_state/safety_state会一直是默认占位值，不影响B+C线正常联调。
    两个子进程刚启动、还没写出第一份状态文件之前，主进程读文件会用初始占位值，
    不会报错崩溃。

运行方式：
    确保 line_b_dev.py / line_c_dev.py / line_d_dev.py / decision_engine.py /
    audio_process_worker.py / imu_touch_process_worker.py
    跟这个文件在同一目录下，依赖装好(参考各自文件开头的"运行方式"说明，
    D线额外需要 pip install pyserial)。

    python bombu_live_demo.py

    如果D线串口自动检测不对，可以用环境变量指定：
    BOMBU_D_LINE_PORT=/dev/cu.usbmodem1101 python bombu_live_demo.py

启动后会看到两个子进程(音频、触觉/姿态)在后台加载/连接的打印，跟主进程B线的
初始化打印穿插在一起，属于正常现象(几个进程各自往同一个终端打印，顺序不完全确定)。
摄像头窗口会在B线自己的初始化完成后就弹出，不需要等C线/D线都就绪。

按 q 退出（先点一下摄像头画面窗口再按），会自动把两个子进程一并关掉。
"""

import json
import os
import subprocess
import sys
import time

import cv2

import line_b_dev as lb
import user_library
from decision_engine import (
    RuleBasedDecisionEngine,
    E_BASELINE, U_BASELINE, I_BASELINE,
    E_HYSTERESIS_UP, E_HYSTERESIS_DOWN,
    U_HYSTERESIS_UP, U_HYSTERESIS_DOWN,
    I_HYSTERESIS_UP, I_HYSTERESIS_DOWN,
)

AUDIO_STATE_FILE_PATH = os.environ.get("BOMBU_AUDIO_STATE_PATH", "bombu_audio_state.json")
DLINE_STATE_FILE_PATH = os.environ.get("BOMBU_DLINE_STATE_PATH", "bombu_dline_state.json")

DEFAULT_AUDIO_STATE = {
    "speech_detected": False,
    "speech_directed_to_robot": "unknown",
    "asr_text": "",
    "speech_emotion": "unknown",
    "keyword": "none",
    "beat_detected": False,
    "semantic_intent": "unknown",
    "semantic_intent_confidence": 0.0,
}

EVENT_COUNTER_KEYS = (
    "loud_noise",
    "keyword_just_detected",
    "command_stop_just_detected",
    "environmental_play_just_detected",
)

DEFAULT_TOUCH_STATE = {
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


class AudioStateReader:
    """
    读取audio_process_worker.py写的JSON状态文件，维护"上次读到的事件计数器"，
    把计数器变化换算成一次性事件的events字典，语义等价于之前线程版本里
    "读了就清零"的共享对象，只是通过跨进程安全的计数器差值方式实现。
    """

    def __init__(self, path):
        self._path = path
        self._last_state = dict(DEFAULT_AUDIO_STATE)
        self._last_seen_counters = {key: 0 for key in EVENT_COUNTER_KEYS}

    def read(self):
        """
        返回 (audio_state, events)。
        文件不存在/读取失败/内容不完整时，直接沿用上一次成功读到的audio_state，
        events全部为False——不因为子进程还没启动完/文件被覆盖写的一瞬间而报错。
        """
        events = {key: False for key in EVENT_COUNTER_KEYS}

        try:
            with open(self._path, "r") as f:
                payload = json.load(f)
            state = payload["state"]
            counters = payload["event_counters"]
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            return dict(self._last_state), events

        for key in EVENT_COUNTER_KEYS:
            current_count = counters.get(key, 0)
            if current_count > self._last_seen_counters[key]:
                events[key] = True
            self._last_seen_counters[key] = current_count

        self._last_state = state
        return dict(state), events


class DLineStateReader:
    """
    读取imu_touch_process_worker.py写的JSON状态文件。
    跟AudioStateReader不同，这里不需要维护计数器——touch_state/safety_state
    本身就是"当前是不是True"的持续状态(子进程自己维护了"事件后维持一段时间，
    然后自动衰减"的逻辑)，直接读当前值给decision_engine用即可。
    """

    def __init__(self, path):
        self._path = path
        self._last_touch_state = dict(DEFAULT_TOUCH_STATE)
        self._last_physical_state = dict(DEFAULT_PHYSICAL_STATE)
        self._last_safety_state = dict(DEFAULT_SAFETY_STATE)

    def read(self):
        """
        返回 (touch_state, safety_state, physical_state)。
        文件不存在/读取失败/内容不完整时，直接沿用上一次成功读到的状态，
        不因为子进程还没启动完/串口没连上/文件被覆盖写的一瞬间而报错。
        """
        try:
            with open(self._path, "r") as f:
                payload = json.load(f)
            touch_state = payload["touch_state"]
            safety_state = payload["safety_state"]
            physical_state = payload["physical_state"]
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            return dict(self._last_touch_state), dict(self._last_safety_state), dict(self._last_physical_state)

        self._last_touch_state = touch_state
        self._last_safety_state = safety_state
        self._last_physical_state = physical_state
        return dict(touch_state), dict(safety_state), dict(physical_state)


def start_audio_subprocess():
    """
    用subprocess启动audio_process_worker.py，作为完全独立的操作系统进程运行。
    用同一个Python解释器(sys.executable)，确保跟当前venv环境一致。
    """
    env = dict(os.environ)
    env["BOMBU_AUDIO_STATE_PATH"] = AUDIO_STATE_FILE_PATH
    worker_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio_process_worker.py")
    return subprocess.Popen([sys.executable, worker_path], env=env)


def start_dline_subprocess():
    """
    用subprocess启动imu_touch_process_worker.py，作为完全独立的操作系统进程运行。
    BOMBU_D_LINE_PORT环境变量(如果外部设置了)会原样透传给子进程，用于手动指定
    D线的串口，不设置就走子进程内部的自动检测逻辑。
    """
    env = dict(os.environ)
    env["BOMBU_DLINE_STATE_PATH"] = DLINE_STATE_FILE_PATH
    worker_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imu_touch_process_worker.py")
    return subprocess.Popen([sys.executable, worker_path], env=env)


def main():
    # 启动前清掉可能残留的旧状态文件，避免读到上一次运行遗留的过期数据
    for path in (AUDIO_STATE_FILE_PATH, DLINE_STATE_FILE_PATH):
        if os.path.exists(path):
            os.remove(path)

    print("启动C线音频子进程...")
    audio_process = start_audio_subprocess()
    print("启动D线触觉/姿态子进程...")
    dline_process = start_dline_subprocess()

    # ---------- B线初始化(跟之前完全一致) ----------
    lb.ensure_face_landmarker_model()
    lb.ensure_gesture_recognizer_model()

    model = lb.YOLO(lb.MODEL_NAME)

    face_base_options = lb.mp_tasks.BaseOptions(model_asset_path=lb.FACE_LANDMARKER_MODEL_PATH)
    face_landmarker_options = lb.mp_vision.FaceLandmarkerOptions(
        base_options=face_base_options,
        running_mode=lb.mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=lb.FACE_MIN_DETECTION_CONFIDENCE,
        min_face_presence_confidence=lb.FACE_MIN_PRESENCE_CONFIDENCE,
        min_tracking_confidence=lb.FACE_MIN_TRACKING_CONFIDENCE,
    )
    face_landmarker = lb.mp_vision.FaceLandmarker.create_from_options(face_landmarker_options)

    # B.2主用户选择用的"候选人脸侦察"实例：IMAGE模式(无时序状态)，独立于上面VIDEO模式
    # 的face_landmarker，见line_b_dev.py compute_candidate_face_area_ratio()的说明。
    face_scout_options = lb.mp_vision.FaceLandmarkerOptions(
        base_options=lb.mp_tasks.BaseOptions(model_asset_path=lb.FACE_LANDMARKER_MODEL_PATH),
        running_mode=lb.mp_vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=lb.FACE_MIN_DETECTION_CONFIDENCE,
        min_face_presence_confidence=lb.FACE_MIN_PRESENCE_CONFIDENCE,
    )
    face_scout_landmarker = lb.mp_vision.FaceLandmarker.create_from_options(face_scout_options)

    gesture_recognizer_base_options = lb.mp_tasks.BaseOptions(
        model_asset_path=lb.GESTURE_RECOGNIZER_MODEL_PATH
    )
    gesture_recognizer_options = lb.mp_vision.GestureRecognizerOptions(
        base_options=gesture_recognizer_base_options,
        running_mode=lb.mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=lb.HAND_GESTURE_MIN_HAND_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=lb.HAND_GESTURE_MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence=lb.HAND_GESTURE_MIN_TRACKING_CONFIDENCE,
    )
    gesture_recognizer = lb.mp_vision.GestureRecognizer.create_from_options(gesture_recognizer_options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("摄像头打不开，检查设备连接或索引号")
        audio_process.terminate()
        dline_process.terminate()
        return

    tracker = lb.PrimaryUserTracker()
    emotion_recognizer = lb.EmotionRecognizer()
    eye_contact_detector = lb.EyeContactDetector()
    hand_gesture_recognizer = lb.HandGestureRecognizer(gesture_recognizer)
    occlusion_detector = lb.CameraOcclusionDetector()

    # ---------- B.11(可选)：用户库。总开关见user_library.FACE_ID_ENABLED，
    # 关掉时UserLibrary内部所有方法短路成空操作，下面这些对象照常创建但不产生
    # 任何开销/文件IO，不需要额外加if判断。 ----------
    user_lib = user_library.UserLibrary()
    face_identifier = lb.FaceIdentifier(user_lib)
    enrollment_tracker = user_library.EnrollmentTracker()

    decision_engine = RuleBasedDecisionEngine()
    audio_reader = AudioStateReader(AUDIO_STATE_FILE_PATH)
    dline_reader = DLineStateReader(DLINE_STATE_FILE_PATH)

    start_time = time.time()
    cv2.namedWindow("Bombu Live Demo", cv2.WINDOW_NORMAL)

    print("按 q 退出（先点一下摄像头画面窗口，确保它拿到键盘焦点，再按q）")
    print("如果q没反应，可以在终端按 Ctrl+C 强制退出")
    print("C线/D线的子进程还没就绪时，对应字段会是初始占位值，就绪后才会有真实数据\n")

    try:
        # _run_loop()可能因为中途摄像头重连而返回一个跟传入时不同的cap对象(见
        # lb.reconnect_camera_with_retry())，这里用返回值覆盖，确保finally里
        # release()的是真正当前生效的句柄。
        cap = _run_loop(cap, model, tracker, emotion_recognizer, eye_contact_detector,
                         hand_gesture_recognizer, occlusion_detector,
                         face_landmarker, face_scout_landmarker,
                         decision_engine, audio_reader, dline_reader, start_time,
                         user_lib, face_identifier, enrollment_tracker)
    except KeyboardInterrupt:
        print("\n检测到 Ctrl+C，正在退出...")
    finally:
        print("正在关闭音频/触觉子进程...")
        for proc in (audio_process, dline_process):
            proc.terminate()
        for proc in (audio_process, dline_process):
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        for path in (AUDIO_STATE_FILE_PATH, DLINE_STATE_FILE_PATH):
            if os.path.exists(path):
                os.remove(path)
        cap.release()
        cv2.destroyAllWindows()
        face_landmarker.close()
        face_scout_landmarker.close()
        gesture_recognizer.close()


def _run_loop(cap, model, tracker, emotion_recognizer, eye_contact_detector,
              hand_gesture_recognizer, occlusion_detector,
              face_landmarker, face_scout_landmarker,
              decision_engine, audio_reader, dline_reader, start_time,
              user_lib, face_identifier, enrollment_tracker):
    prev_identity_version = tracker.identity_version
    last_timestamp_ms = -1
    last_state_print_time = 0.0
    # 2026-07新增：B.2候选人脸侦察降频用的状态。candidate_scout_cache存的是"上一次
    # 真实侦察帧"里每个候选人的(bbox, face_area_ratio)，供跳过侦察的帧结转用，
    # 见lb.CANDIDATE_FACE_SCOUT_INTERVAL_SECONDS/lb.lookup_cached_face_area_ratio()
    # 的详细说明。
    candidate_scout_last_time = 0.0
    candidate_scout_cache = []
    # 2026-07新增：B.12友好度/熟悉度打分用。prev_friendliness_time是"上一次连续
    # 被追踪为primary_user+同一个已识别用户"这条链路上一次tick的时间戳，
    # prev_friendliness_user_id记录当时是谁——只有这一帧和上一帧是同一个用户且
    # 链路没断过，才把这中间的真实经过时间算进这个用户的累计互动时长；用户换了/
    # 追丢了，链路重新起算，不会把断档的时间/别人的时间误记到这个人头上。
    # 2026-07修复：这个链路原本用"decision['M']=='M2'"判断链路是否连续，实测
    # 发现这个条件几乎不会成立，见下面友好度事件应用那段的详细说明。
    prev_friendliness_time = None
    prev_friendliness_user_id = None

    while True:
        ret, frame = cap.read()
        if not ret:
            # 摄像头读取失败，不直接崩溃退出——自动重连，见lb.reconnect_camera_with_retry()
            # 的说明。跟D线串口的重连逻辑是同一类修复。
            print(f"\n[{time.strftime('%H:%M:%S')}] 摄像头读取失败(可能被拔出/"
                  f"被其他程序占用/系统唤醒异常)，尝试重连...")
            cap.release()
            cap = lb.reconnect_camera_with_retry()
            continue

        frame_height, frame_width = frame.shape[:2]
        now = time.time()

        raw_timestamp_ms = int((now - start_time) * 1000)
        timestamp_ms = max(raw_timestamp_ms, last_timestamp_ms + 1)
        last_timestamp_ms = timestamp_ms

        # ---------- B.2: 人体检测 + 主用户选择/追踪(直接复用line_b_dev的类) ----------
        results = model(frame, classes=[0], conf=lb.CONF_THRESHOLD, verbose=False, imgsz=lb.YOLO_INFERENCE_IMGSZ)

        # 2026-07新增：这一帧是不是"真实侦察帧"，只在这一种帧里才会真的调用
        # face_scout_landmarker；不是的话，非主用户候选人结转上一次真实侦察的结果
        # (见lb.CANDIDATE_FACE_SCOUT_INTERVAL_SECONDS上面的详细说明)。
        should_scout_candidates = (
            now - candidate_scout_last_time >= lb.CANDIDATE_FACE_SCOUT_INTERVAL_SECONDS
        )
        if should_scout_candidates:
            candidate_scout_last_time = now
        new_candidate_scout_cache = []

        persons = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            bbox = (x1, y1, x2, y2)
            area_ratio = lb.compute_area_ratio(bbox, frame_width, frame_height)
            detection_conf = float(box.conf[0].item())

            # B.2主用户选择现在按人脸检测框占画面比例判定(见line_b_dev.py
            # PrimaryUserTracker类文档)，lb.AREA_THRESHOLD在这里只是一道预筛选。
            # 顺便保留face_bbox本身，供下面的可视化画框用，不用再检测一次脸。
            face_bbox = None
            face_area_ratio = 0.0
            if area_ratio > lb.AREA_THRESHOLD:
                # 当前主用户不受降频影响，每帧都重新检测——B.8遮挡判定/B.11入库质量
                # 门槛依赖这个值保持实时。
                is_current_primary_user = (
                    tracker.primary_user is not None
                    and lb.compute_iou(tracker.primary_user["bbox"], bbox) > lb.IOU_MATCH_THRESHOLD
                )
                if is_current_primary_user or should_scout_candidates:
                    face_bbox = lb.detect_candidate_face_bbox(frame, bbox, face_scout_landmarker)
                    if face_bbox is not None:
                        face_area_ratio = lb.compute_area_ratio(face_bbox, frame_width, frame_height)
                    new_candidate_scout_cache.append({"bbox": bbox, "face_area_ratio": face_area_ratio})
                else:
                    face_area_ratio = lb.lookup_cached_face_area_ratio(candidate_scout_cache, bbox)

            persons.append({
                "bbox": bbox,
                "area_ratio": area_ratio,
                "face_bbox": face_bbox,
                "face_area_ratio": face_area_ratio,
                "conf": detection_conf,
            })

        if should_scout_candidates:
            candidate_scout_cache = new_candidate_scout_cache

        primary_user = tracker.update(persons, lb.FACE_AREA_THRESHOLD, now)
        distance_trend = tracker.get_distance_trend()
        distance_level = tracker.get_distance_level()

        # ---------- B.8 遮挡检测：全画面，独立于primary_user ----------
        # 2026-07更新：把primary_user_face_area_ratio传进去，供occlusion_detector
        # 做"已经看到够格的人脸就直接判定非遮挡"这个覆盖判定，见CameraOcclusionDetector
        # 类文档——避免近距离人脸被skin_ratio/blur_variance误判成cover_camera。
        person_present = len(persons) > 0
        primary_user_face_area_ratio = primary_user.get("face_area_ratio", 0.0) if primary_user is not None else 0.0
        is_occluded, occlusion_debug = occlusion_detector.update(
            frame, person_present, now, primary_user_face_area_ratio
        )

        if tracker.identity_version != prev_identity_version:
            emotion_recognizer.reset()
            eye_contact_detector.reset()
            hand_gesture_recognizer.reset()
            face_identifier.reset()
            prev_identity_version = tracker.identity_version

        # ---------- B.5/B.6/B.7/B.9：只有主用户存在时才跑，B.8只剩遮挡摄像头状态 ----------
        face_detected = False
        cropped_display = None
        face_emotion = "unknown"
        eye_contact = False
        head_pose = None
        gesture = "none"
        hand_gesture = "none"
        hand_gesture_score = 0.0

        if primary_user is not None:
            crop_box = lb.crop_primary_user_region(frame, primary_user["bbox"])
            cropped_bgr, landmarks = lb.detect_face_landmarks(
                frame, crop_box, face_landmarker, timestamp_ms
            )
            # 2026-07修复(重要)：cropped_display必须是cropped_bgr的副本，不能是同一个
            # numpy数组引用。detect_face_landmarks()内部返回的cropped_bgr是frame的切片
            # (view，不是拷贝)，下面draw_face_landmarks_manual()/cv2.line()会直接在
            # cropped_display上画绿色关键点/头部朝向线——如果这里不做.copy()，这些debug
            # 标记会被画到cropped_bgr本身的像素上，而face_only_crop是从cropped_bgr切出来
            # 的，emotion_recognizer/face_identifier会拿到"脸上被画了几百个绿点"的画面去
            # 算表情/人脸embedding，SFace这类模型对这种像素级噪声很敏感——同一个人不同帧
            # 关键点位置略有不同，画出来的绿点图案也不同，会让embedding距离被这堆无关的
            # 绿点噪声拉得很大，这正是实测同一个人distance到0.9左右的根因，不是真的"对齐
            # 精度不够"。
            cropped_display = cropped_bgr.copy()

            if landmarks is not None:
                face_detected = True
                lb.draw_face_landmarks_manual(cropped_display, landmarks)

                crop_h, crop_w = cropped_display.shape[:2]

                face_x1, face_y1, face_x2, face_y2 = lb.compute_face_bbox_from_landmarks(
                    landmarks, crop_w, crop_h
                )
                face_only_crop = cropped_bgr[face_y1:face_y2, face_x1:face_x2]
                face_emotion = emotion_recognizer.maybe_update(face_only_crop, now)
                # B.11(可选)：跟表情识别一样复用同一份紧凑人脸裁剪区域，库未启用时
                # maybe_update内部直接短路，这里不需要额外判断。
                # 2026-07新增：人脸占比太小(离得远/侧脸)时，不去跑这次推理——一来这种
                # 质量的裁剪本来就不太可能得到可靠的embedding，二来这类质量不够的裁剪
                # 更容易撞上DeepFace centerface后端"这一帧没检测到脸"的已知bug(见
                # FaceIdentifier.maybe_update()异常处理里的说明)，跳过能同时省算力、
                # 减少无意义的失败重试，缓解画面卡顿。门槛复用
                # MIN_FACE_AREA_RATIO_FOR_ENROLLMENT，跟"够不够格被注册"用同一个标准，
                # 不用再引入一个新的magic number。
                # 2026-07新增(降低卡顿第二版)：复用同一份landmarks算出双眼中心点坐标，
                # 换算成face_only_crop自己坐标系下的位置(减掉face_x1/face_y1这个偏移)，
                # 传给FaceIdentifier自己做对齐+detector_backend="skip"，省掉DeepFace
                # 内部重复跑一次centerface检测的开销，见FaceIdentifier.maybe_update()
                # 文档说明。
                face_area_ratio_for_identity = (
                    primary_user.get("face_area_ratio", 0.0) if primary_user is not None else 0.0
                )
                if face_area_ratio_for_identity >= user_library.MIN_FACE_AREA_RATIO_FOR_ENROLLMENT:
                    eye_points = lb.estimate_eye_centers_from_landmarks(
                        landmarks, crop_w, crop_h, offset_x=face_x1, offset_y=face_y1
                    )
                    face_identifier.maybe_update(face_only_crop, now, eye_points=eye_points)

                eye_contact, head_pose = eye_contact_detector.update(
                    landmarks, crop_w, crop_h, now
                )
                if head_pose is not None:
                    cv2.line(cropped_display, head_pose["nose_2d"],
                             head_pose["direction_end_2d"], (0, 220, 255), 2)
            else:
                face_emotion = emotion_recognizer.maybe_update(None, now)
                face_identifier.maybe_update(None, now)
                eye_contact, head_pose = eye_contact_detector.update(None, 0, 0, now)

            if is_occluded:
                gesture = "cover_camera"
                hand_gesture, hand_gesture_score = hand_gesture_recognizer.update(None, now, timestamp_ms)
            else:
                # 2026-07修复：喂给手势识别模型的也应该是没被画点/画线污染的cropped_bgr，
                # 不是画了debug标记的cropped_display——同样是上面那个aliasing bug的一部分，
                # 这里之前一直在用带标记的画面跑手势识别，理由跟emotion/identity一致。
                hand_gesture, hand_gesture_score = hand_gesture_recognizer.update(
                    cropped_bgr, now, timestamp_ms
                )
        else:
            if is_occluded:
                gesture = "cover_camera"
            hand_gesture, hand_gesture_score = hand_gesture_recognizer.update(None, now, timestamp_ms)

        # ---------- B.10：汇总VisionState(直接复用line_b_dev的build_vision_state) ----------
        vision_state = lb.build_vision_state(
            person_present, primary_user, tracker, distance_trend, distance_level,
            face_detected, face_emotion, eye_contact, gesture,
            hand_gesture, hand_gesture_score,
        )

        # ---------- 决策引擎：喂入VisionState + 真实的AudioState(C线) + TouchState/SafetyState(D线) ----------
        audio_state, audio_events = audio_reader.read()
        touch_state, safety_state, physical_state = dline_reader.read()

        # gesture_just_detected(挥手/伸手边沿触发事件)已随B.8整体移除。open_palm的
        # "刚出现"边沿触发改由EUIEngine内部HAND_GESTURE_DELTA机制处理(_prev_hand_gesture
        # 对比)，不需要这里额外计算事件，见decision_engine.py。
        events = dict(audio_events)  # loud_noise/keyword_just_detected/command_stop_just_detected/environmental_play_just_detected

        # B.13(可选)：把当前已识别用户的好感度分数喂给决策引擎，用来调制事件层
        # 刺激的响应幅度/回落速度(见decision_engine.py模块顶部"B.13(可选)"小节)。
        # 这里在B.11身份识别(face_identifier.maybe_update()，本帧更早已经跑过，
        # 见上面的人脸关键点处理段)之后、decision_engine.update()之前取值，取的
        # 是"这一帧已知的识别结果"。没有已识别用户/用户库未启用时传None，
        # decision_engine按中立(3.0分等效)处理，行为不受影响。
        recognized_friendliness_score = None
        if face_identifier.recognized_user_id is not None:
            recognized_friendliness_score = user_lib.users.get(
                face_identifier.recognized_user_id, {}
            ).get("friendliness_score", user_library.FRIENDLINESS_BASELINE)

        decision = decision_engine.update(vision_state, audio_state, touch_state=touch_state,
                                           safety_state=safety_state, physical_state=physical_state,
                                           events=events, now=now,
                                           friendliness_score=recognized_friendliness_score)

        # ---------- B.11(可选)：用户库 —— 已识别用户在M2时更新"最近交互时间"，
        # 未识别用户满足"连续30s主用户+期间进过M2"门槛后尝试匹配/注册。
        # user_library.FACE_ID_ENABLED=False时，下面这些调用全部短路成空操作，
        # 见user_library.py模块文档。 ----------
        enrollment_tracker.update(tracker.identity_version, primary_user is not None,
                                   decision["M"], now)

        if face_identifier.recognized_user_id is not None:
            if primary_user is not None:
                user_lib.touch(face_identifier.recognized_user_id, now)
                if face_identifier.last_embedding is not None:
                    user_lib.add_embedding_sample(
                        face_identifier.recognized_user_id, face_identifier.last_embedding
                    )

                # ---------- B.12(可选)：友好度打分 —— 在"已识别用户+这一帧仍被
                # 追踪为primary_user"下生效，不是随便检测到人脸/手势就计分，避免
                # 路人的无关动作污染分数。
                # 2026-07修复(用户实测反馈：做了open_palm/greeting，decision_engine
                # 明明检测到了，好感度却不变)：这里原本用"decision['M']=='M2'"作为
                # 门槛，实测发现几乎不生效，原因是两个独立的bug：
                #   1) fired_stimuli是边沿触发(见decision_engine.py的_fire_stimulus()/
                #      test_fired_stimuli.py测试2)——手势/意图这类信号只在"刚出现的
                #      那一帧"进入fired_stimuli，之后哪怕持续做着同一个手势也不会
                #      重复出现。但M2需要信号连续满足M2_CONFIRM_SECONDS(0.5秒)才真正
                #      从候选态确认成"M2"(见MResolver.resolve())，等M真的变成"M2"
                #      的那一帧，边沿事件早就已经在更早的某一帧触发过、从
                #      fired_stimuli里消失了——两者在时间上基本对不上。
                #   2) touch/physical_edge:being_carried/physical_edge:shaking/
                #      shaking_intense这几个事件对应的是D线触摸/D.3抱起-晃动，而
                #      MResolver.resolve()的优先级是"M3(接触反馈) > M2(非接触反馈)"，
                #      这几个事件触发的当下M被判定为"M3"，根本不会是"M2"——按旧条件，
                #      这几类事件(包括权重最重的shaking_intense=-1.0)实质上永远不可能
                #      计入友好度。
                #   两个bug加起来，等于旧条件下友好度事件基本只有"极小概率的巧合"才会
                #   真正生效(比如M2因为别的信号已经确认，这时候又叠加了一个新手势
                #   变化，边沿事件才刚好和'M2'这一帧对上)。
                #   改用"primary_user is not None"：不再依赖M-channel的判定结果(它有
                #   确认延迟和优先级抢占这两种跟"边沿事件"天然不匹配的语义)，只要这一帧
                #   仍然把这个人追踪为primary_user，就认为fired_stimuli里的事件是这个
                #   人做的、该计入他的友好度——这本来就已经成立，因为B.9手势识别/B.11
                #   身份识别都是只对primary_user的裁剪区域跑的，fired_stimuli不会包含
                #   别人的信号，不需要M-channel这层判定再额外过滤一次。
                # user_library.FRIENDLINESS_ENABLED=False时下面这些调用全部短路
                # 成空操作，见user_library.py模块文档。 ----------
                for fired_key in decision.get("fired_stimuli", []):
                    user_lib.apply_friendliness_event(face_identifier.recognized_user_id, fired_key)

                # 熟悉度系数用的累计互动时长：只在"这一帧和上一帧是连续的同一个
                # 已识别用户"时才累加中间的真实经过时间，见prev_friendliness_time
                # 上面的详细说明。
                if (prev_friendliness_user_id == face_identifier.recognized_user_id
                        and prev_friendliness_time is not None):
                    friendliness_dt = now - prev_friendliness_time
                    user_lib.accumulate_interaction_time(
                        face_identifier.recognized_user_id, friendliness_dt
                    )
                prev_friendliness_time = now
                prev_friendliness_user_id = face_identifier.recognized_user_id
            else:
                prev_friendliness_time = None
                prev_friendliness_user_id = None
        else:
            prev_friendliness_time = None
            prev_friendliness_user_id = None
        # 2026-07新增诊断：满足30s+M2门槛后，如果卡在质量门槛/embedding还没算出来，
        # 之前是完全静默地每帧重试、什么都不打印，用户没法判断到底卡在哪一步。
        # 这里记一个原因，跟其余状态一起在下面的1Hz节流打印块里输出。
        enrollment_blocked_reason = None
        if enrollment_tracker.should_attempt_enrollment(now) and face_identifier.recognized_user_id is None:
            face_area_ratio = primary_user.get("face_area_ratio", 0.0) if primary_user else 0.0
            quality_ok = face_area_ratio >= user_library.MIN_FACE_AREA_RATIO_FOR_ENROLLMENT
            if quality_ok and face_identifier.last_embedding is not None:
                matched_user_id, _ = user_lib.match(face_identifier.last_embedding)
                if matched_user_id is not None:
                    # 阈值边缘的漏判：这一刻单独匹配上了，按已识别用户处理，不新注册
                    user_lib.touch(matched_user_id, now)
                    face_identifier.recognized_user_id = matched_user_id
                else:
                    user_lib.enroll(
                        face_identifier.last_embedding, face_identifier.last_face_crop, now
                    )
                enrollment_tracker.mark_decided()
            else:
                enrollment_blocked_reason = (
                    f"已满足30s+M2门槛，但暂缓注册: face_area_ratio={face_area_ratio:.4f}"
                    f"(需要>{user_library.MIN_FACE_AREA_RATIO_FOR_ENROLLMENT}，"
                    f"quality_ok={quality_ok}) "
                    f"last_embedding_available={face_identifier.last_embedding is not None}"
                    + ("" if quality_ok else "  ← 常见原因：离摄像头太远/侧脸，人脸检测框太小")
                    + ("" if face_identifier.last_embedding is not None
                       else "  ← 常见原因：DeepFace.represent()还没成功跑出一次结果，"
                            "看看有没有'人脸身份识别出错'的报错打印")
                )

        if now - last_state_print_time >= 1.0:
            last_state_print_time = now
            print(f"[VisionState] {vision_state}")
            print(f"[AudioState]  {audio_state}")
            print(f"[TouchState]  {touch_state}")
            print(f"[PhysicalState] {physical_state}")
            print(f"[Decision] M={decision['M']}  action={decision['action_code']}"
                  f"({decision['action_name']})  E={decision['E']} U={decision['U']} I={decision['I']}")
            if user_library.FACE_ID_ENABLED:
                print(f"[UserLibrary] enabled={user_lib.enabled}  size={user_lib.size()}/"
                      f"{user_library.MAX_LIBRARY_SIZE}  "
                      f"recognized={user_lib.display_label(face_identifier.recognized_user_id)}"
                      f"({face_identifier.recognized_user_id})"
                      f"  match_distance={face_identifier.last_match_distance}")
                if enrollment_blocked_reason is not None:
                    print(f"[UserLibrary] {enrollment_blocked_reason}")
                # B.12友好度/熟悉度：只在有已识别用户时打印，陌生人/没有主用户时
                # 打印出来也没有对应的user_id可看，没有意义。
                if face_identifier.recognized_user_id is not None:
                    rid = face_identifier.recognized_user_id
                    record = user_lib.users.get(rid, {})
                    friendliness_score = record.get(
                        "friendliness_score", user_library.FRIENDLINESS_BASELINE)
                    familiarity_coeff = user_lib.familiarity_coefficient(rid)
                    print(f"[Friendliness] {user_lib.display_label(rid)}({rid})  "
                          f"friendliness_score={friendliness_score:.2f}"
                          f"[{user_library.friendliness_tier_name(friendliness_score)}]  "
                          f"familiarity={familiarity_coeff:.2f}"
                          f"[{user_library.familiarity_tier_name(familiarity_coeff)}]  "
                          f"cumulative_interaction_seconds="
                          f"{record.get('cumulative_interaction_seconds', 0.0):.1f}")

        # ---------- 可视化 ----------
        for person in persons:
            x1, y1, x2, y2 = [int(v) for v in person["bbox"]]
            is_primary = primary_user is not None and person["bbox"] == primary_user["bbox"]
            color = (0, 0, 255) if is_primary else (0, 255, 0)
            thickness = 3 if is_primary else 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            if is_primary:
                label_y = y1 - 10 if y1 - 10 > 10 else y1 + 20
                # B.11(可选)：如果这次识别到的是用户库里的老熟人，在"primary_user"
                # 后面追加known01~known20这个展示标签；库未启用/未识别到时
                # display_label()返回None，标签维持原样不受影响。
                primary_label = "primary_user"
                known_label = user_lib.display_label(face_identifier.recognized_user_id)
                if known_label is not None:
                    primary_label = f"{primary_label} {known_label}"
                    # B.12(可选)：好感度/熟悉度数值也跟着known**标签一起画在检测框上，
                    # 不用等到看1Hz调试面板的[Friendliness]那行才知道。数值后面的括号
                    # 就是对应的中文分档名称(见user_library.friendliness_tier_name()/
                    # familiarity_tier_name())，兼顾"这个数字什么意思"的说明作用，
                    # 不需要再额外拼"好感度:"这种前缀文字撑长标签。只在总开关
                    # FRIENDLINESS_ENABLED打开时才展示——关掉之后这两个数值不会再
                    # 更新，一直显示冻结的旧值反而容易让人误解，不如直接不显示。
                    if user_library.FRIENDLINESS_ENABLED:
                        rid_for_label = face_identifier.recognized_user_id
                        label_record = user_lib.users.get(rid_for_label, {})
                        label_friendliness = label_record.get(
                            "friendliness_score", user_library.FRIENDLINESS_BASELINE)
                        label_familiarity = user_lib.familiarity_coefficient(rid_for_label)
                        primary_label += (
                            f"  好感{label_friendliness:.1f}"
                            f"({user_library.friendliness_tier_name(label_friendliness)})"
                            f"  熟悉{label_familiarity:.1f}"
                            f"({user_library.familiarity_tier_name(label_familiarity)})"
                        )
                cv2.putText(frame, primary_label, (x1, label_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # 人脸检测框(B.2主用户选择现在按这个占比判定)：主用户的脸用黄色，
            # 其他候选人的脸(如果检测到)用青色，方便看出"谁的脸够格"。
            face_bbox = person.get("face_bbox")
            if face_bbox is not None:
                fx1, fy1, fx2, fy2 = [int(v) for v in face_bbox]
                face_color = (0, 255, 255) if is_primary else (255, 255, 0)
                face_thickness = 2 if is_primary else 1
                cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), face_color, face_thickness)

        primary_user_detected = primary_user is not None
        lost_status = ""
        if tracker.lost_since is not None:
            lost_status = f"  lost_for={now - tracker.lost_since:.1f}s"

        line1 = (f"person_present={person_present}  "
                 f"primary_user_detected={primary_user_detected}{lost_status}")
        line2 = (f"distance_trend={distance_trend}  distance_level={distance_level}  "
                 f"gesture={gesture}  hand_gesture={hand_gesture}({hand_gesture_score:.2f})")
        line3 = f"face_emotion={face_emotion}  eye_contact={eye_contact}"
        line4 = (f"speech_detected={audio_state['speech_detected']}  "
                 f"keyword={audio_state['keyword']}  "
                 f"semantic_intent={audio_state['semantic_intent']}  "
                 f"speech_emotion={audio_state['speech_emotion']}")
        # ASR转写文本，放在speech那一行下面，方便对照keyword/semantic_intent是从
        # 哪句话判断出来的。文本可能很长，截断显示避免挤占后面的行。
        raw_asr_text = audio_state.get("asr_text") or ""
        ASR_TEXT_MAX_CHARS = 40
        display_asr_text = (
            raw_asr_text[:ASR_TEXT_MAX_CHARS] + "..."
            if len(raw_asr_text) > ASR_TEXT_MAX_CHARS else raw_asr_text
        )
        line4b = f">>>   asr_text: {display_asr_text if display_asr_text else '(无)'}"
        line5 = (f"touch={touch_state['touch_type']}({touch_state['touch_area']})  "
                 f"posture={physical_state['body_posture']}  "
                 f"physical_state={physical_state['physical_state']}")
        line6 = (f">>> M={decision['M']}[{decision.get('m_reason', '?')}]   "
                 f"action={decision['action_code']} ({decision['action_name']})")
        line7 = (f">>> E={decision['E']:5.1f}(bit={decision['E_bit']})   "
                 f"U={decision['U']:5.1f}(bit={decision['U_bit']})   "
                 f"I={decision['I']:5.1f}(bit={decision['I_bit']})")
        # 基准值(静息基线)和迟滞双阈值(上阈值/下阈值)是decision_engine.py里的固定常量，
        # 不随每帧变化，放在EUI数值这一行下面，方便对照当前E/U/I数值判断"离触发/离
        # 回落还差多少"。
        line7b = (f">>>   基准 E={E_BASELINE:.0f} U={U_BASELINE:.0f} I={I_BASELINE:.0f}   "
                  f"阈值(上/下) E={E_HYSTERESIS_UP:.1f}/{E_HYSTERESIS_DOWN:.1f} "
                  f"U={U_HYSTERESIS_UP:.1f}/{U_HYSTERESIS_DOWN:.1f} "
                  f"I={I_HYSTERESIS_UP:.1f}/{I_HYSTERESIS_DOWN:.1f}")
        line8 = f">>> 已播放 {decision['duration_so_far']:.1f}s"

        # EUI变化原因面板：E/U/I各占两行("氛围"一行 + "事件"一行)，固定6行，不随
        # 内容多少变化面板高度。数据来自decision_engine.py
        # EUIEngine._build_reasons_by_dimension()，跟第7行打印的E/U/I数值同一份计算，
        # 只是拆开展示"这个数值现在是被什么东西撑起来的"：
        #   氛围行：当前成立的持续型信号(比如primary_user_detected/eye_contact)，
        #       数值是这一帧的target贡献量，注意这只是"目标值"的贡献——实际显示的
        #       E/U/I是慢慢追向目标的(见_pursue_half_life)，条件一成立并不会瞬间跳变，
        #       只有事件行(见下)才是真正的瞬间跳变。
        #   事件行：还没衰减完的一次性刺激(巨响/关键词/手势/语义意图/情绪变化/
        #       抱起晃动冲击感)，"余NN%"是这次触发对这个维度的效果，相对它自己
        #       能达到的上限(ceiling)还剩多少百分比没有衰减回去。
        MAX_ITEMS_PER_LINE = 3
        reasons_by_dim = decision.get("eui_reasons_by_dimension") or {}

        def _panel_line(dim, category, cn_label):
            items = (reasons_by_dim.get(dim) or {}).get(category) or []
            if not items:
                text = "(无)"
            else:
                text = ", ".join(items[:MAX_ITEMS_PER_LINE])
                if len(items) > MAX_ITEMS_PER_LINE:
                    text += f" 等{len(items)}项"
            return f"{dim} {cn_label}: {text}"

        panel_lines = [
            _panel_line("E", "ambient", "氛围"),
            _panel_line("E", "impulse", "事件"),
            _panel_line("U", "ambient", "氛围"),
            _panel_line("U", "impulse", "事件"),
            _panel_line("I", "ambient", "氛围"),
            _panel_line("I", "impulse", "事件"),
        ]

        panel_bottom = 290 + 20 * len(panel_lines) + (30 if safety_state.get("is_triggered") else 10)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (900, panel_bottom), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        cv2.putText(frame, line1, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(frame, line2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.putText(frame, line3, (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
        cv2.putText(frame, line4, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 0), 1)
        cv2.putText(frame, line4b, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)
        cv2.putText(frame, line5, (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 150, 255), 1)
        # 决策结果用更大字号、更显眼的颜色，跟上面的原始感知信号区分开
        cv2.putText(frame, line6, (10, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        cv2.putText(frame, line7, (10, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        cv2.putText(frame, line7b, (10, 242), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)
        cv2.putText(frame, line8, (10, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 255, 150), 1)

        # 氛围行用偏蓝色、事件行用偏橙色，方便一眼区分两类来源
        panel_colors = [
            (150, 200, 255), (255, 220, 150),
            (150, 200, 255), (255, 220, 150),
            (150, 200, 255), (255, 220, 150),
        ]
        for idx, (panel_text, color) in enumerate(zip(panel_lines, panel_colors)):
            cv2.putText(frame, panel_text, (10, 293 + idx * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)

        if safety_state.get("is_triggered"):
            cv2.putText(frame, "!! SAFETY_OVERRIDE (跌落/安全事件) !!", (10, panel_bottom - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Bombu Live Demo", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
        try:
            if cv2.getWindowProperty("Bombu Live Demo", cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

    # 把最终在用的cap对象(可能中途重连过)返回给调用方，见main()里的说明
    return cap


if __name__ == "__main__":
    main()
