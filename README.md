# Bangboo_Qwen3VL_Based_Agent

## 本地一键启动

从仓库根目录启动模型、推理网页、机器人仿真和统一工作台：

```bash
./scripts/run_local_stack.sh
```

浏览器会打开 `http://127.0.0.1:8766`。页面左侧显示摄像头、麦克风、模型结果和
阶段耗时，右侧同步显示机器人动作。推理客户端的融合决策会原子写入仿真决策文件。
按 `Ctrl+C` 只关闭本脚本启动的服务，并等待模型 CUDA 进程退出、释放显存。
没有桌面浏览器时使用 `./scripts/run_local_stack.sh --no-browser`。

## Server 配置

使用 RTX 5090 机器部署 `Qwen3-VL-4B-Instruct` BF16 模型，要求 `vllm>=0.11.0`。

项目与模型目录示例：

```text
/root/autodl-tmp/qwen3-project
├── Bangboo_Qwen3_Agent
├── conda-env
└── models
    └── Qwen3-VL-4B-Instruct
```

运行服务端：

```bash
conda activate /root/autodl-tmp/qwen3-project/conda-env
cd /root/autodl-tmp/qwen3-project/Bangboo_Qwen3_Agent

export BOMB_MAX_MODEL_LEN=8192
export BOMB_GPU_MEMORY_UTILIZATION=0.85

python server/bomb_server.py \
  --model-path /root/autodl-tmp/qwen3-project/models/Qwen3-VL-4B-Instruct \
  --host 0.0.0.0 \
  --port 6008
```

健康检查：

```bash
curl http://127.0.0.1:6008/health
```

## Client 配置

客户端使用 Python 3.11。安装依赖：

```bash
python3.11 -m venv .client-venv311
source .client-venv311/bin/activate
pip install -r client/requirements.txt
python scripts/download_local_models.py
python scripts/verify_offline_bundle.py
```

把 WebSocket 地址设置为 AutoDL 的 6008 公网映射地址：

```bash
export BOMB_SERVER_URL="wss://<AutoDL公网地址>/ws"
export BOMB_CLIENT_PORT=7864
python client/bomb_client.py
```

浏览器访问 `http://127.0.0.1:7864/`。

客户端启动前会检查 `client/model_cache/yolov8n.pt`。也可复用其他位置的权重：

```bash
export BOMB_YOLO_MODEL_PATH=/path/to/yolov8n.pt
```

### 本地主链与可选云端增强

Mac 本地的 YOLO、MediaPipe 手势/Pose/人脸子进程、DeepFace、SenseVoice、BGE意图、
巨响/节拍检测、触觉/IMU 和完整规则决策引擎始终运行，
云端 Qwen3-VL 只提供复杂视觉/语义增强。所有感知回调只更新最新状态；只有固定 10Hz 的
本地 tick 推进规则引擎，因此相机帧率、云端响应次数和网络延迟不会改变 EUI 的变化速度。
WebSocket 无法连接或响应超过默认 5 秒时，客户端立即撤销云端 M 候选，但不会清空本地
EUI、重启动画状态或暂停本地感知；断线期间每 120 秒在后台探测一次云端，恢复后只接受
新的响应，不回放过期语音。

本地优先级为：

```text
本地SAFETY_OVERRIDE > 本地COMMAND_STOP > 云端COMMAND_STOP > 本地M3
> 云端增强M3 > 本地M2 > 云端增强M2 > 本地M1 > 本地M4
```

本地语音完成 ASR 后会立即缓存给规则引擎，不等待云端；M2 严格沿用纯规则系统的准则：
必须先检测到主用户，`open_palm`、关键词或 command 意图等信号持续满足 0.5 秒才确认。
持续清晰的双前臂 X 作为额外本地安全手势触发 `COMMAND_STOP`。MediaPipe 在独立进程运行，
避免与主进程中的 FunASR/torch 原生库冲突。模型下载脚本只需运行一次，之后可完全断网启动。

Qwen 的 E/U/I 不再写入本地规则引擎的 excess 状态，而是在最终输出上叠加独立的平滑层。
默认每一维最大偏移为 ±8，约 0.45 秒半衰期追上云端目标；断线或结果过期后，以 4 秒半衰期
回归本地值。已经由本地手势、语音、人员/距离、触觉或 IMU 确认的同一事件不会重复计数。

云端容错参数可调整：

```bash
export BOMB_CLOUD_CONNECT_TIMEOUT_SECONDS=3
export BOMB_CLOUD_SEND_TIMEOUT_SECONDS=2
export BOMB_CLOUD_RESPONSE_TIMEOUT_SECONDS=5
export BOMB_CLOUD_RETRY_SECONDS=120
export BOMB_LOCAL_TICK_SECONDS=0.1
export BOMB_QWEN_EUI_MAX_OFFSET=8
export BOMB_QWEN_EUI_DELTA_SCALE=4
export BOMB_QWEN_EUI_ATTACK_HALF_LIFE=0.45
export BOMB_QWEN_EUI_RELEASE_HALF_LIFE=4
```

若要关闭整个本地视觉子进程，可设置 `BOMB_LOCAL_GESTURE_ENABLED=0`；只关闭较重的
DeepFace 表情可设置 `BOMB_FACE_EMOTION_ENABLED=0`。也可通过 `BOMB_GESTURE_MODEL_PATH`、
`BOMB_POSE_MODEL_PATH`、`BOMB_FACE_MODEL_PATH`、`BOMB_SENSEVOICE_MODEL_PATH` 和
`BOMB_INTENT_MODEL_PATH` 指定当前项目内的其他模型路径。

### 独立部署到新 Mac

运行时源码和模型均以当前项目为根目录，不再读取 `Bangboo_Rule_Based_Agent`。其中
SenseVoice 约 897MB、BGE 约 183MB，连同 MediaPipe、DeepFace 和 YOLO 一起位于
`client/model_cache/`。该目录默认被 Git 忽略，因此有两种部署方式：

1. 新电脑能够联网：克隆仓库、安装依赖，然后运行
   `python scripts/download_local_models.py`。
2. 新电脑部署时不方便下载模型：在当前电脑运行
   `python scripts/build_offline_bundle.py`，把生成的 `*-offline.tar` 复制到新电脑并解压。
   这个包包含被 Git 忽略的全部模型，但不包含机器相关的虚拟环境。

目标 Mac 使用 Python 3.11 创建虚拟环境、安装 `client/requirements.txt` 后，先运行：

```bash
python scripts/verify_offline_bundle.py
```

全部显示 `OK` 后，即使没有原规则项目目录、没有云端连接，也能启动完整本地感知和决策链。

### 头部姿态单应补偿

客户端可使用机器人头部的三自由度姿态，将发送给 Qwen3-VL 的历史帧旋转对齐到
当前帧，并补偿主用户 IoU 跟踪。控制程序持续原子更新一个 JSON 文件：

```json
{"yaw": 12.3, "pitch": -4.5, "roll": 0.0, "timestamp": 1784280000.0}
```

角度默认使用度，`timestamp` 为 Unix 秒。坐标约定采用 OpenCV 相机坐标：x 向右、
y 向下、z 向前；yaw/pitch/roll 分别绕 +y/+x/+z 旋转。启动前设置：

```bash
export BOMB_HEAD_POSE_FILE=/path/to/head_pose.json
export BOMB_CAMERA_FX=520.0
export BOMB_CAMERA_FY=520.0
export BOMB_CAMERA_CX=319.5
export BOMB_CAMERA_CY=239.5
python client/bomb_client.py
```

建议使用相机标定得到的 `fx/fy/cx/cy`。未设置时会按
`BOMB_CAMERA_HFOV_DEGREES=70` 估算焦距。姿态默认超过 0.25 秒即失效；可通过
`BOMB_HEAD_POSE_MAX_AGE_SECONDS` 调整。控制器若输出弧度，可设置
`BOMB_HEAD_POSE_RADIANS=1`。头部角速度超过
`BOMB_HEAD_MOVING_THRESHOLD_DPS=15` 时，客户端会冻结距离趋势并抑制转头造成的遮挡误报；
停止后继续保持 `BOMB_HEAD_MOTION_SETTLE_SECONDS=0.3` 秒。有效重投影区域不足 65% 的
历史帧会被丢弃。

### Mac 本地触觉与 IMU

规则决策和 D 线已分别迁入 `client/bundled_decision_engine.py` 与
`client/bundled_line_d.py`。前者包含 `EUIEngine`、`MResolver`、`M4IdleCycler` 和
`ActionSelector`，后者包含压力触觉、晃动、移动和跌倒检测；两者默认直接从当前项目加载。

ESP32-S3 接入 Mac 后，客户端会自动扫描串口。也可以显式配置：

```bash
export BOMB_TACTILE_PORT=/dev/cu.usbmodem1101
python client/bomb_client.py
```

触觉和 IMU 在 Mac 本地直接进入规则融合器，不发送给 Qwen3。最终优先级沿用
`decision_engine.py`：`SAFETY_OVERRIDE > COMMAND_STOP > M3 > M2 > M1 > M4`。
如果暂时不连接硬件，可设置 `BOMB_TACTILE_ENABLED=0` 关闭本地触觉线程；本地视觉、
语音、EUI 和动作规则仍会继续运行。

M1同样由Mac本地规则决定，不接受Qwen3返回的M1。客户端复用B线的主用户选择、
IoU追踪、0.7秒距离趋势、距离层级和摄像头遮挡检测；主要用户、用户接近、本地巨响、
节拍起始或 environmental_play 事件按原规则触发 M1。视觉状态超过3秒未更新后自动失效。

当前 `line_d_dev.py` 的 `being_moved` 自测尚未通过，因此 IMU 融合默认关闭，避免错误
物理状态抢占动作。修复该回归用例后，可设置 `BOMB_IMU_ENABLED=1` 开启；压力触觉通路
不受影响，默认启用。

当前客户端会完整保留新版D线的 `shake_trigger_count` 和
`shake_intensity_active`。持续晃动由规则引擎按2秒窗口统计强度占比，并使用独立的
`U_shake_bonus`；停止晃动后按规则引擎的真实时间半衰期回落。物理状态超过1秒没有收到
新IMU样本会自动失效，防止串口断开后长期卡在M3。可调整：

```bash
export BOMB_PHYSICAL_STATE_STALE_SECONDS=1.0
export BOMB_TOUCH_EVENT_LATCH_SECONDS=0.2
```

压力触觉的 `tap/pat/hold` 只选择M3，不再被转换成语音意图修改EUI；M3动画的持续播放
仍由 `decision_engine.py` 的 `ActionSelector` 保护。摄像头持续遮挡超过规则文件定义的
`COVER_CAMERA_M3_MIN_SECONDS` 后同样进入M3，并由本地规则独占该事件的EUI更新。
遮挡检测与最新版 `line_b_dev.py` 对齐：只使用亮度骤降、清晰度骤降和肤色占比三项
图像信号投票，连续检测不到人仅作为调试信息，不再参与投票；遮挡导致亮度基线冻结
超过20秒时会自动重新校准，避免一次误判后长期卡在 `cover_camera`。

串口异常后的重连采用 `1s → 2s → 4s → 8s → 10s` 指数退避，重新连接成功后恢复为1秒。

## 测试

自动测试：

```bash
cd client
../.client-venv311/bin/python -m unittest \
  test_decision_fusion test_primary_user_cropper test_speech_processor test_offline_audio_features \
  test_head_pose_stabilizer test_cloud_resilience test_local_gesture_runtime
```

macOS 原生 MediaPipe 子进程烟雾测试需要图形上下文：

```bash
cd client
BOMB_RUN_MEDIAPIPE_SMOKE=1 ../.client-venv311/bin/python -m unittest \
  test_local_gesture_runtime.LocalGestureTests.test_worker_starts_and_processes_a_frame
```

点击摄像头和麦克风的“录制”。网页会显示：

- 语音转写与关键词
- 本地规则与 Qwen3-VL 增强融合后的动作决策结果
- YOLO、SenseVoice、图片编码、云端解码、模型推理、决策、网络和端到端耗时

按 `Ctrl+C` 停止客户端或服务端。
