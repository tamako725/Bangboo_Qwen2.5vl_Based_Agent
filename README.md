# Bangboo_Qwen2.5vl_Based_Agent

**当前版本：v0.3.0**

## 版本变化

- **0.3.0：加入用户陪伴及好感度机制**
- **0.2.0：实现网络断联时自动降级为规则系统**

> 从 v0.3.0 开始，本项目不再通过网页查看运行结果，统一改为 OpenCV 本地窗口。
> 在线大模型和离线规则系统使用同一套画面、用户存储、EUI、好感度与熟悉度状态。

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

把 WebSocket 地址设置为云端6008端口对应的公网WebSocket地址，然后启动OpenCV窗口：

```bash
export BOMB_SERVER_URL="wss://<AutoDL公网地址>/ws"
python client/bombu_live_demo.py
```

### OpenCV 本地窗口（v0.3.0起的统一展示入口）

直接运行本地窗口入口。当前默认采用“云端优先、本地自动降级”模式，
无需设置 `BOMB_CLOUD_ENABLED`：

```bash
python client/bombu_live_demo.py
```

大模型无法连接、请求超时或连接中断时，同一进程会立即切回完整本地规则；云端恢复并完成
首次有效推理后自动重新接管。只有明确设置 `BOMB_CLOUD_ENABLED=0` 时，入口才直接运行
`client/rule_offline/` 中从
`Bangboo_Rule_Based_Agent v0.3.0` 逐字复制的完整主链：B线视觉、C线音频子进程、
D线触觉/姿态子进程、决策引擎、用户匹配、好感度与熟悉度。显示层只额外处理中文字体、
版本号与传感器状态，不参与任何感知或决策。按 `q` 或 `Esc` 退出。D线串口需要手动指定时：

```bash
export BOMBU_D_LINE_PORT=/dev/cu.usbmodem1101
```

设置 `BOMB_CLOUD_ENABLED=0` 可以强制进入纯离线链路。在线与离线共用同一个本地EUI、
用户关系和M4状态机；切换不会重置数值、用户数据或动作循环进度。

### 本地主链与可选云端增强

Mac 本地保留YOLO、MediaPipe/Pose/人脸、SenseVoice、触觉/IMU和完整离线规则代码。
云端健康时，Qwen3-VL只输出scene_cue、M、speech_intent和gesture_type，客户端把感知标签映射为
Rule-Based项目原有的stimulus key；断线时则立即恢复本地BGE/手势语义检测。只有固定10Hz的
本地 tick 推进规则引擎，因此相机帧率、云端响应次数和网络延迟不会改变 EUI 的变化速度。
WebSocket 无法连接或响应超过默认 5 秒时，客户端立即撤销云端 M 候选，但不会清空本地
EUI、重启动画状态或暂停本地感知；断线期间每 120 秒在后台探测一次云端，恢复后只接受
新的响应，不回放过期语音。

本地优先级为：

```text
本地SAFETY_OVERRIDE > 本地COMMAND_STOP > 云端COMMAND_STOP > 本地M3
> 云端增强M3 > 本地M2 > 云端增强M2 > 本地M1 > 本地M4
```

本地语音完成 ASR 后，在录音期间至少发生过一次主用户对视时才发送给云端。云端健康时，
由Qwen输出语言语义标签；断线后本地语义模型立即接管。M2仍要求先检测到主用户，并沿用
规则系统的确认、优先级和动作切换保护。
持续清晰的双前臂 X 作为额外本地安全手势触发 `COMMAND_STOP`。MediaPipe 在独立进程运行，
避免与主进程中的 FunASR/torch 原生库冲突。模型下载脚本只需运行一次，之后可完全断网启动。

Qwen不再输出E/U/I。`praise`、`greeting_with_name`、`teasing`等语义和具体手势会分别
映射到离线系统的`intent:praise`、`intent:greeting + keyword`、`intent:teasing`、
`gesture:open_palm/thumbs_up/victory/love_you/thumbs_down`等事件。EUI幅度、首次60%响应、分类上限、各类恢复半衰期
以及好感度调制全部直接复用离线EUIEngine；同一手势持续保持只在首次出现时触发一次。
大模型健康期间只暂停本地重复的语言/手势语义检测；`primary_user_detected+5`等氛围、
表情、触觉、物理和环境EUI仍由同一个离线引擎连续推进，断线切换不会突变。

云端容错参数可调整：

```bash
export BOMB_CLOUD_CONNECT_TIMEOUT_SECONDS=3
export BOMB_CLOUD_SEND_TIMEOUT_SECONDS=2
export BOMB_CLOUD_RESPONSE_TIMEOUT_SECONDS=5
export BOMB_CLOUD_RETRY_SECONDS=120
export BOMB_LOCAL_TICK_SECONDS=0.1
export BOMB_SEND_INTERVAL_SECONDS=0.7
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
python client/bombu_live_demo.py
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
python client/bombu_live_demo.py
```

触觉和 IMU 在 Mac 本地直接进入规则融合器，不发送给 Qwen3。最终优先级沿用
`decision_engine.py`：`SAFETY_OVERRIDE > COMMAND_STOP > M3 > M2 > M1 > M4`。
如果暂时不连接硬件，可设置 `BOMB_TACTILE_ENABLED=0` 关闭本地触觉线程；本地视觉、
语音、EUI 和动作规则仍会继续运行。

M1可由本地环境规则或Qwen的`user_exist`场景触发，本地安全、停止、M3等更高优先级信号
始终优先。客户端复用B线的主用户选择、
IoU追踪、0.7秒距离趋势、距离层级和摄像头遮挡检测。主用户的初选和挑战改为比较
人脸框占整幅画面的比例（门槛0.01），身份延续仍使用人体框IoU；距离层级也改为按
人脸面积比例划分。主要用户、用户接近、本地巨响、
节拍起始或 environmental_play 事件按原规则触发 M1。视觉状态超过3秒未更新后自动失效。

### 本地用户关系机制

离线客户端现已同步 Rule-Based 项目的 B.11-B.13：使用 SFace embedding 维护最多20人的
本地用户库，连续成为主用户30秒且期间进入过M2后才自动注册，满员时按最近交互时间
淘汰。身份在同一主用户会话内锁定，主用户追踪版本变化后才重新裁决，避免 known 标签
在相近样本之间抖动。

每个已识别用户拥有独立的好感度（1.0~5.0）和熟悉度（累计互动时长对应1.0~1.5）。
好感度直接复用规则引擎的 `fired_stimuli` 更新；它还会按 Rule-Based 项目相同的方向和
幅度调制事件层刺激及其恢复半衰期。熟悉度按主用户累计存在时长计算，用户安静存在也会
正常计时。用户关系状态会直接显示在OpenCV画面中。设置 `BOMB_FACE_ID_ENABLED=0` 可关闭人脸匹配推理；用户数据默认
保存在启动目录下的 `user_library/`。可用以下命令查看或删除用户：

```bash
cd client
python manage_user_library.py --list
python manage_user_library.py --remove known01
```

在线时，以上本地机制仍是唯一的用户关系与EUI状态；Qwen3只提供语言/手势语义标签和M建议，
不会维护另一套好感度或EUI。

当前 `line_d_dev.py` 的 `being_moved` 自测尚未通过，因此 IMU 融合默认关闭，避免错误
物理状态抢占动作。修复该回归用例后，可设置 `BOMB_IMU_ENABLED=1` 开启；压力触觉通路
不受影响，默认启用。

当前客户端会完整保留新版D线的 `shake_trigger_count` 和
`shake_intensity_active`。持续晃动由规则引擎按2秒窗口统计强度占比，并触发
`shaking_intense`事件；停止晃动后按该事件独立的真实时间半衰期回落。物理状态超过1秒没有收到
新IMU样本会自动失效，防止串口断开后长期卡在M3。可调整：

```bash
export BOMB_PHYSICAL_STATE_STALE_SECONDS=1.0
export BOMB_TOUCH_EVENT_LATCH_SECONDS=0.2
```

压力触觉的 `tap/pat/hold` 会按规则系统统一触发一次`touch` EUI/好感度事件并选择M3；
M3动画的持续播放仍由 `decision_engine.py` 的 `ActionSelector` 保护。摄像头持续遮挡超过规则文件定义的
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
  test_head_pose_stabilizer test_cloud_resilience test_local_gesture_runtime test_user_relationships \
  test_json_compat test_opencv_live_demo
```

macOS 原生 MediaPipe 子进程烟雾测试需要图形上下文：

```bash
cd client
BOMB_RUN_MEDIAPIPE_SMOKE=1 ../.client-venv311/bin/python -m unittest \
  test_local_gesture_runtime.LocalGestureTests.test_worker_starts_and_processes_a_frame
```

运行后OpenCV窗口会直接显示摄像头画面、传感器状态、ASR文本、M及其原因、EUI及其原因、
用户好感度、熟悉度和累计陪伴时长。按 `q` 或 `Esc` 关闭窗口；服务端使用 `Ctrl+C` 停止。
