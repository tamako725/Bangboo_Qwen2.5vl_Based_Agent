# Bangboo_Qwen3VL_Based_Agent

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
```

把 WebSocket 地址设置为 AutoDL 的 6008 公网映射地址：

```bash
export BOMB_SERVER_URL="wss://<AutoDL公网地址>/ws"
export BOMB_CLIENT_PORT=7864
python client/bomb_client.py
```

浏览器访问 `http://127.0.0.1:7864/`。

### Mac 本地触觉与 IMU

客户端默认从以下两个现有规则文件加载 D 线感知和最终动作规则：

```text
/Users/lzx/projects/Bangboo_Rule_Based_Agent/line_d_dev.py
/Users/lzx/projects/Bangboo_Rule_Based_Agent/decision_engine.py
```

ESP32-S3 接入 Mac 后，客户端会自动扫描串口。也可以显式配置：

```bash
export BOMB_TACTILE_PORT=/dev/cu.usbmodem1101
export BOMB_LINE_D_PATH=/path/to/line_d_dev.py
export BOMB_DECISION_ENGINE_PATH=/path/to/decision_engine.py
python client/bomb_client.py
```

触觉和 IMU 在 Mac 本地直接进入规则融合器，不发送给 Qwen3。最终优先级沿用
`decision_engine.py`：`SAFETY_OVERRIDE > COMMAND_STOP > M3 > M2 > M1 > M4`。
如果暂时不连接硬件，可设置 `BOMB_TACTILE_ENABLED=0` 关闭本地触觉线程。

M1同样由Mac本地规则决定，不接受Qwen3返回的M1。客户端复用B线的主用户选择、
IoU追踪、0.7秒距离趋势、距离层级和摄像头遮挡检测；检测到主要用户、用户接近或
本地视觉兴趣事件时触发M1。视觉状态超过3秒未更新后自动失效并回落到M4候选。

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

点击摄像头和麦克风的“录制”。网页会显示：

- 语音转写与关键词
- Qwen3-VL 动作决策结果
- YOLO、FunASR、图片编码、云端解码、模型推理、决策、网络和端到端耗时

按 `Ctrl+C` 停止客户端或服务端。
