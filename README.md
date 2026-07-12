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

## 测试

点击摄像头和麦克风的“录制”。网页会显示：

- 语音转写与关键词
- Qwen3-VL 动作决策结果
- YOLO、FunASR、图片编码、云端解码、模型推理、决策、网络和端到端耗时

按 `Ctrl+C` 停止客户端或服务端。
