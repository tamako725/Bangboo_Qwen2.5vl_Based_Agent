# Bangboo Qwen3-VL Agent

服务端已切换为 **Qwen3-VL-4B-Instruct BF16 + vLLM**。客户端 WebSocket 协议不变。

## AutoDL 服务端部署（RTX 5090）

以下步骤按现有 AutoDL 布局编写：模型在 `/root/autodl-tmp/qwen3-project/models`，可运行 Qwen3-VL/vLLM 的 Conda 环境在 `/root/autodl-tmp/qwen3-project/conda-env`。直接复用这个环境，不再创建 `.venv`，也不要无必要地重装 PyTorch、CUDA 或 vLLM。

```bash
cd /root/autodl-tmp
cd qwen3-project
git clone https://github.com/tamako725/Bangboo_Qwen2.5vl_Based_Agent.git

source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/qwen3-project/conda-env

cd /root/autodl-tmp/qwen3-project/Bangboo_Qwen2.5vl_Based_Agent
python -c "import vllm; print('vLLM:', vllm.__version__)"
```

先确认模型目录的实际名称：

```bash
find /root/autodl-tmp/qwen3-project/models -maxdepth 2 -name config.json -print
```

例如输出对应以下模型目录：

```text
/root/autodl-tmp/qwen3-project/models/Qwen3-VL-4B-Instruct/
```

仓库还需要 FastAPI、OpenCV 等运行依赖。先检查，缺少时再安装；不要直接覆盖已经可用的 vLLM 环境：

```bash
python -c "import fastapi, uvicorn, cv2, numpy, PIL; print('app dependencies: OK')"
```

如果上一步提示缺少模块，再执行：

```bash
python -m pip install "fastapi>=0.115,<1" "uvicorn[standard]>=0.30,<1" \
  "opencv-python-headless>=4.10,<5" "pillow>=10,<13"
```

启动：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/qwen3-project/conda-env
cd /root/autodl-tmp/qwen3-project/Bangboo_Qwen2.5vl_Based_Agent
python server/bomb_server.py \
  --model-path /root/autodl-tmp/qwen3-project/models/Qwen3-VL-4B-Instruct \
  --host 0.0.0.0 \
  --port 6008
```

此配置直接加载 BF16，不使用 bitsandbytes。5090 单卡运行 4B 无需张量并行。检查服务：

```bash
curl http://127.0.0.1:6008/health
curl http://127.0.0.1:6008/metrics
```

`/health` 在加载期间返回 `loading`，完成后返回 `ok`。

## AutoDL 端口映射与客户端

在 AutoDL 控制台把容器端口 `6008` 映射为公网端口。客户端使用 WebSocket 地址：

```text
ws://<AutoDL 公网主机>:<公网端口>/ws
```

在 Windows 客户端通过环境变量配置该地址后运行：

```bash
cd client
pip install -r requirements.txt
set BOMB_SERVER_URL=ws://<AutoDL公网主机>:<公网端口>/ws
python bomb_client.py
```

如果 AutoDL 映射地址提供 TLS，则把 `ws://` 换成 `wss://`。PowerShell 使用 `$env:BOMB_SERVER_URL="wss://.../ws"`。

浏览器访问 `http://127.0.0.1:7861/`。

## 服务端可配置项

| 环境变量 | 默认值 | 用途 |
|---|---:|---|
| `BOMB_MODEL_PATH` | `/root/autodl-tmp/models/Qwen/Qwen3-VL-4B-Instruct` | 可选的完整模型路径；本部署建议显式传 `--model-path` |
| `BOMB_DTYPE` | `bfloat16` | BF16 权重的数据类型 |
| `BOMB_QUANTIZATION` | 空 | BF16 必须留空；仅量化权重时设置 |
| `BOMB_MAX_MODEL_LEN` | `8192` | 最大上下文长度 |
| `BOMB_GPU_MEMORY_UTILIZATION` | `0.85` | vLLM 显存预分配比例 |
| `BOMB_SYSTEM_PROMPT` | 仓库内 prompt | 系统提示词路径 |
| `BOMB_RECORD_ROOT` | `runtime/test_record` | 测试记录目录 |

## 常见问题

- `Unsupported architecture Qwen3VL...`：确认 `python -c "import vllm; print(vllm.__version__)"` 至少为 0.11.0。
- 启动 OOM：设置 `BOMB_MAX_MODEL_LEN=4096`，并把 `BOMB_GPU_MEMORY_UTILIZATION` 调至 `0.75`～`0.80`。
- bitsandbytes/量化错误：执行 `unset BOMB_QUANTIZATION`；BF16 模型不应使用 bitsandbytes。
- 图片路径无权访问：保持默认 `runtime/images`；代码会将它配置为 vLLM 允许读取的媒体目录。
