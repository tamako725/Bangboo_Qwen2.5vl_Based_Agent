# 邦布实时动作分析系统 - Server/Client 文档

## 一、系统架构

### 1.1 整体架构（Client-Server 模式）

```
┌─────────────────────────────────────────────────────────────────┐
│                         Client (本地)                            │
│  ┌──────────────┐    ┌──────────────┐    ┌───────────────────┐   │
│  │ Gradio WebUI │◄──▶│ 摄像头采集    │    │ WebSocket 客户端   │   │
│  │  (localhost) │    │  (sampling)  │    │  (实时传输)       │   │
│  └──────────────┘    └──────────────┘    └─────────┬─────────┘   │
│                                                    │              │
│                                    每3秒发送一帧(Base64)         │
└────────────────────────────────────────────────────┼──────────────┘
                                                     │ WebSocket (wss)
┌────────────────────────────────────────────────────▼──────────────┐
│                         Server (云端)                            │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │              FastAPI + WebSocket 服务端                      │ │
│  │  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐   │ │
│  │  │ 连接管理     │◄──▶│ 图像解码     │◄──▶│ 模型推理     │   │ │
│  │  │ (WebSocket)  │    │ (Base64→CV2) │    │ (Qwen2.5-VL) │   │ │
│  │  └──────────────┘    └──────────────┘    └──────────────┘   │ │
│  └─────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

### 1.2 核心文件列表

| 文件 | 路径 | 功能 |
|------|------|------|
| bomb_server.py | `/root/autodl-tmp/utils/bomb_server.py` | 云端服务端，处理WebSocket连接和模型推理 |
| bomb_client_gradio.py | `/root/autodl-tmp/utils/bomb_client_gradio.py` | 本地客户端，Gradio摄像头采集+WebSocket传输 |
| bomb_action_pipeline.py | `/root/autodl-tmp/utils/bomb_action_pipeline.py` | 模型推理管道，集成图像预处理和prompt构建 |
| eui_engine.py | `/root/autodl-tmp/utils/eui_engine.py` | EUI数值更新引擎，含防抖和衰减机制 |
| bomb_action_system_prompt.txt | `/root/autodl-tmp/utils/bomb_action_system_prompt.txt` | 系统提示词，定义动作判定规则 |

---

## 二、模型配置

### 2.1 模型选择

系统使用 **Qwen2.5-VL-7B-Instruct** 多模态模型，具备以下特性：

| 特性 | 说明 |
|------|------|
| 模型名称 | Qwen2.5-VL-7B-Instruct |
| 模型路径 | `/root/autodl-tmp/models/Qwen/Qwen2.5-VL-7B-Instruct` |
| 量化方式 | 4-bit NF4 量化 |
| 显存占用 | ~8GB（RTX 5090） |
| 推理延迟 | ~2-3秒/帧 |

### 2.2 模型加载流程

```python
# bomb_action_pipeline.py - load_model()
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    quantization_config=quantization_config,
    device_map="auto",
    torch_dtype="auto",
    trust_remote_code=True
)
```

### 2.3 多模态输入处理

模型支持图像+文本的多模态输入，处理流程如下：

1. **构建 messages**：包含 `image` 和 `text` 字段
2. **格式化文本**：`processor.apply_chat_template()` 生成模型可读格式
3. **处理视觉信息**：`process_vision_info()` 提取图像特征
4. **编码输入**：`processor()` 将文本和图像编码为张量
5. **模型推理**：`model.generate()` 生成动作判定结果

---

## 三、Prompt 设计

### 3.1 System Prompt 核心内容

```
你是一个邦布动作选择与情绪变更系统。

# 角色设定
你是一只可爱的坐姿布机器人，没有四肢，通过头部动作、眼神、呼吸和声音表达情感。性格温和、好奇、有点害羞，喜欢陪伴用户。

# 行为通道 M（动作类型）
- M1：主动注意/主动发起 - 没有直接输入时主动把注意力投向目标
- M2：非接触反馈 - 对无物理接触的外部输入做出反馈（说话、呼唤、靠近等）
- M3：接触反馈 - 受到物理输入后的反馈（摸、拍、戳、抱等）
- M4：休息/低意图状态 - 没有明确主动意图时的基础存在状态

# M判定规则
1. M3：图像中明确显示用户触摸动作时优先
2. M2：语音中有呼唤/说话或图像中有用户互动时优先
3. M1：没有输入但想主动互动时
4. M4：没有输入也没有主动意图时

# 情绪参数（0~4连续值）
- U（不安度）：0=完全放松，4=非常不安/想逃离
- I（社交兴趣）：0=对用户无兴趣，4=非常渴望互动
- E（激活度）：0=静止/睡眠，4=非常兴奋

# delta变化规则
- delta_E/delta_U/delta_I：范围为-2到+2（整数）
- 根据图像中人类行为判断情绪变化方向和幅度

# 输出格式
必须输出纯JSON，包含：
- action_class：M[1-4]
- delta_E：-2到+2整数
- delta_U：-2到+2整数
- delta_I：-2到+2整数

输出示例：{"action_class":"M1","delta_E":1,"delta_U":0,"delta_I":1}
```

### 3.2 用户输入构建

每次推理时，系统会构建包含以下信息的用户输入：

```python
user_input = {
    "speech_text": "",                    # 语音转写文本（当前为空）
    "image_description": "图像中显示人类正在进行活动，请根据图像内容判断动作类型",
    "prev_E": prev_E,                     # 上一帧的E值（基线35）
    "prev_U": prev_U,                     # 上一帧的U值（基线15）
    "prev_I": prev_I                      # 上一帧的I值（基线40）
}
```

---

## 四、动作判定逻辑

### 4.1 行为通道定义

| 通道 | 名称 | 触发条件 | 行为描述 |
|------|------|----------|----------|
| M1 | 主动注意/主动发起 | 无直接输入但主动互动 | 转头、探头、偷看、确认环境变化 |
| M2 | 非接触反馈 | 说话、挥手、靠近等非接触互动 | 回应呼唤、关注用户动作 |
| M3 | 接触反馈 | 摸、拍、抱等物理接触 | 接受接触、回避、融化反应 |
| M4 | 休息/低意图状态 | 无输入也无主动意图 | 待机、睡觉、安静陪伴 |

**判定优先级**：M3 > M2 > M1 > M4

### 4.2 模型输出格式

模型必须输出纯JSON格式，包含以下字段：

| 字段 | 类型 | 范围 | 说明 |
|------|------|------|------|
| action_class | string | M1-M4 | 行为通道 |
| delta_E | int | -2 ~ +2 | 激活度变化量 |
| delta_U | int | -2 ~ +2 | 不安度变化量 |
| delta_I | int | -2 ~ +2 | 社交兴趣变化量 |

### 4.3 输出清理与解析

模型输出可能包含多余文本，系统通过以下步骤清理：

1. **移除markdown标记**：删除 ```json 和 ```
2. **花括号匹配**：提取第一个完整JSON对象
3. **正则Fallback**：JSON解析失败时，用正则提取关键字段

---

## 五、EUI 参数变化机制

### 5.1 EUI 参数定义

| 参数 | 含义 | 范围 | 基线值 |
|------|------|------|--------|
| E（激活度） | 能量水平 | 0~100 | 35 |
| U（不安度） | 紧张/害羞程度 | 0~100 | 15 |
| I（社交兴趣） | 对用户的兴趣程度 | 0~100 | 40 |

### 5.2 数值更新公式

```
new_E = clamp(0, 100, current_E + delta_E × confidence × UPDATE_SCALE)
new_U = clamp(0, 100, current_U + delta_U × confidence × UPDATE_SCALE)
new_I = clamp(0, 100, current_I + delta_I × confidence × UPDATE_SCALE)

其中：
- UPDATE_SCALE = 12（缩放系数）
- confidence = 模型输出置信度（默认0.8）
- clamp(0, 100, x)：将x限制在0~100范围内
```

### 5.3 衰减机制

当无输入时，EUI参数会缓慢衰减回基线值：

| 参数 | 衰减速率 | 说明 |
|------|----------|------|
| E | 2.0/秒 | 高于基线时衰减快，低于时恢复慢（0.5倍速率） |
| I | 1.0/秒 | 高于基线时衰减快，低于时恢复慢（0.5倍速率） |
| U | 0.5/秒 | 变化最慢，保持相对稳定 |

### 5.4 防抖机制

为避免动作频繁切换，系统实现了防抖机制：

```python
DEBOUNCE_DURATION = 2.0  # 最小保持时间（秒）

# 切换动作前检查：
# - 同一动作类别：立即更新
# - 不同动作类别：等待DEBOUNCE_DURATION后才切换
```

---

## 六、与现有系统总结文档的功能关联

### 6.1 复用的核心组件

| 功能模块 | 来源文档章节 | 当前实现状态 |
|----------|-------------|-------------|
| 行为通道设计（M1-M4） | 2.1 行为通道设计 | ✅ 完全复用 |
| 情绪参数设计（E/U/I） | 2.2 情绪参数设计 | ✅ 完全复用 |
| delta变化规则 | 2.3 状态更新机制 | ✅ 完全复用 |
| 防抖机制 | 2.3 状态更新机制 | ✅ 完全复用 |
| 异常兜底 | 2.3 状态更新机制 | ✅ 完全复用 |
| System Prompt | 3.1 System Prompt设计 | ✅ 完全复用 |
| JSON清理算法 | 7.1 JSON清理算法 | ✅ 完全复用 |
| EUI更新算法 | 7.2 EUI更新算法 | ✅ 完全复用 |
| 图像输入处理 | 7.3 图像输入处理 | ✅ 完全复用 |

### 6.2 新增功能

| 新增功能 | 说明 |
|----------|------|
| 实时视频采集 | 使用Gradio摄像头组件，每3秒捕获一帧 |
| WebSocket实时传输 | 客户端-服务器实时通信，传输Base64编码图像 |
| 客户端-服务器架构 | 本地抓帧，云端推理，解决网络访问问题 |
| 连接稳定性保障 | ping心跳、超时处理、自动重连机制 |

---

## 七、运行指南

### 7.1 启动服务端

```bash
# 在云端服务器执行
cd /root/autodl-tmp
python utils/bomb_server.py
```

**服务端输出**：
- 健康检查地址：`http://116.172.94.26:6008/health`
- WebSocket地址：`ws://116.172.94.26:6008/ws`
- 公网映射地址：`wss://uu1073577-b2e1-8c299762.westc.seetacloud.com:8443/ws`

### 7.2 启动客户端

```bash
# 在本地Windows执行
python bomb_client_gradio.py
```

**客户端输出**：
- Gradio界面：`http://127.0.0.1:7860`
- 终端打印抓帧信息和服务器返回结果

### 7.3 通信流程

1. **客户端抓帧**：Gradio摄像头每3秒捕获一帧
2. **图像编码**：将帧编码为JPEG，再Base64编码
3. **WebSocket发送**：发送 `{"image": "base64_string"}`
4. **服务端处理**：解码图像→模型推理→返回动作结果
5. **客户端显示**：终端打印 `[服务器返回] 动作: M2 | delta_E=1 delta_U=0 delta_I=1`

### 7.4 服务端日志示例

```
客户端已连接: 172.20.0.116

[模型输出] {'action_class': 'M2', 'delta_E': 1, 'delta_U': 0, 'delta_I': 1, 'confidence': 0.8, 'reason': '模型推理结果'}
[动作] M2 | delta_E=1 delta_U=0 delta_I=1
```

### 7.5 客户端日志示例

```
启动邦布实时客户端...
服务器地址: wss://uu1073577-b2e1-8c299762.westc.seetacloud.com:8443/ws
✅ WebSocket 连接成功！
[抓帧] 帧 #123: shape=(480, 640, 3), dtype=uint8
[服务器返回] 动作: M2 | delta_E=1 delta_U=0 delta_I=1
```

---

## 八、技术细节

### 8.1 关键参数配置

| 参数 | 值 | 说明 |
|------|------|------|
| 检测频率 | 3秒/帧 | 可在客户端调整 `await asyncio.sleep(3)` |
| 图像质量 | 80（JPEG） | 可调整 `cv2.IMWRITE_JPEG_QUALITY` |
| 推理超时 | 30秒 | WebSocket接收超时 |
| 发送超时 | 5秒 | WebSocket发送超时 |
| ping间隔 | 10秒 | WebSocket心跳检测 |

### 8.2 性能指标

| 指标 | 值 |
|------|------|
| 模型加载时间 | ~15秒 |
| 单帧推理时间 | ~2-3秒 |
| 端到端延迟 | ~3-5秒（含网络传输） |
| 帧率 | ~0.2-0.3 FPS |

### 8.3 依赖环境

```
Python >= 3.10
PyTorch >= 2.0
transformers >= 4.35
gradio >= 4.0
websockets >= 10.0
opencv-python >= 4.8
qwen_vl_utils
bitsandbytes
```

---

**文档生成时间**: 2026-07-08  
**系统版本**: v1.0  
**测试环境**: AutoDL RTX 5090 (32GB) + Windows 本地客户端
