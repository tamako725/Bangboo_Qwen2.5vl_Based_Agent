# 语音 VAD / ASR 事件化交接

## 结论

本次客户端修改不改动 WebSocket 字段名或类型，旧服务端可继续工作。

- `speech_detected: bool`：VAD 确认用户开始说话后为 `true`，在整句结束前按客户端交互频率（默认 0.8 秒）发送。
- `speech_text: string`：只在句末静音达到阈值、完成整句 ASR 后，附加到最近一次交互中。
- `speech_emotion` / `keyword` / `intent`：行为不变，与 `speech_text` 同次发送。

## 客户端时序

```text
未说话
  -> 连续起音确认 + RMS 能量门槛
  -> speech_detected=true
  -> 说话中（暂停小于句末阈值时不分句）
  -> 默认 1.3 秒句末静音
  -> speech_detected=false
  -> 对整句音频执行一次 ASR
  -> 下一次交互携带 speech_text
```

纯语气词（如“嗯。”、“啊。”）不会生成 `speech_text` 事件。

## 可调客户端参数

| 环境变量 | 默认值 | 作用 |
|---|---:|---|
| `BOMB_VAD_MIN_RMS` | `1200` | 起音最低 RMS；远处声音仍会触发时可逐步调高 |
| `BOMB_VAD_END_SILENCE_MS` | `1300` | 连续静音多久才认为整句结束 |
| `BOMB_VAD_MIN_VOICED_MS` | `500` | 一次语句至少包含的有声时长 |
| `BOMB_SEND_INTERVAL_SECONDS` | `0.8` | 客户端与服务端的周期交互间隔 |

PowerShell 调参示例：

```powershell
$env:BOMB_VAD_MIN_RMS = "1600"
$env:BOMB_VAD_END_SILENCE_MS = "1500"
python .\bomb_client.py
```

## 服务端可选适配

当前 `server/bomb_server.py` 仅读取 `speech_text`，会忽略未识别的额外 JSON 字段，因此不会因本次客户端发布而报错。

若服务端大模型需要在用户尚未说完时感知“正在说话”，再做以下可选适配：

1. 在 `bomb_server.py` 中使用 `speech_detected = bool(data.get("speech_detected", False))` 读取字段。
2. 将该值作为可选参数传入 `run_bomb_pipeline()` 及 `build_user_message()`。
3. 在模型用户输入 JSON 中加入 `speech_detected`。
4. 服务端缺省值必须保持 `False`，以兼容旧客户端。

这是可选的服务端语义增强，不是本次客户端运行的前置条件。
