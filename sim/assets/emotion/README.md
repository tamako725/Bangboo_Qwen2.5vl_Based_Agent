# 邦布动作表情库

目录结构与 `../motion/` 一致：每个已归档的动作使用“动作码 + 中文语义”目录，目录内存放该动作实际播放的 PNG 帧与 `manifest.json`。

`../emotion_frames/` 是不可变的源帧元数据：它按视觉类别（normal、sleepy 等）保存完整原始帧序列。动作目录中的 PNG 是从源帧库显式复制的归档副本；`manifest.json` 记录来源、帧区间、帧率与严格播放顺序。不要在动作目录中静默修改 PNG；应先更新源帧，再重新归档并运行：

```bash
python sim/verify_emotion_library.py
```

当前已归档：

- `M1-U0-I1-E0 温和找人`：BVH 帧绑定的 `dizzy/frame_00–03` 睁眼圆环变化序列、`sleepy/frame_07–14` 闭眼条形序列、再睁眼；
- `M4-U0-I0-E0 睡觉`：`sleepy/frame_07–14` 循环；
- `M4-U0-I1-E0 半梦半醒`：`sleepy/frame_00–15` 循环。

## 交付文档映射

`index.json` 是网页运行时的唯一权威映射。它依据《坐姿布动画交付文档》定义连续源帧、
显示帧率、默认回退和每个动作的 **BVH 局部帧** 分镜；查看器由服务端读取它并直接显示
`../emotion_frames/` 的原始 PNG。`FaceTimeline.js` 不再保存动作表或参数化图元。

`index.json` 同时索引所有 26 个交付动作。每个动作目录均有
`expression_mapping.json`（BVH phase、局部帧区间、原帧连续序列）及
`source_frames/`（实际复制的 PNG）。需要从权威映射重新生成或补齐归档时执行：

```bash
cd sim/robot_viewer && npm run sync:expression-archives
```

每个视觉单元只引用 `emotion_frames` 内的连续帧段：

- `open_ring`：`normal/frame_00–15`；温和找人专用 `open_ring_search`：`dizzy/frame_00–03`；
- `upper_arc`：`happy/frame_03–12`，`lower_arc`：`serious/frame_04–10`；
- `chevron`：`excited/frame_03–11`；
- `fall_asleep`：`sleepy/frame_00–06`，`half_closed`：`sleepy/frame_01–06`，`sleep_bar`：`sleepy/frame_07–14`。

交付文档列出的 26 个动作码均已登记。`M4U0I0E1`、`M4U0I1E1`、`M4U1I0E1`、`M4U1I1E1`
没有给出“对应屏幕表情”的截图或帧区间，因此仅使用 normal 连续序列作非 BVH 的静态回退，
没有人为补造帧绑定。执行 `npm run verify:face` 会验证连续源帧、文档动作覆盖和局部 BVH 帧映射。
