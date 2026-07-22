# 邦布运动查看器

本目录提供不依赖 Isaac Sim 的邦布头部运动回放。

```
bombu_live_demo.py / replay_decision_driver.py / interactive_driver.py
                              │
                              ▼
                 bombu_decision_state.json
                              │
                              ▼
                robot_viewer_server.py
                 动作库 → 浏览器 URDF 查看器
```

## 启动

首次安装和构建前端：

```bash
cd sim/robot_viewer
npx --yes pnpm@9.15.9 install
npx --yes pnpm@9.15.9 build
cd ../..
```

启动查看器：

```bash
python sim/robot_viewer_server.py
```

服务启动后会自动打开默认浏览器；如需只启动服务，追加 `--no-browser`。页面会自动加载邦布的 URDF、7 个关节、原始 PNG 表情屏和动作控制面板。

## 接入本地 Qwen3-VL

查看器内置大模型推理桥。它把文字或可选场景图发送到本仓库的 Qwen WebSocket
服务，再把返回的 `M1`–`M4` 与 `delta_E/U/I` 转成完整仿真动作码并原子写入
决策文件。手动动作覆盖会在推理成功后自动解除。

推荐从仓库根目录一键启动模型、推理网页、仿真页面和统一工作台：

```bash
./scripts/run_local_stack.sh
```

脚本会自动等待全部服务加载完成并打开统一页面 `http://127.0.0.1:8766`。左侧嵌入
推理网页，右侧嵌入 Three.js 仿真；推理客户端生成的融合动作会写入同一决策文件，
因此能同步驱动右侧机器人。各服务使用独立进程组；按 `Ctrl+C` 会关闭该脚本启动的
全部服务及其子进程，并等待 vLLM 的 CUDA PID 消失、报告显存释放量。独立守护进程
也会在启动脚本异常退出时完成清理。启动前已经运行的服务不会被关闭，其占用的显存
也会保留。浏览器窗口不在清理范围内；服务器环境没有桌面时可追加 `--no-browser`。

也可以分别启动各页面：

```bash
./scripts/run_local_server.sh
./scripts/run_local_client.sh
./scripts/run_local_sim.sh
./scripts/run_local_dashboard.sh
```

打开 `http://127.0.0.1:8765`，在右侧“Qwen3-VL 大模型驱动”区域输入文字，
也可以上传场景图。若图片中确有真实用户，应勾选“场景图中包含真实用户”，
以便服务端采用正确的视觉事实。

也可直接调用仿真接口：

```bash
curl -X POST http://127.0.0.1:8765/api/inference \
  -H 'Content-Type: application/json' \
  -d '{"speech_text":"你好邦布","intent":"greeting"}'
```

默认模型地址为 `ws://127.0.0.1:6008/ws`，可通过 `BOMBU_QWEN_URL` 修改。
`scripts/run_local_sim.sh` 默认使用 `sim/bombu_decision_state.json`，也可通过
`BOMBU_DECISION_STATE_PATH` 指向其他决策文件。EUI 事件缩放与迟滞阈值分别可用
`BOMBU_SIM_EUI_EVENT_SCALE`、`BOMBU_SIM_EUI_UP_THRESHOLD` 和
`BOMBU_SIM_EUI_DOWN_THRESHOLD` 调整。

## 表情映射与 PNG 显示

`assets/emotion/index.json` 是唯一权威来源：它定义连续原帧序列、动作的 `entry/loop/exit/single` 局部 BVH 区间、2 FPS 屏幕节奏和无分镜动作的回退序列。服务端将该文件通过 `/api/config` 下发；[FaceTimeline.js](robot_viewer/src/motion/FaceTimeline.js) 只负责解析映射，屏幕直接绘制 `assets/emotion_frames/` 的原始 PNG，不再存在参数化图元、左右镜像或动作码语义推断。

修改 `assets/emotion/index.json` 后，在 `sim/robot_viewer` 中运行：

```bash
npm run sync:expression-archives
npm run verify:face
npm run build
```

前一条命令将权威映射物化为各动作目录的 `expression_mapping.json` 与 `source_frames/`，便于审阅；它们是归档副本，不是运行时的第二份配置。

## 动作来源

默认读取仓库根目录的 `bombu_decision_state.json`。可在另一终端运行任意写端：

```bash
python sim/replay_decision_driver.py --loop
python sim/interactive_driver.py
python bombu_live_demo.py
```

也可固定查看一个动作：

```bash
python sim/robot_viewer_server.py --fixed-code M2U1I1E1
```

## 主要文件

| 文件 | 职责 |
| --- | --- |
| `bvh_motion.py` | BVH 动画到 7 关节目标的坐标转换 |
| `action_motion_library.py` | 动作码、相位和贝塞尔切换状态机 |
| `action_primitives.json` | 头部与耳朵两套完全独立的三位数字原语编号 |
| `renumber_primitives.py` | 从语义备份重建四条轨道的三位数字编号清单 |
| `joint_primitive_parameterization.json` | 头、耳、底盘编号原语的参数范围和关节作用域 |
| `build_joint_motion_primitives.py` | 将编号 BVH 转成可参数化的机器人关节轨迹 |
| `parameterized_joint_primitives.py` | 速度、幅度、目标角、循环和混合采样器 |
| `verify_joint_motion_primitives.py` | 校验所有头耳轨迹、参数效果和 URDF 限位 |
| `interaction_primitive_composition.json` | 三轨原语的兴奋度包络配置 |
| `interaction_primitive_composer.py` | 组合 base/head/ears 时间轨道 |
| `verify_interaction_primitive_composer.py` | 校验三轨并发与兴奋度限制 |
| `base_motion_primitives.json` | 20 个三位数字编号的舵轮底盘原语 |
| `base_motion_primitives.py` | 以机体坐标输出 `vx / vy / wz` 和 SE(2) 位姿增量 |
| `verify_base_motion_primitives.py` | 校验连续帧覆盖、起止静止以及速度/加速度上限 |
| `generate_full_action_library.py` | 按全局数字索引计数或分片生成四轨穷举动作 |
| `verify_full_action_generator.py` | 校验穷举数量、自然时长、轨内串行及单轨 5–6 秒约束 |
| `expression_primitives.json` | 8 条 Lottie 源时间线的 25 个连续表情原语定义 |
| `split_expression_primitives.py` | 无损平移 Lottie 时间轴并生成可独立播放的连续片段 |
| `verify_expression_primitives.py` | 校验源区间覆盖、曲线数据、缓动与文件哈希未丢失 |
| `decision_command_io.py` | 决策 JSON 读写桥 |
| `robot_viewer_server.py` | 本地 HTTP 服务和动作切换 API |
| `robot_viewer/` | 专用 Three.js + URDF 前端 |
| `robot_viewer/src/motion/FaceTimeline.js` | 表情基础图元、原子帧与动作码时间线 |
| `assets/motion/` | 运行时 BVH 动作资产 |
| `assets/joint_motion_primitives/` | 14 个头部、5 个耳朵可参数化关节轨迹 |
| `assets/small_head_ear/` | 浏览器使用的 URDF 与 STL 网格 |
| `assets/emotion_frames/` | PNG 源帧元数据（当前不参与运行时渲染） |
| `assets/emotion/` | 按动作码归档的表情帧副本与清单 |
| `backups/primitives_semantic_20260720_before_numeric_ids/` | 编号前原语、语义反查 JSON/CSV 与原始生成资产 |

## 头部与耳朵原语

头部和耳朵现在是两条完全独立的轨道。`action_primitives.json` 的
`tracks.head.primitive_ids` 含 `001`–`014`，
`tracks.ears.primitive_ids` 含 `001`–`005`。编号作用域是单条轨道，
所以调用时必须同时指定轨道和编号。

当前运行时资产按 `head/` 与 `ears/` 保存，头部轨迹只控制三个头部关节，
耳朵轨迹只控制四个耳朵关节。旧的按 19 个语义动作保存的切片不再属于
当前运行时；原始切片仅留在语义备份中，供编号语义反查和重新构建使用。

四条轨道的数字编号与原语语义一一对应，反查表保存在
`backups/primitives_semantic_20260720_before_numeric_ids/numeric_id_mapping.json`
和同目录的 CSV 文件中。当前原语清单及生成资产不再保存展示名称或描述。

```bash
python sim/renumber_primitives.py
python sim/build_joint_motion_primitives.py --replace
python sim/verify_joint_motion_primitives.py
```

参数化在 Blender→机器人坐标矩阵转换之后执行。`speed_scale` 控制时间重采样，
`amplitude_scale` 保留原轨迹形状并缩放幅度，`amplitude_degrees` 控制振荡最大
偏移，`target_angle_degrees` 控制单轴原语的最终目标角；多关节原语使用
`target_angles_degrees` 或 `amplitudes_degrees`。所有输出都会裁剪到 URDF 限位。

## 空间移动原语

舵轮底盘作为第三条独立轨道，不与头部或耳朵 BVH 混合。坐标约定为
`+X` 向前、`+Y` 向左、`+yaw` 逆时针左转；执行器接收机体坐标系下的
`vx / vy / wz`。当前包含静止/停止、前后左右与四个斜向平移、原地转向、
弧线、绕目标、接近/远离、横向摆动和朝向扫描共 20 个原语。旧 19 个
语义动作的底盘映射和播放接口已删除；空间轨道只通过数字原语编号组合。

```bash
python sim/verify_base_motion_primitives.py
```

## 四轨全动作生成

全动作由 `base / head / ears / expression` 四条轨道组成。同一轨道内原语
无缝串行，不同轨道并行，同一数字原语允许重复。每个片段直接采用对应资产
记录的自然时长，不再统一成 2 秒或 3 秒，也不进行拉伸、裁剪或补齐。

每条轨道分别只保留自然时长总和位于闭区间 `[5, 6]` 秒的序列，四条轨道
之间允许不同总长。动作容器的 `duration_seconds` 等于四轨总长的最大值，
每条轨道的实际自然总长另存于 `track_duration_seconds`。

对轨道 `T`，令原语自然时长为 `d_i`，从当前累计时间 `t` 出发的有效后缀数
满足 `C_T(t)=1[5≤t≤6]+Σ_i C_T(t+d_i)`，且 `t+d_i≤6`。当前精确数量为：

| 轨道 | 原语数 | 5–6 秒自然序列数 |
| --- | ---: | ---: |
| base | 20 | 1,129,619 |
| head | 14 | 216,713 |
| ears | 5 | 22 |
| expression | 25 | 1,574,154,587,268 |
| 四轨笛卡尔积 | — | **8,477,875,076,441,308,834,515,912** |

全集无法实际一次性落盘，因此生成器用固定宽度纯数字动作 ID 支持任意全局
索引的直接解码和连续分片输出。脚本没有默认生成数量，导出时必须显式提供
`--count` 和 `--output`：

```bash
python sim/generate_full_action_library.py --count-only
python sim/generate_full_action_library.py \
  --start-index 1000000 --count 1000 \
  --output sim/generated_actions/actions_1000000_1001000.json
python sim/verify_full_action_generator.py
```

## 兴奋度与时间组合

`InteractionPrimitiveComposer` 位于原语播放器之上，输入归一化兴奋度 `0..1`
和 `base / head / ears` 三条独立时间轨道。兴奋度限制 `speed_scale`、表达性
`amplitude_scale` 和振荡角幅度；同一轨道的时间段不可重叠，不同轨道可以
并发。活动中的头耳循环原语可随兴奋度变化连续调速、调幅。

人物追踪功能已经移除：组合器不保存交互对象坐标，不计算注视角，也不会
在动作播放过程中覆盖头部目标。调用方仍可显式传入固定的
`target_angle_degrees`、`target_angles_degrees`、`target_distance_m` 或
`target_displacement_m`，这些确定参数不会被兴奋度改写。

Python 仿真适配器可按帧调用 `update()`，消费返回的 `start / update / stop`
命令。

```bash
python sim/verify_interaction_primitive_composer.py
```

## 连续表情原语

新增表情使用 Lottie 矢量时间线拆分，不再从动画中挑选少量 PNG 关键帧。
生成器仅改变片段的播放区间并将时间原点移到零；源动画的所有时间关键点、
Bezier 缓动、空间切线、图层和子帧插值数据都会完整保留。因此常态待机中
眼睛大小、瞳孔位置、眨眼压缩与回弹等细微变化仍是连续动画。

当前从 8 条源时间线生成 25 个原语，位于
`assets/expression_primitives/`，包括常态瞳孔微动、100 FPS 完整眨眼、
认真注视、委屈双眨眼、睡眠呼吸、开心弹跳/单眼眨动、激动挤压拉伸和
眩晕切换等进入、循环、强调及退出片段。

```bash
python sim/split_expression_primitives.py --replace
python sim/verify_expression_primitives.py
```
