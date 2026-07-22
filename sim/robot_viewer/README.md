# 邦布网页运动查看器

这是邦布专用的 Three.js 前端，不再支持通用机器人文件加载、USD、MJCF、MuJoCo、编辑器或模型结构图。

它由 `../robot_viewer_server.py` 提供页面和 API；不要单独用 Vite 开发服务器运行，因为动作与模型资源由该服务提供。

```bash
npx --yes pnpm@9.15.9 install
npx --yes pnpm@9.15.9 build
cd ../..
python sim/robot_viewer_server.py
```

浏览器端仅依赖 `three` 与 `urdf-loader`。

表情直接加载原始 `emotion_frames` PNG；没有参数化图元、镜像规则或代码内动作映射。唯一权威来源是 `../assets/emotion/index.json`：它定义连续帧序列、2 FPS 显示策略、默认回退以及各动作的局部 BVH 帧区间。服务端会把该文件随 `/api/config` 下发给浏览器。

修改映射后运行：

```bash
npm run sync:expression-archives
npm run verify:face
npm run build
```

`sync:expression-archives` 只把权威映射复制为各动作目录的审阅副本；运行时始终读取 `index.json`。
