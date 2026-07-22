# 连续表情原语

从 8 条 Lottie 源时间线拆出 25 个连续矢量动画原语。

这些文件不是关键帧图片：每个 `.json` 都是可独立播放的 Lottie 动画，
完整保留源文件的矢量路径、所有时间关键点、Bezier 缓动、空间切线和
子帧插值，因此瞳孔尺寸、位置、眨眼压缩和回弹中的细微变化不会丢失。
拆分只平移时间坐标并设置播放区间，不删减曲线采样点。

帧范围使用 `[start, end)`，即包含起点、不包含终点；实际时长为
`(end - start) / fps`。完整来源、校验哈希和分类播放程序见 `index.json`。

| ID | 表情原语 | 类别 | 源帧 | FPS | 时长 | 播放 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `normal_pupil_micro_loop` | 常态瞳孔微动循环 | `normal` | 0.0–100.0 | 25 | 4.000s | `loop` |
| `normal_blink_once` | 常态完整眨眼 | `normal` | 0.0–100.0 | 100 | 1.000s | `once` |
| `normal_to_serious` | 常态转认真 | `serious` | 0.0–25.0 | 25 | 1.000s | `once` |
| `serious_focus_pulse_loop` | 认真注视轻脉冲循环 | `serious` | 25.0–65.0 | 25 | 1.600s | `loop` |
| `serious_to_normal` | 认真回到常态 | `serious` | 65.0–100.0 | 25 | 1.400s | `once` |
| `normal_to_sad` | 常态转委屈 | `sad` | 0.0–25.0 | 25 | 1.000s | `once` |
| `sad_double_blink_loop` | 委屈双眨眼循环 | `sad` | 25.0–55.0 | 25 | 1.200s | `loop` |
| `sad_close_eyes` | 委屈闭眼 | `sad` | 55.0–63.0 | 25 | 0.320s | `once` |
| `sad_recover_normal` | 委屈闭眼后恢复 | `sad` | 63.0–100.0 | 25 | 1.480s | `once` |
| `drowsy_blink_descent` | 犯困多段下沉 | `sleepy` | 0.0–78.0 | 25 | 3.120s | `once` |
| `sleep_breathing_loop` | 睡眠呼吸循环 | `sleepy` | 78.0–175.0 | 25 | 3.880s | `loop` |
| `sleep_closed_hold` | 睡眠闭眼保持 | `sleepy` | 175.0–183.0 | 25 | 0.320s | `once` |
| `sleep_wake_to_normal` | 睡眠醒来 | `sleepy` | 183.0–200.0 | 25 | 0.680s | `once` |
| `normal_to_happy` | 常态转开心 | `happy` | 0.0–25.0 | 25 | 1.000s | `once` |
| `happy_bounce_loop` | 开心弹跳循环 | `happy` | 25.0–93.0 | 25 | 2.720s | `loop` |
| `happy_wink` | 开心单眼眨动 | `happy` | 93.0–115.0 | 25 | 0.880s | `once` |
| `happy_to_normal` | 开心回到常态 | `happy` | 115.0–125.0 | 25 | 0.400s | `once` |
| `normal_to_excited` | 常态转激动 | `excited` | 0.0–35.0 | 25 | 1.400s | `once` |
| `excited_squash_stretch_loop` | 激动挤压拉伸循环 | `excited` | 35.0–83.0 | 25 | 1.920s | `loop` |
| `excited_release` | 激动释放回弹 | `excited` | 83.0–94.0 | 25 | 0.440s | `once` |
| `excited_happy_flicker` | 激动开心闪动 | `excited` | 94.0–116.0 | 25 | 0.880s | `once` |
| `excited_settle_normal` | 激动回到常态 | `excited` | 116.0–125.0 | 25 | 0.360s | `once` |
| `normal_to_dizzy` | 常态转眩晕 | `dizzy` | 0.0–25.0 | 25 | 1.000s | `once` |
| `dizzy_cross_hold_loop` | 眩晕叉形保持循环 | `dizzy` | 25.0–64.0 | 25 | 1.560s | `loop` |
| `dizzy_to_normal` | 眩晕回到常态 | `dizzy` | 64.0–100.0 | 25 | 1.440s | `once` |
