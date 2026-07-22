"""
线路E - 基于规则的动作决策引擎（不用LLM，纯规则版）

输入：线路B的VisionState + 线路C的AudioState（含C.5语义意图semantic_intent）
     + 线路D的TouchState/PhysicalState/SafetyState
输出：M行为通道(M1-M4，另有SAFETY_OVERRIDE/COMMAND_STOP两个不参与EUI的特殊通道)
     + E/U/I连续值与离散位 + 最终动作编码(如"M2U0I1E1") + 动作中文名

三层设计：
    1. EUIEngine：E/U/I连续数值更新(目标值平滑追赶) + 事件型信号瞬时跳变 + 离散化迟滞
    2. MResolver：M1/M2/M4判断规则(M3依赖线路D触觉数据，暂未接入，恒不触发)
    3. ActionSelector：把M+EUI位组合成最终动作编码，带切换确认延迟+最短播放时长+优先级打断

C.5语义意图(12类)接入方式(按"这个分组在decision_engine里该怎么处理"分成5组)：
    安全直达(command_stop) -> 新增COMMAND_STOP通道，优先级仅次于物理安全事件，
        跳过EUI直接打断，见events["command_stop_just_detected"]和PRIORITY常量。
        没有直接复用safety_state：两者物理来源不同(一个是硬件安全信号，一个是
        用户语音)，分开更方便各自独立调试/加日志，但打断行为(立即抢占+短暂锁定)
        是同一套机制。
    行为指令(command) -> 不解析具体内容，只当成M2的强信号，复用keyword/gesture
        那套"强信号跳过eye_contact要求"机制，见MResolver._is_M2()。
    情绪修饰(greeting/praise/question/comfort_seeking/emotional_disclosure/
        touch_affection/teasing/goodbye) -> 统一走新增的_intent_delta()查表，
        贡献EUI target，跟speech_emotion/face_emotion同一条处理路径。
        (question按"用户在尝试互动"处理，本引擎不做真正问答)
    环境线索(environmental_play) -> 跟beat_detected一样，参与M1的"环境target"
        判断，见events["environmental_play_just_detected"]。
    无信息(unknown) -> 不产生任何贡献，环境线索里的默认兜底也一样不产生贡献。

当前已知限制：
    - M3(接触反馈)恒不触发，等线路D的touch_state接入后补上
    - speech_directed_to_robot 还是C线占位实现，M2判断里用keyword+gesture+command
      意图做强信号，speech_detected+eye_contact做弱信号顶替，等C线做好这个字段后
      应该替换掉弱信号判断
    - 安全反射层(safety_state)是占位参数，等线路D接入后补上真实触发逻辑
    - _intent_delta()里的数值都是占位版本，没有实测校准过
    - M2的强/弱信号需要连续满足M2_CONFIRM_SECONDS(0.5秒)才真正触发，避免手势/关键词
      刚检测到那一帧就立刻抢断当前动作(M2优先级高于M1/M4，会被ActionSelector立即
      放行，不经过正常的切换确认延迟，所以这道确认延迟只能在MResolver这一层自己加)
    - E/U的迟滞阈值已从跟I共用的55/45调整为E:38/33、U:33/23，原因是I的target天花板
      明显高于E/U(primary_user_detected单独就能到60)，共用一套阈值会导致I比E/U
      容易触发得多；这几个数字是按"单一典型信号该不该独立触发"反推出来的起点值，
      还没有实测校准过
    - M3现在由touch_state.touch_detected(D.2手指触摸) 或 physical_state.physical_state
      为"being_carried"/"shaking"(D.3抱起/晃动) 任一触发，两者不区分优先级。
      _physical_state_delta()里being_carried/shaking对EUI的贡献数值也是占位版本，
      没有实测校准过。fall_detected不经过这里，直接接SAFETY_OVERRIDE。
"""

import time
import random
from collections import deque


# ========== 配置常量 ==========

# EUI基线（无输入时的静息值）
E_BASELINE, U_BASELINE, I_BASELINE = 36.0, 15.0, 40.0

# 持续信号追赶速度(base分量)：E/U/I分别独立，且上升/下降也分别独立，一共6个参数。
# 现在全部先给一样的初始值(跟之前统一的EUI_PURSUIT_ALPHA相同)，
# 后续根据实际测试效果，各维度、各方向都可以单独调，互不影响。
E_PURSUIT_RISE_ALPHA = 0.0075
E_PURSUIT_FALL_ALPHA = 0.0075
U_PURSUIT_RISE_ALPHA = 0.0075
U_PURSUIT_FALL_ALPHA = 0.0075
I_PURSUIT_RISE_ALPHA = 0.0075
I_PURSUIT_FALL_ALPHA = 0.0075

# 事件跳变后的回落速度(excess分量)：E/U/I分别独立，一共3个参数。
# 同样先给一样的初始值(跟之前统一的EUI_EVENT_DECAY_ALPHA相同)。
E_EVENT_DECAY_ALPHA = 0.05
U_EVENT_DECAY_ALPHA = 0.15
I_EVENT_DECAY_ALPHA = 0.05

# 离散化(0/1)的双阈值迟滞，E/U/I分别独立，一共6个参数。
# E/U已按实测调整：I的target天花板明显高于E/U(primary_user_detected单独就能到60)，
# 之前三个维度共用55/45时，I很容易越过阈值，E/U的典型单一信号却够不到，
# 导致U1/E1两个bit比I1难触发得多。现在E/U分别下调，让各自"一个典型强信号"
# 能独立越过up阈值(E:happy/surprise单独=50；U:fear/disgust单独=35、too_close单独=40)，
# 同时较弱的信号(比如teasing单独只贡献U+10)不会误触发。
E_HYSTERESIS_UP = 38.0
E_HYSTERESIS_DOWN = 36.5
U_HYSTERESIS_UP = 40.0
U_HYSTERESIS_DOWN = 35.0
I_HYSTERESIS_UP = 55.0
I_HYSTERESIS_DOWN = 45.0

# 事件型信号(只在触发的那一帧为True)对当前值的瞬时跳变幅度，跳完之后靠事件回落速度自然回落
LOUD_NOISE_U_BUMP = 30.0
KEYWORD_I_BUMP = 20.0
# 原来这里还有个GESTURE_I_BUMP，是B.8挥手/伸手(wave/reach)边沿触发时给I的一次性跳变，
# 随B.8整体移除一起删掉了——open_palm现在承担了原来wave/reach的互动信号角色，它的
# "刚出现"边沿触发跳变走下面HAND_GESTURE_DELTA这条通用路径(见open_palm条目)，不需要
# 单独的GESTURE_I_BUMP+gesture_just_detected事件机制了。

# 静态手型友好度(线路B.9，vision_state["hand_gesture"])：MediaPipe默认能识别的7类里，
# 握拳(fist)因为静态手型判断不出方向/力度、含义太模糊(可能是威胁也可能是"加油")暂不接；
# 指向(pointing_up)也暂不接。
# open_palm(张开手掌)现在额外承担了原B.8挥手/伸手(wave/reach)互动信号的角色(B.8已整体
# 移除，见_is_M2()的注释)，所以补进这张表——用它的"刚出现"边沿触发给一次跳变，
# 幅度参考原来的GESTURE_I_BUMP=15(I通道)，E/U给一个温和的正向修正(张开手掌面对镜头
# 本身是比较友善开放的姿态，跟单纯的手腕运动轨迹相比更能体现"友好"倾向，但没有像
# thumbs_up/love_you那么强烈，所以E/U幅度取得比它们小)。
# 跟_physical_state_delta()那种"持续状态慢速追赶"不同，手势是一闪而过的动作，走事件型
# 瞬时跳变更合适(见EUIEngine.update()里的用法，靠_prev_hand_gesture做上升沿检测，
# 同一个手势持续多帧只在刚出现的那一刻跳一次，不会跟着每一帧重复叠加)。
# 以下数值都是占位版本，没有实测校准过：(E增量, U增量, I增量)
HAND_GESTURE_DELTA = {
    "thumbs_up": (10, -5, 10),      # 点赞：友好
    "victory": (8, -5, 10),         # 比耶：友好
    "love_you": (15, -10, 20),      # 爱你手势(形状接近比心)：强烈友好
    "thumbs_down": (-10, 15, -10),  # 倒竖大拇指：不友好
    "open_palm": (5, -3, 15),       # 张开手掌：承担原挥手/伸手互动信号角色，I增量对齐原GESTURE_I_BUMP
}

# 辱骂是一次明确、短促的负向刺激，不走semantic_intent的target慢速追赶路径。
# 首次进入verbal_abuse时只阶跃一次；音频状态在融合层保持数秒也不会逐tick重复累加。
# U+30可让静息U=15在首帧达到45，立即越过U1上阈值40。E轻度上升表示被刺激后的
# 唤醒，I下降表示降低继续互动的意愿；三项随后分别按事件excess衰减速度回落。
VERBAL_ABUSE_E_BUMP = 5.0
VERBAL_ABUSE_U_BUMP = 30.0
VERBAL_ABUSE_I_BUMP = -15.0

# 遮挡摄像头(vision_state["gesture"]=="cover_camera")：这是一个持续状态(只要没松手就一直
# 成立)，不是一闪而过的事件，所以跟being_carried/shaking一样走target慢速追赶路径
# (见_compute_targets())，而不是事件型瞬时跳变——松手后靠U_PURSUIT_FALL_ALPHA自然回落，
# 不需要额外的衰减机制。只推U，不动E/I：遮挡本身意图模糊(可能是玩耍也可能是有意隔断)，
# 强行猜测E/I的方向容易跟实际情况相反，只反映"机器人确实看不见了"这个客观事实。
COVER_CAMERA_U_TARGET_BUMP = 30.0

# 遮挡摄像头持续够久，直接触发M3(跟touch_detected/being_carried/shaking同一优先级)，
# 复用M2_CONFIRM_SECONDS那种"持续时长确认"写法，见MResolver.resolve()。
COVER_CAMERA_M3_MIN_SECONDS = 0.5

# 短时间内多次晃动(D.3物理状态shaking反复触发)：单次shaking只走_physical_state_delta()的
# 慢速target追赶(见该函数注释)，体现"持续晃着"的氛围；但如果晃动频繁到一定比例(比如被
# 连续摇晃，不是晃一下就停)，应该让U值快速跳起来，而不是继续慢慢追。
#
# 检测方式(比例版，取代旧的"2秒内上升沿次数"版本)：维护一个SHAKING_RATIO_WINDOW_SECONDS秒
# 的滑动窗口，窗口里存的是每次decision_engine.update()被调用时"这一拍是否命中shaking"
# (用line_d_dev.ShakeDetector暴露的shake_intensity_active——陀螺仪幅值当前是否超阈值的连续
# 状态，不受触发冷却门限影响——而不是shake_trigger_count的触发次数delta或physical_state
# 标签电平值，这两者都被冷却时间拉稀成脉冲信号，真实持续摇晃时触发频率也只有几Hz，跟主循环
# 几十Hz的轮询频率不在一个量级，占比永远冲不到阈值；原因见_check_shaking_ratio()里的详细注释)。
# 窗口内"命中"的拍数 / 窗口内总拍数 = 晃动比例，超过SHAKING_RATIO_THRESHOLD就判定为
# "正在被剧烈晃动"。
#
# 触发后的U跳变不再是"加一次性的固定跳变值就完事"，而是有独立的目标追赶分量U_shake_bonus：
# 判定为剧烈晃动时，bonus快速朝SHAKING_BONUS_TARGET追(半衰期SHAKING_BONUS_RISE_HALF_LIFE_SECONDS)；
# 晃动一停止，bonus按真实时间(不是按update()调用次数)做指数衰减，半衰期
# SHAKING_BONUS_FALL_HALF_LIFE_SECONDS，保证不管主循环调用频率多高，回落到接近0都至少要
# 1分钟左右，不会出现"U从70多不到1秒就掉回20多"这种不合理的骤降。
# 以下数值都是占位版本，没有用真实晃动数据校准过，需要实测调整：
SHAKING_RATIO_WINDOW_SECONDS = 2.0     # 统计晃动比例用的滑动窗口时长(秒)
SHAKING_RATIO_THRESHOLD = 0.6          # 窗口内"命中晃动"的拍数占比超过这个值，判定为剧烈晃动
SHAKING_BONUS_TARGET = 55.0            # 剧烈晃动时U_shake_bonus追赶的目标值。按U_BASELINE=15、
                                        # 持续晃动的target_U贡献(+20，见_physical_state_delta)估算，
                                        # 触发时U大致落在15~35(base)+55(bonus)≈70~90，符合"上限到
                                        # 80左右"的预期(具体还是要接真实IMU数据实测校准)
SHAKING_BONUS_RISE_HALF_LIFE_SECONDS = 0.3   # 判定为剧烈晃动后，bonus朝目标值上升的半衰期(快)
SHAKING_BONUS_FALL_HALF_LIFE_SECONDS = 15.0  # 晃动停止后，bonus朝0衰减的半衰期(慢)。15秒半衰期意味着
                                              # 60秒(4个半衰期)后剩余约6%，符合"至少1分钟以上才回到
                                              # 原始水平"的要求

# 动作切换保护参数
ACTION_SWITCH_CONFIRM_SECONDS = 0.6   # 同/低优先级动作，duration播完之后，新状态还要再稳定这么久才确认切换
                                       # (在“动作播完”这个大门槛之上，再加一道小防抖，避免刚播完那一刻
                                       #  恰好赶上噪声帧，防止误切)
M2_CONFIRM_SECONDS = 0.5   # M2的强/弱信号(关键词/command/挥手/伸手/说话+对视)必须连续满足这么久，
                            # 才真正判定进入M2，而不是一检测到就立刻切换。
                            # 原因：M2优先级高于M1/M4，ActionSelector对"更高优先级"的切换是立即
                            # 生效、不经过任何防抖的(见ActionSelector.update()里的immediate override
                            # 分支)，如果MResolver这边不自己加一道确认延迟，M2会在信号刚出现的
                            # 那一帧瞬间抢断当前动作，显得"抢答"——尤其是挥手/伸手这种手势信号，
                            # 稍微一晃就立刻打断，体验上过于敏感。

# 每个动作的执行时长(秒)。现在全部是占位值3秒，后续动画师给出真实时长后，
# 直接改这个字典里对应的数字就行，不用动其他任何代码。
# 同优先级/更低优先级的候选动作，必须等当前动作的这个时长播完，才有资格被切换；
# 更高优先级(比如安全反射层)可以无视这个时长立即打断，见ActionSelector.update()。
ACTION_DURATIONS = {
    "M1U0I0E0": 3.0,  # 低能主动环境确认
    "M1U0I0E1": 3.0,  # 主动发现感
    "M1U0I1E0": 3.0,  # 温和找人
    "M1U0I1E1": 3.0,  # 主动邀请关注
    "M1U1I0E0": 3.0,  # 谨慎环境确认
    "M1U1I0E1": 3.0,  # 紧张确认来源
    "M1U1I1E0": 3.0,  # 害羞偷看
    "M1U1I1E1": 3.0,  # 害羞主动发起
    "M2U0I0E0": 3.0,  # 低强度接收
    "M2U0I0E1": 3.0,  # 短促确认
    "M2U0I1E0": 3.0,  # 温柔回应
    "M2U0I1E1": 3.0,  # 积极回应
    "M2U1I0E0": 3.0,  # 谨慎环境确认
    "M2U1I0E1": 3.0,  # 紧张确认来源
    "M2U1I1E0": 3.0,  # 谨慎但想回应
    "M2U1I1E1": 3.0,  # 被cue到的慌张害羞
    "M3U0I0E0": 3.0,  # 接受触碰
    "M3U0I0E1": 3.0,  # 被碰确认
    "M3U0I1E0": 3.0,  # 抚摸融化
    "M3U0I1E1": 3.0,  # 享受互动
    "M3U1I0E0": 3.0,  # 不舒服收缩
    "M3U1I0E1": 3.0,  # 短促回避
    "M3U1I1E0": 3.0,  # 害羞接受
    "M3U1I1E1": 3.0,  # 慌张被摸
    "M4U0I0E0": 3.0,  # 睡觉
    "M4U0I0E1": 3.0,  # 待机
    "M4U0I1E0": 3.0,  # 半梦半醒
    "M4U0I1E1": 3.0,  # 安静陪伴
    "M4U1I0E0": 3.0,  # 厌倦休息
    "M4U1I0E1": 3.0,  # 不安待机
    "M4U1I1E0": 3.0,  # 装睡偷看
    "M4U1I1E1": 3.0,  # 犹豫陪伴
}
SAFETY_OVERRIDE_DURATION = 0.5   # 安全反射层不是"动画"，给个很短的最短锁定时间，
                                  # 只为避免安全信号本身闪烁导致跳变，不应该卡在这里太久
COMMAND_STOP_OVERRIDE_DURATION = 0.5   # 语音"停止"指令的最短锁定时间，跟SAFETY_OVERRIDE
                                  # 初始值一样，但独立配置，方便后续分别调优——物理安全
                                  # 事件和用户主动喊停，锁定时间不一定该一样长
DEFAULT_ACTION_DURATION = 3.0    # 兜底默认值，理论上不会用到(32个动作都在表里)

# 优先级(数字越小优先级越高)，高优先级可以立即打断低优先级正在播的动作
PRIORITY = {
    "SAFETY_OVERRIDE": 0,
    "COMMAND_STOP": 1,   # 用户语音明确要求停止，优先级仅次于物理安全事件，
                          # 高于M3(触觉)/M2/M1/M4
    "M3": 2,
    "M2": 3,
    "M1": 4,
    "M4": 5,
}

# ---------- M4空闲随机切换(展示功能) ----------
# 只要进入M4，就立刻用给定权重在8个M4子状态之间随机切换，不再要求先卡在睡觉状态
# 一段时间才触发(旧版本的行为)。这样"半梦半醒/厌倦休息/装睡偷看"这些子状态也能
# 穿插出现，不用等EUI位精确算出对应的U/I/E组合，同时把"长期卡在睡觉不动"的老问题
# 也顺带解决了(睡觉权重被压得很低，且进入M4的头几分钟内完全不会被选中，见
# M4_SLEEP_SUPPRESS_SECONDS)。每次选中一个动作后，用随机数决定"这个动作要完整
# 循环几次才重新掷骰子"，不是固定等多少秒——这样即使以后动画师给的真实时长跟
# 现在的3秒占位值不一样，等待时间会自动跟着按比例变化，不用手动重新计算。
# 一旦被M1/M2/M3/安全事件打断离开M4，这个机制的状态会重置，下次重新进入M4会
# 重新开始计算"进入M4多久了"，睡觉限流窗口也重新开始。
M4_IDLE_CYCLE_MIN_LOOPS = 15   # 重新掷骰子前，当前动作至少要完整循环这么多次(随机范围下限)
M4_IDLE_CYCLE_MAX_LOOPS = 25   # 随机范围上限
                                # (按3秒占位时长算，15-25次约等于45-75秒，落在"分钟级"区间；
                                #  等真实时长替换占位值后，实际等待秒数会自动按比例调整)
#
# 实测反馈(务必看)：原来只在"睡觉/待机/安静陪伴"3个状态里随机，且只有当natural_code
# (EUI原始算出来的状态)本身就是睡觉时才会触发这套随机切换——现在改成只要M=M4就立刻
# 用这张权重表随机选(不再要求先卡在睡觉状态)，8个M4子状态全部纳入候选池，睡觉权重压得
# 很低(封顶5%，配合M4IdleCycler里的M4_SLEEP_SUPPRESS_SECONDS，进入M4的头3分钟内
# 直接完全不选睡觉)，待机权重大幅提高，其余状态平均分掉剩下的权重、穿插出现。
# 8个权重加起来正好是1.0，改动这张表时要保证总和还是1.0(或者不用管，
# _weighted_random_choice用的是random.choices，权重不需要自己先归一化，
# 但保持总和为1能让每个数字直接读成"大概百分之多少"，方便调参时对着数字有直觉)。
M4_IDLE_CYCLE_WEIGHTS = {
    "M4U0I0E0": 0.05,  # 睡觉(压到封顶5%，且进入M4头3分钟内额外完全排除，见M4_SLEEP_SUPPRESS_SECONDS)
    "M4U0I0E1": 0.55,  # 待机(大幅提升，作为M4期间最主要的默认状态)
    "M4U0I1E0": 0.08,  # 半梦半醒
    "M4U0I1E1": 0.12,  # 安静陪伴
    "M4U1I0E0": 0.06,  # 厌倦休息
    "M4U1I0E1": 0.06,  # 不安待机
    "M4U1I1E0": 0.04,  # 装睡偷看
    "M4U1I1E1": 0.04,  # 犹豫陪伴
}

# 从别的M状态(M1/M2/M3)进入M4开始算，这么多秒内完全不允许随机选到睡觉，
# 不管M4_IDLE_CYCLE_WEIGHTS里给睡觉分了多少权重，这个时间窗口内都会被强制排除。
# 用户需求原话是"3分钟"，这里按180秒实现。
M4_SLEEP_SUPPRESS_SECONDS = 180.0

# 32种动作母型的中文名称(来自产品文档)
ACTION_NAMES = {
    "M1U0I0E0": "低能主动环境确认",
    "M1U0I0E1": "主动发现感",
    "M1U0I1E0": "温和找人",
    "M1U0I1E1": "主动邀请关注",
    "M1U1I0E0": "谨慎环境确认",
    "M1U1I0E1": "紧张确认来源",
    "M1U1I1E0": "害羞偷看",
    "M1U1I1E1": "害羞主动发起",
    "M2U0I0E0": "低强度接收",
    "M2U0I0E1": "短促确认",
    "M2U0I1E0": "温柔回应",
    "M2U0I1E1": "积极回应",
    "M2U1I0E0": "谨慎环境确认",
    "M2U1I0E1": "紧张确认来源",
    "M2U1I1E0": "谨慎但想回应",
    "M2U1I1E1": "被cue到的慌张害羞",
    "M3U0I0E0": "接受触碰",
    "M3U0I0E1": "被碰确认",
    "M3U0I1E0": "抚摸融化",
    "M3U0I1E1": "享受互动",
    "M3U1I0E0": "不舒服收缩",
    "M3U1I0E1": "短促回避",
    "M3U1I1E0": "害羞接受",
    "M3U1I1E1": "慌张被摸",
    "M4U0I0E0": "睡觉",
    "M4U0I0E1": "待机",
    "M4U0I1E0": "半梦半醒",
    "M4U0I1E1": "安静陪伴",
    "M4U1I0E0": "厌倦休息",
    "M4U1I0E1": "不安待机",
    "M4U1I1E0": "装睡偷看",
    "M4U1I1E1": "犹豫陪伴",
}


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


def _pursue(current, target, rise_alpha, fall_alpha):
    """
    朝目标值追赶：目标比当前值高，用rise_alpha(上升速度)；
    目标比当前值低，用fall_alpha(下降速度)。两个方向速度可以不一样。
    """
    alpha = rise_alpha if target >= current else fall_alpha
    return current + (target - current) * alpha


def _emotion_delta(emotion):
    """
    情绪类别到(E增量, U增量)的映射，语音情绪(线路C)和表情识别(线路B)共用同一套逻辑，
    两个信号源各自独立调用，效果是叠加的(比如语音和表情都判断出高兴，会比只有一个更强)。

    设计依据：
    - happy/surprise：明显的高激活正面情绪，只推E，不推U
    - sad：低激活负面情绪，E往下拉
    - neutral：平淡/看不出明显情绪，不产生任何贡献——这是"没有信息"，不是"低落"，
      不应该主动把E往下拉
    - angry：既是高激活(推E)，又带负面色彩(推U)——这个原本只在注释里提到过，
      之前的实现只处理了E那一半，这次一并补上U这一半
    - fear/disgust：这两个之前完全没被处理过(既不影响E也不影响U)，
      这次按"不安类情绪"补上，只推U，不推E
    - unknown/其他：不产生任何影响
    """
    if emotion in ("happy", "surprise"):
        return 15, 0
    if emotion == "sad":
        return -10, 0
    if emotion == "angry":
        return 10, 15
    if emotion in ("fear", "disgust"):
        return 0, 20
    return 0, 0


def _intent_delta(semantic_intent):
    """
    语义意图(线路C.5)到(E增量, U增量, I增量)的映射，只覆盖"情绪修饰类"的8个intent：
    greeting/praise/question/comfort_seeking/emotional_disclosure/touch_affection/
    teasing/goodbye。verbal_abuse不在此表中追赶target，而是在EUIEngine.update()
    中按意图上升沿执行一次性阶跃。

    command/command_stop不走这里(见MResolver单独处理)；verbal_abuse走事件阶跃；
    environmental_play/unknown不产生任何贡献，跟_emotion_delta()的unknown分支一样，
    没匹配到就返回全0，不编造数值。

    以下数值都是占位版本，按类别语义直觉写的，没有用真实交互数据校准过：
    - greeting：轻度社交接触，只推I小幅上升
    - praise：正向反馈，I明显上升，E也跟着上升，U略降(被认可，感觉更安全)
    - question：这个引擎不做真正问答，question唯一的价值是"有人在尝试互动"，
      按跟greeting同等的轻度社交信号处理
    - comfort_seeking：用户在寻求安慰，I应该明显上升(要更专注地响应对方)，
      E略降(表现得沉稳而不是兴奋)，U不变
    - emotional_disclosure：用户在倾诉，具体是开心还是难过这个类别本身分不出来
      (那是speech_emotion该管的事)，这里只贡献一个中等的I上升，代表"在认真听"
    - touch_affection：语言上的亲昵表达(配合触摸动作说的话，比如"抱抱我")，
      I和E都上升，U下降(放松、被信任的状态)
    - teasing：调戏/逗弄，"略警觉+想回应"：U小幅上升(警觉)，I也上升(想回应)
    - goodbye：道别，交互要结束了，I下降(收束注意力)，E略降(平静下来)
    """
    if semantic_intent == "greeting":
        return 0, 0, 10
    if semantic_intent == "praise":
        return 10, -5, 15
    if semantic_intent == "question":
        return 0, 0, 10
    if semantic_intent == "comfort_seeking":
        return -5, 0, 15
    if semantic_intent == "emotional_disclosure":
        return 0, 0, 10
    if semantic_intent == "touch_affection":
        return 10, -10, 15
    if semantic_intent == "teasing":
        return 0, 10, 10
    if semantic_intent == "goodbye":
        return -5, 0, -15
    return 0, 0, 0


def _physical_state_delta(physical_state):
    """
    D.3物理状态(线路D的IMU姿态/运动感知)到(E增量, U增量, I增量)的映射，
    只覆盖being_carried/shaking这两个值，fall_detected不走这里(直接接
    SAFETY_OVERRIDE，跳过EUI，见MResolver)，idle不产生任何贡献。

    以下数值都是占位版本，没有用真实抱起/摇晃数据校准过：
    - being_carried(正在被抱起/搬动)：脱离了平稳的地面支撑，带来一定的空间
      不确定感，U小幅上升；同时这是一次明显的身体互动，I也跟着上升；
      E小幅上升(有事情正在发生，稍微更活跃一点)
    - shaking(明显的晃动)：比being_carried更剧烈的扰动，U上升幅度更大
      (更强的物理不安感)，I也上升(更强的刺激)，E同样上升(更高唤醒)
    """
    if physical_state == "being_carried":
        return 5, 10, 10
    if physical_state == "shaking":
        return 10, 20, 15
    return 0, 0, 0


def _duration_of(code):
    """查表得到某个动作编码的执行时长(秒)，SAFETY_OVERRIDE/COMMAND_STOP单独处理"""
    if code == "SAFETY_OVERRIDE":
        return SAFETY_OVERRIDE_DURATION
    if code == "COMMAND_STOP":
        return COMMAND_STOP_OVERRIDE_DURATION
    return ACTION_DURATIONS.get(code, DEFAULT_ACTION_DURATION)


def _weighted_random_choice(weights_dict):
    codes = list(weights_dict.keys())
    weights = list(weights_dict.values())
    return random.choices(codes, weights=weights, k=1)[0]


def _weighted_random_choice_excluding(weights_dict, exclude_keys):
    """
    跟_weighted_random_choice一样按权重随机选，但先排除掉exclude_keys里的key
    (不是把权重压到0再选，是直接从候选池里拿掉，避免exclude_keys传入空集合以外的
    极端情况——比如把权重压到0在random.choices里其实也可以，但直接拿掉候选项
    语义更明确，也不用担心"权重0是不是还有极小概率被选中"这类浮点数边界问题)。
    exclude_keys为空集合时效果等同于普通的_weighted_random_choice。
    """
    filtered = {code: w for code, w in weights_dict.items() if code not in exclude_keys}
    if not filtered:
        # 兜底：理论上不会发生(调用方目前只会排除"睡觉"一个key，不可能把整张表排空)，
        # 但万一真的排空了，退回原始权重表，不能让随机选择直接报错崩掉
        filtered = weights_dict
    return _weighted_random_choice(filtered)


def _to_bit(value, prev_bit, threshold_up, threshold_down):
    """双阈值迟滞离散化，避免数值在阈值附近来回抖动导致bit跟着抖"""
    if prev_bit == 0 and value >= threshold_up:
        return 1
    if prev_bit == 1 and value <= threshold_down:
        return 0
    return prev_bit


class EUIEngine:
    """
    E/U/I 连续数值引擎。
    最终数值 = base分量 + excess分量，两者各自独立，速度可以分别调，
    且E/U/I三个维度、上升/下降两个方向，全部是独立参数(现在先给一样的初始值，后续分别调)：
    - base分量：朝目标值(target)追赶，速度由 E/U/I_PURSUIT_RISE_ALPHA(上升) 和
      E/U/I_PURSUIT_FALL_ALPHA(下降) 分别控制，管"整体氛围"变化快慢
      (比如有没有人在场、离得远近这类持续信号)。
    - excess分量：事件跳变(比如巨响)时，多出来的部分记在这里，朝0单独衰减，
      速度由 E/U/I_EVENT_DECAY_ALPHA 分别控制，管"一次性刺激的余韵持续多久"。
    一共9个独立速度参数(3维度 × 上升/下降/事件回落)，互不干扰，
    可以配出"整体氛围变化很慢但被吓一下能很快平静"这类不对称效果。
    最后离散化成0/1，用双阈值迟滞防抖。
    """

    def __init__(self):
        self.E_base = float(E_BASELINE)
        self.U_base = float(U_BASELINE)
        self.I_base = float(I_BASELINE)
        self.E_excess = 0.0
        self.U_excess = 0.0
        self.I_excess = 0.0
        # U_shake_bonus: 晃动比例超过阈值时快速追赶上去、比例回落后按真实时间慢速衰减的独立分量，
        # 见_update_shake_bonus()。跟U_excess(loud_noise等瞬时事件用的那条路径)是分开的独立状态，
        # 不共用同一个衰减速度，因为这两者对"回落该多快"的预期不一样。必须在下面_combined()
        # 调用之前初始化，因为_combined()会读取这个属性。
        self.U_shake_bonus = 0.0

        E0, U0, I0 = self._combined()
        self.E_bit = 1 if E0 >= E_HYSTERESIS_UP else 0
        self.U_bit = 1 if U0 >= U_HYSTERESIS_UP else 0
        self.I_bit = 1 if I0 >= I_HYSTERESIS_UP else 0

        # 晃动比例检测用：滑窗里存(时间戳, 这一拍是否命中晃动)，见_check_shaking_ratio()。
        self._shaking_ratio_samples = deque()  # 每项是(timestamp, hit: bool)
        self._last_update_now = None  # 用于算dt，让衰减速度跟真实经过的时间挂钩、不受调用频率影响

        # 静态手型上升沿检测用：记录上一帧的hand_gesture标签，只在"刚从别的值变成
        # HAND_GESTURE_DELTA里的某个手势"那一刻触发一次跳变，避免同一个手势在B线的
        # 平滑窗口内连续好几帧都是同一个标签时，被当成好几次单独的手势反复叠加跳变
        # (道理跟之前_check_shaking_ratio()改用比例检测之前的"上升沿漏计"问题相反：
        # 这里不是要防止漏计，是要防止同一个手势因为持续多帧而被重复计数)。
        self._prev_hand_gesture = None
        # verbal_abuse按语义意图上升沿只触发一次，避免3秒音频保持期逐tick重复跳变。
        self._prev_semantic_intent = None

    def _combined(self):
        """base+excess合成后的当前值，仅在输出时clamp到0-100，不约束内部分量本身"""
        return (
            _clamp(self.E_base + self.E_excess, 0, 100),
            _clamp(self.U_base + self.U_excess + self.U_shake_bonus, 0, 100),
            _clamp(self.I_base + self.I_excess, 0, 100),
        )

    def _compute_targets(self, vision_state, audio_state, physical_state):
        target_E, target_U, target_I = float(E_BASELINE), float(U_BASELINE), float(I_BASELINE)

        # --- I：社交互动兴趣 ---
        if vision_state.get("primary_user_detected"):
            target_I += 20
        if vision_state.get("eye_contact"):
            target_I += 15
        if vision_state.get("distance_trend") == "approaching":
            target_I += 10

        # --- U：不安度 ---
        if vision_state.get("distance_level") == "too_close":
            target_U += 25
        is_cover_camera = vision_state.get("gesture") == "cover_camera"
        # 遮挡摄像头会连带导致YOLO检测不到人(person_present变False)——这不是"真的独处"，
        # 是"有人挡住了镜头"，两者物理意义完全相反，不能同时套用"独处没有社交压力"的-10。
        # 之前没排除这种情况时，+15(cover_camera)和-10(误判独处)几乎互相抵消，
        # target_U实际只比基线高5，比预期的"持续遮挡应该明显不安"弱了很多，
        # 表现出来就是"遮挡摄像头一段时间U值几乎不涨"。
        if not vision_state.get("person_present") and not is_cover_camera:
            target_U -= 10  # 独处没有社交压力，U应该更低而不是更高
        if is_cover_camera:
            target_U += COVER_CAMERA_U_TARGET_BUMP  # 持续状态，见该常量注释

        # --- E/U：情绪来源，语音情绪(线路C)和表情识别(线路B)各自独立贡献，效果叠加 ---
        speech_e_delta, speech_u_delta = _emotion_delta(audio_state.get("speech_emotion"))
        face_e_delta, face_u_delta = _emotion_delta(vision_state.get("face_emotion"))
        target_E += speech_e_delta + face_e_delta
        target_U += speech_u_delta + face_u_delta

        # --- E/U/I：语义意图(线路C.5)，只有"情绪修饰类"的8个intent会走到这里贡献非零值，
        #     command/command_stop/environmental_play/unknown见_intent_delta()说明 ---
        intent_e_delta, intent_u_delta, intent_i_delta = _intent_delta(audio_state.get("semantic_intent"))
        target_E += intent_e_delta
        target_U += intent_u_delta
        target_I += intent_i_delta

        # --- E/U/I：D.3物理状态(being_carried/shaking)，fall_detected不走这里
        #     (直接接SAFETY_OVERRIDE)，idle不产生贡献 ---
        physical_label = physical_state.get("physical_state") if physical_state else None
        phys_e_delta, phys_u_delta, phys_i_delta = _physical_state_delta(physical_label)
        target_E += phys_e_delta
        target_U += phys_u_delta
        target_I += phys_i_delta

        return (
            _clamp(target_E, 0, 100),
            _clamp(target_U, 0, 100),
            _clamp(target_I, 0, 100),
        )

    def _check_shaking_ratio(self, shake_intensity_active, now):
        """
        检测"过去SHAKING_RATIO_WINDOW_SECONDS秒窗口内，shaking在所有物理状态采样中的占比"：
        每次update()被调用都算一"拍"，取line_d_dev.ShakeDetector暴露的shake_intensity_active
        (陀螺仪幅值当前是否超过晃动阈值的连续状态，不受触发冷却门限影响)作为这一拍是否
        命中"shaking"。

        注意：这里特意不用shake_trigger_count的差值(delta>0)判断，也不用physical_state
        这个粗粒度标签的电平值——两者都是被SHAKE_COOLDOWN_SECONDS冷却门限"拉稀"过的脉冲
        信号，持续疯狂摇晃时触发频率最快也只有~1/SHAKE_COOLDOWN_SECONDS(现在约3.3Hz)，
        而主循环轮询频率通常几十Hz，分子(触发次数)和分母(轮询拍数)量级差太多，占比永远
        冲不到阈值。shake_intensity_active是幅值本身是否超阈值的连续状态，真实持续摇晃时
        会在整段时间内保持True，用它算占比才能如实反映"是不是在剧烈晃"。

        窗口内"命中"拍数 / 窗口内总拍数 = 晃动比例，超过SHAKING_RATIO_THRESHOLD就判定
        为"正在被剧烈晃动"。

        若physical_state没提供shake_intensity_active字段(比如没接D线、用的是旧格式测试数据)，
        退化为"这一拍没有命中"，不会报错。

        返回: bool，这一拍是否处于"剧烈晃动"状态(供_update_shake_bonus()决定追赶目标)。
        """
        hit = bool(shake_intensity_active)

        self._shaking_ratio_samples.append((now, hit))

        while (self._shaking_ratio_samples
               and now - self._shaking_ratio_samples[0][0] > SHAKING_RATIO_WINDOW_SECONDS):
            self._shaking_ratio_samples.popleft()

        total = len(self._shaking_ratio_samples)
        if total == 0:
            return False
        hit_count = sum(1 for _, h in self._shaking_ratio_samples if h)
        ratio = hit_count / total
        return ratio > SHAKING_RATIO_THRESHOLD

    def _update_shake_bonus(self, is_shaking_intensely, now):
        """
        U_shake_bonus朝目标值追赶：判定为剧烈晃动时目标是SHAKING_BONUS_TARGET(快速追上去，
        半衰期SHAKING_BONUS_RISE_HALF_LIFE_SECONDS)，否则目标是0(慢速衰减回去，半衰期
        SHAKING_BONUS_FALL_HALF_LIFE_SECONDS)。用的是基于真实经过时间(dt)的指数衰减，
        不是按调用次数算的固定比例——否则回落速度会跟主循环调用频率绑死，调用越频繁衰减
        看起来越快，这正是之前"不到1秒就从70多掉回20多"的原因(旧版衰减是每次调用固定
        乘以(1-alpha)，调用频率一高，单位时间内的衰减次数暴涨)。
        """
        if self._last_update_now is None:
            dt = 0.0
        else:
            dt = max(0.0, now - self._last_update_now)
        self._last_update_now = now

        target = SHAKING_BONUS_TARGET if is_shaking_intensely else 0.0
        half_life = (SHAKING_BONUS_RISE_HALF_LIFE_SECONDS if target >= self.U_shake_bonus
                     else SHAKING_BONUS_FALL_HALF_LIFE_SECONDS)

        if half_life <= 0 or dt <= 0:
            decay_factor = 0.0 if half_life <= 0 else 1.0
        else:
            decay_factor = 0.5 ** (dt / half_life)

        # decay_factor越接近0，越快追上target；越接近1，变化越慢(dt相对half_life很小时)
        self.U_shake_bonus = target + (self.U_shake_bonus - target) * decay_factor

    def update(self, vision_state, audio_state, events, physical_state=None, now=None):
        """
        vision_state: 线路B的VisionState
        audio_state: 线路C的AudioState
        physical_state: 线路D.3的物理状态字典({"physical_state": "idle"/"being_carried"/
            "shaking"/"fallen", ...}），不传则等同于没有D线数据，不产生任何EUI贡献
        events: dict，事件型信号，只在触发的那一帧为True，例如：
            {"loud_noise": bool, "keyword_just_detected": bool,
             "command_stop_just_detected": bool, "environmental_play_just_detected": bool}
            (原来这里还有个gesture_just_detected，随B.8挥手/伸手检测整体移除一起删了，
             open_palm的边沿触发现在走HAND_GESTURE_DELTA那条通用路径，不需要单独事件)
            (后两个是C.5语义意图新增的，只在MResolver里用来判断M，不在EUIEngine这里
            产生任何数值贡献——语义意图对EUI的贡献走的是_intent_delta()查表，
            通过audio_state["semantic_intent"]这个持续状态计算target，不是事件跳变)
        now: 当前时间戳(秒)，用于SHAKING_RATIO_WINDOW_SECONDS滑窗计时和U_shake_bonus衰减，不传则用time.time()。
            由调用方(RuleBasedDecisionEngine.update())统一传入，保证跟M层用的是同一个时间基准。
        返回当前的E/U/I连续值和离散位
        """
        now = now if now is not None else time.time()
        target_E, target_U, target_I = self._compute_targets(vision_state, audio_state, physical_state)

        # 第一层：base分量朝目标值追赶，E/U/I分别用各自的上升/下降速度
        self.E_base = _pursue(self.E_base, target_E, E_PURSUIT_RISE_ALPHA, E_PURSUIT_FALL_ALPHA)
        self.U_base = _pursue(self.U_base, target_U, U_PURSUIT_RISE_ALPHA, U_PURSUIT_FALL_ALPHA)
        self.I_base = _pursue(self.I_base, target_I, I_PURSUIT_RISE_ALPHA, I_PURSUIT_FALL_ALPHA)

        # 第二层：excess分量朝0单独衰减，E/U/I分别用各自的事件回落速度
        self.E_excess += (0.0 - self.E_excess) * E_EVENT_DECAY_ALPHA
        self.U_excess += (0.0 - self.U_excess) * U_EVENT_DECAY_ALPHA
        self.I_excess += (0.0 - self.I_excess) * I_EVENT_DECAY_ALPHA

        # 第三层：事件型信号，直接加到excess分量上，不等衰减
        if events.get("loud_noise"):
            self.U_excess += LOUD_NOISE_U_BUMP
        if events.get("keyword_just_detected"):
            self.I_excess += KEYWORD_I_BUMP

        semantic_intent = audio_state.get("semantic_intent")
        if semantic_intent == "verbal_abuse" and semantic_intent != self._prev_semantic_intent:
            self.E_excess += VERBAL_ABUSE_E_BUMP
            self.U_excess += VERBAL_ABUSE_U_BUMP
            self.I_excess += VERBAL_ABUSE_I_BUMP
        self._prev_semantic_intent = semantic_intent

        # 静态手型友好度(线路B.9)：只在"刚出现"这一帧触发一次，同一个手势持续多帧
        # (B线内部有平滑窗口)不会重复叠加，见_prev_hand_gesture的注释。
        # vision_state不传/没有这个字段时get()返回None，不在HAND_GESTURE_DELTA里，
        # 自然跳过，不报错。
        hand_gesture = vision_state.get("hand_gesture")
        if hand_gesture in HAND_GESTURE_DELTA and hand_gesture != self._prev_hand_gesture:
            hg_e_delta, hg_u_delta, hg_i_delta = HAND_GESTURE_DELTA[hand_gesture]
            self.E_excess += hg_e_delta
            self.U_excess += hg_u_delta
            self.I_excess += hg_i_delta
        self._prev_hand_gesture = hand_gesture

        # 晃动比例检测：跟_compute_targets()里shaking贡献的target_U慢速追赶
        # (_physical_state_delta())是两条独立叠加的路径，互不冲突——单次/持续晃动走慢速
        # 氛围追赶，过去2秒内晃动比例超过阈值时，U_shake_bonus额外快速追赶上去一段，
        # 停止晃动后U_shake_bonus按真实时间慢速衰减(不是这里的瞬时一次性加值)。
        shake_intensity_active = physical_state.get("shake_intensity_active") if physical_state else None
        is_shaking_intensely = self._check_shaking_ratio(shake_intensity_active, now)
        self._update_shake_bonus(is_shaking_intensely, now)

        E, U, I = self._combined()

        # 第四层：离散化，双阈值迟滞
        self.E_bit = _to_bit(E, self.E_bit, E_HYSTERESIS_UP, E_HYSTERESIS_DOWN)
        self.U_bit = _to_bit(U, self.U_bit, U_HYSTERESIS_UP, U_HYSTERESIS_DOWN)
        self.I_bit = _to_bit(I, self.I_bit, I_HYSTERESIS_UP, I_HYSTERESIS_DOWN)

        return {
            "E": round(E, 1), "U": round(U, 1), "I": round(I, 1),
            "E_bit": self.E_bit, "U_bit": self.U_bit, "I_bit": self.I_bit,
        }


class MResolver:
    """
    M行为通道判断。
    优先级：SAFETY_OVERRIDE > COMMAND_STOP(语音停止) > M3(接触反馈) > M2(非接触反馈)
           > M1(主动注意) > M4(休息，默认兜底)
    M3由touch_state(D.2手指触摸) 或 physical_state(D.3抱起/晃动) 或 vision_state
    (持续遮挡摄像头够久)任一触发。
    """

    def __init__(self):
        self.prev_beat_detected = False
        self.m2_candidate_since = None  # M2强/弱信号从什么时候开始连续满足，用于M2_CONFIRM_SECONDS确认延迟
        self.cover_camera_since = None  # gesture=="cover_camera"从什么时候开始连续成立，
                                         # 用于COVER_CAMERA_M3_MIN_SECONDS确认延迟

    def resolve(self, vision_state, audio_state, touch_state, safety_state, events, now, physical_state=None):
        if safety_state and safety_state.get("is_triggered"):
            return "SAFETY_OVERRIDE"

        # 用户语音明确要求停止，跳过EUI直接打断，优先级仅次于物理安全事件。
        # 用一次性事件标志(跟keyword_just_detected同一个模式)，不检查
        # audio_state["semantic_intent"]这个持续状态本身——避免ASR结果在两次
        # 说话之间还留着"command_stop"这个旧值时，被反复重新触发。
        if events.get("command_stop_just_detected"):
            return "COMMAND_STOP"

        # 遮挡摄像头需要连续满足COVER_CAMERA_M3_MIN_SECONDS才算数，避免手滑一晃而过
        # 摄像头就立刻触发M3(优先级比M2/M1都高，会被ActionSelector立即放行，不经过
        # 正常的切换确认延迟，所以这道确认延迟只能在这里自己加，跟M2_CONFIRM_SECONDS
        # 是同一个道理)。
        if vision_state.get("gesture") == "cover_camera":
            if self.cover_camera_since is None:
                self.cover_camera_since = now
        else:
            self.cover_camera_since = None
        cover_camera_confirmed = (
            self.cover_camera_since is not None
            and now - self.cover_camera_since >= COVER_CAMERA_M3_MIN_SECONDS
        )

        # M3：手指触摸(D.2) 或 D.3判定为"正在被抱起/搬动"或"正在被晃动" 或 持续遮挡摄像头
        # 够久，三者任一满足即可。fall_detected不在这里处理(那个已经直接接SAFETY_OVERRIDE了，
        # 优先级更高，走到这里之前就已经return掉了)。
        touch_active = touch_state and touch_state.get("touch_detected")
        physical_label = physical_state.get("physical_state") if physical_state else None
        physical_active = physical_label in ("being_carried", "shaking")
        if touch_active or physical_active or cover_camera_confirmed:
            return "M3"

        # M2需要强/弱信号连续满足M2_CONFIRM_SECONDS才真正触发，见该常量的注释说明，
        # 避免手势/关键词刚检测到那一帧就立刻抢断当前动作。
        is_m2_signal = self._is_M2(vision_state, audio_state)
        if is_m2_signal:
            if self.m2_candidate_since is None:
                self.m2_candidate_since = now
            if now - self.m2_candidate_since >= M2_CONFIRM_SECONDS:
                return "M2"
            # 信号还没持续够，先不算数，继续往下走M1/M4判断
        else:
            self.m2_candidate_since = None

        beat_detected = audio_state.get("beat_detected", False)
        beat_just_started = beat_detected and not self.prev_beat_detected
        self.prev_beat_detected = beat_detected

        has_target = (
            vision_state.get("primary_user_detected", False)
            or vision_state.get("distance_trend") == "approaching"
            or events.get("loud_noise", False)
            or beat_just_started
            or events.get("environmental_play_just_detected", False)
        )
        if has_target:
            return "M1"

        return "M4"

    def _is_M2(self, vision_state, audio_state):
        if not vision_state.get("primary_user_detected"):
            return False

        # 强信号：本身已经足够明确，不需要眼神接触佐证。
        # semantic_intent=="command"跟keyword/hand_gesture走同一条强信号路径——
        # 不解析command具体说的是什么，只当成"这是一句行为指令"的信号本身。
        #
        # hand_gesture=="open_palm"(B.9静态手型识别)现在是唯一的挥手/伸手互动信号：
        # 原来B.8基于手腕关键点时间序列的动态轨迹判断(wave/reach)在摄像头晃动/双手交叉
        # 抱胸/自然下垂等场景下误判率一直压不下去(试过肩宽归一化、几何静止区门控、
        # 引入CTR-GCN骨架动作识别模型等多版方案都没能根治)，已整体移除。open_palm是
        # 完全独立的静态手型分类，不看动态轨迹只看"手当前摆成什么形状"，交叉抱胸/自然
        # 下垂这些姿态手指通常是蜷起/被遮挡的，很难被误识别成open_palm，天然更干净。
        # 代价是不再区分"挥手"和"伸手"两种具体动作，这里对M2判断没有影响——这两种
        # 动作本来就走的是同一条强信号路径。
        strong_cue = (
            audio_state.get("keyword", "none") != "none"
            or vision_state.get("hand_gesture") == "open_palm"
            or audio_state.get("semantic_intent") == "command"
        )
        if strong_cue:
            return True

        # 弱信号：speech_detected本身不知道是不是在跟它说话
        # (speech_directed_to_robot还是C线占位实现)，需要eye_contact辅助佐证
        weak_cue = audio_state.get("speech_detected", False) and vision_state.get("eye_contact", False)
        return weak_cue


def build_action_code(m, eui_bits):
    """把 M + (E_bit,U_bit,I_bit) 拼成动作编码字符串，比如"M2U0I1E1"。
    SAFETY_OVERRIDE/COMMAND_STOP这两个特殊通道不参与EUI，直接原样返回"""
    if m in ("SAFETY_OVERRIDE", "COMMAND_STOP"):
        return m
    return f"{m}U{eui_bits['U_bit']}I{eui_bits['I_bit']}E{eui_bits['E_bit']}"


class M4IdleCycler:
    """
    展示功能：M4期间的子状态用加权随机在8个M4子状态之间切换，避免长时间卡在
    M4U0I0E0(睡觉)不动，也让"半梦半醒/厌倦休息/装睡偷看"这些子状态有机会穿插出现，
    不是只有EUI位精确算出对应的U/I/E组合时才会出现。

    触发时机：只要MResolver判定m=="M4"(不管这一刻natural_code具体是什么)，
    就立刻接管，用M4_IDLE_CYCLE_WEIGHTS的权重随机选一个M4子状态覆盖掉原始结果——
    不再要求"natural_code先卡在睡觉状态一段时间"才触发(旧版本的行为)，
    因为现在的目标是"整个M4期间的子状态分布"，不只是"避免卡死在睡觉"这一个问题。

    睡觉限流：
    - 从别的M状态(M1/M2/M3)进入M4开始算，M4_SLEEP_SUPPRESS_SECONDS秒内
      (默认180秒/3分钟)完全不会随机选到睡觉，不管权重表里给了多少。
    - 过了这个窗口之后，睡觉才会按权重表里的比例(默认5%)参与随机。

    每次选中一个动作后，用随机数(M4_IDLE_CYCLE_MIN_LOOPS到MAX_LOOPS之间)决定
    "这个动作要完整循环几次才重新掷骰子"，不是固定等多少秒——等待的实际秒数
    = 随机次数 × 这个动作自己的时长，动作时长变了(比如以后动画师给了真实数据)，
    等待时间会自动跟着按比例变化。

    只要系统离开M4(被M1/M2/M3/安全事件打断)，这里的计时和随机状态会整体重置，
    下次重新进入M4从头开始计算"进入M4多久了"，睡觉限流窗口也重新开始。
    """

    def __init__(self):
        self.m4_entered_at = None       # 这一次从别的M状态进入M4的时间点，离开M4就清空
        self.cycling_active = False
        self.cycle_started_at = None    # 当前选中的动作从什么时候开始算循环次数
        self.current_override_code = None
        self.loops_target = None        # 这一轮需要循环满几次才重新掷骰子(随机数，每次重掷后重新抽一次)

    def reset(self):
        self.m4_entered_at = None
        self.cycling_active = False
        self.cycle_started_at = None
        self.current_override_code = None
        self.loops_target = None

    def _sleep_suppressed(self, now):
        return (
            self.m4_entered_at is not None
            and now - self.m4_entered_at < M4_SLEEP_SUPPRESS_SECONDS
        )

    def _reroll(self, now):
        exclude = {"M4U0I0E0"} if self._sleep_suppressed(now) else set()
        self.current_override_code = _weighted_random_choice_excluding(M4_IDLE_CYCLE_WEIGHTS, exclude)
        self.cycle_started_at = now
        self.loops_target = random.randint(M4_IDLE_CYCLE_MIN_LOOPS, M4_IDLE_CYCLE_MAX_LOOPS)

    def update(self, m, natural_code, now):
        """
        m: 这一刻resolve出来的M
        natural_code: EUI位算出来的原始动作编码，M4期间会被这里的随机结果整体覆盖，
            不再原样透传(旧版本只在natural_code=="M4U0I0E0"时才覆盖，现在只要m=="M4"
            就覆盖，见类文档)
        返回: 最终应该使用的动作编码
        """
        if m != "M4":
            self.reset()
            return natural_code

        if self.m4_entered_at is None:
            self.m4_entered_at = now

        if not self.cycling_active:
            # 刚进入M4(或者是reset之后第一次调用)，立刻掷第一次骰子，不用等natural_code
            # 先卡在睡觉状态
            self.cycling_active = True
            self._reroll(now)
            return self.current_override_code

        # 已经在随机模式中，检查当前选中动作是否已经循环满它自己的随机目标次数
        current_duration = _duration_of(self.current_override_code)
        loops_elapsed = (now - self.cycle_started_at) / current_duration if current_duration > 0 else 0
        if loops_elapsed >= self.loops_target:
            self._reroll(now)

        return self.current_override_code


class ActionSelector:
    """
    接收外部已经算好的目标动作编码(可能是EUI位算出来的，也可能是M4IdleCycler随机覆盖的)，
    做切换确认+循环边界保护，避免状态抖动/动画在循环播放中途被打断，
    同时允许高优先级立即打断低优先级。

    "循环边界保护"具体是：动作是循环播放的，同/低优先级的切换不能只是"过了一轮时长就行"——
    因为切换确认还需要额外等ACTION_SWITCH_CONFIRM_SECONDS，这段等待很可能落在
    第二轮循环播放到一半的位置，如果这时候真的切换，就把第二轮从中间打断了。
    所以真正切换的时机，必须是"已经完整播完了新一轮循环的那一刻"(循环次数发生进位的那一帧)，
    而不是"随便什么时候，只要已经过了至少一轮时长"。
    """

    def __init__(self):
        self.current_action_code = "M4U0I0E1"  # 默认待机
        # 注意：这里不能初始化成0.0——update()用的now通常是time.time()绝对时间戳(~17亿秒量级)，
        # 如果程序启动后第一个决策结果刚好还是默认的"M4U0I0E1"(没有触发过_commit())，
        # duration_so_far=now-action_started_at就会算出"已运行17亿秒"这种荒谬的大数。
        # 改成None，在第一次真正调用update()时(见下面update()开头)才用当前的now建立基准。
        self.action_started_at = None
        self.pending_code = None
        self.pending_since = None
        self.last_completed_loops = 0  # 当前动作已经完整播完过几轮循环，用于检测"刚跨过一个循环边界"

    def _priority_of(self, code):
        if code in ("SAFETY_OVERRIDE", "COMMAND_STOP"):
            m = code
        else:
            m = code.split("U")[0]
        return PRIORITY.get(m, PRIORITY["M4"])

    def update(self, code, now):
        if self.action_started_at is None:
            # 第一次调用：不管这一帧的code是不是默认值，都要先建立时间基准，
            # 否则duration_so_far会拿now直接减掉初始化时的占位值，算出一个巨大的数
            self.action_started_at = now

        if code == self.current_action_code:
            self.pending_code = None
            return self._result(now)

        current_priority = self._priority_of(self.current_action_code)
        new_priority = self._priority_of(code)

        # 更高优先级立即打断，不受循环边界/确认延迟限制
        if new_priority < current_priority:
            self._commit(code, now)
            return self._result(now)

        # 记录/更新候选，判断是否已经稳定(防止候选本身在抖动)
        if self.pending_code != code:
            self.pending_code = code
            self.pending_since = now
        candidate_stable = (now - self.pending_since) >= ACTION_SWITCH_CONFIRM_SECONDS

        # 检测这一帧是不是"刚好跨过一个新的循环边界"：
        # 当前已经完整播完的循环次数(向下取整)比上一次检查时更多了，说明这一刻正好是循环刚播完的时机
        current_duration = _duration_of(self.current_action_code)
        elapsed = now - self.action_started_at
        completed_loops = int(elapsed // current_duration) if current_duration > 0 else 0
        just_crossed_boundary = completed_loops > self.last_completed_loops
        self.last_completed_loops = completed_loops

        # 只有"候选已经稳定" 且 "这一刻正好跨过循环边界"，才真正切换，
        # 保证任何一轮已经开始播放的循环都会被完整播完，不会中途被打断
        if candidate_stable and just_crossed_boundary:
            self._commit(code, now)

        return self._result(now)

    def _commit(self, code, now):
        self.current_action_code = code
        self.action_started_at = now
        self.pending_code = None
        self.pending_since = None
        self.last_completed_loops = 0  # 新动作从第0轮循环重新开始计数

    def _result(self, now):
        name = ACTION_NAMES.get(self.current_action_code, self.current_action_code)
        return {
            "action_code": self.current_action_code,
            "action_name": name,
            "duration_so_far": round(now - self.action_started_at, 2),
        }


class RuleBasedDecisionEngine:
    """
    整合入口：喂入线路B/C(未来D)的state，输出最终动作决策。
    每次线路B/C数据更新就调用一次update()，内部各层按自己的节奏处理频率/防抖问题，
    不需要调用方关心。
    """

    def __init__(self):
        self.eui_engine = EUIEngine()
        self.m_resolver = MResolver()
        self.m4_idle_cycler = M4IdleCycler()
        self.action_selector = ActionSelector()

    def update(self, vision_state, audio_state, touch_state=None, safety_state=None,
               physical_state=None, events=None, now=None):
        now = now if now is not None else time.time()
        events = events or {}

        eui_bits = self.eui_engine.update(vision_state, audio_state, events, physical_state, now)
        m = self.m_resolver.resolve(vision_state, audio_state, touch_state, safety_state, events, now,
                                     physical_state)

        natural_code = build_action_code(m, eui_bits)
        final_code = self.m4_idle_cycler.update(m, natural_code, now)

        action = self.action_selector.update(final_code, now)

        return {
            "M": m,
            "E": eui_bits["E"], "U": eui_bits["U"], "I": eui_bits["I"],
            "E_bit": eui_bits["E_bit"], "U_bit": eui_bits["U_bit"], "I_bit": eui_bits["I_bit"],
            **action,
        }
