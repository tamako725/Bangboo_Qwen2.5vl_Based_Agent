"""
测试脚本：验证decision_engine.py 2026-07新增的fired_stimuli字段——EUIEngine内部
每次调用_fire_stimulus()触发的事件层刺激key，是否被如实记录并透传到
RuleBasedDecisionEngine.update()的最终返回值里(assert式，失败会抛异常)。

这是B.12友好度打分(user_library.py)复用的钩子：友好度需要监听跟EUI完全相同的一批
边沿触发事件，但不应该在bombu_live_demo.py里重新写一遍"手势变了没/意图变了没"这些
边沿检测逻辑(容易两边慢慢不一致)，而是直接消费EUIEngine已经算好的这份清单。

decision_engine.py是纯Python逻辑，不依赖mediapipe/deepface这些重依赖，可以直接import，
不需要像B线测试那样打桩。
"""

import sys

sys.path.insert(0, ".")
from decision_engine import RuleBasedDecisionEngine, EUIEngine


def base_vision_state(**overrides):
    state = {
        "person_present": True,
        "primary_user_detected": True,
        "distance_trend": "stable",
        "distance_level": "ok",
        "face_detected": True,
        "face_emotion": "unknown",
        "eye_contact": True,
        "hand_gesture": "none",
    }
    state.update(overrides)
    return state


def base_audio_state(**overrides):
    state = {
        "speech_detected": False,
        "keyword": "none",
        "speech_emotion": "unknown",
        "semantic_intent": "unknown",
    }
    state.update(overrides)
    return state


print("=" * 60)
print("测试1：手势刚出现时，gesture:<label>应该出现在fired_stimuli里")
print("=" * 60)
engine = RuleBasedDecisionEngine()
now = 1000.0
decision = engine.update(base_vision_state(hand_gesture="thumbs_up"), base_audio_state(), now=now)
assert "gesture:thumbs_up" in decision["fired_stimuli"], (
    f"测试1失败：手势刚出现应该触发gesture:thumbs_up，实际fired_stimuli={decision['fired_stimuli']}"
)
print(f"测试1通过：fired_stimuli={decision['fired_stimuli']}")

print()
print("=" * 60)
print("测试2：同一个手势持续出现(没有变化)，不应该重复触发——这是edge-trigger的本意，"
      "不然友好度会被同一个手势按帧疯狂加分")
print("=" * 60)
now += 0.1
decision2 = engine.update(base_vision_state(hand_gesture="thumbs_up"), base_audio_state(), now=now)
assert "gesture:thumbs_up" not in decision2["fired_stimuli"], (
    f"测试2失败：手势没变化不应该重复触发，实际fired_stimuli={decision2['fired_stimuli']}"
)
print(f"测试2通过：fired_stimuli={decision2['fired_stimuli']}(不含gesture:thumbs_up)")

print()
print("=" * 60)
print("测试3：表情刚变化(unknown->happy)应该触发emotion:face:happy")
print("=" * 60)
now += 0.1
decision3 = engine.update(
    base_vision_state(hand_gesture="thumbs_up", face_emotion="happy"), base_audio_state(), now=now
)
assert "emotion:face:happy" in decision3["fired_stimuli"], (
    f"测试3失败：表情刚变化应该触发emotion:face:happy，实际fired_stimuli={decision3['fired_stimuli']}"
)
print(f"测试3通过：fired_stimuli={decision3['fired_stimuli']}")

print()
print("=" * 60)
print("测试4：fired_stimuli每次调用都会重置，不会跨帧累积/重复上一帧的内容")
print("=" * 60)
now += 0.1
decision4 = engine.update(base_vision_state(hand_gesture="thumbs_up", face_emotion="happy"), base_audio_state(), now=now)
assert decision4["fired_stimuli"] == [], (
    f"测试4失败：手势/表情都没变化，这一帧不应该有任何新触发，实际fired_stimuli={decision4['fired_stimuli']}"
)
print("测试4通过：没有新变化时fired_stimuli正确为空列表，不会残留上一帧的内容")

print()
print("=" * 60)
print("测试5：物理状态shaking_intense是持续型判定(比例检测)，条件持续成立期间"
      "应该每帧都出现在fired_stimuli里，不是像手势/表情那样只在刚出现时触发一次")
print("=" * 60)
engine5 = EUIEngine()
now5 = 2000.0
physical = {"physical_state": "shaking", "shake_intensity_active": True}
fired_counts = 0
for i in range(20):
    now5 += 0.1
    result = engine5.update(base_vision_state(), base_audio_state(), events={}, physical_state=physical, now=now5)
    if "shaking_intense" in result["fired_stimuli"]:
        fired_counts += 1
assert fired_counts >= 10, (
    f"测试5失败：持续晃动期间shaking_intense应该反复触发(比例检测积累到阈值后每帧都会触发)，"
    f"实际只触发了{fired_counts}/20次"
)
print(f"测试5通过：持续剧烈晃动期间shaking_intense触发了{fired_counts}/20帧，符合"
      f"'持续型信号每帧都重新触发'的预期")

print()
print("=" * 60)
print("测试6：不认识的事件类型不会导致崩溃，STIMULUS_CEILINGS覆盖范围之外的key"
      "也应该被如实记录(fired_stimuli不受STIMULUS_CEILINGS限制)")
print("=" * 60)
engine6 = EUIEngine()
engine6._fire_stimulus("some_key_not_in_ceilings_table")
assert "some_key_not_in_ceilings_table" in engine6._fired_stimuli_this_frame, (
    "测试6失败：fired_stimuli应该记录所有被_fire_stimulus()调用过的key，"
    "不应该被STIMULUS_CEILINGS表过滤掉"
)
print("测试6通过：fired_stimuli如实记录所有触发过的key，不受STIMULUS_CEILINGS限制")

print()
print("=" * 60)
print("全部fired_stimuli测试通过")
print("=" * 60)
