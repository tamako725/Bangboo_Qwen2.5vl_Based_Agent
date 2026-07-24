"""
测试脚本：验证decision_engine.py 2026-07新增的B.13(可选)机制——好感度
(friendliness_score，1.0~5.0，3.0中立)对EUI事件层("刺激-习惯化-饱和"那套
STIMULUS_CEILINGS机制)响应幅度/回落速度的调制(assert式，失败会抛异常)。

用户设计的规则(见decision_engine.py模块顶部"B.13(可选)"小节)：
    - 好感度<3：E/I受"上升信息"(ceiling>0)刺激幅度变小、回落变快；受"下降信息"
      (ceiling<0)刺激幅度变大、回落变慢。U完全相反。
    - 好感度>3：跟好感度<3完全相反。
    - 好感度=3(或不传/None)：完全不调制，等价于这个机制不存在。

decision_engine.py是纯Python逻辑，不依赖mediapipe/deepface这些重依赖，可以直接import。
"""

import sys

sys.path.insert(0, ".")
from decision_engine import (
    EUIEngine,
    RuleBasedDecisionEngine,
    STIMULUS_CEILINGS,
    _friendliness_deviation_ratio,
    _friendliness_scale_factors,
)
import decision_engine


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
print("测试1：_friendliness_deviation_ratio() —— 分数转[-1,1]偏离比例，边界值正确")
print("=" * 60)
assert _friendliness_deviation_ratio(3.0) == 0.0, "测试1失败：3.0(中立)应该对应0"
assert _friendliness_deviation_ratio(None) == 0.0, "测试1失败：None应该按中立处理，对应0"
assert _friendliness_deviation_ratio(1.0) == -1.0, "测试1失败：1.0应该对应-1"
assert _friendliness_deviation_ratio(5.0) == 1.0, "测试1失败：5.0应该对应+1"
assert abs(_friendliness_deviation_ratio(4.0) - 0.5) < 1e-9, "测试1失败：4.0应该对应+0.5"
print("测试1通过：偏离比例转换边界值全部正确")

print()
print("=" * 60)
print("测试2：_friendliness_scale_factors() —— 好感度=3.0(或None)时四个系数全是1.0"
      "(完全不调制)")
print("=" * 60)
for dim in ("E", "U", "I"):
    factors_neutral = _friendliness_scale_factors(3.0, dim)
    factors_none = _friendliness_scale_factors(None, dim)
    assert factors_neutral == (1.0, 1.0, 1.0, 1.0), (
        f"测试2失败：{dim}维度好感度=3.0时应该全是1.0，实际={factors_neutral}"
    )
    assert factors_none == (1.0, 1.0, 1.0, 1.0), (
        f"测试2失败：{dim}维度好感度=None时应该全是1.0，实际={factors_none}"
    )
print("测试2通过：中立好感度下E/U/I三个维度的调制系数都精确等于1.0")

print()
print("=" * 60)
print("测试3：_friendliness_scale_factors() —— E/I维度：好感度<3时上升信息被压制"
      "+回落变快，下降信息被放大+回落变慢；好感度>3时完全相反")
print("=" * 60)
for dim in ("E", "I"):
    amp_up_low, amp_down_low, hl_up_low, hl_down_low = _friendliness_scale_factors(1.0, dim)
    amp_up_high, amp_down_high, hl_up_high, hl_down_high = _friendliness_scale_factors(5.0, dim)
    assert amp_up_low < 1.0 < amp_up_high, (
        f"测试3失败：{dim}维度上升信息幅度，好感度低应该<1.0<好感度高，"
        f"实际低={amp_up_low} 高={amp_up_high}"
    )
    assert amp_down_low > 1.0 > amp_down_high, (
        f"测试3失败：{dim}维度下降信息幅度，好感度低应该>1.0>好感度高，"
        f"实际低={amp_down_low} 高={amp_down_high}"
    )
    assert hl_up_low < 1.0 < hl_up_high, (
        f"测试3失败：{dim}维度上升信息回落速度(半衰期系数)，好感度低应该<1.0<好感度高"
        f"(半衰期越小回落越快)，实际低={hl_up_low} 高={hl_up_high}"
    )
    assert hl_down_low > 1.0 > hl_down_high, (
        f"测试3失败：{dim}维度下降信息回落速度(半衰期系数)，好感度低应该>1.0>好感度高"
        f"(半衰期越大回落越慢)，实际低={hl_down_low} 高={hl_down_high}"
    )
print("测试3通过：E/I两个维度在好感度<3/>3时的四个方向全部符合用户设计的规则")

print()
print("=" * 60)
print("测试4：_friendliness_scale_factors() —— U维度极性跟E/I相反：好感度<3时"
      "上升信息被放大+回落变慢，下降信息被压制+回落变快")
print("=" * 60)
amp_up_low, amp_down_low, hl_up_low, hl_down_low = _friendliness_scale_factors(1.0, "U")
amp_up_high, amp_down_high, hl_up_high, hl_down_high = _friendliness_scale_factors(5.0, "U")
assert amp_up_low > 1.0 > amp_up_high, (
    f"测试4失败：U维度上升信息幅度，好感度低应该>1.0>好感度高(跟E/I相反)，"
    f"实际低={amp_up_low} 高={amp_up_high}"
)
assert amp_down_low < 1.0 < amp_down_high, (
    f"测试4失败：U维度下降信息幅度，好感度低应该<1.0<好感度高，"
    f"实际低={amp_down_low} 高={amp_down_high}"
)
assert hl_up_low > 1.0 > hl_up_high, (
    f"测试4失败：U维度上升信息回落速度，好感度低应该>1.0>好感度高(回落更慢)，"
    f"实际低={hl_up_low} 高={hl_up_high}"
)
assert hl_down_low < 1.0 < hl_down_high, (
    f"测试4失败：U维度下降信息回落速度，好感度低应该<1.0<好感度高(回落更快)，"
    f"实际低={hl_down_low} 高={hl_down_high}"
)
print("测试4通过：U维度四个方向都跟E/I完全相反，符合用户设计")

print()
print("=" * 60)
print("测试5：端到端 —— EUIEngine首次触发gesture:thumbs_up(E上升+15/U下降-5)，"
      "好感度越高E跳变越大、U下降越多；好感度越低E跳变越小、U下降越少")
print("=" * 60)
# 用第一次调用(dt=0，衰减不生效)单独隔离"幅度"这一个变量，不受衰减干扰。
e_ceiling, u_ceiling, _ = STIMULUS_CEILINGS["gesture:thumbs_up"]
assert e_ceiling > 0 and u_ceiling < 0, "前置条件：gesture:thumbs_up应该是E上升信息+U下降信息，跟测试设计的场景对应"

results = {}
for label, score in (("低好感度(1.0)", 1.0), ("中立(3.0)", 3.0), ("高好感度(5.0)", 5.0), ("不传(None)", None)):
    engine = EUIEngine()
    result = engine.update(
        base_vision_state(hand_gesture="thumbs_up"), base_audio_state(),
        events={}, now=1000.0, friendliness_score=score,
    )
    results[label] = result["E"] - decision_engine.E_BASELINE  # 相对基线的偏移量，即E上升信息的实际幅度
    print(f"  {label}: E={result['E']}  (相对基线偏移={results[label]:.2f})  U={result['U']}")

assert results["中立(3.0)"] == results["不传(None)"], "测试5失败：好感度=3.0应该跟不传(None)完全等价"
assert results["低好感度(1.0)"] < results["中立(3.0)"] < results["高好感度(5.0)"], (
    f"测试5失败：E的跳变幅度应该随好感度单调递增(低<中立<高)，实际={results}"
)
print("测试5通过：E(上升信息)的跳变幅度随好感度单调递增，好感度=3.0与不传完全等价")

print()
print("=" * 60)
print("测试6：端到端 —— 同一次gesture:thumbs_up触发，U(下降信息)在高好感度下降得"
      "更多(更负)，低好感度下降得更少")
print("=" * 60)
u_results = {}
for label, score in (("低好感度(1.0)", 1.0), ("中立(3.0)", 3.0), ("高好感度(5.0)", 5.0)):
    engine = EUIEngine()
    result = engine.update(
        base_vision_state(hand_gesture="thumbs_up"), base_audio_state(),
        events={}, now=1000.0, friendliness_score=score,
    )
    u_results[label] = result["U"] - decision_engine.U_BASELINE
    print(f"  {label}: U相对基线偏移={u_results[label]:.2f}")
assert u_results["高好感度(5.0)"] < u_results["中立(3.0)"] < u_results["低好感度(1.0)"], (
    f"测试6失败：U的下降幅度应该随好感度升高而增大(数值更负)，实际={u_results}"
)
print("测试6通过：U(下降信息)在高好感度下降得更多，符合U维度跟E/I相反的设计")

print()
print("=" * 60)
print("测试7：端到端 —— 回落速度：触发一次后经过相同的真实时间，高好感度下E衰减"
      "更慢(残留更多)，低好感度下E衰减更快(残留更少)")
print("=" * 60)
decay_remaining = {}
for label, score in (("低好感度(1.0)", 1.0), ("中立(3.0)", 3.0), ("高好感度(5.0)", 5.0)):
    engine = EUIEngine()
    engine.update(base_vision_state(hand_gesture="thumbs_up"), base_audio_state(),
                   events={}, now=1000.0, friendliness_score=score)
    # 手势维持不变(不重新边沿触发)，只经过40秒(默认恢复半衰期)真实时间，只看衰减效果。
    result2 = engine.update(base_vision_state(hand_gesture="thumbs_up"), base_audio_state(),
                             events={}, now=1040.0, friendliness_score=score)
    decay_remaining[label] = result2["E"] - decision_engine.E_BASELINE
    print(f"  {label}: 40秒后E相对基线残留={decay_remaining[label]:.2f}")
assert decay_remaining["高好感度(5.0)"] > decay_remaining["中立(3.0)"] > decay_remaining["低好感度(1.0)"], (
    f"测试7失败：40秒后残留量应该随好感度升高而增大(回落更慢)，实际={decay_remaining}"
)
print("测试7通过：高好感度下E(上升信息)回落更慢，低好感度下回落更快")

print()
print("=" * 60)
print("测试8：端到端(相反符号场景) —— intent:teasing是U上升(+50)+I下降(-30)的组合，"
      "验证I(下降信息)在低好感度下跌得更深、回落更慢")
print("=" * 60)
_, u_ceiling_teasing, i_ceiling_teasing = STIMULUS_CEILINGS["intent:teasing"]
assert i_ceiling_teasing < 0, "前置条件：intent:teasing应该是I下降信息，跟测试设计的场景对应"

i_drop = {}
for label, score in (("低好感度(1.0)", 1.0), ("中立(3.0)", 3.0), ("高好感度(5.0)", 5.0)):
    engine = EUIEngine()
    result = engine.update(
        base_vision_state(eye_contact=True),
        base_audio_state(speech_detected=True, semantic_intent="teasing"),
        events={}, now=1000.0, friendliness_score=score,
    )
    i_drop[label] = result["I"] - decision_engine.I_BASELINE
    print(f"  {label}: I相对基线偏移={i_drop[label]:.2f}")
assert i_drop["低好感度(1.0)"] < i_drop["中立(3.0)"] < i_drop["高好感度(5.0)"], (
    f"测试8失败：I(下降信息)应该在低好感度下跌得更深(数值更负)，实际={i_drop}"
)
print("测试8通过：低好感度下teasing对I的打击被放大，高好感度下被削弱，"
      "符合'下降信息幅度跟好感度反向变化'的设计")

print()
print("=" * 60)
print("测试9：FRIENDLINESS_EUI_MODULATION_ENABLED=False时完全不调制(临时关闭总开关验证)")
print("=" * 60)
original_flag = decision_engine.FRIENDLINESS_EUI_MODULATION_ENABLED
try:
    decision_engine.FRIENDLINESS_EUI_MODULATION_ENABLED = False
    factors = _friendliness_scale_factors(1.0, "E")  # 即使传极端好感度，也应该被总开关短路成全1.0
    assert factors == (1.0, 1.0, 1.0, 1.0), (
        f"测试9失败：总开关关闭后不管传什么好感度都应该返回全1.0，实际={factors}"
    )
finally:
    decision_engine.FRIENDLINESS_EUI_MODULATION_ENABLED = original_flag
print("测试9通过：总开关关闭后，_friendliness_scale_factors()正确短路成全1.0")

print()
print("=" * 60)
print("测试10：极端好感度(1.0/5.0精确边界)不会导致半衰期/幅度系数变成非正数"
      "(数值稳定性防御性检查)")
print("=" * 60)
for score in (1.0, 5.0):
    for dim in ("E", "U", "I"):
        amp_r, amp_f, hl_r, hl_f = _friendliness_scale_factors(score, dim)
        assert amp_r > 0 and amp_f > 0 and hl_r > 0 and hl_f > 0, (
            f"测试10失败：好感度={score}维度={dim}时出现了非正数系数："
            f"amp_rising={amp_r} amp_falling={amp_f} hl_rising={hl_r} hl_falling={hl_f}"
        )
print("测试10通过：极端好感度下所有系数都保持正数，不会导致衰减计算异常")

print()
print("=" * 60)
print("测试11：RuleBasedDecisionEngine.update()正确透传friendliness_score给EUIEngine"
      "(集成层面，不是只在EUIEngine单测里生效)")
print("=" * 60)
engine_high = RuleBasedDecisionEngine()
engine_low = RuleBasedDecisionEngine()
decision_high = engine_high.update(
    base_vision_state(hand_gesture="thumbs_up"), base_audio_state(),
    now=2000.0, friendliness_score=5.0,
)
decision_low = engine_low.update(
    base_vision_state(hand_gesture="thumbs_up"), base_audio_state(),
    now=2000.0, friendliness_score=1.0,
)
assert decision_high["E"] > decision_low["E"], (
    f"测试11失败：RuleBasedDecisionEngine层面，高好感度的E应该大于低好感度，"
    f"实际高={decision_high['E']} 低={decision_low['E']}"
)
print(f"测试11通过：RuleBasedDecisionEngine.update()正确透传friendliness_score，"
      f"高好感度E={decision_high['E']} > 低好感度E={decision_low['E']}")

print()
print("=" * 60)
print("测试12：不传friendliness_score(旧调用方式)完全不受影响，向后兼容")
print("=" * 60)
engine_old_style = RuleBasedDecisionEngine()
decision_old = engine_old_style.update(
    base_vision_state(hand_gesture="thumbs_up"), base_audio_state(), now=3000.0,
)  # 不传friendliness_score，走旧调用方式
engine_explicit_neutral = RuleBasedDecisionEngine()
decision_neutral = engine_explicit_neutral.update(
    base_vision_state(hand_gesture="thumbs_up"), base_audio_state(), now=3000.0,
    friendliness_score=3.0,
)
assert decision_old["E"] == decision_neutral["E"] and decision_old["U"] == decision_neutral["U"], (
    "测试12失败：不传friendliness_score应该跟显式传3.0(中立)完全等价，"
    f"实际不传={decision_old['E']},{decision_old['U']}  显式中立={decision_neutral['E']},{decision_neutral['U']}"
)
print("测试12通过：不传friendliness_score的旧调用方式与显式传中立值完全等价，向后兼容")

print()
print("=" * 60)
print("全部B.13好感度EUI调制测试通过")
print("=" * 60)
