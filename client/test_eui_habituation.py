"""
手动验证脚本：验证新EUIEngine的"刺激-习惯化-饱和"机制。
1. 连续多次同类刺激(loud_noise)，观察每次跳变幅度递减，且U值收敛到一个上限附近，不会无限叠加。
2. 停止刺激一段真实时间后，再次触发，观察是否基本恢复满幅度跳变。
3. 不同类型刺激(loud_noise vs keyword)各自独立饱和，互不影响。
"""
import sys
sys.path.insert(0, ".")
from decision_engine import EUIEngine


def empty_vision_state():
    return {"person_present": False, "primary_user_detected": False, "face_emotion": "unknown",
            "eye_contact": False, "gesture": "none", "distance_trend": "unknown", "distance_level": "unknown"}


def empty_audio_state():
    return {"speech_detected": False, "speech_emotion": "unknown", "keyword": "none",
            "beat_detected": False, "semantic_intent": "unknown"}


print("=" * 70)
print("场景1：连续5次loud_noise，间隔0.3秒（来不及恢复），观察U跳变递减+收敛")
print("=" * 70)
engine = EUIEngine()
now = 1000.0
prev_u = None
for i in range(5):
    now += 0.3
    result = engine.update(empty_vision_state(), empty_audio_state(), events={"loud_noise": True}, now=now)
    delta = "" if prev_u is None else f"  (本次跳变+{result['U'] - prev_u:.1f})"
    print(f"第{i+1}次触发  t={now:.1f}  U={result['U']}{delta}")
    prev_u = result["U"]

print()
print("=" * 70)
print("场景2：停止刺激，静置25秒（约2个恢复半衰期），观察U自然回落")
print("=" * 70)
for step in range(5):
    now += 5.0
    result = engine.update(empty_vision_state(), empty_audio_state(), events={}, now=now)
    print(f"静置+{(step+1)*5:.0f}s  t={now:.1f}  U={result['U']}")

print()
print("=" * 70)
print("场景3：静置后再触发一次loud_noise，验证跳变幅度是否基本恢复")
print("=" * 70)
now += 0.3
before = engine._combined()[1]
result = engine.update(empty_vision_state(), empty_audio_state(), events={"loud_noise": True}, now=now)
print(f"触发前U≈{before:.1f}  触发后U={result['U']}  跳变+{result['U']-before:.1f}（对比场景1第1次的跳变，应接近）")

print()
print("=" * 70)
print("场景4：不同类型刺激独立饱和 - loud_noise连续触发到饱和后，keyword刺激应仍是满幅度")
print("=" * 70)
engine2 = EUIEngine()
now2 = 2000.0
for i in range(6):
    now2 += 0.2
    r = engine2.update(empty_vision_state(), empty_audio_state(), events={"loud_noise": True}, now=now2)
print(f"loud_noise连续触发6次后: U={r['U']}")
now2 += 0.2
r2 = engine2.update(empty_vision_state(), empty_audio_state(), events={"keyword_just_detected": True}, now=now2)
print(f"紧接着首次触发keyword: I={r2['I']} (应有明显跳变，不受loud_noise饱和影响)")
