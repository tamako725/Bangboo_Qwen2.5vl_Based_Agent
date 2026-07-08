import json
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class Decision:
    action_class: str = "M4U0I0E0"
    delta_E: int = 0
    delta_U: int = 0
    delta_I: int = 0
    reason: str = ""
    confidence: float = 0.0
    timestamp: float = 0.0


@dataclass
class EUIState:
    E: int = 35
    U: int = 15
    I: int = 40
    last_action_class: str = "M4U0I0E0"
    last_action_timestamp: float = 0.0
    last_valid_decision: Decision = field(default_factory=lambda: Decision())
    pending_action: Optional[Decision] = None


class EUIEngine:
    BASELINE_E = 35
    BASELINE_U = 15
    BASELINE_I = 40
    
    UPDATE_SCALE = 12
    
    DECAY_RATE_E = 2.0
    DECAY_RATE_I = 1.0
    DECAY_RATE_U = 0.5
    
    DEBOUNCE_DURATION = 2.0
    
    DEFAULT_REST = Decision(
        action_class="M4U0I0E0",
        delta_E=0,
        delta_U=0,
        delta_I=0,
        reason="Fallback to default REST state",
        confidence=1.0
    )

    def __init__(self):
        self.state = EUIState()
        self.state.last_valid_decision = self.DEFAULT_REST

    def clamp(self, value: float, min_val: int = 0, max_val: int = 100) -> int:
        return max(min_val, min(max_val, int(round(value))))

    def update_eui(self, decision: Decision) -> Tuple[int, int, int]:
        delta_E = decision.delta_E * decision.confidence * self.UPDATE_SCALE
        delta_U = decision.delta_U * decision.confidence * self.UPDATE_SCALE
        delta_I = decision.delta_I * decision.confidence * self.UPDATE_SCALE

        new_E = self.clamp(self.state.E + delta_E)
        new_U = self.clamp(self.state.U + delta_U)
        new_I = self.clamp(self.state.I + delta_I)

        self.state.E = new_E
        self.state.U = new_U
        self.state.I = new_I

        return new_E, new_U, new_I

    def decay_to_baseline(self, elapsed_time: float) -> Tuple[int, int, int]:
        if self.state.E > self.BASELINE_E:
            self.state.E = self.clamp(self.state.E - self.DECAY_RATE_E * elapsed_time)
        elif self.state.E < self.BASELINE_E:
            self.state.E = self.clamp(self.state.E + self.DECAY_RATE_E * elapsed_time * 0.5)

        if self.state.I > self.BASELINE_I:
            self.state.I = self.clamp(self.state.I - self.DECAY_RATE_I * elapsed_time)
        elif self.state.I < self.BASELINE_I:
            self.state.I = self.clamp(self.state.I + self.DECAY_RATE_I * elapsed_time * 0.5)

        if self.state.U > self.BASELINE_U:
            self.state.U = self.clamp(self.state.U - self.DECAY_RATE_U * elapsed_time)
        elif self.state.U < self.BASELINE_U:
            self.state.U = self.clamp(self.state.U + self.DECAY_RATE_U * elapsed_time * 0.5)

        return self.state.E, self.state.U, self.state.I

    def map_eui_to_action_class(self) -> str:
        M = self.state.last_action_class[:2]
        U_code = "U1" if self.state.U >= 50 else "U0"
        I_code = "I1" if self.state.I >= 50 else "I0"
        E_code = "E1" if self.state.E >= 50 else "E0"
        return f"{M}{U_code}{I_code}{E_code}"

    def validate_decision(self, decision: Decision) -> bool:
        if not hasattr(decision, 'action_class') or decision.action_class is None:
            return False
        if not hasattr(decision, 'delta_E') or decision.delta_E is None:
            return False
        if not hasattr(decision, 'delta_U') or decision.delta_U is None:
            return False
        if not hasattr(decision, 'delta_I') or decision.delta_I is None:
            return False
        if not hasattr(decision, 'confidence') or decision.confidence is None:
            return False

        if not isinstance(decision.action_class, str) or not decision.action_class:
            return False
        if not isinstance(decision.delta_E, int) or not (-2 <= decision.delta_E <= 2):
            return False
        if not isinstance(decision.delta_U, int) or not (-2 <= decision.delta_U <= 2):
            return False
        if not isinstance(decision.delta_I, int) or not (-2 <= decision.delta_I <= 2):
            return False
        if not isinstance(decision.confidence, (int, float)) or not (0.0 <= decision.confidence <= 1.0):
            return False

        return True

    def parse_json_decision(self, json_str: str) -> Optional[Decision]:
        try:
            data = json.loads(json_str)
            return Decision(
                action_class=data.get("action_class", "M4U0I0E0"),
                delta_E=data.get("delta_E", 0),
                delta_U=data.get("delta_U", 0),
                delta_I=data.get("delta_I", 0),
                reason=data.get("reason", ""),
                confidence=data.get("confidence", 0.0),
                timestamp=time.time()
            )
        except (json.JSONDecodeError, TypeError, ValueError):
            return None

    def apply_debounce(self, decision: Decision) -> Optional[Decision]:
        current_time = time.time()
        time_since_last_action = current_time - self.state.last_action_timestamp

        action_main_class = decision.action_class[0]
        last_main_class = self.state.last_action_class[0]

        if action_main_class == last_main_class:
            self.state.last_action_timestamp = current_time
            self.state.last_action_class = decision.action_class
            return decision

        if time_since_last_action >= self.DEBOUNCE_DURATION:
            self.state.pending_action = None
            self.state.last_action_timestamp = current_time
            self.state.last_action_class = decision.action_class
            return decision

        self.state.pending_action = decision
        return None

    def check_pending_action(self) -> Optional[Decision]:
        if self.state.pending_action is None:
            return None

        current_time = time.time()
        time_since_last_action = current_time - self.state.last_action_timestamp

        if time_since_last_action >= self.DEBOUNCE_DURATION:
            pending = self.state.pending_action
            self.state.pending_action = None
            self.state.last_action_timestamp = current_time
            self.state.last_action_class = pending.action_class
            return pending

        return None

    def fallback(self, error_reason: str = "") -> Decision:
        fallback_decision = Decision(
            action_class=self.state.last_valid_decision.action_class,
            delta_E=0,
            delta_U=0,
            delta_I=0,
            reason=f"Fallback: {error_reason}" if error_reason else "Fallback to last valid decision",
            confidence=1.0,
            timestamp=time.time()
        )
        return fallback_decision

    def process(self, json_str: str = "") -> dict:
        current_time = time.time()
        
        if self.state.last_action_timestamp == 0.0:
            elapsed_time = 0.0
        else:
            elapsed_time = current_time - self.state.last_action_timestamp

        if elapsed_time > 0:
            self.decay_to_baseline(elapsed_time)

        pending_action = self.check_pending_action()
        if pending_action:
            self.update_eui(pending_action)
            self.state.last_valid_decision = pending_action
            return {
                "action_class": pending_action.action_class,
                "E": self.state.E,
                "U": self.state.U,
                "I": self.state.I,
                "reason": pending_action.reason,
                "confidence": pending_action.confidence,
                "source": "pending_action"
            }

        if not json_str:
            mapped_class = self.map_eui_to_action_class()
            rest_decision = Decision(
                action_class=mapped_class,
                delta_E=0,
                delta_U=0,
                delta_I=0,
                reason="No input, maintaining current state with decay",
                confidence=0.5,
                timestamp=current_time
            )
            self.state.last_action_class = mapped_class
            self.state.last_action_timestamp = current_time
            return {
                "action_class": mapped_class,
                "E": self.state.E,
                "U": self.state.U,
                "I": self.state.I,
                "reason": rest_decision.reason,
                "confidence": rest_decision.confidence,
                "source": "no_input"
            }

        parsed_decision = self.parse_json_decision(json_str)
        if parsed_decision is None:
            fallback = self.fallback("JSON parse failed")
            return {
                "action_class": fallback.action_class,
                "E": self.state.E,
                "U": self.state.U,
                "I": self.state.I,
                "reason": fallback.reason,
                "confidence": fallback.confidence,
                "source": "fallback_json_parse"
            }

        if not self.validate_decision(parsed_decision):
            fallback = self.fallback("Decision validation failed")
            return {
                "action_class": fallback.action_class,
                "E": self.state.E,
                "U": self.state.U,
                "I": self.state.I,
                "reason": fallback.reason,
                "confidence": fallback.confidence,
                "source": "fallback_validation"
            }

        debounced_decision = self.apply_debounce(parsed_decision)
        if debounced_decision is None:
            mapped_class = self.map_eui_to_action_class()
            return {
                "action_class": mapped_class,
                "E": self.state.E,
                "U": self.state.U,
                "I": self.state.I,
                "reason": "Debounce active, maintaining current action",
                "confidence": parsed_decision.confidence,
                "source": "debounce"
            }

        self.update_eui(debounced_decision)
        self.state.last_valid_decision = debounced_decision

        return {
            "action_class": debounced_decision.action_class,
            "E": self.state.E,
            "U": self.state.U,
            "I": self.state.I,
            "reason": debounced_decision.reason,
            "confidence": debounced_decision.confidence,
            "source": "new_decision"
        }

    def get_state(self) -> dict:
        return {
            "E": self.state.E,
            "U": self.state.U,
            "I": self.state.I,
            "last_action_class": self.state.last_action_class,
            "last_action_timestamp": self.state.last_action_timestamp,
            "has_pending_action": self.state.pending_action is not None
        }

    def reset(self):
        self.state = EUIState()
        self.state.last_valid_decision = self.DEFAULT_REST


if __name__ == "__main__":
    engine = EUIEngine()
    
    test_cases = [
        '{"action_class":"M2U0I1E1","delta_E":2,"delta_U":0,"delta_I":2,"reason":"用户微笑呼唤","confidence":0.9}',
        '{"action_class":"M3U0I1E1","delta_E":1,"delta_U":-1,"delta_I":1,"reason":"用户抚摸邦布","confidence":0.85}',
        '{"action_class":"M1U1I1E0","delta_E":0,"delta_U":1,"delta_I":1,"reason":"害羞偷看","confidence":0.7}',
        'invalid json',
        '{"action_class":"M4U0I0E0","delta_E":0,"delta_U":0,"delta_I":0,"reason":"休息","confidence":1.0}'
    ]

    print("=== Initial State ===")
    print(engine.get_state())
    print()

    for i, test_input in enumerate(test_cases):
        print(f"=== Test {i+1}: {test_input[:50]}... ===")
        result = engine.process(test_input)
        print(f"Result: {result}")
        print(f"State: {engine.get_state()}")
        print()

    print("=== Testing decay (2 seconds later) ===")
    time.sleep(2)
    result = engine.process()
    print(f"Result after decay: {result}")
    print(f"State: {engine.get_state()}")