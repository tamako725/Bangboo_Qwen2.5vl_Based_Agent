"""Small testable state machine for optional cloud enhancement."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CloudResilienceState:
    retry_interval_seconds: float = 120.0
    mode: str = "probing"
    next_probe_at: float = 0.0
    last_error: str = ""
    consecutive_failures: int = 0

    def should_probe(self, now):
        return now >= self.next_probe_at

    def connected(self, now):
        self.mode = "enhanced"
        self.next_probe_at = now
        self.last_error = ""
        self.consecutive_failures = 0

    def failed(self, now, error):
        self.mode = "local_only"
        self.next_probe_at = now + self.retry_interval_seconds
        self.last_error = str(error)
        self.consecutive_failures += 1

    def probing(self):
        self.mode = "probing"

    def seconds_until_probe(self, now):
        return max(0.0, self.next_probe_at - now)

    def snapshot(self, now):
        return {
            "mode": self.mode,
            "retry_in_seconds": round(self.seconds_until_probe(now), 1),
            "consecutive_failures": self.consecutive_failures,
            "last_error": self.last_error,
        }
