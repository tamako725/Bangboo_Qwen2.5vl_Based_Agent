"""Gate cloud ASR forwarding by eye contact observed during one utterance."""

from __future__ import annotations

import threading


class EyeContactDuringSpeechGate:
    def __init__(self):
        self._lock = threading.Lock()
        self._speech_active = False
        self._had_eye_contact = False

    def observe_speech(self, detected, primary_user_detected=False, eye_contact=False):
        """Return the completed utterance's eligibility on the falling edge."""
        detected = bool(detected)
        with self._lock:
            if detected:
                if not self._speech_active:
                    self._speech_active = True
                    self._had_eye_contact = False
                if primary_user_detected and eye_contact:
                    self._had_eye_contact = True
                return None
            if not self._speech_active:
                return None
            eligible = self._had_eye_contact
            self._speech_active = False
            self._had_eye_contact = False
            return eligible

    def observe_vision(self, primary_user_detected=False, eye_contact=False):
        with self._lock:
            if self._speech_active and primary_user_detected and eye_contact:
                self._had_eye_contact = True
