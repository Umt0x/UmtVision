"""Visual snap detection from the thumb, middle fingertip and palm."""

from dataclasses import dataclass
from math import hypot


@dataclass
class Pinch:
    start: int
    last: int
    reach: float
    ready: bool = False


class SnapDetector:
    def __init__(self):
        self.pinches = {}
        self.cooldown_until = 0

    def update(self, tracks, now_ms):
        """Return (armed hand IDs, snap position or None). Keep the gesture tied to one hand ID."""
        if now_ms < self.cooldown_until:
            return (), None
        self.pinches = {key: value for key, value in self.pinches.items()
                        if now_ms - value.last <= 320}
        armed = []
        for track in tracks:
            p = track.raw
            scale = max(hypot(*(p[0, :2] - p[9, :2])), hypot(*(p[5, :2] - p[17, :2])))
            if scale < 22:
                continue
            distance = hypot(*(p[4, :2] - p[12, :2])) / scale
            reach = hypot(*(p[0, :2] - p[12, :2])) / scale
            depth_gap = abs(p[4, 2] - p[12, 2]) / scale
            hold = self.pinches.get(track.id)
            # Reject a closed fist and apparent 2D contact between distant fingers.
            bones = sum(hypot(*(p[a, :2] - p[b, :2])) for a, b in ((5, 6), (6, 7), (7, 8)))
            straight = hypot(*(p[5, :2] - p[8, :2])) / max(bones, 1e-6)
            if distance < 0.28 and depth_gap < 0.48 and reach > 0.80 and (straight > 0.84 or hold is not None and hold.ready):
                if hold is None:
                    hold = self.pinches[track.id] = Pinch(now_ms, now_ms, reach)
                hold.last = now_ms
                hold.reach = reach
                hold.ready = now_ms - hold.start >= 130
            elif hold is not None and distance > 0.43:
                elapsed = now_ms - hold.last
                # A snap folds the middle finger toward the wrist. Opening a
                # pinch or translating the whole hand should not blank the view.
                landing = hypot(*(p[12, :2] - (p[0, :2] + p[5, :2]) / 2)) / scale
                index_out = hypot(*(p[0, :2] - p[8, :2])) / scale > 0.75
                if (hold.ready and elapsed <= 200 and landing < 0.8 and index_out
                        and hold.reach - reach > max(0.25, elapsed * 0.0015)):
                    self.pinches.clear()
                    self.cooldown_until = now_ms + 2000
                    return (), (p[4, :2] + p[12, :2]) / 2
                if reach > hold.reach + 0.10 or elapsed > 160:
                    self.pinches.pop(track.id)
                    continue
            if hold is not None and hold.ready:
                armed.append(track.id)
        return tuple(armed), None


FLASH_SECONDS = 2.6


def flash(elapsed):
    """Return (reach of the white wave, how much of the picture has re-formed), both 0-1."""
    if not 0 <= elapsed < FLASH_SECONDS:
        return 0.0, 1.0
    reach = min(1.0, elapsed / 0.26)
    back = min(1.0, max(0.0, (elapsed - 0.95) / (FLASH_SECONDS - 0.95)))
    return 1 - (1 - reach) ** 2, back * back * (3 - 2 * back)
