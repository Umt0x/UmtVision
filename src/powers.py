"""One power for each stone, each called with its own hand sign held for a moment."""

import numpy as np


HOLD = .45
# id: (name, stone index in effects.STONES, sign)
POWERS = {
    1: ("Güç", 1, "yumruk"),
    2: ("Uzay", 2, "zafer işareti"),
    3: ("Gerçeklik", 3, "başparmak + yüzük"),
    4: ("Ruh", 4, "başparmak + serçe"),
    5: ("Zaman", 0, "başparmak yukarı"),
    6: ("Zihin", 5, "başparmak + işaret"),
}


def sign(points, up):
    """Which power this hand is asking for, or 0."""
    size = max(np.linalg.norm(points[0] - points[9]), np.linalg.norm(points[5] - points[17]), 1.0)
    gap = lambda tip: np.linalg.norm(points[4, :2] - points[tip, :2]) / size
    index, middle, ring, little = up[1:]
    if gap(8) < .22 and middle and ring and little:
        return 6
    if gap(16) < .25 and index and middle and little:
        return 3
    if gap(20) < .27 and index and middle and ring:
        return 4
    if index and middle and not ring and not little and np.linalg.norm(points[8, :2] - points[12, :2]) > size * .3:
        return 2
    # In a fist the finger tips fold back inside the knuckles; a claw keeps them beyond.
    if not up[1:].any() and all(np.linalg.norm(points[k + 3, :2] - points[0, :2]) < np.linalg.norm(points[k, :2] - points[0, :2]) * 1.08
                              for k in (5, 9, 13, 17)):
        thumb = points[4, :2] - points[2, :2]
        raised = -thumb[1] > size * .3 and abs(thumb[0]) < -thumb[1] and points[4, 1] < points[5, 1] - size * .15
        return 5 if raised else 1      # a snap keeps the middle finger out, so it is never a fist
    return 0


def near_face(point, face):
    """Hands at the face are touching it, not casting anything."""
    if face is None:
        return False
    low, high = face.points[:, :2].min(axis=0), face.points[:, :2].max(axis=0)
    pad = (high - low) * .22
    return bool(np.all(point[:2] > low - pad) and np.all(point[:2] < high + pad))


class Powers:
    def __init__(self):
        self.asked = 0
        self.held = 0.0
        self.active = 0
        self.level = 0.0
        self.center = np.zeros(2)

    def update(self, dt, hands):
        """`hands` is [(21x3 points, fingers up)] that may cast. Returns True when a power starts."""
        found = [(sign(points, up), points) for points, up in hands]
        asked, points = next(((s, p) for s, p in found if s), (0, None))
        self.held = self.held + dt if asked and asked == self.asked else 0.0
        self.asked = asked
        started = False
        if asked and self.held >= HOLD:
            started = self.active != asked
            self.active = asked
            self.center = points[9, :2].copy()
        wanted = bool(asked) and self.active == asked
        self.level = float(np.clip(self.level + dt * (3 if wanted else -4), 0, 1))
        if self.level == 0:
            self.active = 0
        return started
