"""Turn raw face landmarks into a steady head pose, a gaze direction and lip measurements."""

from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np


CANON = np.load(Path(__file__).resolve().parent.parent / "assets" / "face.npz")
SHAPE = CANON["v"]                       # canonical face in centimetres, y up, z to camera
TRIANGLES = CANON["tri"]

# Points that stay put on the bone while the mouth, brows and eyelids move.
RIGID = np.array([10, 338, 297, 332, 109, 67, 103, 151, 9, 8, 168, 6, 197, 195, 5,
                  33, 133, 362, 263, 127, 356, 234, 454, 162, 389])
RIGID_SHAPE = SHAPE[RIGID]
PROFILE = np.array([10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 2, 33, 133, 362, 263])

OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
BROWS = ([46, 53, 52, 65, 55, 107, 66, 105, 63, 70], [276, 283, 282, 295, 285, 336, 296, 334, 293, 300])
NOSE = ([168, 6, 197, 195, 5, 4], [48, 64, 98, 97, 2, 326, 327, 294, 278])
EYES = ([33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
        [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249])
IRIS = (468, 473)
OUTER_LIP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
INNER_LIP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
CORNERS = ((33, 133), (362, 263))        # each pair runs left to right in the image


@dataclass
class Face:
    moment: float
    points: np.ndarray                   # 478 x 3 pixels, z grows away from the camera
    velocity: np.ndarray
    rotation: np.ndarray                 # canonical axes -> image axes (x right, y up, z to camera)
    scale: float                         # pixels per centimetre
    origin: np.ndarray                   # image position (y up) of the canonical origin
    jaw: float                           # radians
    gaze: np.ndarray                     # unit vector, x right, y down, z to the camera
    data: dict = field(default_factory=dict)

    def moved(self, ahead):
        step = self.velocity * ahead
        flipped = step * (1, -1, -1)
        return replace(self, points=self.points + step, origin=self.origin + flipped)


def fit(shape, target):
    """Similarity transform between two point sets (Umeyama)."""
    middle, center = shape.mean(axis=0), target.mean(axis=0)
    u, d, vt = np.linalg.svd((target - center).T @ (shape - middle))
    sign = np.array((1, 1, np.sign(np.linalg.det(u @ vt))))
    rotation = (u * sign) @ vt
    scale = (d * sign).sum() / ((shape - middle) ** 2).sum()
    return rotation, scale, center - scale * rotation @ middle


def fit_flat(shape, target):
    """Pose from image positions only, for landmarks whose depth cannot be trusted.

    Also returns how evenly both image axes were explained: near 1 for a real head.
    """
    middle, center = shape.mean(axis=0), target.mean(axis=0)
    matrix = np.linalg.lstsq(shape - middle, target - center, rcond=None)[0].T
    u, d, vt = np.linalg.svd(matrix, full_matrices=False)
    rotation = u @ vt
    rotation = np.vstack((rotation, np.cross(*rotation)))
    scale = d.mean()
    origin = np.append(center, 0.0) - scale * rotation @ middle
    return rotation, scale, origin, d[1] / max(d[0], 1e-6)


def fit_pose(points):
    """Canonical face to pixels, with y up and z to the camera."""
    target = points * (1, -1, -1)
    rotation, scale, origin = fit(RIGID_SHAPE, target[RIGID])
    # In side views the model squeezes the cheek and ear. Settle size and place on the profile.
    turned = (rotation @ SHAPE[PROFILE].T).T[:, :2]
    flat = target[PROFILE, :2]
    local = turned - turned.mean(axis=0)
    scale = float(np.clip((local * (flat - flat.mean(axis=0))).sum() / (local ** 2).sum(), scale, scale * 1.2))
    origin[:2] = flat.mean(axis=0) - scale * turned.mean(axis=0)
    return rotation, scale, origin


def angles(rotation):
    """Head yaw, pitch and roll in degrees."""
    forward = rotation[:, 2]
    yaw = np.degrees(np.arctan2(forward[0], forward[2]))
    pitch = np.degrees(np.arcsin(np.clip(forward[1], -1, 1)))
    roll = np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))
    return yaw, pitch, roll


def compass(x, y, limit=0.16):
    """Direction words for an image-space vector. x is mirrored by the caller when needed."""
    vertical = "yukarı" if y < -limit else "aşağı" if y > limit else ""
    side = "sağ" if x > limit else "sol" if x < -limit else ""
    return " ".join(part for part in (side, vertical) if part) or "kamera"


def expression(s):
    smile = (s["mouthSmileLeft"] + s["mouthSmileRight"]) / 2
    frown = (s["mouthFrownLeft"] + s["mouthFrownRight"]) / 2
    brow_down = (s["browDownLeft"] + s["browDownRight"]) / 2
    wide = (s["eyeWideLeft"] + s["eyeWideRight"]) / 2
    if s["jawOpen"] > .30 and (s["browInnerUp"] > .35 or wide > .25):
        return "Şaşkın"
    if smile > .40:
        return "Mutlu"
    if brow_down > .45:
        return "Kızgın"
    if frown > .25 or (s["browInnerUp"] > .55 and smile < .1):
        return "Üzgün"
    return "Sakin"


class FaceTrack:
    def __init__(self):
        self.previous = None
        self.gaze = np.array((0.0, 0.0, 1.0))
        self.closed = False
        self.blinks = 0
        self.lips = deque(maxlen=60)
        self.speaking = 0.0

    def smooth(self, points, moment):
        if self.previous is None or not 0 < moment - self.previous[0] < 0.5:
            self.previous = (moment, points, np.zeros(3))
            return self.previous
        before, old, drift = self.previous
        elapsed = moment - before
        size = max(np.linalg.norm(points[234, :2] - points[454, :2]), 20)
        shift = (points - old)[RIGID].mean(axis=0)
        # Head motion and facial movement are filtered separately.
        head = np.clip(0.35 + np.linalg.norm(shift[:2]) / size * 14, 0.35, 0.95)
        local = points - old - shift
        amount = np.linalg.norm(local[:, :2], axis=1, keepdims=True) / size
        weight = np.clip(0.38 + amount * 26, 0.38, 0.95)
        points = old + head * shift + weight * local
        drift = drift + 0.5 * (head * shift / elapsed - drift)
        self.previous = (moment, points, drift)
        return self.previous

    def look(self, points, rotation, s, elapsed):
        """Gaze from where each iris sits between the eye corners, turned by the head."""
        side = 0.0
        for (left, right), iris in zip(CORNERS, IRIS):
            axis = points[right, :2] - points[left, :2]
            side += (points[iris, :2] - points[left, :2]) @ axis / max(axis @ axis, 1) - 0.5
        side = np.clip(side / 2 * 2.9, -.85, .85)
        up = (s["eyeLookUpLeft"] + s["eyeLookUpRight"] - s["eyeLookDownLeft"] - s["eyeLookDownRight"]) / 2
        up = np.clip(up * .72 + .06, -.7, .7)
        local = np.array((side, up, np.sqrt(max(.05, 1 - side * side - up * up))))
        target = rotation @ local * (1, -1, 1)
        change = np.linalg.norm(target - self.gaze)
        weight = 1 - np.exp(-elapsed * np.clip(5 + change * 40, 5, 26))
        gaze = self.gaze + weight * (target - self.gaze)
        self.gaze = gaze / max(np.linalg.norm(gaze), 1e-6)
        return self.gaze

    def update(self, result, moment, shape):
        if not result.face_landmarks:
            self.previous = None
            self.closed = False
            return None
        height, width = shape[:2]
        raw = np.array([(p.x * width, p.y * height, p.z * width) for p in result.face_landmarks[0]])
        if len(raw) < 478 or not np.isfinite(raw).all():
            return None
        elapsed = min(moment - self.previous[0], .2) if self.previous else .2
        _, points, velocity = self.smooth(raw, moment)
        rotation, scale, origin = fit_pose(points)
        s = {item.category_name: item.score for item in result.face_blendshapes[0]}

        blink = (s["eyeBlinkLeft"] + s["eyeBlinkRight"]) / 2
        if self.closed and blink < .35:
            self.closed = False
        elif not self.closed and blink > .55:
            self.closed = True
            self.blinks += 1
        gaze = self.gaze if blink > .5 else self.look(points, rotation, s, elapsed)

        gap = np.linalg.norm(points[13] - points[14]) / scale
        gap = max(0.0, gap - .12)
        wide = np.linalg.norm(points[61] - points[291]) / scale
        open_ = float(np.clip(gap / 4.2, 0, 1))
        self.lips.append((moment, open_))
        recent = np.array([value for when, value in self.lips if moment - when < .9])
        moving = 0.0
        if len(recent) > 5:
            turns = np.count_nonzero(np.diff(np.sign(np.diff(recent[np.r_[True, np.abs(np.diff(recent)) > .008]]))))
            moving = float(np.clip(recent.std() * 12, 0, 1)) * (turns >= 2)
        self.speaking += .3 * (moving - self.speaking)
        smile = (s["mouthSmileLeft"] + s["mouthSmileRight"]) / 2
        pucker = max(s["mouthPucker"], s["mouthFunnel"] * .8)
        if self.speaking > .28:
            state = "Konuşuyor"
        elif open_ > .22:
            state = "Açık"
        elif pucker > .55 and wide < 4.9:
            state = "Öpücük"
        elif smile > .38:
            state = "Gülümsüyor"
        else:
            state = "Kapalı"
        yaw, pitch, roll = angles(rotation)
        data = dict(open=open_, width=wide, gap=gap, smile=smile, pucker=pucker, speaking=self.speaking,
                    lips=state, mood=expression(s), eye_left=1 - s["eyeBlinkLeft"], eye_right=1 - s["eyeBlinkRight"],
                    closed=self.closed, blinks=self.blinks, yaw=yaw, pitch=pitch, roll=roll)
        return Face(moment, points, velocity, rotation, scale, origin,
                    float(np.arctan2(gap * .92, 8.6)), gaze.copy(), data)
