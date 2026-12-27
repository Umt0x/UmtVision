"""Everything that moves: the hand portal, eye beam, lips, stones, sparks and sound cues.

`Effects.update` fills plain arrays (lines, beams, sprites, labels); renderer.py draws them.
Colours are RGB in 0-1.
"""

from collections import deque

import numpy as np

from face_tracking import BROWS, EYES, INNER_LIP, IRIS, NOSE, OUTER_LIP, OVAL, SHAPE, TRIANGLES, compass
from powers import POWERS, Powers, near_face
from snap import FLASH_SECONDS
from song import RISE, Song, flat


PATTERNS = ("Röntgen", "İskelet", "Termal", "Neon", "Matrix", "Çizgi roman", "Kaleydoskop", "Piksel", "Hologram")
BONE_PATTERNS = (0, 1)

ICE = np.array((.46, .84, 1.0))
LIME = np.array((.78, .95, .56))
ROSE = np.array((1.0, .42, .55))
BEAM = np.array((1.0, .20, .16))
ARC = np.array((.50, .66, 1.0))
# Thumb, index, middle, ring, little finger and palm.
STONES = np.array(((.08, 1.0, .34), (.66, .16, 1.0), (.06, .48, 1.0), (1.0, .07, .14), (1.0, .42, .02), (1.0, .84, .08)))
KNUCKLES = np.array((2, 5, 9, 13, 17))
TIPS = np.array((4, 8, 12, 16, 20))
DOT, STAR, HEART, RING = 0, 1, 2, 3
MAX_PARTICLES = 700
PUSH_GROWTH = 1.17                     # a hand this much bigger within PUSH_WINDOW was pushed forward
PUSH_WINDOW = .4
MIN_WIDTH, MIN_HEIGHT = .24, .30       # smallest locked frame, as a share of the picture


def mesh_edges():
    """Unique face-mesh edges with the two triangles that share each of them."""
    owner = {}
    for index, (a, b, c) in enumerate(TRIANGLES):
        for pair in ((a, b), (b, c), (c, a)):
            owner.setdefault(tuple(sorted(pair)), []).append(index)
    edges = np.array(list(owner))
    sides = np.array([(t[0], t[-1]) for t in owner.values()])
    return edges, sides


EDGES, EDGE_SIDES = mesh_edges()
EDGE_HEIGHT = SHAPE[EDGES, 1].mean(axis=1)


def ease(value):
    return value * value * (3 - 2 * value)


def approach(value, target, dt, speed):
    return target + (value - target) * np.exp(-dt * speed)


def hand_size(points):
    return max(np.linalg.norm(points[0] - points[9]), np.linalg.norm(points[5] - points[17]), 1.0)


def fingers_up(points):
    """Which of thumb, index, middle, ring and little finger are stretched out."""
    wrist = points[0]
    reach = np.linalg.norm(points[TIPS] - wrist, axis=1)
    knuckle = np.linalg.norm(points[[2, 6, 10, 14, 18]] - wrist, axis=1)
    up = reach > knuckle * 1.12
    up[0] = np.linalg.norm(points[4] - points[17]) > np.linalg.norm(points[2] - points[17]) * 1.12
    return up


def gesture(points):
    up = fingers_up(points)
    size = hand_size(points)
    if np.linalg.norm(points[4] - points[8]) < size * .25 and up[2:].all():
        return "Tamam"
    names = {(0, 0, 0, 0): "Yumruk", (1, 0, 0, 0): "İşaret", (1, 1, 0, 0): "Zafer",
             (1, 0, 0, 1): "Rock", (1, 1, 1, 1): "Açık el", (1, 1, 1, 0): "Üç"}
    key = tuple(int(v) for v in up[1:])
    if key == (0, 0, 0, 0) and up[0]:
        return "Beğeni"
    if key == (1, 0, 0, 0) and up[0]:
        return "Kare"
    return names.get(key, "Serbest")


class Portal:
    """The frame made with both thumbs and index fingers. Re-opening it changes the pattern."""

    def __init__(self):
        self.quad = None
        self.level = 0.0
        self.active = False
        self.pattern = 0
        self.used = self.pinned = False
        self.top_locked = False
        self.sizes = {}
        self.calm = 0.0
        self.age = 0.0
        self.lost = 0.0
        self.wait = 0.0

    @staticmethod
    def corners(hands):
        tips = np.concatenate([points[[4, 8], :2] for _, _, points in hands])
        center = tips.mean(axis=0)
        order = np.argsort(np.arctan2(*(tips - center).T[::-1]))
        tips = tips[order]
        return np.roll(tips, -int(np.argmin(tips.sum(axis=1))), axis=0)

    @staticmethod
    def area(quad):
        x, y = quad.T
        return abs((x * np.roll(y, -1) - y * np.roll(x, -1)).sum()) / 2

    def update(self, hands, size, dt, enabled):
        """Returns 'open', 'close' or None."""
        event = None
        ready = quad = None
        if not enabled:
            self.pinned = self.top_locked = False
        pushed = self.pushed(hands, dt)
        self.age = self.age + dt if self.active else 0.0
        if pushed and self.active and self.age > .7:
            if self.pinned:
                # Only a push made with the frame gesture lets a locked frame go.
                if len(hands) == 2 and all(fingers_up(p)[2:].sum() == 0 for _, _, p in hands):
                    self.pinned = False
                    return "next"
            elif self.top_locked:
                self.top_locked, self.pinned = False, True
                return "next"
            elif self.quad is not None:
                self.lock_top(size)
                return "next"
        if self.pinned or self.top_locked:   # locked sides stay, hands or not
            if self.top_locked and hands:
                low = max(points[8, 1] for _, _, points in hands)
                top = self.quad[:2, 1].max()
                low = float(np.clip(low, top + size[1] * MIN_HEIGHT, size[1] - 4))
                self.quad[2:, 1] = approach(self.quad[2:, 1], low, dt, 14)
            self.level = float(np.clip(self.level + dt * 5.5, 0, 1))
            return event
        if enabled and len(hands) == 2:
            quad = self.corners(hands)
            sizes = [hand_size(points) for _, _, points in hands]
            spread = [np.linalg.norm(points[4, :2] - points[8, :2]) / s for (_, _, points), s in zip(hands, sizes)]
            area = self.area(quad) / (np.mean(sizes) ** 2)
            folded = [np.count_nonzero(~fingers_up(points)[2:]) for _, _, points in hands]
            if self.active:
                ready = min(spread) > .28 and area > .22 and max(folded) >= 1
            else:
                ready = min(spread) > .48 and area > .45 and min(folded) >= 2
        if self.active:
            self.lost = 0.0 if ready else self.lost + dt
            if self.lost > .28:
                self.active = False
                event = "close"
        else:
            # Ask for a short steady hold so that passing hands do not open it.
            self.wait = self.wait + dt if ready else 0.0
            if self.wait > .10:
                self.active = True
                self.lost = self.wait = 0.0
                if self.used:
                    self.pattern = (self.pattern + 1) % len(PATTERNS)
                self.used = True
                self.quad = quad
                event = "open"
        if self.active and ready:
            self.quad = quad if self.quad is None else approach(self.quad, quad, dt, 38)
        self.level = float(np.clip(self.level + dt * (5.5 if self.active else -7), 0, 1))
        return event

    def pushed(self, hands, dt):
        """True once when a hand comes quickly towards the camera."""
        self.calm = max(0.0, self.calm - dt)
        result = False
        seen = {}
        for key, _, points in hands:
            history = [(age + dt, s) for age, s in self.sizes.get(key, []) if age + dt <= PUSH_WINDOW]
            now = hand_size(points)
            if history and now > min(s for _, s in history) * PUSH_GROWTH and self.calm == 0:
                result = True
            seen[key] = history + [(0.0, now)]
        self.sizes = seen
        if result:
            self.calm = 1.0
            self.sizes = {}
        return result

    def lock_top(self, size):
        """Keep the upper side where it is, widened if the frame is very small."""
        left, right = self.quad[[0, 3], 0].mean(), self.quad[[1, 2], 0].mean()
        middle = (left + right) / 2
        half = max(right - left, size[0] * MIN_WIDTH) / 2
        middle = float(np.clip(middle, half + 4, size[0] - half - 4))
        top = float(np.clip(self.quad[:2, 1].mean(), 4, size[1] * (1 - MIN_HEIGHT) - 4))
        low = max(self.quad[2:, 1].mean(), top + size[1] * MIN_HEIGHT)
        self.quad = np.array(((middle - half, top), (middle + half, top), (middle + half, low), (middle - half, low)))
        self.top_locked = True

    def shown(self):
        """The visible quad, growing out of its centre while it opens."""
        if self.quad is None or self.level <= 0:
            return None
        center = self.quad.mean(axis=0)
        return center + (self.quad - center) * ease(self.level)


class Particles:
    def __init__(self):
        self.data = np.zeros((0, 12))          # x y vx vy age life size r g b kind gravity
        self.random = np.random.default_rng(3)

    def add(self, position, velocity, life, size, color, kind=DOT, gravity=0.0):
        position = np.atleast_2d(position)
        n = len(position)
        block = np.zeros((n, 12))
        block[:, 0:2] = position
        block[:, 2:4] = velocity
        block[:, 5] = life
        block[:, 6] = size
        block[:, 7:10] = color
        block[:, 10] = kind
        block[:, 11] = gravity
        self.data = np.concatenate((self.data, block))[-MAX_PARTICLES:]

    def burst(self, center, count, speed, life, size, color, kind=DOT, gravity=0.0):
        r = self.random
        angle = r.uniform(0, 2 * np.pi, count)
        fast = speed * r.uniform(.15, 1, count) ** 1.4
        velocity = np.stack((np.cos(angle) * fast, np.sin(angle) * fast), -1)
        self.add(np.repeat(np.atleast_2d(center), count, 0) if np.ndim(center) == 1 else center,
                 velocity, life * r.uniform(.4, 1, count), size * r.uniform(.4, 1, count), color, kind, gravity)

    def update(self, dt):
        d = self.data
        if not len(d):
            return
        d[:, 4] += dt
        d[:, 2:4] *= np.exp(-dt * 1.7)
        d[:, 3] += d[:, 11] * dt
        d[:, 0:2] += d[:, 2:4] * dt
        self.data = d[d[:, 4] < d[:, 5]]

    def sprites(self):
        d = self.data
        if not len(d):
            return np.zeros((0, 8))
        t = d[:, 4] / d[:, 5]
        fade = np.minimum(1, t * 12) * (1 - t) ** 1.3
        grow = np.where(d[:, 10] == RING, .2 + t * 1.6, 1 - .45 * t)
        return np.column_stack((d[:, 0:2], d[:, 6] * grow, d[:, 7:10], fade, d[:, 10]))


class Canvas:
    """Collects one frame of drawing."""

    def __init__(self):
        self.lines, self.beams, self.sprites, self.labels, self.gems = [], [], [], [], []
        self.fade = 1.0

    def segments(self, a, b, width, color, alpha=1.0):
        a = np.asarray(a, float)
        row = np.empty((len(a), 9))
        row[:, 0:2], row[:, 2:4], row[:, 4] = a[:, :2], np.asarray(b)[:, :2], width
        row[:, 5:8], row[:, 8] = color, np.asarray(alpha) * self.fade
        self.lines.append(row)

    def path(self, points, width, color, alpha=1.0, closed=False):
        points = np.asarray(points)
        if closed:
            points = np.concatenate((points, points[:1]))
        if np.ndim(alpha):
            alpha = np.asarray(alpha)[:len(points) - 1]
        self.segments(points[:-1], points[1:], width, color, alpha)

    def sprite(self, position, size, color, alpha=1.0, kind=DOT):
        position = np.atleast_2d(position)[:, :2]
        row = np.empty((len(position), 8))
        row[:, 0:2], row[:, 2], row[:, 3:6], row[:, 6], row[:, 7] = position, size, color, np.asarray(alpha) * self.fade, kind
        self.sprites.append(row)

    def beam(self, a, b, start, end, color, alpha):
        self.beams.append((*a, *b, start, end, *color, alpha))

    def label(self, text, position, size=17, color=(1, 1, 1), alpha=1.0, anchor=(.5, .5), plate=True):
        self.labels.append((text, tuple(position), size, tuple(color), alpha, anchor, plate))


class Effects:
    def __init__(self):
        self.portal = Portal()
        self.particles = Particles()
        self.random = np.random.default_rng(7)
        self.cues = []
        self.loops = dict(portal=0.0, beam=0.0, charge=0.0, arc=0.0)
        self.beam_level = self.arc_level = 0.0
        self.charge = {}
        self.was_armed = False
        self.target = None
        self.looking = "—"
        self.gestures = []
        self.trails = {}
        self.waves = deque(maxlen=8)
        self.next_wave = self.next_heart = 0.0
        self.snap_at = -99.0
        self.snap_center = np.zeros(2)
        self.time = 0.0
        self.face_key = self.face_art = self.face = None
        self.song = Song()
        self.powers = Powers()

    # ---------------------------------------------------------------- events
    def snap(self, now, center, size):
        if now - self.snap_at < FLASH_SECONDS or (center is not None and near_face(center, self.face)):
            return
        self.snap_at = now
        self.snap_center = np.array(size) / 2 if center is None else np.asarray(center, float)
        self.cues.append("snap")
        for color in STONES:
            self.particles.burst(self.snap_center, 26, size[0] * .85, 1.5, 11, color, STAR, 120)

    def snap_age(self, now):
        age = now - self.snap_at
        return age if age < FLASH_SECONDS else -1.0

    def toggle_pin(self, size):
        """Lock the hand frame in place; without one, open a frame in the middle."""
        portal = self.portal
        portal.pinned = not (portal.pinned or portal.top_locked)
        portal.top_locked = False
        if portal.pinned and not portal.active:
            (w, h), portal.active, portal.used = size, True, True
            portal.quad = np.array(((w * .28, h * .2), (w * .72, h * .2), (w * .72, h * .8), (w * .28, h * .8)))
            self.cues.append("open")
        else:
            self.cues.append("next")

    def next_pattern(self, step=1):
        self.set_pattern(self.portal.pattern + step)

    def set_pattern(self, index):
        self.portal.pattern = index % len(PATTERNS)
        self.portal.used = False
        self.cues.append("next")

    def wants_pose(self, layers, hands):
        if "body" in layers:
            return True
        return "portal" in layers and self.portal.pattern in BONE_PATTERNS and (self.portal.active or len(hands) == 2)

    # ---------------------------------------------------------------- frame
    def update(self, now, dt, hands, face, armed, layers, size):
        self.time = now
        canvas = Canvas()
        width, height = size
        unit = width / 1280
        self.gestures = [gesture(points) for _, _, points in hands]
        self.face = face

        event = self.portal.update(hands, size, dt, "portal" in layers)
        if event:
            self.cues.append(event)
        if event == "open":
            self.particles.burst(self.portal.quad, 4, 260 * unit, .7, 9 * unit, ICE, STAR)
            for corner in self.portal.quad:
                self.particles.burst(corner, 12, 320 * unit, .7, 8 * unit, ICE, STAR)
        self.draw_portal(canvas, dt, unit)

        if face is not None:
            # Step back while the hand frame is open so that its picture stays clear.
            canvas.fade = 1.0 if self.portal.pinned else 1 - .88 * self.portal.level
            # The same face is shown until the next camera picture arrives; draw it once.
            key = (face.moment, tuple(face.points[1, :2]), layers, canvas.fade)
            if key != self.face_key:
                self.face_key, self.face_art = key, Canvas()
                self.face_art.fade = canvas.fade
                self.draw_face(self.face_art, face, layers, unit)
                if "lips" in layers:
                    self.draw_lips(self.face_art, face, unit)
            canvas.lines += self.face_art.lines
            canvas.sprites += self.face_art.sprites
            if "lips" in layers:
                self.lip_events(canvas, face, now, unit)
            canvas.fade = 1.0
        self.draw_beam(canvas, face, dt, "beam" in layers, size, unit)

        if "stones" in layers:
            free = [(key, label, points) for key, label, points in hands if not near_face(points[9], face)]
            self.draw_stones(canvas, hands, [key for key, _, _ in free if key in armed], dt, unit)
            busy = self.portal.active and not self.portal.pinned or len(free) == 2 and self.portal.level > 0
            self.cast(canvas, [] if busy else [(p, fingers_up(p)) for _, _, p in free], dt, unit)
        else:
            self.loops["charge"] = 0.0
            self.powers.level, self.powers.active = 0.0, 0
        if "sparks" in layers:
            self.draw_arcs(canvas, hands, dt, size, unit)
            self.draw_trails(canvas, hands, now, unit)
        else:
            self.loops["arc"] = 0.0
            self.trails.clear()
        if "song" in layers:
            self.draw_song(canvas, hands, now, dt, unit)
        else:
            self.song.playing, self.song.rising = False, []

        age = self.snap_age(now)
        if .9 < age < 2.1:
            # Bright dust drifts off while the picture comes back.
            spots = self.random.uniform((0, 0), size, (3, 2))
            tint = STONES[self.random.integers(0, 6, 3)]
            self.particles.add(spots, self.random.normal(0, 40, (3, 2)) - (0, 60), 1.0, 7 * unit, tint, DOT, -60)
        self.particles.update(dt)
        canvas.sprites.append(self.particles.sprites())
        return canvas

    # ---------------------------------------------------------------- portal
    def draw_portal(self, canvas, dt, unit):
        quad = self.portal.shown()
        level = self.portal.level
        self.loops["portal"] = 0.0 if self.portal.pinned else ease(level) * .5
        if quad is None:
            return
        glow = ICE * .75 + .25
        canvas.path(quad, 2.6 * unit, glow, .95 * level, closed=True)
        for a, b in zip(quad, np.roll(quad, -1, axis=0)):
            length = np.linalg.norm(b - a)
            canvas.path(self.bolt(a, b, 5 * unit, max(5, int(length / (22 * unit)))), 1.2 * unit, ICE, .6 * level)
            # Heavier brackets hug the corners.
            for start, end in ((a, b), (b, a)):
                canvas.segments([start], [start + (end - start) * min(.2, 60 * unit / max(length, 1))],
                                5.5 * unit, glow, .9 * level)
        canvas.sprite(quad, 26 * unit, ICE, .8 * level, STAR)
        if self.random.random() < dt * 45:
            i = self.random.integers(4)
            spot = quad[i] + (quad[(i + 1) % 4] - quad[i]) * self.random.random()
            out = spot - quad.mean(axis=0)
            self.particles.add(spot, out / max(np.linalg.norm(out), 1) * 70 * unit, .8, 6 * unit, ICE)
        lowest = quad[np.argsort(quad[:, 1])[-2:]].mean(axis=0)
        name = PATTERNS[self.portal.pattern]
        if self.portal.top_locked:
            name = "Üst kenar sabit: alt kenarı indir, sonra elini ileri it"
        canvas.label(name, lowest + (0, 30 * unit), 19, glow, level)

    def bolt(self, a, b, jitter, count):
        t = np.linspace(0, 1, count)
        side = np.array((-(b - a)[1], (b - a)[0])) / max(np.linalg.norm(b - a), 1)
        # Broad bends with ever finer crackle on top, pinned at both ends.
        shake = sum(np.interp(t, np.linspace(0, 1, knots), self.random.normal(0, size, knots))
                    for knots, size in ((4, .8), (9, .42), (max(count // 2, 3), .24)))
        return a + (b - a) * t[:, None] + side * (shake * np.sin(t * np.pi) ** .6 * jitter)[:, None]

    # ---------------------------------------------------------------- face
    def draw_face(self, canvas, face, layers, unit):
        p = face.points[:, :2]
        line = max(1.0, 1.25 * unit)
        if "face" in layers:
            corners = p[TRIANGLES]
            u, v = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
            turned = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            front = turned * np.sign(np.median(turned)) > 0
            seen = front[EDGE_SIDES].any(axis=1)
            # A band of light sweeps slowly over the head.
            sweep = 10.5 - ((self.time * 7) % 34)
            band = np.exp(-((EDGE_HEIGHT - sweep) / 1.1) ** 2)
            alpha = (.13 + .62 * band)[seen]
            edges = EDGES[seen]
            canvas.segments(p[edges[:, 0]], p[edges[:, 1]], line * .8, ICE, alpha)
            canvas.path(p[OVAL], line * 1.5, ICE, .72, closed=True)
            for brow in BROWS:
                canvas.path(p[brow], line * 1.2, ICE, .62, closed=True)
            for part in NOSE:
                canvas.path(p[part], line * 1.3, ICE, .55)
        if "eyes" in layers:
            for index, (lids, iris) in enumerate(zip(EYES, IRIS)):
                self.draw_eye(canvas, p, lids, iris, face.data["eye_left" if index else "eye_right"], line)
        if "head" in layers:
            self.draw_head(canvas, face, line, unit)

    def draw_eye(self, canvas, p, lids, iris, opened, line):
        canvas.path(p[lids], line * 1.3, LIME, .85, closed=True)
        if opened < .42:
            return
        center = p[iris]
        radius = np.linalg.norm(p[iris + 1] - p[iris + 3]) / 2
        turn = np.linspace(0, 2 * np.pi, 25)
        circle = np.stack((np.cos(turn), np.sin(turn)), -1)
        canvas.path(center + circle * radius, line * 1.3, LIME * .6 + .4, .95)
        spin = self.time * 1.6
        for part in range(3):
            arc = np.linspace(0, 1.25, 8) + spin + part * 2 * np.pi / 3
            canvas.path(center + np.stack((np.cos(arc), np.sin(arc)), -1) * radius * 1.75, line, LIME, .75)
        canvas.sprite(center, radius * .55, (1, 1, 1), .9)

    def draw_head(self, canvas, face, line, unit):
        def place(points):
            q = (face.rotation @ np.asarray(points, float).T).T * face.scale + face.origin
            return q[:, :2] * (1, -1), q[:, 2]

        turn = np.linspace(0, 2 * np.pi, 65)
        ring = np.stack((np.sin(turn) * 11.5, np.full(65, 5.2), np.cos(turn) * 12.5 - 2.5), -1)
        flat, depth = place(ring)
        middle = place([(0, 5.2, -2.5)])[1][0]
        near = np.clip((depth - middle) / (face.scale * 8), 0, 1)
        canvas.path(flat, line * 1.5, LIME, .10 + .75 * near)
        ticks = turn[:-1:2]
        inner = np.stack((np.sin(ticks) * 12.1, np.full(32, 5.2), np.cos(ticks) * 13.1 - 2.5), -1)
        a, za = place(inner)
        b, _ = place(inner * (1.05, 1, 1.05))
        canvas.segments(a, b, line, LIME, .05 + .6 * np.clip((za - middle) / (face.scale * 8), 0, 1))
        tip, _ = place([(0, 5.2, 10.6), (-.9, 5.2, 12.2), (0, 5.2, 14.2), (.9, 5.2, 12.2)])
        canvas.path(tip, line * 1.8, LIME, .95, closed=True)

    def draw_lips(self, canvas, face, unit):
        p = face.points[:, :2]
        line = max(1.0, 1.35 * unit)
        outer, inner = p[OUTER_LIP], p[INNER_LIP]
        canvas.path(outer, line * 1.5, ROSE, .92, closed=True)
        canvas.path(inner, line * 1.2, ROSE * .6 + .4, .8, closed=True)
        # Short strokes between the contours follow the shape of the lips.
        canvas.segments(outer, inner, line * .8, ROSE, .26)
        center = inner.mean(axis=0)
        span = p[291] - p[61]
        wide = max(np.linalg.norm(span), 1)
        across = span / wide
        down = np.array((-across[1], across[0]))
        if down[1] < 0:
            down = -down
        # Gauges: width under the mouth, opening beside it.
        low = wide * .42 + np.linalg.norm(p[17] - center)
        a, b = p[61] + down * (low - (p[61] - center) @ down), p[291] + down * (low - (p[291] - center) @ down)
        tick = down * 5 * unit
        canvas.segments([a, a - tick, b - tick], [b, a + tick, b + tick], line, ROSE * .7 + .3, .75)
        side = p[291] + across * wide * .30
        top = side + down * ((p[13] - side) @ down)
        bottom = side + down * ((p[14] - side) @ down)
        bar = across * 5 * unit
        canvas.segments([top, top - bar, bottom - bar], [bottom, top + bar, bottom + bar],
                        line * 1.4, ROSE * .7 + .3, .85)

    def lip_events(self, canvas, face, now, unit):
        """Rings while talking, hearts for a kiss."""
        d = face.data
        line = max(1.0, 1.35 * unit)
        outer = face.points[OUTER_LIP, :2]
        center = face.points[INNER_LIP, :2].mean(axis=0)
        if d["speaking"] > .28 and now > self.next_wave:
            self.next_wave = now + .17
            self.waves.append([now, outer - center])
        for born, shape in self.waves:
            t = (now - born) / .8
            if 0 <= t < 1:
                canvas.path(center + shape * (1.1 + t * 1.5), line, ROSE, .6 * (1 - t) ** 2, closed=True)
        if d["lips"] == "Öpücük" and now > self.next_heart:
            self.next_heart = now + .2
            drift = self.random.normal((0, -120), (55, 25)) * unit
            self.particles.add(center, drift, 1.7, self.random.uniform(17, 30) * unit, ROSE, HEART, -40)

    # ---------------------------------------------------------------- gaze
    def draw_beam(self, canvas, face, dt, enabled, size, unit):
        visible = face is not None and not face.data["closed"]
        strength = 0.0
        if face is not None:
            # Words follow the person's own left and right.
            self.looking = compass(-face.gaze[0], face.gaze[1]) if visible else "kapalı"
            eyes = face.points[list(IRIS), :2]
            middle = eyes.mean(axis=0)
            aim = middle + face.gaze[:2] * size[0] * .95
            reach = np.linalg.norm(aim - middle)
            strength = float(np.clip((reach / size[0] - .10) / .09, 0, 1)) if visible and enabled else 0.0
            # Stop at the edge of the picture.
            step = aim - middle
            limits = [((size[i] - 14 if step[i] > 0 else 14) - middle[i]) / step[i]
                      for i in (0, 1) if abs(step[i]) > 1e-3]
            cut = min([1.0, *[v for v in limits if v > 0]])
            clipped = middle + step * cut
            self.target = clipped if self.target is None else approach(self.target, clipped, dt, 26)
        else:
            self.looking = "—"
            self.target = None
        self.beam_level = float(approach(self.beam_level, strength, dt, 14))
        self.loops["beam"] = self.beam_level * .55
        if face is None or not enabled:
            return
        level = self.beam_level
        iris = np.linalg.norm(face.points[469, :2] - face.points[471, :2]) / 2
        if visible:
            # Looking straight at the lens gives a flare instead of a beam.
            canvas.sprite(eyes, iris * 3.4, BEAM, .16 + .5 * level, STAR)
        if level < .03:
            return
        flicker = .86 + .14 * np.sin(self.time * 47) * np.sin(self.time * 31)
        for eye in eyes:
            canvas.beam(eye, self.target, iris * .55, iris * (.9 + 1.0 * max(face.gaze[2], 0)), BEAM, level * flicker)
        canvas.sprite(self.target, 46 * unit, BEAM, level, STAR)
        turn = np.linspace(0, 2 * np.pi, 33)
        circle = np.stack((np.cos(turn), np.sin(turn)), -1)
        canvas.path(self.target + circle * 24 * unit, 1.6 * unit, (1, .75, .68), level * .9)
        for part in range(4):
            angle = part * np.pi / 2 + self.time * .9
            ray = np.array((np.cos(angle), np.sin(angle)))
            canvas.segments([self.target + ray * 30 * unit], [self.target + ray * 40 * unit], 2 * unit, (1, .75, .68), level)
        if self.random.random() < dt * 40 * level:
            back = (eyes.mean(axis=0) - self.target)
            back = back / max(np.linalg.norm(back), 1) * 190 * unit
            self.particles.add(self.target, back + self.random.normal(0, 130, 2) * unit, .55, 8 * unit,
                               (1, .55, .25), STAR, 420 * unit)
        lift = -46 * unit if self.target[1] > 90 * unit else 46 * unit
        canvas.label(self.looking, self.target + (0, lift), 15, (1, .82, .78), level)

    # ---------------------------------------------------------------- hands
    def draw_stones(self, canvas, hands, armed, dt, unit):
        alive = {key for key, _, _ in hands}
        self.charge = {key: value for key, value in self.charge.items() if key in alive}
        any_armed = False
        for key, _, points in hands:
            ready = key in armed
            any_armed |= ready
            level = self.charge[key] = float(approach(self.charge.get(key, 0.0), 1.0 if ready else 0.0, dt, 9))
            palm_axis = points[9] - points[0]
            span = points[5] - points[17]
            size = hand_size(points)
            normal = np.cross(palm_axis, span)
            normal /= max(np.linalg.norm(normal), 1e-6)
            if normal[2] > 0:
                normal = -normal
            centers = points[KNUCKLES] * .90 + points[KNUCKLES + 1] * .10
            palm = points[0] * .46 + points[[5, 9, 13, 17]].mean(axis=0) * .54
            centers = np.vstack((centers, palm))
            axes = np.vstack((points[KNUCKLES + 1] - points[KNUCKLES] + palm_axis * .25, palm_axis))
            radii = np.array((.088, .092, .094, .090, .080, .150)) * size
            lift = normal * size * .10
            canvas.gems.append((centers + lift, axes, normal, radii, level))
            pulse = 1 + .12 * np.sin(self.time * 5 + np.arange(6))
            canvas.sprite(centers, radii * (2.5 + .9 * level) * pulse, STONES, .15 + .26 * level)
            if level > .05:
                for i in range(5):
                    bolt = self.bolt(centers[i, :2], centers[5, :2], size * .045, 18)
                    canvas.path(bolt, 1.8 * unit, STONES[i] * .7 + .3, level * self.random.uniform(.5, 1))
                if self.random.random() < dt * 40 * level:
                    i = self.random.integers(6)
                    self.particles.burst(centers[i, :2], 2, 130 * unit, .8, 8 * unit, STONES[i], STAR, -60)
        if any_armed and not self.was_armed:
            self.cues.append("arm")
        self.was_armed = any_armed
        self.loops["charge"] = max(self.charge.values(), default=0.0) * .6

    def cast(self, canvas, hands, dt, unit):
        powers = self.powers
        if powers.update(dt, hands):
            self.cues.append("arm")
            color = STONES[POWERS[powers.active][1]]
            self.particles.burst(powers.center, 40, 500 * unit, 1.0, 10 * unit, color, STAR)
        if not powers.active:
            return
        name, stone, _ = POWERS[powers.active]
        color, level = STONES[stone], powers.level
        canvas.sprite(powers.center, 120 * unit * level, color, .5 * level)
        ring = (self.time * 1.4) % 1
        canvas.sprite(powers.center, (60 + 260 * ring) * unit, color, .7 * (1 - ring) * level, RING)
        canvas.label(name + " Taşı", powers.center - (0, 130 * unit), 26, color * .5 + .5, level)

    def draw_arcs(self, canvas, hands, dt, size, unit):
        """Lightning between the fingertips of two open hands."""
        level = 0.0
        if len(hands) == 2 and (self.portal.pinned or self.portal.level < .05):
            a, b = hands[0][2], hands[1][2]
            if fingers_up(a)[1:].sum() >= 3 and fingers_up(b)[1:].sum() >= 3:
                gap = np.linalg.norm(a[9, :2] - b[9, :2]) / (hand_size(a) + hand_size(b))
                level = float(np.clip((3.2 - gap) / 1.0, 0, 1))
        self.arc_level = float(approach(self.arc_level, level, dt, 10))
        self.loops["arc"] = self.arc_level * .7
        if self.arc_level < .04 or len(hands) != 2:
            return
        a, b = hands[0][2][TIPS, :2], hands[1][2][TIPS, :2]
        for start, end in zip(a, b):
            length = np.linalg.norm(end - start)
            power = self.arc_level * self.random.uniform(.55, 1)
            main = self.bolt(start, end, length * .055, 34)
            canvas.path(main, 2.6 * unit, ARC * .5 + .5, power)
            canvas.path(self.bolt(start, end, length * .085, 26), 1.1 * unit, ARC, power * .7)
            fork = main[self.random.integers(6, 28)]
            canvas.path(self.bolt(fork, fork + self.random.normal(0, .11, 2) * length, length * .03, 10),
                        1.1 * unit, ARC, power * .8)
        canvas.sprite(np.concatenate((a, b)), 22 * unit, ARC, .8 * self.arc_level, STAR)

    def draw_song(self, canvas, hands, now, dt, unit):
        hand = next((points for _, _, points in hands if flat(points, fingers_up(points))), None)
        song = self.song
        song.update(now, dt, hand)
        if song.playing and not song.lines:
            canvas.label(song.note or "Spotify/YouTube aç ya da sarki klasörüne sözler.txt koy", song.anchor - (0, 50 * unit), 20)
        for born, line in song.rising:
            t = (now - born) / RISE
            spot = song.anchor + (np.sin(born * 7 + t * 5) * 14 * unit, -(30 + t * 330) * unit)
            alpha = min(1.0, t * 6, (1 - t) * 2.2)
            canvas.label(line, spot, round(30 - 8 * t), LIME * (1 - t) + ICE * t, alpha)
            if self.random.random() < dt * 9:
                self.particles.add(spot + self.random.normal(0, 40, 2) * unit, (0, -70 * unit), .9, 8 * unit, LIME, STAR)

    def draw_trails(self, canvas, hands, now, unit):
        """A single raised index finger paints light in the air."""
        for key, _, points in hands:
            up = fingers_up(points)
            if up[1] and not up[2:].any() and not up[0] and (self.portal.pinned or self.portal.level < .05):
                self.trails.setdefault(key, deque(maxlen=70)).append((now, *points[8, :2]))
                canvas.sprite(points[8], 17 * unit, LIME, .9, STAR)
        for key in list(self.trails):
            trail = self.trails[key]
            while trail and now - trail[0][0] > 1.0:
                trail.popleft()
            if not trail:
                del self.trails[key]
            elif len(trail) > 2:
                data = np.array(trail)
                fresh = 1 - (now - data[:-1, 0])
                near = np.diff(data[:, 0]) < .12
                canvas.segments(data[:-1, 1:], data[1:, 1:], 1 + 7 * unit * fresh, LIME,
                                np.where(near, fresh ** 1.5, 0))
