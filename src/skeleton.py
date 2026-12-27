"""Place the 3D bones on the tracked landmarks.

Everything is in image pixels: x right, y down, z away from the camera. Each bone
instance is a 4x3 block (x axis, y axis, z axis, origin) for the vertex shader.
"""

from types import SimpleNamespace

import numpy as np

from face_tracking import fit_flat


FLIP = np.array((1.0, -1.0, -1.0))
JAW_PIVOT = np.array((0.0, 0.0, -1.9))
SKULL_BASE = np.array((0.0, -1.2, -4.2))
SHOULDER_CM, TRUNK_CM = 35.0, 50.0

FINGERS = np.array(((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)))
WIDTH = np.array((1.12, 1.0, 1.04, .96, .84))


def unit(v, axis=-1):
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-6)


def frames(starts, ends, radii, facing, trim=0.0):
    """Orient unit bones from starts to ends. `facing` hints where their front points."""
    starts, ends = np.asarray(starts, float), np.asarray(ends, float)
    span = ends - starts
    starts, span = starts + span * trim, span * (1 - 2 * trim)
    y = unit(span)
    z = facing - (facing * y).sum(-1, keepdims=True) * y
    x = unit(np.cross(y, z))
    z = np.cross(x, y)
    radii = np.asarray(radii, float)[:, None]
    return np.stack((x * radii, span, z * radii, starts), axis=1)


def hand_bones(points):
    """Wrist, palm and finger bones for one 21 x 3 hand."""
    wrist = points[0]
    palm = points[9] - wrist
    span = points[5] - points[17]
    size = max(np.linalg.norm(palm), np.linalg.norm(span) * 1.05)
    if size < 8 or not np.isfinite(points).all():
        return {}
    normal = unit(np.cross(palm, span))
    if normal[2] > 0:
        normal = -normal
    r = size * .070

    starts = points[FINGERS[:, :3]]
    ends = points[FINGERS[:, 1:]]
    # The thumb rolls about a quarter turn relative to the palm.
    facing = np.repeat(normal[None], 5, 0)
    facing[0] = unit(normal + unit(span) * .8)
    out = {}
    widths = r * WIDTH
    out["phalanx"] = np.concatenate((
        frames(starts[:, 0], ends[:, 0], widths, facing, .012),
        frames(starts[1:, 1], ends[1:, 1], widths[1:] * .84, facing[1:], .012),
        frames(starts[:1, 1], ends[:1, 1], widths[:1] * .92, facing[:1], .012)))
    out["distal"] = frames(starts[:, 2], ends[:, 2] + (ends[:, 2] - starts[:, 2]) * .12,
                           widths * .74, facing, .012)
    spread = np.array((.36, .235, .075, -.085, -.225))[:, None]
    level = np.array((.17, .235, .245, .235, .215))[:, None]
    roots = wrist + level * palm + spread * span
    tips = points[FINGERS[:, 0]].copy()
    if np.linalg.norm(tips[0] - roots[0]) < size * .12:
        roots[0] = wrist + .06 * palm + .22 * span
    out["metacarpal"] = frames(roots, tips, r * np.array((1.02, 1.0, 1.02, .92, .86)), facing, .012)

    # Two rows of small wrist bones, the second one wider.
    row = np.array(((.035, .155, 1.10), (.045, .035, 1.12), (.045, -.085, 1.0), (.075, -.185, .82),
                    (.165, .275, 1.02), (.175, .16, .95), (.18, .03, 1.22), (.165, -.12, 1.12)))
    centers = wrist + row[:, :1] * palm + row[:, 1:2] * span
    along = unit(palm)[None] * (size * .135)
    out["carpal"] = frames(centers - along / 2, centers + along / 2, size * .070 * row[:, 2],
                           np.repeat(normal[None], 8, 0))
    return out


def skull_matrix(face):
    basis = (FLIP[:, None] * face.rotation) * face.scale
    origin = face.origin * FLIP
    head = np.vstack((basis.T, origin))[None]
    c, s = np.cos(face.jaw), np.sin(face.jaw)
    turn = np.array(((1, 0, 0), (0, c, -s), (0, s, c)))
    jaw_basis = basis @ turn
    jaw_origin = origin + basis @ (JAW_PIVOT - turn @ JAW_PIVOT)
    return head, np.vstack((jaw_basis.T, jaw_origin))[None]


# Pose landmarks of the head on the canonical face: nose, eyes, ears and mouth corners.
HEAD_MARKS = np.array((0, 2, 5, 7, 8, 9, 10))
HEAD_SHAPE = np.array(((0, -.6, 7.3), (3.2, 2.6, 3.9), (-3.2, 2.6, 3.9), (7.6, .4, -2.6), (-7.6, .4, -2.6),
                       (2.4, -4.3, 4.3), (-2.4, -4.3, 4.3)))


def head_from_pose(pose):
    """A coarser head for full side views, where the face model sees nothing."""
    points, seen = pose
    target = points[HEAD_MARKS] * FLIP
    if seen[HEAD_MARKS].min() < .5:
        return None
    rotation, scale, origin, even = fit_flat(HEAD_SHAPE, target[:, :2])
    error = np.linalg.norm((rotation[:2] @ HEAD_SHAPE.T).T * scale + origin[:2] - target[:, :2], axis=1).mean()
    # Seen from behind the model only guesses, and the guess does not form a head.
    if scale < 1 or even < .55 or error > scale * 1.6:
        return None
    return SimpleNamespace(rotation=rotation, scale=scale, origin=origin, jaw=0.0)


def attach_wrists(points, seen, hands):
    """Pose and hand models disagree at the wrist. Let the hand model win when close."""
    pairs = []
    for wrist in (15, 16):
        if seen[wrist] < .3:
            continue
        for index, (_, _, hand) in enumerate(hands):
            size = np.linalg.norm(hand[0, :2] - hand[9, :2])
            distance = np.linalg.norm(points[wrist, :2] - hand[0, :2])
            if distance < max(size * 1.1, 30):
                pairs.append((distance, wrist, index))
    used = set()
    for _, wrist, index in sorted(pairs):
        if wrist in used or ("hand", index) in used:
            continue
        used.update((wrist, ("hand", index)))
        points[wrist, :2] = hands[index][2][0, :2]
        seen[wrist] = 1.0


def body_bones(pose, hands, face, size):
    """Trunk, arms, legs and neck. Limbs whose joints are out of sight are left out."""
    points, seen = pose[0].astype(float), pose[1].copy()
    width, height = size
    points = points.copy()
    attach_wrists(points, seen, hands)
    margin = np.array((width, height)) * .12
    inside = ((points[:, :2] > -margin) & (points[:, :2] < (width, height) + margin)).all(axis=1)
    good = (seen > .5) & inside
    out = {}
    if not (good[11] and good[12]):
        return out
    # Pose depth is coarse. Halve it so that arms do not swing towards the lens.
    points[:, 2] *= .5
    left, right = points[11], points[12]
    middle = (left + right) / 2
    across = left - right
    if abs(across[0]) < 12:
        return out
    px = np.linalg.norm(across) / SHOULDER_CM
    flat = np.array((-across[1], across[0], 0.0)) * np.sign(across[0])
    hips = good[23] and good[24]
    down = (points[23] + points[24]) / 2 - middle if hips else unit(flat) * px * TRUNK_CM
    length = np.clip(np.linalg.norm(down), px * TRUNK_CM * .82, px * TRUNK_CM * 1.2)
    x = unit(across)
    y = unit(down - (down @ x) * x)
    forward = -np.cross(x, y)
    py = length / TRUNK_CM

    top = middle - y * py * 4.6
    if face is not None:
        # Hang the trunk from the skull so that the neck always has a sensible depth.
        base = (FLIP * (face.rotation @ SKULL_BASE * face.scale + face.origin))
        shift = base[2] + px * 3.0 - (top - forward * px * 5.0)[2]
        points[:, 2] += shift
        top = top + (0, 0, shift)
        neck_low = top + y * py * .2 - forward * px * 5.2
        gap = np.linalg.norm(neck_low[:2] - base[:2])
        if px * 2 < gap < px * 26:
            count = 7
            t = (np.arange(count) + .5) / count
            bend = forward * (np.sin(t * np.pi)[:, None] * px * .9)
            centers = base + (neck_low - base) * t[:, None] + bend
            pitch = gap / count
            step = unit(neck_low - base)
            z = unit(forward - (forward @ step) * step)
            side = np.cross(step, z)
            scale = px * np.linspace(.62, .78, count)[:, None]
            out["vertebra"] = np.stack((side * scale, np.repeat(step[None] * pitch / 2.05, count, 0),
                                        z * scale, centers), axis=1)
    out["trunk"] = np.stack((x * px, y * py, forward * px, top))[None]

    facing = np.array((0.0, 0.0, -1.0))
    limbs = {"humerus": [], "radius": [], "ulna": [], "femur": [], "tibia": [], "fibula": [], "foot": []}

    def add(name, a, b, radius, mirror):
        block = frames(a[None], b[None], [radius], facing[None])
        if mirror:
            block[:, 0] *= -1
        limbs[name].append(block)

    for side in (0, 1):
        sign = -1 if side else 1                       # subject's right limbs mirror the left
        shoulder, elbow, wrist = points[11 + side], points[13 + side], points[15 + side]
        if good[11 + side] and good[13 + side]:
            add("humerus", shoulder, elbow, px * 1.42, sign > 0)
        if good[13 + side] and good[15 + side]:
            axis = unit(wrist - elbow)
            off = unit(np.cross(axis, facing)) * sign * px
            add("radius", elbow - off * 1.15 + axis * px * .6, wrist - off * .75, px * 1.12, sign > 0)
            add("ulna", elbow + off * .95 - axis * px * 1.2, wrist + off * 1.25, px * 1.15, sign > 0)
        hip, knee, ankle = points[23 + side], points[25 + side], points[27 + side]
        if good[23 + side] and good[25 + side]:
            add("femur", hip, knee, px * 1.75, sign < 0)
        if good[25 + side] and good[27 + side]:
            axis = unit(ankle - knee)
            off = unit(np.cross(axis, facing)) * sign * px
            add("tibia", knee, ankle, px * 1.75, sign < 0)
            add("fibula", knee - off * 2.6 + axis * px * 2, ankle - off * 1.7 + axis * px, px * .95, False)
            if good[29 + side] and good[31 + side]:
                add("foot", points[29 + side], points[31 + side], px * 2.6, sign < 0)
    if hips:
        hip_axis = points[23] - points[24]
        hx = unit(hip_axis)
        hy = unit(y - (y @ hx) * hx)
        wide = max(np.linalg.norm(hip_axis) / 18, px * .9)
        out["pelvis"] = np.stack((hx * wide, hy * wide, -np.cross(hx, hy) * wide,
                                  (points[23] + points[24]) / 2))[None]
    for name, blocks in limbs.items():
        if blocks:
            out[name] = np.concatenate(blocks)
    return out
