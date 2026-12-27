"""Build assets/skeleton.npz: every bone is modelled as a distance field, then meshed.

Run only after changing a shape:  .venv\\Scripts\\python tools\\build_meshes.py [skull jaw ...]
Skull units are the centimetres of MediaPipe's canonical face (x right, y up, z to camera).
"""

from pathlib import Path
import sys

import numpy as np


OUT = Path(__file__).resolve().parent.parent / "assets" / "skeleton.npz"


# ---------------------------------------------------------------- distance fields
def ell(p, center, radii, power=2.0):
    q = np.abs((p - np.float32(center)) / np.float32(radii))
    if power == 2.0:
        k0 = np.sqrt((q * q).sum(-1))
    else:
        k0 = (q ** power).sum(-1) ** (1 / power)
    return (k0 - 1) * min(radii) * np.clip(1 + (k0 - 1) * .2, .7, 1.6)


def cap(p, a, b, ra, rb=None, stretch=(1, 1, 1)):
    s = np.float32(stretch)
    a, b = np.float32(a) / s, np.float32(b) / s
    pa, ba = p / s - a, b - a
    h = np.clip(pa @ ba / (ba @ ba), 0, 1)
    rb = ra if rb is None else rb
    d = pa - h[..., None] * ba
    return np.sqrt((d * d).sum(-1)) - (ra + (rb - ra) * h)


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * .25


def cut(a, b, k):
    return -smin(-a, b, k)


def chain(p, points, radii, k=.4, stretch=(1, 1, 1)):
    d = None
    for i in range(len(points) - 1):
        c = cap(p, points[i], points[i + 1], radii[i], radii[i + 1], stretch)
        d = c if d is None else smin(d, c, min(k, .06))
    return d


def teeth(p, y, height):
    """Seven teeth per side on an elliptical dental arch. p.x is already mirrored."""
    d = None
    for j, half in enumerate((.42, .37, .40, .40, .42, .50, .50)):
        a = .15 + j * .232
        c = np.float32((2.72 * np.sin(a), y, .9 + 3.45 * np.cos(a)))
        t = np.float32((np.cos(a), 0, -np.sin(a)))
        n = np.float32((np.sin(a), 0, np.cos(a)))
        q = p - c
        q = np.stack((q @ t, q[..., 1], q @ n), -1)
        tooth = ell(q, (0, 0, 0), (half, height * (1.05 if j in (0, 2) else .94), .36), 3.2)
        d = tooth if d is None else np.minimum(d, tooth)
    return d


def gum(p, y, radius):
    """The ridge that holds the tooth roots."""
    angles = np.linspace(0, 1.6, 7)
    points = [(2.68 * np.sin(a), y, .8 + 3.4 * np.cos(a)) for a in angles]
    return chain(p, points, [radius] * 7, .06, (1, 1.7, 1))


def skull(q):
    p = q.copy()
    p[..., 0] = np.abs(p[..., 0])
    d = ell(p, (0, 5.3, -3.5), (6.9, 6.7, 8.2))
    d = smin(d, ell(p, (0, 6.3, .3), (5.5, 4.7, 4.15)), 3.2)            # frontal bone
    d = smin(d, ell(p, (0, 3.2, -8.0), (4.8, 4.6, 4.2)), 3.0)           # occipital
    d = cut(d, ell(p, (8.5, 3.0, 2.0), (2.6, 3.4, 3.4)), 1.4)           # temples
    d = smin(d, ell(p, (0, .4, 1.0), (3.7, 4.2, 3.3)), .9)              # midface
    d = smin(d, ell(p, (0, -2.1, 1.35), (2.95, 1.75, 3.15), 2.6), 1.1)      # maxilla
    d = smin(d, chain(p, ((.5, 4.15, 4.5), (2.9, 4.95, 4.15), (5.0, 4.05, 2.5), (5.35, 2.6, 1.9)),
                      (.60, .62, .58, .52), .5), .95)                      # brow ridge
    d = smin(d, chain(p, ((5.35, 2.6, 1.9), (5.05, 1.2, 2.2), (4.6, .1, 2.6), (3.4, .3, 3.55), (1.45, 1.5, 4.15)),
                      (.52, .68, .98, .66, .44), .6), .75)                     # cheekbone, lower orbit
    d = smin(d, cap(p, (4.5, -.4, 2.5), (2.9, -2.2, 2.7), .85, .7), 1.1)
    d = smin(d, chain(p, ((5.0, .1, 2.2), (6.35, .15, .4), (6.75, .55, -1.6), (6.2, .9, -3.2)),
                      (.62, .40, .38, .55), .4), .35)                     # zygomatic arch
    d = smin(d, ell(p, (5.0, .4, -3.7), (1.7, 2.4, 2.6)), 1.6)
    d = smin(d, ell(p, (5.3, -1.7, -4.0), (.95, 1.5, 1.25)), 1.0)         # mastoid
    d = smin(d, cap(p, (0, 3.9, 4.1), (0, 1.75, 5.0), .66, .46, (1.25, 1, 1)), .7)  # nasal bones
    orbit = ell(p, (3.12, 2.55, 4.5), (1.92, 1.72, 2.6), 2.5)
    orbit = smin(orbit, ell(p, (2.5, 2.4, 1.8), (1.2, 1.1, 2.4)), .7)
    d = cut(d, orbit, .42)
    nose = smin(ell(p, (.55, -.85, 4.9), (.72, .85, 2.6)), ell(p, (0, .35, 5.2), (.62, 1.25, 2.6)), .45)
    d = cut(d, nose, .25)
    d = np.minimum(d, np.maximum(np.abs(p[..., 0]) - .07, ell(p, (0, -.5, 3.1), (.6, 1.4, 1.2))))
    d = cut(d, ell(p, (3.6, -1.35, 4.75), (1.1, 1.3, 1.1)), 1.0)           # below the cheekbone
    d = smin(d, gum(p, -2.55, .46), .7)
    return smin(d, teeth(p, -3.62, .66), .10)


def jaw(q):
    p = q.copy()
    p[..., 0] = np.abs(p[..., 0])
    body = chain(p, ((0, -7.0, 3.72), (1.0, -7.0, 3.6), (2.0, -6.95, 3.05), (2.95, -6.8, 2.1), (3.75, -6.5, 1.0),
                     (4.5, -6.05, -.1), (5.1, -5.45, -1.1)), (.70, .70, .69, .67, .65, .60, .55), .5, (1, 2.15, 1))
    d = smin(body, ell(p, (0, -8.15, 3.95), (1.4, .8, .62)), 1.2)        # chin
    ramus = chain(p, ((5.05, -5.6, -1.0), (5.4, -3.8, -1.05), (5.65, -2.2, -1.1), (5.8, -.9, -1.35)), (.50, .46, .42, .36), .4, (1, 1, 3.1))
    d = smin(d, ramus, 1.1)
    d = smin(d, ell(p, (5.85, .05, -2.1), (.85, .55, .55)), .4)           # condyle
    d = smin(d, cap(p, (5.45, -2.2, -.4), (5.3, .1, .4), .42, .22), .5)   # coronoid
    d = cut(d, ell(p, (5.85, -1.0, -.55), (1.6, .95, .55)), .35)
    d = smin(d, gum(p, -6.0, .48), .8)
    return smin(d, teeth(p, -5.02, .60), .10)


# Long and small bones run along +y from 0 to 1 and use radius units for x and z.
def ybone(shape, length):
    def field(q):
        p = q.copy()
        p[..., 1] *= length
        return shape(p, length)
    return field


def phalanx(p, n):
    d = cap(p, (0, .6, 0), (0, n - .6, 0), .60, .50, (1.12, 1, .86))
    d = smin(d, ell(p, (0, .55, 0), (1.12, .62, .92)), .7)
    for x in (-.42, .42):
        d = smin(d, ell(p, (x, n - .55, .06), (.48, .58, .66)), .35)
    d = cut(d, ell(p, (0, -.35, 0), (.85, .55, .7)), .25)
    return d


def distal(p, n):
    d = cap(p, (0, .6, 0), (0, n - .55, 0), .60, .34, (1.12, 1, .75))
    d = smin(d, ell(p, (0, .5, 0), (1.10, .58, .85)), .6)
    return smin(d, ell(p, (0, n - .5, -.02), (.72, .52, .34)), .4)


def metacarpal(p, n):
    d = cap(p, (0, .6, .12), (0, n - .9, .10), .62, .50, (1, 1, .95))
    d = smin(d, ell(p, (0, .6, 0), (.95, .75, .95), 2.8), .8)
    return smin(d, ell(p, (0, n - .82, -.04), (.90, .84, .98)), .6)


def carpal(q):
    d = ell(q, (0, .5, 0), (.9, .5, .8), 2.6)
    return cut(d, ell(q, (.9, .9, .5), (.5, .25, .5)), .3)


def humerus(p, n):
    d = cap(p, (0, 1.4, 0), (0, n - 1.6, 0), .86, .72)
    d = smin(d, ell(p, (-.75, .95, .1), (1.45, 1.35, 1.4)), 1.1)
    d = smin(d, ell(p, (1.0, 1.3, .2), (.75, 1.1, .85)), .8)
    d = smin(d, cap(p, (-1.75, n - 1.5, 0), (1.55, n - 1.5, 0), .50, .45), 1.6)
    d = smin(d, cap(p, (-1.1, n - .72, .1), (1.2, n - .72, .1), .66, .60), .5)
    return cut(d, ell(p, (0, n - 1.7, .75), (.6, .55, .45)), .3)


def radius_bone(p, n):
    d = cap(p, (0, 1.0, 0), (0, n - 1.6, 0), .55, .70)
    d = smin(d, ell(p, (0, .45, 0), (.92, .48, .92)), .35)
    d = smin(d, ell(p, (-.35, n * .15, .25), (.45, .75, .4)), .5)
    d = smin(d, ell(p, (0, n - .95, 0), (1.45, 1.0, .95), 2.5), 1.0)
    return smin(d, ell(p, (.95, n - .35, 0), (.45, .6, .45)), .4)


def ulna(p, n):
    d = cap(p, (0, 1.2, 0), (0, n - .8, 0), .72, .46)
    d = smin(d, ell(p, (0, .75, -.25), (.95, 1.35, 1.05)), .7)
    d = cut(d, ell(p, (0, .75, 1.05), (1.2, .66, .72)), .3)
    d = smin(d, ell(p, (0, n - .5, 0), (.66, .5, .66)), .4)
    return smin(d, cap(p, (-.4, n - .4, 0), (-.45, n, 0), .22, .14), .25)


def femur(p, n):
    d = cap(p, (.25, 2.2, 0), (0, n - 1.6, 0), .88, .82)
    d = smin(d, cap(p, (.35, 2.1, 0), (-1.65, .9, .1), .72, .74), .8)
    d = smin(d, ell(p, (-1.95, .75, .1), (1.02, 1.02, 1.02)), .3)
    d = smin(d, ell(p, (.75, 1.7, -.1), (.85, 1.25, .95)), .8)
    for x in (-.85, .85):
        d = smin(d, ell(p, (x, n - 1.0, -.1), (.92, 1.05, 1.25)), .8)
    return cut(d, ell(p, (0, n - .1, -.5), (.35, .8, .9)), .3)


def tibia(p, n):
    d = cap(p, (0, 1.4, 0), (0, n - 1.0, 0), .95, .62, (1, 1, 1.05))
    d = smin(d, ell(p, (0, .75, 0), (1.95, .85, 1.35), 2.6), 1.5)
    d = smin(d, ell(p, (0, 2.0, .75), (.5, .9, .45)), .7)
    return smin(d, ell(p, (-.15, n - .7, 0), (1.15, .75, .95), 2.5), .8)


def fibula(p, n):
    d = cap(p, (0, .7, 0), (0, n - .9, 0), .58, .55)
    d = smin(d, ell(p, (0, .6, 0), (.95, .7, .9)), .6)
    return smin(d, ell(p, (0, n - .8, 0), (.85, .95, .8)), .6)


# Trunk units: centimetres, x right, y down from the shoulder line, z to the camera.
def vertebra(p, wide=1.0):
    d = ell(p, (0, 0, .3), (1.75 * wide, .95, 1.35 * wide), 3.0)
    d = cut(d, ell(p, (0, 0, 2.2 * wide), (3.0, .5, .9)), .5)
    d = smin(d, cap(p, (0, .1, -1.2), (0, 1.0, -3.6), .48, .30, (1, 1.5, 1)), .5)
    q = p.copy()
    q[..., 0] = np.abs(q[..., 0])
    d = smin(d, cap(q, (.9, 0, -.9), (2.9 * wide, -.25, -1.6), .46, .38), .5)
    return cut(d, ell(p, (0, 0, -1.35), (.62, 2.0, .5)), .15)


def sternum(p):
    d = ell(p, (0, 4.8, 6.4), (2.7, 2.1, .72), 2.8)
    d = cut(d, ell(p, (0, 2.6, 6.4), (1.0, .7, 1.6)), .5)
    d = smin(d, cap(p, (0, 7.2, 7.2), (0, 15.2, 9.3), 1.15, 1.55, (1, 1, .52)), .45)
    return smin(d, cap(p, (0, 16.2, 9.4), (0, 19.2, 9.3), .55, .22, (1, 1, .7)), .5)


def scapula(q):
    p = q.copy()
    p[..., 0] = np.abs(p[..., 0])
    a, b, c = np.float32((14.6, 2.6)), np.float32((7.4, 2.2)), np.float32((8.6, 15.0))
    flat = None
    for s, e in ((a, b), (b, c), (c, a)):
        t = e - s
        n = np.float32((-t[1], t[0])) / np.hypot(*t)
        side = (p[..., :2] - s) @ n
        flat = side if flat is None else -smin(-flat, -side, 1.2)
    surface = -8.9 + .035 * (p[..., 0] - 10) ** 2 + .02 * (p[..., 1] - 7) ** 2 * .6
    plate = -smin(-flat, -(np.abs(p[..., 2] - surface) - .24), .5)
    d = smin(plate, cap(p, (14.4, 3.2, -7.4), (8.6, 14.6, -8.0), .55, .5), .5)
    d = smin(d, chain(p, ((7.8, 5.0, -8.9), (12.2, 2.4, -9.6), (16.6, -.5, -6.4), (17.6, -.7, -3.6)),
                      (.38, .55, .75, .60), .5, (1, 1, 1)), .5)
    d = smin(d, ell(p, (15.6, 3.0, -4.6), (.9, 1.9, 1.3)), .9)
    d = smin(d, cap(p, (14.6, 3.0, -7.2), (15.6, 3.0, -4.8), .9, .8), .8)
    return smin(d, chain(p, ((14.6, 1.6, -5.2), (14.0, .7, -2.6), (14.9, 1.4, -1.0)), (.6, .5, .45), .4), .5)


def clavicle(q):
    p = q.copy()
    p[..., 0] = np.abs(p[..., 0])
    return chain(p, ((2.5, 3.0, 5.6), (6.0, 1.4, 6.6), (9.6, .4, 4.2), (13.4, -.6, -.4), (17.0, -1.1, -2.8)),
                 (1.0, .62, .58, .62, .72), .5)


def pelvis(q):
    """Origin between the hip joints, y down, joints at x = +-9 cm."""
    p = q.copy()
    p[..., 0] = np.abs(p[..., 0])
    bowl = np.sqrt((((p - np.float32((2.6, -7.0, 4.2))) / np.float32((1, 1.05, 1))) ** 2).sum(-1)) - 11.4
    wing = np.abs(bowl) - .38
    zone = ell(p, (10.4, -8.2, -1.8), (6.2, 7.2, 8.6))
    d = -smin(-wing, -zone, .8)
    d = smin(d, chain(p, ((13.0, -9.5, 4.2), (13.4, -13.2, 0), (10.4, -14.6, -4.4), (5.6, -11.2, -8.0)),
                      (.7, .75, .75, .8), .6), .8)                        # iliac crest
    d = smin(d, ell(p, (8.4, -.2, .2), (3.1, 3.0, 2.8)), 1.8)
    d = cut(d, ell(p, (10.6, 0, .9), (2.4, 2.3, 2.3)), .4)                # acetabulum
    d = smin(d, chain(p, ((7.4, -.2, 2.2), (4.2, .4, 4.4), (1.0, 1.6, 4.8)), (1.1, .85, 1.0), .6), .9)
    d = smin(d, chain(p, ((7.6, 1.4, -1.0), (6.4, 5.4, -1.8), (4.0, 4.4, 1.6), (1.1, 2.4, 4.5)),
                      (1.2, 1.25, .75, .8), .7), .9)                      # ischium
    sacrum = cap(p, (0, -10.4, -5.8), (0, -.6, -8.6), 3.1, .9, (1.05, 1, .5))
    for i in range(4):
        sacrum = cut(sacrum, ell(p, (1.7 - i * .22, -9.4 + i * 1.9, -4.6 - i * .55), (.42, .42, .9)), .3)
    d = smin(d, sacrum, .7)
    d = smin(d, cap(p, (4.6, -9.8, -6.6), (2.4, -8.4, -6.4), 1.3), 1.0)
    return smin(d, cap(p, (0, .2, -8.6), (0, 2.6, -7.4), .6, .3), .5)


def foot(p, n):
    d = ell(p, (0, .9, .2), (.95, 1.2, .95))
    for x, s in ((-.75, .42), (-.3, .34), (.08, .32), (.45, .30), (.8, .30)):
        d = smin(d, cap(p, (x * .55, 2.2, .1), (x * 1.25, n - .5, -.05), s, s * .85), .35)
    return smin(d, ell(p, (0, 2.0, .25), (.9, .8, .6)), .6)


# ---------------------------------------------------------------- meshing
def mesh(field, low, high, step, tone=0.0, reach=1.0):
    low, high = np.float32(low), np.float32(high)
    step = np.float32(np.broadcast_to(step, 3))
    count = np.ceil((high - low) / step).astype(int) + 1
    # Judge 8-cell blocks by their centre and evaluate only those near the surface.
    size = 8
    starts = [np.arange(0, count[i], size) for i in range(3)]
    middle = np.stack(np.meshgrid(*[low[i] + step[i] * (starts[i] + size / 2 - .5) for i in range(3)],
                                  indexing="ij"), -1).astype(np.float32)
    rough = field(middle)
    grid = rough.repeat(size, 0).repeat(size, 1).repeat(size, 2)
    near = np.stack(np.nonzero(np.abs(rough) < np.linalg.norm(step) * size * 1.15), -1)
    cube = np.stack(np.meshgrid(*[np.arange(size)] * 3, indexing="ij"), -1)
    for i in range(0, len(near), 256):
        cell = near[i:i + 256, None, None, None] * size + cube
        grid[tuple(np.moveaxis(cell, -1, 0))] = field((low + cell * step).astype(np.float32))
    grid = grid[:count[0], :count[1], :count[2]]
    inside = grid < 0
    cells = np.array(count) - 1
    corners = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]

    def corner(array, o):
        return array[o[0]:o[0] + cells[0], o[1]:o[1] + cells[1], o[2]:o[2] + cells[2]]

    total = sum(corner(inside, o).astype(np.int8) for o in corners)
    where = np.nonzero((total > 0) & (total < 8))
    index = np.full(cells, -1, np.int32)
    index[where] = np.arange(len(where[0]))
    base = np.stack(where, -1)
    acc = np.zeros((len(base), 3), np.float32)
    hits = np.zeros(len(base), np.float32)
    for o in corners:
        for axis in range(3):
            if o[axis]:
                continue
            e = list(o)
            e[axis] = 1
            a = grid[tuple((base + o).T)]
            b = grid[tuple((base + e).T)]
            cross = (a < 0) != (b < 0)
            t = np.where(cross, a / np.where(cross, a - b, 1), 0)
            point = np.tile(np.float32(o), (len(base), 1))
            point[:, axis] = t
            acc += point * cross[:, None]
            hits += cross
    vertices = low + (base + acc / hits[:, None]) * step

    faces = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        first = [slice(None)] * 3
        second = [slice(None)] * 3
        first[axis], second[axis] = slice(0, -1), slice(1, None)
        a, b = inside[tuple(first)], inside[tuple(second)]
        edges = np.stack(np.nonzero(a != b), -1)
        edges = edges[(edges[:, u] > 0) & (edges[:, v] > 0)
                      & (edges[:, u] < cells[u]) & (edges[:, v] < cells[v])]
        quad = []
        for du, dv in ((1, 1), (0, 1), (0, 0), (1, 0)):
            c = edges.copy()
            c[:, u] -= du
            c[:, v] -= dv
            quad.append(index[tuple(c.T)])
        quad = np.stack(quad, -1)
        flip = ~a[tuple(edges.T)]
        quad[flip] = quad[flip][:, ::-1]
        faces.append(quad[(quad >= 0).all(1)])
    quads = np.concatenate(faces)

    eps = step * .5

    def gradient(points):
        g = np.stack([field(points + np.eye(3, dtype=np.float32)[i] * eps[i])
                      - field(points - np.eye(3, dtype=np.float32)[i] * eps[i])
                      for i in range(3)], -1) / (2 * eps)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)

    normals = gradient(vertices)
    unit = float(step.mean())
    vertices = vertices - normals * np.clip(field(vertices), -unit * .4, unit * .4)[:, None]
    normals = gradient(vertices)
    # Crevice shading from the field itself, so sockets and joints read as deep.
    shade = np.zeros(len(vertices), np.float32)
    for k, h in enumerate((.35, .9, 1.9)):
        h *= reach
        shade += np.clip(1 - field(vertices + normals * h) / h, 0, 1) * (.5, .32, .28)[k]
    ao = np.clip(1 - shade, .06, 1)
    triangles = np.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    return vertices.astype(np.float32), normals.astype(np.float32), ao, np.full(len(ao), tone, np.float32), triangles


def bone(shape, length, width, tone=0.0, step=.13):
    result = mesh(ybone(shape, length), (-width, -.6 / length, -width * .85),
                  (width, 1 + .6 / length, width * .85), (step, step / length, step), tone, .55)
    vertices, normals, *rest = result
    normals = normals * (1, 1 / length, 1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return vertices, normals.astype(np.float32), *rest


def tube(points, wide, thick, tone):
    """Sweep a flat oval along a rib. wide and tone are per point."""
    points = np.asarray(points, np.float32)
    tangent = np.gradient(points, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    outward = points * (1, 0, 1)
    outward -= (outward * tangent).sum(1, keepdims=True) * tangent
    outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-5)
    up = np.cross(tangent, outward)
    sides = 10
    phi = np.arange(sides) / sides * 2 * np.pi
    ring = (np.cos(phi)[None, :, None] * outward[:, None] * thick
            + np.sin(phi)[None, :, None] * up[:, None] * np.asarray(wide)[:, None, None])
    normal = (np.cos(phi)[None, :, None] * outward[:, None] / thick
              + np.sin(phi)[None, :, None] * up[:, None] / np.asarray(wide)[:, None, None])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    n = len(points)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij")
    a, b = i * sides + j, i * sides + (j + 1) % sides
    tri = np.concatenate((np.stack((a, a + sides, b), -1).reshape(-1, 3),
                          np.stack((b, a + sides, b + sides), -1).reshape(-1, 3)))
    # Inner faces of the cage stay darker than the outside.
    ao = np.clip(.72 + .28 * np.cos(phi), .3, 1)[None].repeat(n, 0)
    return ((points[:, None] + ring).reshape(-1, 3).astype(np.float32), normal.reshape(-1, 3).astype(np.float32),
            ao.ravel().astype(np.float32), np.repeat(np.asarray(tone, np.float32), sides), tri)


def spine(y):
    """Depth of the spine at a height below the shoulder line."""
    return np.interp(y, (-3, 2, 12, 22, 30, 38, 42), (-4.6, -5.6, -8.2, -7.6, -5.0, -4.2, -5.6))


def ribs():
    parts = []
    wide = (6.6, 9.2, 11.2, 12.5, 13.3, 13.8, 14.0, 13.9, 13.4, 12.4, 11.2, 9.4)
    front = (4.4, 5.6, 6.8, 7.8, 8.5, 9.0, 9.2, 9.0, 8.2, 7.0, 0, 0)
    drop = (4.4, 5.6, 6.6, 7.4, 8.1, 8.8, 9.4, 9.8, 9.8, 9.3, 5.2, 3.6)
    joint = (4.6, 6.9, 9.0, 11.0, 12.9, 14.6, 15.9, 17.3, 19.2, 21.3)
    for i in range(12):
        y0 = 1.6 + i * 2.32
        back = float(spine(y0)) - .6
        floating = i > 9
        end = (.60, .44)[i - 10] if floating else .80 - .012 * i
        t = np.linspace(.07, end, 34)
        a = t * np.pi
        depth = front[i] if front[i] else 7.0
        x = wide[i] * np.sin(a) ** .82
        z = (back + depth) / 2 - (depth - back) / 2 * np.cos(a)
        z -= 1.5 * np.exp(-((t - .17) / .10) ** 2)
        y = y0 + drop[i] * (1 - np.cos(a)) / 2 / ((1 - np.cos(end * np.pi)) / 2)
        points = np.stack((x, y, z), -1)
        width = np.interp(t, (.07, .16, .5, end), (.42, .52, .62, .66 if not floating else .30))
        tone = np.zeros(len(t))
        if not floating:
            # Costal cartilage turns back up to the sternum or to the rib above.
            tip = points[-1]
            lead = points[-1] - points[-3]
            lead /= np.linalg.norm(lead)
            if i < 7:
                target = np.float32((1.75 if i else 2.4, joint[i], np.interp(joint[i], (4, 16), (6.6, 9.3))))
            else:
                target = np.float32((2.9 + (i - 7) * 1.75, joint[i], 9.1 - (i - 7) * .55))
            u = np.linspace(0, 1, 13)[1:, None]
            reach = np.linalg.norm(target - tip)
            c1 = tip + lead * reach * .45
            c2 = target + np.float32((reach * .30, reach * (.05 + .03 * i), 0))
            curve = (1 - u) ** 3 * tip + 3 * u * (1 - u) ** 2 * c1 + 3 * u * u * (1 - u) * c2 + u ** 3 * target
            points = np.concatenate((points, curve))
            width = np.concatenate((width, np.full(12, .58)))
            tone = np.concatenate((tone, np.ones(12)))
        for sign in (-1, 1):
            v, n, ao, tn, tri = tube(points, width, .36, tone)
            v, n = v * np.float32((sign, 1, 1)), n * np.float32((sign, 1, 1))
            parts.append((v, n, ao, tn, tri if sign > 0 else tri[:, ::-1]))
    return parts


def join(parts):
    offset, out = 0, [[] for _ in range(5)]
    for v, n, ao, tone, tri in parts:
        for store, value in zip(out, (v, n, ao, tone, tri + offset)):
            store.append(value)
        offset += len(v)
    return tuple(np.concatenate(item) for item in out)


def trunk():
    parts = ribs()
    parts.append(mesh(sternum, (-3.4, 1.8, 4.6), (3.4, 20, 10.8), .26, .15))
    parts.append(mesh(clavicle, (-18.5, -2.6, -4.2), (18.5, 5, 8), (.34, .3, .3)))
    parts.append(mesh(scapula, (-19, -2.2, -11.4), (19, 16.5, .4), (.36, .36, .30)))
    for i in range(17):
        y = 1.2 + i * 2.32 if i < 12 else 29.4 + (i - 12) * 3.15
        wide = np.interp(i, (0, 11, 16), (.72, 1.0, 1.35))
        size = np.float32((wide, 1.02 if i < 12 else 1.4, wide))
        v, n, ao, tone, tri = VERTEBRA
        slope = float(spine(y + 1) - spine(y - 1)) / 2
        v = v * size + (0, y, 0)
        v[:, 2] += spine(y) + slope * (v[:, 1] - y)
        n = n / size
        parts.append((v.astype(np.float32), (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32),
                      ao, tone, tri))
        if i:
            disc = mesh(lambda p: ell(p, (0, 0, 0), (1.5 * wide, .45, 1.15 * wide), 2.6),
                        (-2.4, -.7, -1.9), (2.4, .7, 1.9), .34, .8)
            gap = y - (1.16 if i < 12 else 1.55)
            parts.append((disc[0] + np.float32((0, gap, spine(gap) + .3 * wide)), *disc[1:]))
    return join(parts)


if __name__ == "__main__":
    VERTEBRA = mesh(vertebra, (-3.7, -1.6, -4.2), (3.7, 1.9, 2.3), .24)
    meshes = {
        "skull": lambda: mesh(skull, (-7.6, -4.9, -12.9), (7.6, 12.6, 6.8), .17, 0, 1.0),
        "jaw": lambda: mesh(jaw, (-7.2, -9.5, -4.0), (7.2, 1.2, 5.5), .15, 0, .8),
        "trunk": lambda: trunk(),
        "vertebra": lambda: VERTEBRA,
        "pelvis": lambda: mesh(pelvis, (-15.4, -16.6, -11), (15.4, 7.6, 7.6), .36, 0, 1.6),
        "phalanx": lambda: bone(phalanx, 5.0, 1.5),
        "distal": lambda: bone(distal, 4.0, 1.5),
        "metacarpal": lambda: bone(metacarpal, 7.5, 1.4),
        "carpal": lambda: mesh(carpal, (-1.2, -.2, -1.2), (1.2, 1.2, 1.2), .11, 0, .4),
        "humerus": lambda: bone(humerus, 17.0, 2.6, step=.17),
        "radius": lambda: bone(radius_bone, 18.0, 1.9, step=.15),
        "ulna": lambda: bone(ulna, 19.0, 1.5, step=.15),
        "femur": lambda: bone(femur, 19.0, 3.3, step=.19),
        "tibia": lambda: bone(tibia, 18.0, 2.3, step=.18),
        "fibula": lambda: bone(fibula, 26.0, 1.3, step=.15),
        "foot": lambda: bone(foot, 6.0, 1.9, step=.13),
    }
    wanted = sys.argv[1:] or list(meshes)
    packed = dict(np.load(OUT)) if sys.argv[1:] else {}
    for name in wanted:
        v, n, ao, tone, tri = meshes[name]()
        packed[name] = np.column_stack((v, n, ao, tone)).astype(np.float32)
        packed[name + "_i"] = tri.astype(np.uint32)
        print(f"{name:11s} {len(v):6d} nokta {len(tri):6d} ucgen  y {v[:, 1].min():.2f}..{v[:, 1].max():.2f}")
    OUT.parent.mkdir(exist_ok=True)
    np.savez(OUT, **packed)
    print(OUT, OUT.stat().st_size // 1024, "KB")
