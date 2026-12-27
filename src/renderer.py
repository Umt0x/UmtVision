"""Draws a frame on the graphics card: camera, bones, stones, light and the final mix."""

from functools import lru_cache
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import shaders
from effects import BONE_PATTERNS, STONES
from skeleton import body_bones, hand_bones, head_from_pose, skull_matrix


ASSETS = Path(__file__).resolve().parent.parent / "assets"
CORNERS = np.array((0, 0, 1, 0, 0, 1, 1, 1), np.float32)
BACKDROP = (.0706, .0706, .0706)


@lru_cache(maxsize=96)
def text_image(text, size, color, plate):
    font = ImageFont.truetype("seguisb.ttf", size)
    left, top, right, bottom = font.getbbox(text)
    ascent, descent = font.getmetrics()
    pad = (round(size * .62), round(size * .26)) if plate else (2, 2)
    width, height = right - left + pad[0] * 2, ascent + descent + pad[1] * 2
    image = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(image)
    if plate:
        draw.rounded_rectangle((0, 0, width - 1, height - 1), radius=round(height * .32), fill=(10, 12, 15, 168))
    draw.text((pad[0] - left, pad[1]), text, tuple(round(v * 255) for v in color), font)
    pixels = np.asarray(image, np.float32) / 255
    pixels = pixels * np.concatenate((np.repeat(pixels[..., 3:], 3, -1), np.ones_like(pixels[..., 3:])), -1)
    return width, height, np.rint(pixels * 255).astype(np.uint8).tobytes()


def glyph_strip():
    strip = Image.new("L", (16 * 18, 26))
    draw = ImageDraw.Draw(strip)
    font = ImageFont.truetype("consolab.ttf", 24)
    for i, char in enumerate("01<>+*HXZ#7E$K=%"):
        draw.text((i * 18 + 9, 13), char, 255, font, anchor="mm")
    return strip


def gem_mesh():
    """A faceted oval stone (kind 0) in a round gold setting with claws (kind 1)."""
    triangles, kinds = [], []

    def ring(count, radius, z, turn=0.0):
        a = np.arange(count) / count * 2 * np.pi + turn
        return np.stack((np.cos(a) * radius, np.sin(a) * radius, np.full(count, z)), -1)

    n = 10
    step = np.pi / n
    table, crown, girdle = ring(n, .50, .52), ring(n, .76, .36, step), ring(n * 2, .90, .10)
    top = np.array((0, 0, .54))
    for i in range(n):
        j = (i + 1) % n
        k, l, m = girdle[2 * i], girdle[2 * i + 1], girdle[(2 * i + 2) % (2 * n)]
        for face in ((top, table[i], table[j]), (table[i], crown[i], table[j]),
                     (table[j], crown[i], crown[j]),
                     (crown[i], k, l), (crown[i], l, m), (crown[i], m, crown[j])):
            triangles.append(face)
            kinds.append((0, len(triangles)))
    flat = np.array(triangles, float)
    normal = np.cross(flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    normal *= np.sign((normal * (flat.mean(axis=1) - (0, 0, -.2))).sum(1, keepdims=True))
    position = flat.reshape(-1, 3)
    normals = normal.repeat(3, 0)
    kind = np.array(kinds, float).repeat(3, 0)

    # Lathe the setting, then add small claws around it.
    profile = np.array(((.84, .06), (.88, .24), (.96, .30), (1.04, .26), (1.10, .12), (1.20, .06), (1.24, -.08), (1.16, -.22)))
    turn = np.linspace(0, 2 * np.pi, 49)
    grid = np.stack([np.stack((np.cos(turn) * r, np.sin(turn) * r, np.full(49, z)), -1) for r, z in profile])
    slope = np.gradient(profile, axis=0)
    facing = np.stack([np.stack((np.cos(turn) * -s[1], np.sin(turn) * -s[1], np.full(49, s[0])), -1) for s in slope])
    facing *= np.where(facing[..., 2:].mean() < 0, -1, 1)
    parts_p, parts_n = [], []

    def patch(points, vectors):
        a, b, c, d = points[:-1, :-1], points[1:, :-1], points[:-1, 1:], points[1:, 1:]
        parts_p.append(np.stack((a, b, c, c, b, d), 2).reshape(-1, 3))
        a, b, c, d = vectors[:-1, :-1], vectors[1:, :-1], vectors[:-1, 1:], vectors[1:, 1:]
        parts_n.append(np.stack((a, b, c, c, b, d), 2).reshape(-1, 3))

    patch(grid, facing)
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 11), np.linspace(-.2, np.pi / 2, 6))
    ball = np.stack((np.cos(u) * np.cos(v), np.sin(u) * np.cos(v), np.sin(v)), -1)
    for i in range(8):
        a = (i + .5) * np.pi / 4
        patch(ball * (.11, .11, .13) + (np.cos(a) * .92, np.sin(a) * .92, .25), ball)
    gold = np.concatenate(parts_p)
    gold_n = np.concatenate(parts_n)
    gold_n /= np.maximum(np.linalg.norm(gold_n, axis=1, keepdims=True), 1e-6)
    position = np.concatenate((position, gold))
    normals = np.concatenate((normals, gold_n))
    kind = np.concatenate((kind, np.tile((1.0, 0.0), (len(gold), 1))))
    return np.column_stack((position, normals, kind)).astype(np.float32)


class Batch:
    """An instanced quad with a growing instance buffer."""

    def __init__(self, ctx, program, corners, layout, names, floats):
        self.ctx, self.floats = ctx, floats
        self.program = program
        self.capacity = 4096
        self.buffer = ctx.buffer(reserve=self.capacity * floats * 4, dynamic=True)
        self.vao = ctx.vertex_array(program, [(corners, "2f", "in_corner"), (self.buffer, layout + "/i", *names)])

    def draw(self, rows):
        if not len(rows):
            return
        data = np.asarray(rows, np.float32)[-self.capacity:]
        self.buffer.orphan()
        self.buffer.write(data.tobytes())
        self.vao.render(moderngl.TRIANGLE_STRIP, instances=len(data))


class Mesh:
    def __init__(self, ctx, vertices, indices, programs):
        self.instances = ctx.buffer(reserve=48 * 32, dynamic=True)
        vertex, index = ctx.buffer(vertices.tobytes()), ctx.buffer(indices.tobytes())
        self.vaos = [ctx.vertex_array(program, [
            (vertex, "3f 3f 2f", "in_pos", "in_nrm", "in_shade"),
            (self.instances, "3f 3f 3f 3f/i", "i_x", "i_y", "i_z", "i_at")], index) for program in programs]

    def draw(self, blocks, which):
        data = np.asarray(blocks, np.float32)[:32]
        self.instances.write(data.tobytes())
        self.vaos[which].render(instances=len(data))


class Renderer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.size = None
        self.plate = self.plate_source = None
        self.stamp = self.solid_key = None
        self.solid_drawn = False
        self.corners = ctx.buffer(CORNERS.tobytes())
        program = lambda v, f: ctx.program(vertex_shader=v, fragment_shader=f)
        self.lit = program(shaders.BONE_VERTEX, shaders.BONE_LIT)
        self.rays = program(shaders.BONE_VERTEX, shaders.BONE_XRAY)
        self.gem = program(shaders.GEM_VERTEX, shaders.GEM_FRAGMENT)
        self.line = program(shaders.LINE_VERTEX, shaders.LINE_FRAGMENT)
        self.sprite = program(shaders.SPRITE_VERTEX, shaders.SPRITE_FRAGMENT)
        self.beam = program(shaders.BEAM_VERTEX, shaders.BEAM_FRAGMENT)
        self.blur = program(shaders.SCREEN_VERTEX, shaders.BLUR_FRAGMENT)
        self.label = program(shaders.LABEL_VERTEX, shaders.LABEL_FRAGMENT)
        self.final = program(shaders.SCREEN_VERTEX, shaders.COMPOSITE)

        quad = lambda p: ctx.vertex_array(p, [(self.corners, "2f", "in_corner")])
        self.blur_quad, self.label_quad, self.final_quad = quad(self.blur), quad(self.label), quad(self.final)
        self.lines = Batch(ctx, self.line, self.corners, "4f 1f 4f", ("i_ends", "i_width", "i_color"), 9)
        self.sprites = Batch(ctx, self.sprite, self.corners, "3f 4f 1f", ("i_place", "i_color", "i_kind"), 8)
        self.beams = Batch(ctx, self.beam, self.corners, "4f 2f 4f", ("i_ends", "i_width", "i_color"), 10)

        with np.load(ASSETS / "skeleton.npz") as data:
            names = [name for name in data.files if not name.endswith("_i")]
            self.meshes = {name: Mesh(ctx, data[name], data[name + "_i"], (self.lit, self.rays)) for name in names}
        gem = gem_mesh()
        self.gem_buffer = ctx.buffer(reserve=16 * 4 * 24, dynamic=True)
        self.gem_vao = ctx.vertex_array(self.gem, [
            (ctx.buffer(gem.tobytes()), "3f 3f 2f", "in_pos", "in_nrm", "in_kind"),
            (self.gem_buffer, "3f 3f 3f 3f 4f/i", "i_x", "i_y", "i_z", "i_at", "i_tint")])

        glyphs = glyph_strip()
        self.glyphs = ctx.texture(glyphs.size, 1, glyphs.tobytes(), alignment=1)
        self.texts = {}
        self.final["stones"].write(STONES.astype(np.float32).tobytes())
        self.final["backdrop"] = BACKDROP
        for unit, name in enumerate(("camera", "bones", "xray", "glow", "soft", "wide", "glyphs", "inner", "plate")):
            self.final[name] = unit

    # ---------------------------------------------------------------- targets
    def resize(self, size):
        ctx, self.size = self.ctx, size
        width, height = size

        def target(scale=1, components=4, dtype="f1"):
            texture = ctx.texture((max(1, width // scale), max(1, height // scale)), components, dtype=dtype)
            texture.repeat_x = texture.repeat_y = False
            return texture, ctx.framebuffer([texture])

        self.camera = ctx.texture(size, 3, alignment=1)
        self.camera.swizzle = "BGR1"
        self.camera.repeat_x = self.camera.repeat_y = False
        samples = min(4, ctx.max_samples)
        self.solid = ctx.framebuffer([ctx.renderbuffer(size, 4, samples=samples)],
                                     ctx.depth_renderbuffer(size, samples=samples))
        self.density = ctx.framebuffer([ctx.renderbuffer(size, 1, samples=samples, dtype="f2")])
        self.bones, self.bones_fbo = target()
        self.xray, self.xray_fbo = target(1, 1, "f2")
        self.inner, self.inner_fbo = target()
        self.glow, self.glow_fbo = target()
        self.small = [target(4), target(4)]
        self.tiny = [target(12), target(12)]
        for program in (self.lit, self.rays, self.gem, self.line, self.sprite, self.beam):
            program["size"] = size
        self.final["size"] = size

    def upload(self, frame, stamp):
        size = frame.shape[1::-1]
        if size != self.size:
            self.resize(size)
            self.stamp = self.solid_key = None
        if stamp != self.stamp:
            self.stamp = stamp
            self.camera.write(np.ascontiguousarray(frame))
            self.camera.build_mipmaps(max_level=4)

    def upload_plate(self, plate, vanish):
        """The picture of the empty room; unusable if the camera size has changed."""
        if plate is None or vanish <= 0 or plate.shape[1::-1] != self.size:
            return 0.0
        if plate is not self.plate_source:
            if self.plate:
                self.plate.release()
            self.plate_source = plate
            self.plate = self.ctx.texture(self.size, 3, np.ascontiguousarray(plate), alignment=1)
            self.plate.swizzle = "BGR1"
            self.plate.repeat_x = self.plate.repeat_y = False
            self.plate.build_mipmaps(max_level=4)
        return float(vanish)

    # ---------------------------------------------------------------- passes
    def draw_bones(self, groups, which):
        for name, blocks in groups.items():
            self.meshes[name].draw(blocks, which)

    def draw_gems(self, gems, time):
        rows = []
        for centers, axes, normal, radii, level in gems:
            for i in np.argsort(-centers[:, 2]):
                y = axes[i] / max(np.linalg.norm(axes[i]), 1e-6)
                z = normal - (normal @ y) * y
                z /= max(np.linalg.norm(z), 1e-6)
                # Keep every stone turned partly to the viewer.
                z = z + np.array((0, 0, -.55))
                z -= (z @ y) * y
                z /= max(np.linalg.norm(z), 1e-6)
                x = np.cross(y, z)
                r = radii[i]
                rows.append(np.concatenate((x * r * .80, y * r, z * r, centers[i], STONES[i], (level,))))
        if rows:
            data = np.array(rows, np.float32)[:24]
            self.gem_buffer.write(data.tobytes())
            self.gem["time"] = time % 1000
            self.gem_vao.render(moderngl.TRIANGLES, instances=len(data))

    def render(self, target, view, frame, stamp, scene):
        """`target` is a framebuffer; `view` is its size. `scene` holds one frame of everything."""
        ctx = self.ctx
        self.upload(frame, stamp)
        self.vanish = self.upload_plate(scene.get("plate"), scene.get("vanish", 0.0))
        width, height = self.size
        layers, portal, canvas = scene["layers"], scene["portal"], scene["canvas"]
        quad = portal.shown()
        open_ = quad is not None and portal.level > .01
        bone_window = open_ and portal.pattern in BONE_PATTERNS
        ctx.disable(moderngl.CULL_FACE | moderngl.BLEND | moderngl.DEPTH_TEST)

        # Bones and stones change with the camera picture, not with every drawn frame.
        key = (stamp, scene.get("revision"), frozenset(layers), portal.pattern if bone_window else None)
        if key != self.solid_key:
            self.solid_key = key
            self.draw_solids(scene, bone_window)

        # Light: everything here is added to the picture and also feeds the bloom.
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        self.glow_fbo.use()
        self.glow_fbo.clear()
        if canvas.beams:
            self.beam["time"] = scene["time"] % 1000
            self.beams.draw(canvas.beams)
        if canvas.lines:
            self.lines.draw(np.concatenate(canvas.lines))
        if canvas.sprites:
            self.sprites.draw(np.concatenate(canvas.sprites))
        ctx.disable(moderngl.BLEND)
        self.spread(self.glow, self.small)
        self.spread(self.small[0][0], self.tiny)

        self.mix(target, view, scene, quad, open_)

    def draw_solids(self, scene, bone_window):
        """Bones over the picture, and the complete skeleton for the hand frame."""
        ctx = self.ctx
        layers, face, pose, gems = scene["layers"], scene["face"], scene["pose"], scene["canvas"].gems
        pattern = scene["portal"].pattern
        hands = [hand_bones(points) for _, _, points in scene["hands"]]
        if pose is not None and (face is None or abs(face.data["yaw"]) > 62):
            face = head_from_pose(pose) or face
        body = {}
        if pose is not None and ("body" in layers or bone_window):
            body = body_bones(pose, scene["hands"], face, self.size)
        skull = {}
        if face is not None and ("skull" in layers or bone_window):
            skull["skull"], skull["jaw"] = skull_matrix(face)
        over = {}
        if "body" in layers:
            over.update(body)
        if "skull" in layers:
            over.update(skull)
        else:
            over.pop("vertebra", None)
        window = {**body, **skull}
        shown = hands if "hands" in layers else ()

        if bone_window and pattern == 1:
            # Kept in its own texture so that it never leaks out of the hand frame.
            self.solid_pass(window, hands, (), scene, self.inner, self.inner_fbo)
        self.solid_drawn = bool(over or gems or shown)
        if self.solid_drawn:
            self.solid_pass(over, shown, gems, scene, self.bones, self.bones_fbo)
        if bone_window and pattern == 0:
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            self.density.use()
            self.density.clear()
            self.rays["gain"] = .85
            neck = window.pop("vertebra", None)
            self.draw_bones(window, 1)
            if neck is not None:
                self.rays["gain"] = .42
                self.draw_bones({"vertebra": neck}, 1)
            self.rays["gain"] = 1.0
            for bones in hands:
                self.draw_bones(bones, 1)
            ctx.copy_framebuffer(self.xray_fbo, self.density)
            ctx.disable(moderngl.BLEND)

    def solid_pass(self, bones, hands, gems, scene, texture, fbo):
        """Lit bones and stones, resolved from one antialiased target into `texture`."""
        ctx = self.ctx
        self.solid.use()
        self.solid.clear(0, 0, 0, 0, 1)
        ctx.enable(moderngl.DEPTH_TEST)
        self.draw_bones(bones, 0)
        for blocks in hands:
            self.clear_depth()
            self.draw_bones(blocks, 0)
        if gems:
            self.clear_depth()
            self.draw_gems(gems, scene["time"])
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.copy_framebuffer(fbo, self.solid)
        texture.build_mipmaps(max_level=4)

    def clear_depth(self):
        """Hands are always in front of the trunk, whatever their own depth origin is."""
        self.solid.color_mask = (False, False, False, False)
        self.solid.clear(depth=1)
        self.solid.color_mask = (True, True, True, True)
        self.solid.use()

    def spread(self, source, pair):
        (first, first_fbo), (second, second_fbo) = pair
        for image, fbo, step in ((source, second_fbo, (1 / first.width, 0)), (second, first_fbo, (0, 1 / first.height))):
            fbo.use()
            image.use(0)
            self.blur["step_"] = step
            self.blur_quad.render(moderngl.TRIANGLE_STRIP)

    def fit(self, view):
        width, height = self.size
        scale = min(view[0] / width, view[1] / height)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        return ((view[0] - w) // 2, (view[1] - h) // 2, w, h)

    def mix(self, target, view, scene, quad, open_):
        ctx, final = self.ctx, self.final
        x, y, w, h = self.fit(view)
        target.use()
        target.viewport = (0, 0, *view)
        target.clear(*BACKDROP, 1)
        target.viewport = (x, y, w, h)
        for unit, texture in enumerate((self.camera, self.bones, self.xray, self.glow,
                                        self.small[0][0], self.tiny[0][0], self.glyphs, self.inner, self.plate or self.camera)):
            texture.use(unit)
        portal = scene["portal"]
        final["view"] = (w, h)
        final["mirror"] = float(scene["mirror"])
        final["time"] = scene["time"] % 1000
        final["level"] = portal.level if open_ else 0.0
        final["vanish"] = self.vanish
        final["dim"] = 0.0 if portal.pinned else 1.0
        final["power"] = scene.get("power", (0.0, 0.0, 0.0, 0.0))
        final["pattern"] = float(portal.pattern)
        final["bone_mix"] = scene["bone_mix"] if self.solid_drawn else 0.0
        final["radius"] = float(scene.get("radius", 0))
        if open_:
            final["quad"].write(quad.astype(np.float32).tobytes())
        age, center, wave = scene["snap"]
        final["snap"] = (*map(float, center), age)
        final["wave"] = wave
        self.final_quad.render(moderngl.TRIANGLE_STRIP)
        self.draw_labels(scene, w, h)

    def draw_labels(self, scene, w, h):
        labels = scene["canvas"].labels
        if not labels:
            return
        ctx = self.ctx
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        scale = w / self.size[0]
        for text, (px, py), size, color, alpha, anchor, plate in labels:
            points = int(np.clip(round(size * w / 1280), 11, 40))
            key = (text, points, color, plate)
            item = self.texts.pop(key, None)
            if item is None:
                tw, th, pixels = text_image(*key)
                item = ctx.texture((tw, th), 4, pixels, alignment=1)
                if len(self.texts) > 60:
                    self.texts.pop(next(iter(self.texts))).release()
            self.texts[key] = item
            tw, th = item.size
            left = ((self.size[0] - px) if scene["mirror"] else px) * scale - tw * anchor[0]
            top = py * scale - th * anchor[1]
            left, top = round(min(max(left, 6), w - tw - 6)), round(min(max(top, 6), h - th - 6))
            self.label["box"] = (left / w * 2 - 1, 1 - top / h * 2, (left + tw) / w * 2 - 1, 1 - (top + th) / h * 2)
            self.label["alpha"] = float(alpha)
            item.use(0)
            self.label_quad.render(moderngl.TRIANGLE_STRIP)
        ctx.disable(moderngl.BLEND)

    def snapshot(self, frame, stamp, scene):
        """Render at camera resolution and return RGB pixels, top row first."""
        self.upload(frame, stamp)
        fbo = self.ctx.simple_framebuffer(self.size, 3)
        try:
            self.render(fbo, self.size, frame, stamp, {**scene, "radius": 0})
            pixels = np.frombuffer(fbo.read(components=3, alignment=1), np.uint8)
            return pixels.reshape(self.size[1], self.size[0], 3)[::-1].copy()
        finally:
            fbo.release()
