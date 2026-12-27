"""GLSL sources. Internal textures keep image row 0 at v = 0, so pixels map straight to uv."""

NOISE = """
float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float hash3(vec3 p){ p = fract(p * vec3(.1031, .1030, .0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
float grain2(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
float grain3(vec3 p){ vec3 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  vec2 e = vec2(0, 1);
  return mix(mix(mix(hash3(i + e.xxx), hash3(i + e.yxx), f.x), mix(hash3(i + e.xyx), hash3(i + e.yyx), f.x), f.y),
             mix(mix(hash3(i + e.xxy), hash3(i + e.yxy), f.x), mix(hash3(i + e.xyy), hash3(i + e.yyy), f.x), f.y), f.z); }
float fbm(vec2 p){ return grain2(p) * .55 + grain2(p * 2.1 + 7.) * .28 + grain2(p * 4.3 + 3.) * .17; }
"""

BONE_VERTEX = """#version 330
in vec3 in_pos; in vec3 in_nrm; in vec2 in_shade;
in vec3 i_x; in vec3 i_y; in vec3 i_z; in vec3 i_at;
uniform vec2 size;
out vec3 v_nrm; out vec3 v_obj; out vec2 v_shade;
void main(){
  vec3 p = i_x * in_pos.x + i_y * in_pos.y + i_z * in_pos.z + i_at;
  v_nrm = i_x * in_nrm.x / dot(i_x, i_x) + i_y * in_nrm.y / dot(i_y, i_y) + i_z * in_nrm.z / dot(i_z, i_z);
  // Bones are stretched along y only; undo that so that the surface grain stays round.
  v_obj = in_pos * vec3(1, length(i_y) / length(i_x), 1); v_shade = in_shade;
  gl_Position = vec4(p.xy / size * 2. - 1., clamp(p.z / (size.x * 3.), -.99, .99), 1);
}"""

BONE_LIT = "#version 330\n" + NOISE + """
in vec3 v_nrm; in vec3 v_obj; in vec2 v_shade; out vec4 color;
void main(){
  vec3 n = normalize(v_nrm);
  float ao = v_shade.x;
  float key = max((dot(n, normalize(vec3(-.52, -.66, -.62))) + .18) / 1.18, 0.);
  float fill = max(dot(n, normalize(vec3(.8, .05, -.45))), 0.);
  float sky = .5 - .5 * n.y;
  float grain = grain3(v_obj * 3.1) * .55 + grain3(v_obj * 9.) * .45;
  vec3 ivory = mix(vec3(.80, .70, .53), vec3(.97, .92, .80), smoothstep(.15, .75, grain * .6 + ao * .4));
  vec3 base = mix(ivory, vec3(.70, .78, .80), v_shade.y);
  base = mix(vec3(.23, .13, .08), base, smoothstep(.0, .62, ao));
  vec3 light = vec3(1.12, 1.04, .93) * key + vec3(.20, .27, .36) * fill + mix(vec3(.10, .09, .09), vec3(.25, .27, .30), sky);
  float shine = pow(max(dot(n, normalize(vec3(-.30, -.40, -.98))), 0.), 38.) * .24 * ao;
  float rim = pow(1. - abs(n.z), 3.) * .30;
  vec3 c = base * light * mix(.30, 1., ao) + shine + rim * vec3(.42, .60, .72) * ao;
  color = vec4(pow(c, vec3(.88)), 1);
}"""

BONE_XRAY = """#version 330
in vec3 v_nrm; in vec3 v_obj; in vec2 v_shade; out vec4 color;
uniform float gain;
void main(){
  float edge = 1. - abs(normalize(v_nrm).z);
  color = vec4(gain * (.10 + .95 * pow(edge, 2.1)) * mix(1., .45, v_shade.y));
}"""

GEM_VERTEX = """#version 330
in vec3 in_pos; in vec3 in_nrm; in vec2 in_kind;
in vec3 i_x; in vec3 i_y; in vec3 i_z; in vec3 i_at; in vec4 i_tint;
uniform vec2 size;
out vec3 v_nrm; out vec3 v_obj; out vec2 v_kind; flat out vec4 v_tint;
void main(){
  vec3 p = i_x * in_pos.x + i_y * in_pos.y + i_z * in_pos.z + i_at;
  v_nrm = i_x * in_nrm.x / dot(i_x, i_x) + i_y * in_nrm.y / dot(i_y, i_y) + i_z * in_nrm.z / dot(i_z, i_z);
  v_obj = in_pos; v_kind = in_kind; v_tint = i_tint;
  gl_Position = vec4(p.xy / size * 2. - 1., clamp(p.z / (size.x * 3.), -.99, .99), 1);
}"""

GEM_FRAGMENT = "#version 330\n" + NOISE + """
in vec3 v_nrm; in vec3 v_obj; in vec2 v_kind; flat in vec4 v_tint; out vec4 color;
uniform float time;
float studio(vec3 r){                      // soft boxes reflected by polished faces
  float a = smoothstep(.35, .95, dot(r, normalize(vec3(-.55, -.70, -.45))));
  float b = smoothstep(.72, .98, dot(r, normalize(vec3(.75, -.20, -.60)))) * .55;
  float c = smoothstep(.0, .5, sin(r.y * 7. + r.x * 3.)) * .22;
  return a + b + c;
}
void main(){
  vec3 n = normalize(v_nrm);
  if (n.z > 0.) n = -n;
  vec3 r = reflect(vec3(0, 0, 1), n);
  if (v_kind.x > .5) {                     // gold setting
    float s = studio(r);
    vec3 gold = mix(vec3(.26, .12, .03), vec3(1., .72, .28), .22 + .78 * clamp(s, 0., 1.)) + vec3(1., .93, .72) * pow(s, 3.) * .30;
    gold += v_tint.rgb * .07 * (1. + v_tint.a);
    color = vec4(gold, 1);
    return;
  }
  // Light bent by the lower facets: every facet sees its own part of the stone.
  float id = v_kind.y;
  vec2 q = v_obj.xy + n.xy * .55;
  float a = atan(q.y, q.x) + id * 1.7;
  float inner = .5 + .5 * sin(a * 5. + length(q) * 9. + id * 4. + n.x * 6. - n.y * 5.);
  float twinkle = pow(.5 + .5 * sin(id * 12.9 + time * 1.4 + n.x * 9. + n.y * 7.), 6.);
  float swirl = fbm(v_obj.xy * 2.6 + vec2(time * .22, -time * .17) + id * .02);
  float core = exp(-3.2 * dot(v_obj.xy, v_obj.xy));
  vec3 tint = v_tint.rgb;
  vec3 c = tint * (.16 + .62 * inner * inner + .55 * core + .35 * swirl);
  c += mix(tint, vec3(1), .45) * (twinkle * .42 + core * .30 * (1. + v_tint.a * 1.6));
  c += pow(clamp(studio(r), 0., 1.), 2.) * vec3(.62);
  c *= 1. + v_tint.a * .7;
  color = vec4(c, 1);
}"""

LINE_VERTEX = """#version 330
in vec2 in_corner; in vec4 i_ends; in float i_width; in vec4 i_color;
uniform vec2 size;
out vec2 v_p; flat out float v_len; flat out float v_half; flat out vec4 v_color;
void main(){
  vec2 a = i_ends.xy, b = i_ends.zw, d = b - a;
  float l = length(d); d = l > 1e-4 ? d / l : vec2(1, 0);
  float pad = i_width * .5 + 1.2;
  v_p = vec2(mix(-pad, l + pad, in_corner.x), (in_corner.y * 2. - 1.) * pad);
  v_len = l; v_half = i_width * .5; v_color = i_color;
  vec2 p = a + d * v_p.x + vec2(-d.y, d.x) * v_p.y;
  gl_Position = vec4(p / size * 2. - 1., 0, 1);
}"""

LINE_FRAGMENT = """#version 330
in vec2 v_p; flat in float v_len; flat in float v_half; flat in vec4 v_color; out vec4 color;
void main(){
  float d = length(vec2(v_p.x - clamp(v_p.x, 0., v_len), v_p.y));
  float a = clamp(v_half + .6 - d, 0., 1.) * v_color.a;
  color = vec4(v_color.rgb * a, a);
}"""

SPRITE_VERTEX = """#version 330
in vec2 in_corner; in vec3 i_place; in vec4 i_color; in float i_kind;
uniform vec2 size;
out vec2 v_p; flat out vec4 v_color; flat out int v_kind;
void main(){
  v_p = in_corner * 2. - 1.; v_color = i_color; v_kind = int(i_kind + .5);
  gl_Position = vec4((i_place.xy + v_p * i_place.z) / size * 2. - 1., 0, 1);
}"""

SPRITE_FRAGMENT = """#version 330
in vec2 v_p; flat in vec4 v_color; flat in int v_kind; out vec4 color;
void main(){
  float r = length(v_p), a; vec3 c = v_color.rgb;
  if (v_kind == 1) {
    float rays = max(0., 1. - 9. * abs(v_p.x * v_p.y) - r);
    a = exp(-9. * r * r) * .75 + rays * rays * .8;
    c = mix(c, vec3(1), exp(-34. * r * r));
  } else if (v_kind == 2) {
    vec2 q = vec2(abs(v_p.x), -v_p.y) * 1.25 + vec2(0, .30);
    float d = q.y + q.x > 1. ? length(q - vec2(.25, .75)) - .3536
            : sqrt(min(dot(q - vec2(0, 1), q - vec2(0, 1)), dot(q - .5 * max(q.x + q.y, 0.), q - .5 * max(q.x + q.y, 0.)))) * sign(q.x - q.y);
    a = smoothstep(.05, -.05, d) * (.65 + .5 * smoothstep(-.35, 0., d));
  } else if (v_kind == 3) {
    a = smoothstep(.16, .0, abs(r - .8));
  } else {
    a = exp(-4.6 * r * r) - .01;
  }
  a = max(a, 0.) * v_color.a;
  color = vec4(c * a, a);
}"""

BEAM_FRAGMENT = "#version 330\n" + NOISE + """
in vec2 v_uv; flat in vec4 v_color; flat in float v_len; out vec4 color;
uniform float time;
void main(){
  float y = abs(v_uv.y), x = v_uv.x;
  float flow = fbm(vec2(x * v_len * .012 - time * 9., v_uv.y * 1.6 + 3.));
  float core = exp(-y * y * 150.);
  float body = exp(-y * y * 20.) * (.40 + .70 * flow);
  float halo = max(exp(-y * y * 4.5) - .011, 0.) * .14;
  float ends = smoothstep(0., .015, x);
  vec3 c = v_color.rgb * (body + halo) + vec3(1., .86, .78) * core * .95;
  color = vec4(c * v_color.a * ends, 1);
}"""

BEAM_VERTEX = """#version 330
in vec2 in_corner; in vec4 i_ends; in vec2 i_width; in vec4 i_color;
uniform vec2 size;
out vec2 v_uv; flat out vec4 v_color; flat out float v_len;
void main(){
  vec2 d = i_ends.zw - i_ends.xy; v_len = max(length(d), 1e-3); d /= v_len;
  v_uv = vec2(in_corner.x, in_corner.y * 2. - 1.); v_color = i_color;
  float w = mix(i_width.x, i_width.y, in_corner.x) * 3.2;
  vec2 p = mix(i_ends.xy, i_ends.zw, in_corner.x) + vec2(-d.y, d.x) * v_uv.y * w;
  gl_Position = vec4(p / size * 2. - 1., 0, 1);
}"""

SCREEN_VERTEX = """#version 330
in vec2 in_corner; out vec2 uv;
void main(){ uv = in_corner; gl_Position = vec4(in_corner * 2. - 1., 0, 1); }"""

BLUR_FRAGMENT = """#version 330
in vec2 uv; out vec4 color; uniform sampler2D image; uniform vec2 step_;
void main(){
  vec4 c = texture(image, uv) * .1964;
  c += (texture(image, uv + step_ * 1.411) + texture(image, uv - step_ * 1.411)) * .2969;
  c += (texture(image, uv + step_ * 3.294) + texture(image, uv - step_ * 3.294)) * .0945;
  c += (texture(image, uv + step_ * 5.176) + texture(image, uv - step_ * 5.176)) * .0104;
  color = c;
}"""

LABEL_VERTEX = """#version 330
in vec2 in_corner; uniform vec4 box; out vec2 uv;
void main(){ uv = in_corner; gl_Position = vec4(mix(box.xy, box.zw, in_corner), 0, 1); }"""

LABEL_FRAGMENT = """#version 330
in vec2 uv; out vec4 color; uniform sampler2D image; uniform float alpha;
void main(){ color = texture(image, uv) * alpha; }"""

COMPOSITE = "#version 330\n" + NOISE + """
in vec2 uv; out vec4 color;
uniform sampler2D camera, bones, xray, glow, soft, wide, glyphs, inner, plate;
uniform float vanish;                      // 0 visible, 1 gone
uniform vec2 size, view;
uniform vec4 power;                        // centre in pixels, id, strength
uniform float dim, mirror, time, level, bone_mix, radius, pattern;
uniform vec2 quad[4];
uniform vec3 snap;                         // centre in pixels, age or -1
uniform vec2 wave;                         // reach, re-formed part
uniform vec3 stones[6];
uniform vec3 backdrop;

float lum(vec3 c){ return dot(c, vec3(.299, .587, .114)); }
vec3 cam(vec2 p){ return texture(camera, p).rgb; }
vec3 cam(vec2 p, float lod){ return textureLod(camera, p, lod).rgb; }

vec2 sobel(vec2 p, float lod, float reach){
  vec2 e = reach / size;
  float a = lum(cam(p + vec2(-e.x, -e.y), lod)), b = lum(cam(p + vec2(0, -e.y), lod)), c = lum(cam(p + vec2(e.x, -e.y), lod));
  float d = lum(cam(p + vec2(-e.x, 0), lod)), f = lum(cam(p + vec2(e.x, 0), lod));
  float g = lum(cam(p + vec2(-e.x, e.y), lod)), h = lum(cam(p + vec2(0, e.y), lod)), i = lum(cam(p + vec2(e.x, e.y), lod));
  return vec2(c + 2. * f + i - a - 2. * d - g, g + 2. * h + i - a - 2. * b - c);
}

float inside(vec2 p){                      // signed distance to the hand frame, positive inside
  float d = 1e6; float turn = 0.;
  for (int i = 0; i < 4; i++) { vec2 a = quad[i], b = quad[(i + 1) % 4]; turn += a.x * b.y - a.y * b.x; }
  for (int i = 0; i < 4; i++) {
    vec2 a = quad[i], e = quad[(i + 1) % 4] - a;
    d = min(d, sign(turn) * (e.x * (p.y - a.y) - e.y * (p.x - a.x)) / max(length(e), 1.));
  }
  return d;
}

vec3 heat(float t){
  t = clamp(t, 0., 1.);
  vec3 c = mix(vec3(.02, .01, .16), vec3(.35, .02, .55), smoothstep(0., .25, t));
  c = mix(c, vec3(.90, .12, .32), smoothstep(.22, .48, t));
  c = mix(c, vec3(1., .58, .08), smoothstep(.45, .70, t));
  return mix(c, vec3(1., .98, .78), smoothstep(.68, 1., t));
}
vec3 rainbow(float h){ return .55 + .45 * cos(6.2832 * (h + vec3(0, .33, .67))); }

vec3 pattern_color(vec2 p, vec2 px){
  int k = int(pattern + .5);
  if (k == 0) {                            // x-ray
    float l = lum(cam(p, 1.6));
    float tissue = smoothstep(.0, 1., l) * .50 + .06;
    float density = 1. - exp(-texture(xray, p).r * 1.25);
    vec3 c = vec3(.10, .34, .62) * tissue + vec3(.03, .10, .22);
    c += vec3(.12, .30, .48) * length(sobel(p, 1.5, 2.)) * .45;
    c = mix(c, vec3(.86, .97, 1.), density);
    c *= .93 + .07 * sin(px.y * 1.6);
    c += .10 * exp(-pow(fract(p.y - time * .22) * 14., 2.)) * vec3(.4, .8, 1.);
    return c + (hash(px + time) - .5) * .06;
  }
  if (k == 1) {                            // skeleton on a dimmed picture
    float l = lum(cam(p, 1.));
    vec3 c = vec3(.10, .15, .19) * (.25 + l * 1.05);
    vec4 bone = texture(inner, p);
    float shade = textureLod(inner, p + vec2(4., 6.) / size, 3.5).a;
    c *= 1. - .75 * shade;
    c += vec3(.10, .34, .40) * textureLod(inner, p, 4.).a * .55;
    return mix(c, bone.rgb * 1.06, bone.a);
  }
  if (k == 2) {
    float l = lum(cam(p, 2.));
    vec3 c = heat(l * 1.12 + .04 * sin(px.y * .05 + time));
    return c * (.92 + .08 * sin(px.y * 2.));
  }
  if (k == 3) {
    vec2 g = sobel(p, .6, 1.4);
    float e = smoothstep(.16, .85, length(g));
    vec3 tint = rainbow(atan(g.y, g.x) / 6.2832 + time * .12 + p.x * .6);
    return cam(p, 1.) * vec3(.05, .05, .10) + tint * e * 1.5;
  }
  if (k == 4) {
    vec2 cell = vec2(7., 10.);
    vec2 id = floor(px / cell), f = fract(px / cell);
    vec2 at = (id + .5) * cell / size;
    float l = smoothstep(.10, .80, lum(cam(at, 2.4))) + length(sobel(at, 2., 3.)) * .9;
    float speed = 5. + 9. * hash(vec2(id.x, 3.));
    float drop = fract((id.y * .035) - time * speed * .035 + hash(vec2(id.x, 9.)));
    float trail = pow(1. - drop, 3.);
    float glyph = floor(hash(id + floor(time * (2. + 3. * hash(id)))) * 16.);
    float ink = texture(glyphs, vec2((glyph + f.x) / 16., f.y)).r;
    vec3 c = mix(vec3(.05, .85, .30), vec3(.80, 1., .86), smoothstep(.86, 1., trail));
    return c * ink * (l * 1.25 + trail * (.12 + .5 * l) + .03) + vec3(0, .05, .025) * (.4 + l);
  }
  if (k == 5) {
    vec3 c = cam(p, 1.);
    c = mix(vec3(lum(c)), c, 1.75);
    c = floor(clamp(c, 0., 1.) * 4.5 + .5) / 4.5;
    mat2 turn = mat2(.8, -.6, .6, .8);
    vec2 g = fract(turn * px / 7.) - .5;
    float dot_ = smoothstep(.05, -.05, length(g) - .62 * sqrt(1. - clamp(lum(cam(p, 2.)), 0., 1.)));
    c = mix(c, c * .52, dot_);
    float ink = smoothstep(.42, .85, length(sobel(p, 1., 1.6)));
    return mix(c * 1.12 + .04, vec3(.04, .03, .07), ink);
  }
  if (k == 6) {
    vec2 mid = (quad[0] + quad[1] + quad[2] + quad[3]) / 4.;
    vec2 d = px - mid;
    float slice = 6.2832 / 10., a = atan(d.y, d.x) + time * .15;
    a = abs(mod(a, slice) - slice * .5) - time * .10;
    vec2 q = (mid + length(d) * vec2(cos(a), sin(a)) * 1.05) / size;
    vec3 c = cam(abs(1. - abs(fract(q * .5) * 2. - 1.)), .5);
    return mix(vec3(lum(c)), c, 1.45) * (.75 + .5 * rainbow(length(d) / size.x * 1.6 - time * .1));
  }
  if (k == 7) {
    float s = 15.;
    vec2 id = floor(px / s), f = fract(px / s) - .5;
    vec3 c = cam((id + .5) * s / size, 3.2);
    c = mix(vec3(lum(c)), c, 1.55);
    float led = smoothstep(.50, .38, length(f));
    return c * (1.35 * led + .10) + pow(c, vec3(3.)) * exp(-9. * dot(f, f)) * .5;
  }
  float band = step(.94, hash(vec2(floor(px.y / 9.), floor(time * 13.)))) * (hash(vec2(floor(time * 13.), 4.)) - .5) * 60.;
  vec2 o = vec2(band, 0) / size, s = vec2(4. + 3. * sin(time * 2.), 0) / size;
  float r = lum(cam(p + o + s, 1.)), g = lum(cam(p + o, 1.)), b = lum(cam(p + o - s, 1.));
  vec3 c = vec3(.18, .85, 1.) * g * .85 + vec3(.75, .10, .75) * abs(r - b) * 2.4;
  c += vec3(.25, .85, 1.) * length(sobel(p + o, 1., 1.6)) * .55;
  c *= .68 + .32 * sin(px.y * 2.1 - time * 6.);
  return c + vec3(.01, .05, .09) + .12 * exp(-pow(fract(p.y + time * .3) * 10., 2.)) * vec3(.4, .9, 1.);
}

void main(){
  vec2 p = vec2(mirror > .5 ? 1. - uv.x : uv.x, 1. - uv.y);
  vec2 px = p * size;
  float front = 0., gone = 0.;
  if (snap.z >= 0.) {
    vec2 d = px - snap.xy;
    float far = wave.x * 1.55 * size.x, r = length(d) + .001;
    front = exp(-pow((r - far) / (.055 * size.x), 2.)) * step(snap.z, .30);
    px += d / r * front * -46.; p = px / size;
    gone = smoothstep(far, far - .16 * size.x, r);
  }
  float pw = power.w, pid = power.z;
  vec2 from = px - power.xy;
  float rad = length(from) + .001;
  if (pw > 0.) {
    if (pid == 1.) p += (from / rad * sin(rad * .055 - time * 22.) * 16. * exp(-rad / (.35 * size.x))
                        + vec2(sin(time * 61.), cos(time * 53.)) * 5.) * pw / size;
    else if (pid == 2.) {
      float turn = pw * 4.5 * exp(-rad * rad / pow(.17 * size.x, 2.));
      mat2 m = mat2(cos(turn), sin(turn), -sin(turn), cos(turn));
      p = (power.xy + m * from) / size;
    }
    else if (pid == 3.) p += vec2(sin(px.y * .03 + time * 5.), cos(px.x * .025 + time * 4.)) * 9. * pw / size;
  }
  vec3 c = cam(p);
  if (vanish > 0.) {                        // the empty room shows where the picture differs from it
    float body = smoothstep(.10, .30, length(textureLod(camera, p, 3.).rgb - textureLod(plate, p, 3.).rgb));
    vec2 bend = vec2(sin(px.y * .05 + time * 6.), cos(px.x * .045 + time * 5.)) * body * (3. + 22. * (1. - vanish)) / size;
    vec3 room = texture(plate, p + bend).rgb + vec3(.5, .8, 1.) * body * (1. - body) * .35;
    float n = fbm(px / 26.);
    float gone_ = smoothstep(n - .03, n + .03, vanish * 1.3 - .15);
    float spark = smoothstep(.09, .0, abs(n - (vanish * 1.3 - .15))) * body * step(vanish, .999);
    c = mix(c, room, gone_) + vec3(.4, .8, 1.) * spark;
  }
  c = mix(c, c * c * (3. - 2. * c), .22);
  if (pw > 0.) {
    float lum = dot(c, vec3(.299, .587, .114));
    vec3 to = c;
    if (pid == 1.) to = c * vec3(1.1, .7, 1.35) + vec3(.06, 0, .1);
    else if (pid == 2.) to = c * vec3(.7, .85, 1.3) + vec3(0, .02, .12) * exp(-rad / (.3 * size.x));
    else if (pid == 3.) to = mix(c.brg, vec3(lum * 1.5, lum * .25, lum * .3), .5 + .4 * sin(time * 2.));
    else if (pid == 4.) to = vec3(lum) * vec3(1.25, .85, .45) + cam(p + from / size * .06) * vec3(.35, .18, .0);
    else if (pid == 5.) to = mix(vec3(lum), c, .2) * vec3(.65, 1.15, .75) * (.9 + .1 * step(.5, fract(rad * .02 - time)));
    else if (pid == 6.) {
      vec2 off = from / size * (.07 + .03 * sin(time * 3.));
      to = (c + cam(p - off) + cam(p - off * 2.)) / 3. * vec3(1.25, 1.12, .55);
    }
    c = mix(c, to, pw);
  }

  float d = level > 0. ? inside(px) : -1.;
  float window = level > 0. ? smoothstep(-.8, .8, d) : 0.;
  if (bone_mix > 0.) {
    vec4 b = texture(bones, p);
    float shade = textureLod(bones, p + vec2(3., 5.) / size, 3.).a;
    c *= 1. - .42 * shade * bone_mix;
    c = mix(c, b.rgb, b.a * bone_mix);
  }
  if (window > 0.) {
    vec3 w = pattern_color(p, px);
    w += vec3(.35, .75, 1.) * exp(-d / 9.) * .35;             // light from the edge
    w = mix(w, vec3(1), pow(1. - level, 2.) * .8);
    c = mix(c, w, window);
  } else if (level > 0.) {
    c *= 1. - .34 * level * dim;                                    // the room dims behind the frame
  }
  c += texture(glow, p).rgb + texture(soft, p).rgb * .85 + texture(wide, p).rgb * .75;

  if (gone > 0.) {                          // white, then the picture grows back from dust
    float n = fbm(px / 34.) * .72 + hash(floor(px / 2.5)) * .28;
    float back = wave.y * 1.25 - .10;
    float shown = smoothstep(n - .015, n + .015, back);
    float ember = smoothstep(.13, .0, n - back) * (1. - shown) * step(.001, wave.y);
    vec3 tint = stones[int(mod(floor(fbm(px / 150. + 4.) * 13.), 6.))];
    vec3 white = vec3(1.) - .05 * fbm(px / 90. + time * .4);
    white = mix(white, tint * .8 + .35, ember);
    c = mix(c, mix(white, c, shown), gone);
  }
  c += front * vec3(1., .98, .94) * 1.1;

  vec2 e = uv - .5;
  c *= 1. - .30 * dot(e, e) * (1. - gone);
  vec2 q = abs(uv - .5) * view - view * .5 + radius;
  float edge = clamp(.5 - (length(max(q, 0.)) + min(max(q.x, q.y), 0.) - radius), 0., 1.);
  color = vec4(mix(backdrop, clamp(c, 0., 1.), radius > 0. ? edge : 1.), 1);
}"""
