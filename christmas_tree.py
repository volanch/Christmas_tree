"""
only needs numpy

Controls:
  SPACE       = pause / resume
  R           = replay build-up
  F           = launch firework
  Drag        = rotate tree manually
  Scroll      = zoom in / out
  Up / Down   = tilt camera
  ESC         = quit
"""
import math
import time
import numpy as np

W = H = 805
rng = np.random.default_rng(7)

TREE_H, TREE_R, BASE_Y, TIERS = 2.6, 1.15, -1.25, 6
GOLD = (255, 205, 75)
RED = (235, 55, 55)
LIGHTS = [RED, GOLD, (80, 160, 255), (255, 130, 200), (255, 245, 200)]

GIFTS = [
    (215, 1.15, (.48, .34, .44), 20, (70, 115, 210), GOLD, 0.2),
    (325, 1.20, (.52, .32, .46), -25, RED, GOLD, 0.5),
    (35,  1.10, (.40, .28, .40), 15, (65, 165, 95), RED, 0.8),
]


def rot_y(p, a):
    c, s = math.cos(a), math.sin(a)
    return p @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T


def tree_radius(h):
    frac = (h * TIERS) % 1.0
    return TREE_R * (1 - h) * (0.68 + 0.32 * (1 - frac))


def box_surface(size, n):
    sx, sy, sz = size
    areas = np.array([sy * sz, sy * sz, sx * sz, sx * sz, sx * sy, sx * sy])
    face = rng.choice(6, n, p=areas / areas.sum())
    pts = rng.uniform(-.5, .5, (n, 3)) * np.array(size)
    nrm = np.zeros((n, 3))
    for f in range(6):
        m = face == f
        axis, sign = f // 2, (1 if f % 2 else -1)
        pts[m, axis] = sign * size[axis] / 2
        nrm[m, axis] = sign
    return pts, nrm


class Cloud:
    def __init__(self):
        self._p, self._c, self._t, self._g, self._prio, self._tag = [], [], [], [], [], []

    def add(self, pts, color, t0, glyph_bias=0.0, priority=0, tag=0):
        # tags: 0=default, 1=ground, 2=tree/swayable, 3=fairy_light
        pts = np.asarray(pts, float).reshape(-1, 3)
        n = len(pts)
        self._p.append(pts)
        self._c.append(np.broadcast_to(np.asarray(color, float), (n, 3)).copy())
        self._t.append(np.broadcast_to(np.asarray(t0, float), (n,)).copy())
        self._g.append(np.full(n, glyph_bias, float))
        self._prio.append(np.full(n, priority, float))
        self._tag.append(np.full(n, tag, np.int8))

    def finish(self):
        self.pos = np.concatenate(self._p)
        self.col = np.clip(np.concatenate(self._c), 0, 255)
        self.t0 = np.concatenate(self._t)
        self.bias = np.concatenate(self._g)
        self.prio = np.concatenate(self._prio)
        self.tag = np.concatenate(self._tag)
        self.phase = rng.uniform(0, 2 * np.pi, len(self.pos))
        # Per-point character spread so adjacent points show varied symbols
        self.jitter = rng.uniform(-0.14, 0.14, len(self.pos))
        return self


def build_scene():
    cloud = Cloud()

    # 1. Concentric dashed ground rings
    n = 4700
    ring_idx = rng.integers(1, 13, n)
    r = (ring_idx / 12.0) * 2.15 + rng.normal(0, 0.015, n)
    a = rng.random(n) * 2 * np.pi
    pts = np.stack([r * np.cos(a), np.full(n, BASE_Y - 0.02), r * np.sin(a)], 1)
    shade = 70 + (1 - np.clip(r / 2.2, 0, 1)) * 105
    col = np.stack([shade * 0.85, shade * 0.92, shade], 1)
    cloud.add(pts, col, r * 0.28, glyph_bias=-0.42, priority=0, tag=1)

    # 2. Trunk
    n = 140
    a = rng.random(n) * 2 * np.pi
    pts = np.stack([.10 * np.cos(a), BASE_Y + rng.random(n) * .28, .10 * np.sin(a)], 1)
    cloud.add(pts, (125, 82, 45), 0.1, priority=1, tag=0)

    # 3. Foliage shell
    n = 6300
    h = rng.random(n) ** 0.88
    a = rng.random(n) * 2 * np.pi
    r = tree_radius(h) * (0.84 + 0.16 * rng.random(n))
    pts = np.stack([r * np.cos(a), BASE_Y + h * TREE_H, r * np.sin(a)], 1)
    k = rng.random((n, 1))
    col = np.hstack([25 + 45 * k, 125 + 115 * k, 45 + 50 * k])
    cloud.add(pts, col, 0.3 + h * 2.4 + rng.random(n) * 0.2, glyph_bias=0.04, priority=1, tag=2)

    # 4. Garland spiral
    n = 2160
    h = np.sort(rng.uniform(0.06, 0.92, n))
    ang = h * 5.0 * 2 * np.pi
    r = tree_radius(h) * 1.035
    pts = np.stack([r * np.cos(ang), BASE_Y + h * TREE_H, r * np.sin(ang)], 1)
    cloud.add(pts, np.array(RED) * 1.05, 2.8 + h * 1.8, glyph_bias=0.25, priority=2, tag=2)

    # 5. Twinkling fairy lights
    n_lights = 360
    lh = rng.uniform(0.06, 0.92, n_lights)
    la = rng.uniform(0, 2 * np.pi, n_lights)
    lr = tree_radius(lh) * 1.03
    lpts = np.stack([lr * np.cos(la), BASE_Y + lh * TREE_H, lr * np.sin(la)], 1)
    lcols = np.array([LIGHTS[i % len(LIGHTS)] for i in range(n_lights)])
    cloud.add(lpts, lcols, 3.2 + lh * 1.8, glyph_bias=0.45, priority=3, tag=3)

    # 6. Star + vertical spire beam
    cy = BASE_Y + TREE_H + 0.12
    star = []
    while len(star) < 110:
        x, y = rng.uniform(-1, 1, 2)
        ang, rad = math.atan2(y, x), math.hypot(x, y)
        d = abs((ang - math.pi / 2 + math.pi / 5) % (2 * math.pi / 5) - math.pi / 5)
        if rad <= 1.0 + (0.40 - 1.0) * d / (math.pi / 5):
            star.append((x * .16, cy + y * .16, rng.uniform(-.02, .02)))
    cloud.add(star, (255, 225, 110), 3.6, glyph_bias=0.5, priority=3, tag=2)

    spire_y = np.linspace(cy + 0.18, cy + 1.15, 24)
    spire_pts = np.stack([np.zeros_like(spire_y), spire_y, np.zeros_like(spire_y)], 1)
    spire_col = np.linspace(235, 45, 24)[:, None] * np.array([[1.0, 0.85, 0.45]])
    cloud.add(spire_pts, spire_col, 3.9, glyph_bias=-0.15, priority=2, tag=2)

    # 7. Gifts
    for deg, dist, size, yaw, color, rib, delay in GIFTS:
        a, y = math.radians(deg), math.radians(yaw)
        sx, sy, sz = size
        base = np.array([dist * math.cos(a), BASE_Y + sy / 2, dist * math.sin(a)])
        pts, nrm = box_surface(size, 550)
        w = .065 * (sx + sz)
        is_rib = ((np.abs(pts[:, 0]) < w) & (nrm[:, 0] == 0)) | ((np.abs(pts[:, 2]) < w) & (nrm[:, 2] == 0))
        col = np.where(is_rib[:, None], np.array(rib, float), np.array(color, float))
        t0 = 4.2 + delay + (pts[:, 1] / sy + .5) * .3
        cloud.add(rot_y(pts, y) + base, col, t0, glyph_bias=0.18, priority=2, tag=0)

    return cloud.finish(), n_lights

# fireworks
class Fireworks:
    """3D ASCII fireworks with launch trails, ring/sphere bursts, and ground glow."""

    PALETTES = [
        (255, 95, 95),    # crimson
        (255, 215, 85),   # gold
        (95, 210, 255),   # cyan
        (235, 120, 255),  # magenta
        (120, 255, 150),  # emerald
    ]

    def __init__(self):
        self.pos = np.empty((0, 3), float)
        self.vel = np.empty((0, 3), float)
        self.col = np.empty((0, 3), float)
        self.age = np.empty((0,), float)
        self.life = np.empty((0,), float)
        self.jitter = np.empty((0,), float)
        self.rockets = []
        self.flashes = []
        self.cooldown = 0.8

    def launch(self):
        start = np.array([rng.uniform(-1.8, 1.8), BASE_Y, rng.uniform(-2.4, -0.7)])
        target_y = rng.uniform(0.75, 2.05)
        vy = rng.uniform(2.6, 3.3)
        vx = rng.uniform(-0.35, 0.35)
        vz = rng.uniform(-0.25, 0.25)
        color = np.array(self.PALETTES[rng.integers(len(self.PALETTES))], float)
        self.rockets.append([start, np.array([vx, vy, vz]), target_y, color])

    def detonate(self, center, base_col):
        n = rng.integers(85, 130)
        is_ring = rng.random() < 0.35

        if is_ring:
            theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
            dirs = np.stack([np.cos(theta), np.zeros(n), np.sin(theta)], 1)
            dirs = rot_y(dirs, rng.uniform(0, np.pi))
            tilt = rng.uniform(-0.6, 0.6)
            c, s = math.cos(tilt), math.sin(tilt)
            dirs = dirs @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
            speeds = rng.uniform(0.95, 1.25, (n, 1))
        else:
            dirs = rng.normal(size=(n, 3))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            speeds = rng.uniform(0.55, 1.45, (n, 1))

        if rng.random() < 0.4:
            alt_col = np.array(self.PALETTES[rng.integers(len(self.PALETTES))], float)
            mix = (rng.random(n) < 0.45)[:, None]
            spark_col = np.where(mix, alt_col, base_col)
        else:
            spark_col = base_col * rng.uniform(0.85, 1.15, (n, 1))

        spark_col = np.clip(spark_col, 0, 255)
        self.pos = np.vstack([self.pos, np.repeat(center[None, :], n, axis=0)])
        self.vel = np.vstack([self.vel, dirs * speeds])
        self.col = np.vstack([self.col, spark_col])
        self.age = np.concatenate([self.age, np.zeros(n)])
        self.life = np.concatenate([self.life, rng.uniform(1.1, 1.75, n)])
        self.jitter = np.concatenate([self.jitter, rng.uniform(-0.12, 0.12, n)])

        self.flashes.append([center[0], center[2], base_col.copy(), 1.0])

    def update(self, dt):
        self.cooldown -= dt
        if self.cooldown <= 0:
            self.launch()
            self.cooldown = rng.uniform(1.0, 2.2)

        self.flashes = [[x, z, c, i - dt * 1.1] for x, z, c, i in self.flashes if i - dt * 1.1 > 0]

        remaining_rockets = []
        for pos, vel, target_y, col in self.rockets:
            pos += vel * dt
            vel[1] -= 0.6 * dt
            if pos[1] >= target_y or vel[1] <= 0.2:
                self.detonate(pos.copy(), col)
            else:
                remaining_rockets.append([pos, vel, target_y, col])
        self.rockets = remaining_rockets

        if len(self.pos) == 0:
            return

        self.age += dt
        alive = self.age < self.life
        self.pos = self.pos[alive]
        self.vel = self.vel[alive]
        self.col = self.col[alive]
        self.age = self.age[alive]
        self.life = self.life[alive]
        self.jitter = self.jitter[alive]

        if len(self.pos) == 0:
            return

        self.vel *= math.exp(-1.6 * dt)
        self.vel[:, 1] -= 0.72 * dt
        self.pos += self.vel * dt

    def get_render_data(self):
        pts_list, col_list, bias_list = [], [], []

        for pos, vel, _, col in self.rockets:
            trail = np.array([pos, pos - vel * 0.04, pos - vel * 0.08])
            tcol = np.array([col, col * 0.6, col * 0.3])
            pts_list.append(trail)
            col_list.append(tcol)
            bias_list.append(np.array([0.3, 0.0, -0.3]))

        if len(self.pos) > 0:
            fade = np.clip(1.0 - (self.age / self.life) ** 1.6, 0.0, 1.0)
            twinkle = np.where(fade < 0.45, rng.uniform(0.3, 1.1, len(fade)), 1.0)
            cols = np.clip(self.col * (fade * twinkle)[:, None], 0, 255)
            bias = fade * 0.4 - 0.25 + self.jitter

            pts_list.append(self.pos)
            col_list.append(cols)
            bias_list.append(bias)

            pts_list.append(self.pos - self.vel * 0.035)
            col_list.append(cols * 0.42)
            bias_list.append(bias - 0.35)

        if not pts_list:
            return np.empty((0, 3)), np.empty((0, 3)), np.empty((0,))
        return np.vstack(pts_list), np.vstack(col_list), np.concatenate(bias_list)

# rendering
def project(pos, angle, cam_dist, tilt):
    p = rot_y(pos, angle)
    c, s = math.cos(tilt), math.sin(tilt)
    y = p[:, 1] * c - p[:, 2] * s
    z = p[:, 1] * s + p[:, 2] * c
    focal = 2250.0 * 805 / 900
    k = focal / (cam_dist - z)
    return W / 2 + p[:, 0] * k, H / 2 - y * k, z


# 28 distinct 5x7 ASCII glyphs ordered from faint/sparse to bold/dense
CW, CH = 5, 7
COLS, ROWS = W // CW, H // CH
GLYPH_ORDER = ".,:;~^-_+*=xo<>v^/\\|&$#%@MBW"
GLYPH_ROWS = {
    ".": [".....", ".....", ".....", ".....", ".....", "..#..", "....."],
    ",": [".....", ".....", ".....", ".....", "..#..", "..#..", ".#..."],
    ":": [".....", ".....", "..#..", ".....", "..#..", ".....", "....."],
    ";": [".....", ".....", "..#..", ".....", "..#..", "..#..", ".#..."],
    "~": [".....", ".....", ".#.#.", "#.#.#", ".....", ".....", "....."],
    "^": [".....", "..#..", ".#.#.", "#...#", ".....", ".....", "....."],
    "-": [".....", ".....", ".....", ".###.", ".....", ".....", "....."],
    "_": [".....", ".....", ".....", ".....", ".....", ".....", "#####"],
    "+": [".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."],
    "*": [".....", "#.#.#", ".###.", "#####", ".###.", "#.#.#", "....."],
    "=": [".....", ".....", "#####", ".....", "#####", ".....", "....."],
    "x": [".....", ".....", "#...#", ".#.#.", "..#..", ".#.#.", "#...#"],
    "o": [".....", ".....", ".###.", "#...#", "#...#", ".###.", "....."],
    "<": [".....", "...#.", "..#..", ".#...", "..#..", "...#.", "....."],
    ">": [".....", ".#...", "..#..", "...#.", "..#..", ".#...", "....."],
    "v": [".....", ".....", "#...#", "#...#", ".#.#.", "..#..", "....."],
    "/": ["....#", "...#.", "...#.", "..#..", ".#...", ".#...", "#...."],
    "\\": ["#....", ".#...", ".#...", "..#..", "...#.", "...#.", "....#"],
    "|": ["..#..", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
    "&": [".##..", "#..#.", "#.#..", ".#...", "#.#.#", "#..#.", ".##.#"],
    "$": ["..#..", ".####", "#.#..", ".###.", "..#.#", "####.", "..#.."],
    "#": [".#.#.", ".#.#.", "#####", ".#.#.", "#####", ".#.#.", ".#.#."],
    "%": ["##..#", "##..#", "...#.", "..#..", ".#...", "#..##", "#..##"],
    "@": [".###.", "#...#", "#.###", "#.#.#", "#.###", "#....", ".###."],
    "M": ["#...#", "##.##", "#.#.#", "#...#", "#...#", "#...#", "#...#"],
    "B": ["####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."],
    "W": ["#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"],
}
# Ensure every character in GLYPH_ORDER is present
GLYPH_ORDER = "".join(ch for ch in GLYPH_ORDER if ch in GLYPH_ROWS)
GL = np.array([[[c == "#" for c in row] for row in GLYPH_ROWS[ch]] for ch in GLYPH_ORDER])
GL = np.concatenate([GL, np.zeros((1, CH, CW), bool)])
SLASH_L_IDX = GLYPH_ORDER.index("/")
SLASH_R_IDX = GLYPH_ORDER.index("\\")
NSTARS = 110


def render(scene, stars, fireworks, t, state):
    vis = np.nonzero(scene.t0 <= t)[0]
    pos = scene.pos[vis].copy()
    col = scene.col[vis].copy()
    bias = scene.bias[vis] + scene.jitter[vis]
    prio = scene.prio[vis]
    tag = scene.tag[vis]
    phase = scene.phase[vis]

    # Gentle breeze sway on upper tree branches & ornaments
    sway_mask = (tag == 2) | (tag == 3)
    if np.any(sway_mask):
        rel_h = np.clip((pos[sway_mask, 1] - BASE_Y) / TREE_H, 0.0, 1.3)
        bend = (rel_h ** 1.8) * 0.045
        pos[sway_mask, 0] += np.sin(t * 1.4 + rel_h * 2.5) * bend
        pos[sway_mask, 2] += np.cos(t * 1.1 + rel_h * 2.0) * bend * 0.7

    # Animated twinkling & bright sparkle flashes on fairy lights
    light_mask = tag == 3
    if np.any(light_mask):
        pulse = 0.65 + 0.35 * np.sin(t * 3.8 + phase[light_mask])
        sparkle = pulse > 0.96
        col[light_mask] = np.clip(col[light_mask] * pulse[:, None], 0, 255)
        col[light_mask][sparkle] = 255.0
        bias[light_mask] += np.where(sparkle, 0.35, 0.0)

    # Dynamic firework reflections on ground rings
    ground_mask = tag == 1
    if fireworks.flashes and np.any(ground_mask):
        gpos = pos[ground_mask]
        gcol = col[ground_mask]
        for fx, fz, fcol, fint in fireworks.flashes:
            dist2 = (gpos[:, 0] - fx) ** 2 + (gpos[:, 2] - fz) ** 2
            falloff = np.exp(-dist2 * 0.65) * fint * 0.45
            gcol += falloff[:, None] * fcol
        col[ground_mask] = np.clip(gcol, 0, 255)

    pos_list = [pos]
    col_list = [col]
    bias_list = [bias]
    prio_list = [prio]
    tag_list = [tag]

    # Twinkling stars
    star_twinkle = 0.55 + 0.45 * np.sin(t * 2.2 + np.arange(NSTARS))
    pos_list.append(stars)
    col_list.append(np.full((NSTARS, 3), 175.0) * star_twinkle[:, None])
    bias_list.append(np.where(star_twinkle > 0.8, -0.15, -0.45))
    prio_list.append(np.zeros(NSTARS))
    tag_list.append(np.zeros(NSTARS, np.int8))

    # Periodic shooting star every 7 seconds
    cycle = t % 7.0
    if cycle < 0.75:
        u = cycle / 0.75
        head = np.array([-2.6 + u * 5.2, 2.3 - u * 1.1, -2.5])
        streak = np.array([head - np.array([0.16, -0.035, 0.0]) * k for k in range(5)])
        scol = np.linspace(255, 40, 5)[:, None] * np.array([[0.85, 0.95, 1.0]])
        pos_list.append(streak)
        col_list.append(scol)
        bias_list.append(np.linspace(0.25, -0.45, 5))
        prio_list.append(np.full(5, 1.0))
        tag_list.append(np.zeros(5, np.int8))

    # Fireworks
    fw_pos, fw_col, fw_bias = fireworks.get_render_data()
    if len(fw_pos) > 0:
        pos_list.append(fw_pos)
        col_list.append(fw_col)
        bias_list.append(fw_bias)
        prio_list.append(np.full(len(fw_pos), 1.5))
        tag_list.append(np.zeros(len(fw_pos), np.int8))

    all_pos = np.vstack(pos_list)
    all_col = np.vstack(col_list)
    all_bias = np.concatenate(bias_list)
    all_prio = np.concatenate(prio_list)
    all_tag = np.concatenate(tag_list)

    x, y, z = project(all_pos, state["angle"], state["cam_dist"], state["tilt"])
    order = np.argsort(z + all_prio * 0.08)
    x, y, z = x[order], y[order], z[order]
    all_col, all_bias, all_tag = all_col[order], all_bias[order], all_tag[order]

    cx, cy = (x // CW).astype(np.int32), (y // CH).astype(np.int32)
    ok = (cx >= 0) & (cx < COLS) & (cy >= 0) & (cy < ROWS)
    x, z, cell = x[ok], z[ok], (cy * COLS + cx)[ok]
    all_col, all_bias, all_tag = all_col[ok], all_bias[ok], all_tag[ok]

    depth_shade = np.clip(0.50 + 0.50 * (z + 2.2) / 4.4, 0.45, 1.0)
    lum = (all_col.mean(axis=1) / 255.0) * depth_shade + all_bias
    glyph_idx = np.clip((lum * len(GLYPH_ORDER)).astype(np.int8), 0, len(GLYPH_ORDER) - 1)

    # Give outer silhouette edges of the tree directional / and \ characters
    tree_pts = all_tag == 2
    if np.any(tree_pts):
        dx = x[tree_pts] - (W / 2)
        edge_left = dx < -95
        edge_right = dx > 95
        t_glyphs = glyph_idx[tree_pts]
        t_glyphs = np.where(edge_left & (t_glyphs % 2 == 0), SLASH_L_IDX, t_glyphs)
        t_glyphs = np.where(edge_right & (t_glyphs % 2 == 0), SLASH_R_IDX, t_glyphs)
        glyph_idx[tree_pts] = t_glyphs

    gid = np.full(ROWS * COLS, -1, np.int8)
    out_col = np.zeros((ROWS * COLS, 3), np.uint8)
    gid[cell] = glyph_idx
    out_col[cell] = np.clip(all_col * depth_shade[:, None], 0, 255).astype(np.uint8)

    active_chars = int(np.count_nonzero(gid >= 0))
    mask = GL[gid.reshape(ROWS, COLS)].transpose(0, 2, 1, 3).reshape(H, W)
    px = np.repeat(np.repeat(out_col.reshape(ROWS, COLS, 3), CH, 0), CW, 1)
    img = np.where(mask[..., None], px, 0).astype(np.uint8)
    return img, active_chars


def main():
    import tkinter as tk

    scene, n_lights = build_scene()
    fireworks = Fireworks()
    stars = np.stack([
        rng.uniform(-3.6, 3.6, NSTARS),
        rng.uniform(-0.8, 2.6, NSTARS),
        rng.uniform(-3.6, 3.6, NSTARS),
    ], 1)

    root = tk.Tk()
    root.title("Christmas Tree")
    root.resizable(False, False)
    canvas = tk.Canvas(root, width=W, height=H, bg="black", highlightthickness=0)
    canvas.pack()
    photo = tk.PhotoImage(width=W, height=H)
    canvas.create_image(0, 0, image=photo, anchor="nw")

    canvas.create_text(
        W // 2, H - 36,
        text="M E R R Y   C H R I S T M A S   2 0 2 7",
        fill="#d8b858",
        font=("Courier", 11, "bold")
    )
    hud_id = canvas.create_text(
        16, H - 14,
        anchor="sw",
        text="",
        fill="#6e7681",
        font=("Courier", 9)
    )

    state = {
        "t": 0.0,
        "angle": 0.0,
        "cam_dist": 9.2,
        "tilt": 0.20,
        "paused": False,
        "last": time.time(),
        "drag_x": None,
    }

    def key(e):
        k = e.keysym.lower()
        if e.keysym == "Escape":
            root.destroy()
        elif e.keysym == "space":
            state["paused"] = not state["paused"]
        elif k == "r":
            state["t"] = 0.0
        elif k == "f":
            fireworks.launch()
        elif e.keysym == "Up":
            state["tilt"] = min(0.65, state["tilt"] + 0.03)
        elif e.keysym == "Down":
            state["tilt"] = max(-0.15, state["tilt"] - 0.03)

    def on_press(e):
        state["drag_x"] = e.x

    def on_drag(e):
        if state["drag_x"] is not None:
            state["angle"] += (e.x - state["drag_x"]) * 0.008
            state["drag_x"] = e.x

    def on_release(_e):
        state["drag_x"] = None

    def on_wheel(e):
        delta = -0.35 if e.delta > 0 else 0.35
        state["cam_dist"] = float(np.clip(state["cam_dist"] + delta, 5.5, 14.0))

    root.bind("<Key>", key)
    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    canvas.bind("<MouseWheel>", on_wheel)

    def frame():
        start = time.time()
        dt, state["last"] = start - state["last"], start
        if state["paused"]:
            dt = 0.0
        state["t"] += dt
        if state["drag_x"] is None:
            state["angle"] += dt * 0.45

        fireworks.update(dt)

        img, active_chars = render(scene, stars, fireworks, state["t"], state)
        photo.configure(data=b"P6 %d %d 255\n" % (W, H) + img.tobytes())

        deg = math.degrees(state["angle"]) % 360
        canvas.itemconfigure(
            hud_id,
            text=f"rotation {deg:5.1f}°  |  lights {n_lights}  |  chars {active_chars:,}"
        )

        root.after(max(1, int(1000 / 60 - (time.time() - start) * 1000)), frame)

    frame()
    root.mainloop()


if __name__ == "__main__":
    main()