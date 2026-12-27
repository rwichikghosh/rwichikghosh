"""Original animated pixel-art scenes, painted entirely in code.

Usage: python3 pixel_scenes.py [train|deep|gardener ...] [--gif]
Needs numpy and Pillow. Writes looping 900x430 lossless WebPs to ../assets/bio/
(--gif writes GIFs instead, about 7 MB each, for sites that do not take WebP).
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from math import cos, exp, pi, sin, tau
from pathlib import Path

import numpy as np
from PIL import Image

W, H, N, MS = 450, 215, 120, 100          # art size, frames in a loop, ms a frame
Y, X = np.mgrid[0:H, 0:W].astype(float)
_b = np.array([[0]])
for _ in range(3):
    _b = np.block([[4 * _b, 4 * _b + 2], [4 * _b + 3, 4 * _b + 1]])
BAYER = np.tile((_b + .5) / 64, (H // 8 + 1, W // 8 + 1))[:H, :W]


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.uint8)


def ramp(s):
    return np.array([rgb(h) for h in s.split()])


def shade(im, mask, light, r, d=.8):
    """Fill mask from a colour ramp; light is 0..1, d is dither strength."""
    i = np.floor(light * (len(r) - 1) + .5 + d * (BAYER - .5))
    i = np.clip(np.broadcast_to(i, (H, W)), 0, len(r) - 1).astype(int)
    im[mask] = r[i[mask]]


def fill(im, mask, c):
    im[mask] = rgb(c)


def glow(im, amount, c):
    """Add light in four dithered steps, so it stays pixel art."""
    a = np.floor(np.clip(amount, 0, 1) * 5 + BAYER) / 5
    im[:] = (im + (rgb(c).astype(float) - im) * a[..., None]).astype(np.uint8)


def box(x0, y0, x1, y1):
    return (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)


def ell(cx, cy, rx, ry):
    return ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 <= 1


def ball(cx, cy, rx, ry, lx=-.5, ly=-.6):
    """Light on a sphere, 0..1."""
    u, v = (X - cx) / rx, (Y - cy) / ry
    z = np.sqrt(np.clip(1 - u * u - v * v, 0, 1))
    return np.clip(.3 + .75 * (u * lx + v * ly + z * .55), 0, 1)


def poly(*p):
    m = np.zeros((H, W), bool)
    for (x0, y0), (x1, y1) in zip(p, p[1:] + p[:1]):
        if y0 != y1:
            m ^= ((Y >= min(y0, y1)) & (Y < max(y0, y1))
                  & (X < x0 + (Y - y0) * (x1 - x0) / (y1 - y0)))
    return m


def edge(m):
    """Pixels just outside a mask."""
    p = np.pad(m, 1)
    return (p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]) & ~m


def dot(im, x, y, c, w=1, h=1):
    x, y = int(round(x)), int(round(y))
    im[max(y, 0):max(y + h, 0), max(x, 0):max(x + w, 0)] = rgb(c)


def sprite(im, x, y, rows, pal, flip=False):
    for j, r in enumerate(rows):
        for i, ch in enumerate(r[::-1] if flip else r):
            if ch in pal and 0 <= int(y) + j < H and 0 <= int(x) + i < W:
                im[int(y) + j, int(x) + i] = rgb(pal[ch])


def noise(seed, xs, scale):
    r = np.random.default_rng(seed).random(4096)
    q = np.asarray(xs) / scale
    i = np.floor(q).astype(int)
    f = q - i
    f = f * f * (3 - 2 * f)
    return r[i % 4096] * (1 - f) + r[(i + 1) % 4096] * f


def ridge(seed, base, amp, scale):
    return base - amp * (.65 * noise(seed, X, scale) + .25 * noise(seed + 1, X, scale / 3)
                         + .1 * noise(seed + 2, X, scale / 9))


def stars(im, seed, n, ymax, p, cols=('ffffff', 'cfd8ff', '8f9bd0')):
    r = np.random.default_rng(seed)
    for _ in range(n):
        x, y, ph, k, big = r.integers(0, W), int(r.random() ** 1.4 * ymax), r.random(), r.integers(1, 4), r.random()
        b = .5 + .5 * sin(tau * (k * p + ph))
        dot(im, x, y, cols[0 if b > .7 else 1 if b > .3 else 2])
        if big > .94 and b > .45:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                dot(im, x + dx, y + dy, cols[2])


def smooth(a, b, v):
    v = np.clip((v - a) / (b - a), 0, 1)
    return v * v * (3 - 2 * v)


# ---------------------------------------------------------------- 1. train

SEA = 146
DUSK = ramp('0d1233 151a45 232357 3a2d6b 5a3a7c 854a84 b45f84 dc7d80 f4a27f ffc98f ffe3ae')


def cloud(im, cx, cy, s, seed, r):
    q = np.random.default_rng(seed)
    m, l = np.zeros((H, W), bool), np.zeros((H, W))
    for _ in range(13):
        t = q.uniform(-1, 1)
        rx = s * q.uniform(.16, .32)
        ry = rx * .62
        bx, by = cx + t * s, cy - (1 - t * t) * s * .2 * q.random()
        e = ell(bx, by, rx, ry) & (Y < cy + 2)
        l[e] = (ball(bx, by, rx, ry, .45, -.7) * .8 + .1)[e]
        m |= e
    shade(im, m, l, r, .5)


def viaduct(im):
    deck = box(0, 124, W, 131)
    u = (X + 6) % 56 - 28
    hole = (Y > 131) & (np.abs(u) < 22) & ((Y > 153) | ((u / 22) ** 2 + ((Y - 153) / 20) ** 2 < 1))
    wall = (Y >= 131) & (Y < SEA + 7) & ~hole
    stone = ramp('1c1838 2a2148 3d2d58 573d68 7a5273 a56f7c')
    li = .28 + .3 * (u > 21) + .12 * ((Y % 6 < 1) | ((X + 5 * (Y // 6 % 2)) % 10 < 1)) * -1 + .15
    shade(im, wall, li, stone, .5)
    ring = (Y > 129) & (Y < 153) & ~hole & ((u / 25) ** 2 + ((Y - 153) / 23) ** 2 < 1)
    shade(im, ring, .62 + .15 * (np.floor(np.arctan2(Y - 153, u) * 9) % 2), stone, .3)
    shade(im, deck, .35 + .0 * X, stone, .4)
    fill(im, box(0, 124, W, 125), 'd18c86')
    fill(im, box(0, 130, W, 131), '191534')


def train(im, x):
    """x is the nose of the engine; it travels right."""
    x = int(round(x))
    body = ramp('2b1026 4a1630 74203a a5323f d4563f f08a52')
    for k in range(4):                                       # carriages
        a = x - 58 - (k + 1) * 43
        m = box(a, 105, a + 40, 121)
        shade(im, m, np.clip((121 - Y) / 16, 0, 1) * .75, body, .3)
        fill(im, box(a - 1, 102, a + 41, 105), '1b1330')
        fill(im, box(a + 1, 102, a + 39, 103), 'e58f79')
        fill(im, box(a, 115, a + 40, 116), 'f4c06a')
        for w in range(5):
            wx = a + 3 + w * 7
            fill(im, box(wx, 107, wx + 5, 113), 'ffe08a')
            fill(im, box(wx, 107, wx + 5, 108), 'fff6cf')
            if (w * 3 + k * 5) % 4 == 0:                     # a passenger
                fill(im, box(wx + 1, 110, wx + 4, 113) | box(wx + 2, 109, wx + 3, 110), '6d3040')
        for wx in (a + 7, a + 32):
            fill(im, ell(wx, 121.5, 3.2, 3.2), '120e26')
            dot(im, wx, 121, 'a77b86')
        fill(im, box(a + 40, 118, a + 43, 120), '120e26')
    iron = ramp('0f1430 1a2550 28407a 3f66a0 77a6c4 c6e6e0')
    a = x - 58
    fill(im, box(a, 106, a + 14, 121), '14183a')             # tender
    shade(im, box(a + 1, 108, a + 13, 119), .4 + 0 * X, iron, .3)
    shade(im, box(a + 1, 103, a + 13, 107) & (Y > 104 + np.sin(X * 1.3)), .1 + 0 * X, iron)
    shade(im, box(a + 16, 101, a + 29, 121), .45 + 0 * X, iron, .3)     # cab
    fill(im, box(a + 14, 98, a + 31, 101), '0f1430')
    fill(im, box(a + 15, 98, a + 30, 99), '77a6c4')
    fill(im, box(a + 19, 104, a + 26, 111), 'ffd275')
    fill(im, box(a + 21, 106, a + 24, 111), '4a2338')        # driver
    shade(im, box(a + 29, 106, a + 54, 118), np.clip(1 - np.abs(Y - 108) / 9, 0, 1) * .95, iron, .5)
    for bx in (34, 41, 48):
        fill(im, box(a + bx, 106, a + bx + 1, 118), 'e0a553')
    fill(im, box(a + 47, 97, a + 52, 106), '0f1430')         # chimney and dome
    fill(im, box(a + 45, 95, a + 54, 98), '28407a')
    fill(im, box(a + 45, 95, a + 54, 96), 'c6e6e0')
    fill(im, ell(a + 38, 106, 4, 4) & (Y < 106), 'e0a553')
    fill(im, box(a + 54, 107, a + 56, 117), '0f1430')
    fill(im, box(a + 55, 109, a + 58, 113), 'fff6cf')        # lamp
    fill(im, poly((a + 53, 118), (a + 57, 118), (a + 62, 124), (a + 53, 124)), '74203a')
    for i, (wx, r) in enumerate(((a + 22, 4.6), (a + 33, 4.6), (a + 44, 4.6), (a + 51, 2.6))):
        cy = 124 - r
        fill(im, ell(wx, cy, r, r), '0a0c22')
        fill(im, ell(wx, cy, r - 1.4, r - 1.4), 'b23a42')
        t = x * .18
        dot(im, wx + cos(t) * r * .5, cy + sin(t) * r * .5, 'ffd9a0')
    t = x * .18
    yy = 119 + round(sin(t) * 2)
    fill(im, box(a + 22 + round(cos(t) * 2), yy, a + 45 + round(cos(t) * 2), yy + 1), 'c6e6e0')


WATCHER = ['....hhhhh.....', '...hhhhhhh....', '...hhhhhhhh...', '...hhhhhhhh...', '...hhhhhhh....',
           '....ssss......', '...rrrrrrr....', '..rrrrrrrr....', '..ccccccccc...', '.cccccccccc...',
           '.cCcccccccc...', '.cCccccccCc...', '.cCccccccCc...', '.cCccccccCc...', '..ccccccccc...',
           '..pppppppppp..', '..ppppppppppp.']


def scene_train(f):
    p = f / N
    im = np.zeros((H, W, 3), np.uint8)
    shade(im, Y < SEA, (Y / SEA) ** 1.35, DUSK)
    stars(im, 5, 95, 74, p)
    q = p * 6                                                # one shooting star
    if 2.1 < q < 2.6:
        t = (q - 2.1) / .5
        for i in range(16):
            dot(im, 235 - t * 95 - (-i), 12 + t * 34 - i * .36, ('ffffff', 'ffffff', 'b9b8ea', '6f68b0')[i // 4])
    glow(im, .55 * np.exp(-np.hypot(X - 316, Y - 66) / 34), 'f0a28e')
    moon = ell(316, 66, 27, 27)
    shade(im, moon, ball(316, 66, 27, 27, -.35, -.5) * .8 + .2, ramp('c77d86 e6a08e f7c69d ffe5b8 fff7dc'))
    for cx, cy, r in ((307, 58, 6), (325, 72, 8), (312, 79, 4), (329, 55, 3), (300, 71, 3)):
        fill(im, ell(cx, cy, r, r * .85) & moon & (BAYER < .8), 'eeb898')
        fill(im, ell(cx, cy, r, r * .85) & moon & ~ell(cx + 1, cy + 1, r, r * .85), 'd8957f')
    far = ramp('4a3672 6d4580 9c5b86 cf7c86 f3a78a ffd3a0')
    near = ramp('2e2a5e 4a3672 7a4a80 b86a86 ea9688 ffcb9c')
    sway = 3 * sin(tau * p)
    cloud(im, 372 + sway, 92, 58, 3, far)
    cloud(im, 262 - sway, 104, 46, 8, near)
    cloud(im, 60 + sway, 112, 62, 12, far)
    cloud(im, 176 - sway, 111, 40, 21, far)
    hills = ridge(40, SEA + 2, 26, 60)
    shade(im, (Y > hills) & (Y < SEA), np.clip(1 - (Y - hills) / 16, 0, 1) * .6, ramp('493468 5d3f74 7d4c7c a3607f'))

    # lighthouse
    shade(im, poly((352, 147), (366, 130), (377, 121), (389, 118), (397, 113), (415, 113), (424, 119), (437, 122), (450, 131), (450, 147)),
          (150 - Y) / 40 - .008 * (X - 395) + .1 * np.sin(X * .5 + Y * .8), ramp('17132e 261d42 3f2c56 6a4467 a0657a'))
    tw = (np.abs(X - 405) < 6 + (Y - 70) * .055) & (Y >= 72) & (Y < 115)
    li = np.clip(.95 - (X - 397) / 17, 0, 1)
    shade(im, tw, li, ramp('54406e 8f6b8a d3a6a4 ffe9cf'), .4)
    shade(im, tw & (((Y - 72) // 10) % 2 == 1), li, ramp('45173a 7b2342 b93a49 e96a55'), .4)
    fill(im, box(397, 69, 414, 72), '1c1838')
    fill(im, box(400, 60, 411, 69), 'fff3b8')
    fill(im, box(400, 60, 401, 69) | box(410, 60, 411, 69) | box(405, 60, 406, 69), '1c1838')
    fill(im, poly((398, 60), (405.5, 52), (413, 60)), 'a5323f')
    for y in (85, 97):
        fill(im, box(404, y, 407, y + 4), 'ffd275')
    fill(im, box(403, 107, 408, 115), '45173a')
    viaduct(im)

    # train and its steam
    x = -20 + p * (W + 270)
    speed = (W + 270) / N
    for k in range(34, 0, -1):
        x0 = x - k * speed
        if x0 < -4 or x0 > W + 40:
            continue
        age = k / 34
        r = 3 + 9 * age
        cx, cy = x0 - 9 + 7 * age, 93 - 34 * age ** .8 + 2.5 * sin(k * 1.7 + f * 1.7)
        e = ell(cx, cy, r, r * .8) & (BAYER > age * 1.15 - .22)
        shade(im, e, ball(cx, cy, r, r * .8, .5, -.6), ramp('6a4a80 a0698c d99a98 ffd5b5 fff2dc'), .5)
    train(im, x)
    lamp = (X > x) & (np.abs(Y - 111) < 2 + (X - x) * .16)
    glow(im, lamp * np.clip(.55 - (X - x) / 130, 0, 1), 'ffe9a8')

    # revolving beam: sweeps left, away from us, right, toward us
    a = tau * p * 2
    c, front = cos(a), max(sin(a), 0)
    if abs(c) > .06:
        d = (X - 405) * np.sign(c)
        reach = 330 * abs(c)
        beam = (d > 5) & (np.abs(Y - 64.5) < 2 + d * .075)
        glow(im, beam * np.clip(.5 * (1 - d / reach), 0, 1), 'fff0b8')
    glow(im, (.35 + .6 * front ** 3) * np.exp(-np.hypot(X - 405, Y - 64.5) / (6 + 12 * front ** 3)), 'fff3b8')

    # sea mirrors everything above it
    src = im.copy()
    dy = (Y - SEA).astype(int)
    rows = np.clip(SEA - 1 - (dy * 1.55).astype(int), 0, SEA - 1)
    amp = 1 + dy.clip(0) * .07
    wob = np.round(amp * (np.sin(Y * 1.05 + tau * p * 3) + .6 * np.sin(Y * .47 - tau * p * 2))).astype(int)
    ref = src[rows, np.clip(X.astype(int) + wob, 0, W - 1)].astype(float)
    ref = ref * np.array([.5, .56, .72]) + np.array([8, 12, 34])
    water = Y >= SEA
    piers = (Y < SEA + 7) & (np.abs((X + 6) % 56 - 28) >= 22)
    m = water & ~piers
    im[m] = (np.round(ref / 10) * 10).clip(0, 255).astype(np.uint8)[m]
    q = np.random.default_rng(9)
    for _ in range(170):
        gy = SEA + 2 + int(q.random() ** 1.3 * 62)
        path = q.random() < .5
        gx = q.normal(316, 9 + (gy - SEA) * .35) if path else q.uniform(0, W)
        ph = q.random()
        if sin(tau * (p * q.integers(1, 4) + ph)) > .25:
            dot(im, gx + 2 * sin(tau * (p + ph)), gy, 'ffd9a8' if path else '8a6a9c', int(2 + (gy - SEA) * .1))

    # headland with someone watching
    top = 176 + 34 * smooth(70, 176, X) + 2 * np.sin(X * .13)
    land = (Y > top) & (X < 178)
    shade(im, land, np.clip(.75 - (Y - top) / 20, 0, 1), ramp('0c0d22 141733 1f2646 2f3d58 56626a'))
    for i in range(0, 172, 2):
        h = 3 + (i * 7919 % 7)
        g = 176 + 34 * float(smooth(70, 176, np.float64(i))) + 2 * sin(i * .13)
        for j in range(h):
            dot(im, i + (j / h) ** 2 * (2.6 + 1.8 * sin(tau * p * 3 - i * .07)), g - j,
                '8a7a78' if j > h - 2 and i % 3 else '2f3d58' if j > 2 else '1f2646')
        if i % 22 == 6:
            sx = i + 2.6 + 1.8 * sin(tau * p * 3 - i * .07)
            dot(im, sx, g - h - 1, 'f4a27f', 2, 2)
    sprite(im, 58, 161, WATCHER, dict(h='2a1730', s='d99a86', r='e8553f', c='2f5a72', C='1f3e58', p='1a1c3a'))
    fill(im, box(66, 162, 67, 166), '7a4a50')
    for i in range(15):                                      # scarf in the wind
        yy = 168 + 1.6 * sin(i * .65 - tau * p * 6) - i * .15
        dot(im, 57 - i, yy, 'e8553f' if i % 5 else 'ffc07a', 1, 3 if i < 11 else 2)
    fill(im, box(77, 171, 83, 178), '1b1330')                # lantern
    fill(im, box(78, 172, 82, 177), 'ffe08a')
    fill(im, box(79, 168, 81, 171), '1b1330')
    glow(im, (.5 + .08 * sin(tau * p * 5)) * np.exp(-np.hypot(X - 80, Y - 174) / 11), 'ffb45e')
    return im


# ---------------------------------------------------------------- 2. deep

def jelly(im, x, y, s, ph, p, r, k=5):
    pul = sin(tau * (k * p + ph))
    y += 3 * sin(tau * (k * p + ph) - 1.2) + 7 * sin(tau * (p + ph))
    rx, ry = s * (1 + .13 * pul), s * (.82 - .12 * pul)
    glow(im, .5 * np.exp(-np.hypot(X - x, Y - y) / (s * 1.05)), '%02x%02x%02x' % tuple(r[2]))
    for t in range(7):                                       # trailing threads
        u = (t - 3) / 3
        L = s * (2.6 - .6 * abs(u)) * (1 - .08 * pul)
        for j in range(int(L)):
            v = j / L
            tx = x + u * rx * .8 * (1 - .25 * v) + v * s * .32 * sin(j * .3 + t - tau * (k * p + ph))
            if v < .55 or (j + t) % 3:
                dot(im, tx, y + j, '%02x%02x%02x' % tuple(r[3 if v < .3 else 2 if v < .7 else 1]))
    for t in (-1, 0, 1):                                     # frilled arms
        for j in range(int(s * 1.5)):
            w = 2 if (j // 2) % 2 else 3
            dot(im, x + t * s * .28 + 1.8 * sin(j * .45 + t * 2 - tau * (k * p + ph)), y + j,
                '%02x%02x%02x' % tuple(r[4 if (j // 2) % 2 else 3]), w if j < s else 1)
    m = ell(x, y, rx, ry) & (Y < y + 1 + 1.2 * np.sin(X * 1.6))
    shade(im, m, ball(x, y, rx, ry) * .8 + .15 * (np.abs(((X - x) / rx * 3.2) % 1 - .5) < .16), r, .6)
    fill(im, edge(m) & (Y < y - ry * .3), '%02x%02x%02x' % tuple(r[5]))


def whale(im, p):
    x0, L = 206 + 7 * sin(tau * p), 206
    s = (X - x0) / L                                         # 0 at nose, 1 at tail
    c = 92 + 5 * sin(tau * p + .8) + 9 * np.clip(s, 0, 1) ** 1.6 * np.sin(tau * (2 * p) - s * 2.6) - 8 * np.clip(s, 0, 1) ** 2
    ss = np.clip(s, 0, 1)
    prof = np.sin(pi * ss ** .56).clip(0) ** .72 + .05 + .06 * smooth(.8, 1, ss)
    up, lo = 25 * prof, 33 * prof * (1 - .12 * smooth(.5, 1, ss))
    v = (Y - c) / np.where(Y < c, up, lo)
    m = (s >= 0) & (s <= 1) & (np.abs(v) <= 1)
    back = ramp('0e2347 153461 1f4c7e 2f6c9b 4a92b4 7cc0c8 b7e6dc')
    belly = ramp('4a7f9d 7fb2bd b5d9d2 e2f1e0 fbfbee')
    cy = lambda t: 92 + 5 * sin(tau * p + .8) + 9 * t ** 1.6 * sin(tau * 2 * p - t * 2.6) - 8 * t * t
    # tail flukes, seen slightly from above
    tx, ty = x0 + L * .985, cy(.985)
    lift = 5 * sin(tau * 2 * p - 3.2)
    fl = poly((tx - 6, ty - 2), (tx + 8, ty - 9 + lift), (tx + 30, ty - 21 + lift * 1.6), (tx + 24, ty - 6 + lift),
              (tx + 15, ty + lift * .6), (tx + 25, ty + 5 + lift), (tx + 29, ty + 15 + lift * 1.5), (tx + 9, ty + 8 + lift * .6), (tx - 6, ty + 3))
    shade(im, fl, .55 - (Y - ty) / 60, back, .7)
    fill(im, edge(fl) & (X > tx + 2), '0a1c3c')
    far = poly((x0 + 66, c[0, int(x0 + 66)] + 22), (x0 + 82, cy(.4) + 20), (x0 + 80, cy(.4) + 42), (x0 + 72, cy(.4) + 40))
    shade(im, far, .1 + 0 * X, back)
    shade(im, m, np.clip(.52 - v * .5 + .06 * np.sin(X * .2 + Y * .3), 0, 1), back, .9)
    jaw = .12 + .5 * smooth(0, .22, s) - .12 * smooth(.3, .62, s) + 1.2 * smooth(.55, .8, s)
    under = m & (v > jaw)
    shade(im, under, np.clip(1.05 - v * .75 - .25 * ss, 0, 1), belly, .6)
    groove = under & (s < .5) & (np.floor((v - jaw * .8) * 17) % 3 == 0) & (v > jaw + .06)
    fill(im, groove, '6a9fb0')
    fill(im, m & (np.abs(v - jaw) < .045) & (s < .24), '0e2347')
    fill(im, edge(m) & (v > -3) & (s < .97), '0a1c3c')
    top = m & (v < -.8) & (s > .04) & (s < .8) & (BAYER > .35)
    fill(im, top, '7cc0c8')
    dx, dy = x0 + L * .64, cy(.64) - 25 * sin(pi * .64 ** .56) ** .72
    fin = poly((dx - 10, dy), (dx + 1, dy - 7), (dx + 11, dy - 10), (dx + 8, dy - 3), (dx + 11, dy + 5), (dx - 8, dy + 4))
    shade(im, fin, .62 - (X - dx) / 50, back)
    fill(im, edge(fin) & ~m, '0a1c3c')
    q = np.random.default_rng(4)
    for _ in range(46):                                      # freckles and barnacles
        t, w = q.uniform(.05, .85), q.uniform(-.75, .1)
        pr = 25 * sin(pi * t ** .56) ** .72
        dot(im, x0 + t * L, cy(t) + w * pr, '7cc0c8' if q.random() < .7 else 'b7e6dc')
    ex, ey = x0 + 38, cy(.18) + 6
    fill(im, ell(ex, ey, 3.6, 2.8), '0a1c3c')
    fill(im, ell(ex, ey, 1.8, 1.8), '1f4c7e')
    blink = .47 < p < .5
    if not blink:
        dot(im, ex - 1, ey - 1, 'ffffff', 2, 1)
    # near flipper, slow stroke
    a = .95 + .3 * sin(tau * 2 * p)
    bx, by = x0 + 60, cy(.3) + 16
    ux, uy = cos(a), sin(a)
    fp = poly((bx - 6, by), (bx + 9, by - 2), (bx + 9 + ux * 30, by + uy * 30), (bx + 6 + ux * 46, by + uy * 46),
              (bx + ux * 42 - 3, by + uy * 42), (bx + ux * 18 - 7, by + uy * 20))
    shade(im, fp, np.clip(.75 - (Y - by) / 70 - (X - bx) / 130, 0, 1), back, .7)
    fill(im, edge(fp) & ~(m & (Y < by + 3)), '0a1c3c')


def submarine(im, x, y, f):
    b = (X > x + 24) & (np.abs(Y - y - 2 - (X - x - 24) * .16) < 3 + (X - x - 24) * .24)
    glow(im, b * np.clip(.62 - (X - x) / 165, 0, 1), 'fff2b0')
    hull = ramp('5a2a1e 9a4a1e d9822b f7b538 ffdc6b fff6c2')
    fill(im, box(x - 5, y - 21, x - 3, y - 12) | box(x - 5, y - 21, x + 2, y - 19), '5a2a1e')
    dot(im, x + 1, y - 21, 'aef4ec', 2, 2)
    t = box(x - 10, y - 16, x + 6, y - 6)
    shade(im, t, .8 - (X - x + 10) / 26, hull, .4)
    m = ell(x, y, 26, 12.5)
    tail = poly((x - 22, y - 3), (x - 33, y - 11), (x - 33, y + 11), (x - 22, y + 3))
    shade(im, tail, .35 + 0 * X, hull)
    shade(im, m, ball(x, y, 26, 12.5, -.25, -.7), hull, .6)
    fill(im, edge(m | t | tail), '2b1420')
    fill(im, m & (np.abs(Y - y - 5) < .6), '9a4a1e')
    for i, cx in enumerate((x - 11, x + 1)):
        fill(im, ell(cx, y - 1, 4.4, 4.4), '7a3a1e')
        fill(im, ell(cx, y - 1, 3.1, 3.1), '8ff0e6')
        fill(im, ell(cx + .5, y + 1, 1.7, 1.9), '3a2440')
        dot(im, cx - 2, y - 3, 'ffffff', 2, 1)
    dome = ell(x + 17, y - 2, 6.5, 6.5)
    fill(im, dome, '5fd0d6')
    fill(im, dome & ~ell(x + 18.5, y - .5, 6, 6), 'e8fffa')
    fill(im, ell(x + 17, y + 1, 2.6, 3) , 'e8553f')          # pilot in a red cap
    fill(im, box(x + 15, y + 1, x + 20, y + 3), 'f2c6a0')
    fill(im, box(x + 22, y + 5, x + 27, y + 9), '2b1420')
    fill(im, box(x + 25, y + 6, x + 28, y + 8), 'ffffff')
    h = (9, 6, 2, 6)[f % 4]
    fill(im, box(x - 36, y - h, x - 34, y + h), 'c9d3cf')
    fill(im, box(x - 37, y - 1, x - 32, y + 2), '5a2a1e')


FISH = ['..aa...', 'b.aaaa.', 'bbaaawk', 'b.aaaa.', '..aa...']


def scene_deep(f):
    p = f / N
    im = np.zeros((H, W, 3), np.uint8)
    col = np.clip((Y / H) ** .72 + .2 * ((X - 250) / 300) ** 2, 0, 1)
    shade(im, X >= 0, col, ramp('a6efdc 6fd6cf 3db4bd 2590aa 1b6f95 16527d 123b66 0d2850 0a1a3c 07102a'))
    for i, (bx, w) in enumerate(((120, 16), (188, 26), (262, 18), (330, 30), (402, 14))):
        a = .34 + .05 * sin(tau * (p + i * .21))
        d = np.abs(X - bx - (Y + 20) * a * (-.7 if i < 2 else .3)) - w * .5 - Y * .07
        glow(im, (d < 0) * (.27 + .1 * sin(tau * (2 * p + i * .37))) * np.clip(1 - Y / 175, 0, 1), 'd8fff0')
    for x in range(0, W, 3):                                 # broken surface light
        if sin(x * .19 + tau * p * 2) + sin(x * .071 - tau * p) > .5:
            dot(im, x, 1 + (x * 13 % 4), 'eafff4', 4)
    for i, (b, amp, s, r) in enumerate(((186, 58, 85, '14507a 124570 103a62'), (200, 46, 60, '0f3560 0d2b52 0b2246'))):
        t = ridge(70 + i * 9, b, amp, s) + 30 * np.exp(-((X - 215) / 110) ** 2)
        shade(im, Y > t, 1 - np.clip((Y - t) / 40, 0, 1), ramp(r)[::-1])
    q = np.random.default_rng(31)                            # far shoal
    for i in range(34):
        ax, ay = q.normal(0, 26), q.normal(0, 9)
        x = (90 + p * (W + 140) + ax) % (W + 140) - 70
        y = 38 + ay + 6 * sin(tau * p * 2 + ax * .05)
        dot(im, x, y, '14507a', 4)
        dot(im, x - 2 + (f + i) % 2, y - 1, '14507a', 1, 3)
        dot(im, x + 1, y - 1, '7fe0d8', 2)
    jelly(im, 172, 46, 14, .3, p, ramp('1d4f86 3a5fa8 6d78cc a898ea dcc4ff ffffff'))
    whale(im, p)
    jelly(im, 396, 140, 13, .62, p, ramp('5a2a6a 8a3a86 cf5a9a ff8fae ffc6c2 fff2e6'))
    jelly(im, 218, 150, 10, .1, p, ramp('5a2a6a 8a3a86 cf5a9a ff8fae ffc6c2 fff2e6'))
    submarine(im, 76, 128 + 4 * sin(tau * p * 2), f)
    for i in range(16):                                      # propeller bubbles
        t = (p * 3 + i / 16) % 1
        x, y = 38 - 22 * t + 3 * sin(i * 2 + t * 9), 126 - 122 * t
        fill(im, ell(x, y, 1.2 + (i % 3) * .7, 1.2 + (i % 3) * .7), 'aef4ec')
        dot(im, x - 1, y - 1, 'ffffff')

    # reef
    sand = 194 - 6 * np.sin(X * .021 + 1) - 3 * np.sin(X * .06)
    shade(im, Y > sand, np.clip(.75 - (Y - sand) / 30 + .1 * np.sin(X * .3 + Y * .9), 0, 1),
          ramp('0a1636 122a50 1f4767 3a6d7c 6a9c94 a8cbb0'))
    q = np.random.default_rng(12)

    def rock(cx, cy, rx, ry):
        m = ell(cx, cy, rx, ry) | ell(cx + rx * .6, cy + 4, rx * .7, ry * .7)
        shade(im, m, ball(cx, cy, rx * 1.3, ry * 1.1) * .8, ramp('0a1330 142447 223f63 3b6780 6c9c9c'), .9)

    def branch(x, y, a, L, r, d):
        for j in range(int(L)):
            w = max(1, d)
            dot(im, x + cos(a) * j, y - sin(a) * j, r[1 if j % 4 else 2], w, w)
            dot(im, x + cos(a) * j, y - sin(a) * j, r[2])
        x, y = x + cos(a) * L, y - sin(a) * L
        if d > 1:
            for t in (-.55, .1, .6):
                branch(x, y, a + t + q.uniform(-.15, .15), L * q.uniform(.6, .8), r, d - 1)
        else:
            dot(im, x, y - 1, r[3], 2, 2)

    def kelp(x, y, h, ph, c):
        for j in range(h):
            v = j / h
            k = x + 9 * v * sin(tau * (2 * p + ph) - j * .055) + 2 * sin(j * .11)
            dot(im, k, y - j, c[1], 2)
            if j % 7 < 5 and j > 4:
                L = (2, 5, 7, 6, 3)[j % 7]
                if (j // 7) % 2:
                    dot(im, k + 2, y - j, c[2], L)
                    dot(im, k + L, y - j, c[3])
                else:
                    dot(im, k - L, y - j, c[1], L)
                    dot(im, k - L, y - j, c[2])

    kg = ('0b2b3e', '14574f', '2b8a5c', '8fce6b')
    kd = ('0b2b3e', '0f3f4c', '1a5f58', '3a8a68')
    for x, h, ph in ((3, 128, .1), (20, 92, .4), (440, 140, .3), (424, 96, .7)):
        kelp(x, 206, h, ph, kd)
    rock(30, 200, 26, 16), rock(150, 212, 22, 13), rock(352, 203, 30, 19), rock(428, 204, 30, 24)
    for x, h, ph in ((11, 84, .6), (34, 56, .85), (433, 104, .5), (447, 78, .15), (409, 50, .95)):
        kelp(x, 212, h, ph, kg)
    red, gold, pink = ('6a1c3c', 'c23a4c', 'ff7a5c', 'ffd0a0'), ('7a4a1e', 'd98a2b', 'ffc24a', 'fff0a8'), ('5a2a6a', 'b04a96', 'f080b4', 'ffd0dc')
    branch(58, 204, 1.6, 12, red, 3), branch(346, 189, 1.5, 11, red, 3), branch(300, 206, 1.6, 8, gold, 3)
    branch(168, 200, 1.5, 7, pink, 3), branch(388, 208, 1.65, 9, gold, 3)
    for x, y, r in ((134, 200, 9), (371, 195, 11), (92, 208, 8)):   # brain coral
        m = ell(x, y, r, r * .8)
        shade(im, m, ball(x, y, r, r * .8) - .3 * (np.sin(X * 1.5 + 2 * np.sin(Y * .9)) > .4), ramp('2a3a6a 4a5aa0 8a7ad0 c4a8ee f2e0ff'), .4)
    for x in (108, 218, 268, 325):                           # anemones
        for t in range(9):
            for j in range(10):
                dot(im, x + (t - 4) * (1 + j * .12) + j * .25 * sin(tau * (2 * p) + t * .5 + x), 207 - j - (4 - abs(t - 4)) * .5,
                    'ffe6c2' if j == 9 else 'ff9a7a' if j > 4 else 'c2456a')
    for i in range(7):                                       # near fish, both ways round
        d = 1 if i % 2 else -1
        x = (i * 83 + d * p * (W + 40) * (1 + (i % 3 == 0))) % (W + 40) - 20
        y = 172 + (i * 37 % 26) + 3 * sin(tau * (p * 3 + i * .3))
        c = (('ffb03a', 'e8553f'), ('8ff0e6', '2aa0b0'), ('ff8fae', 'c2456a'))[i % 3]
        rows = FISH if (f // 2 + i) % 2 else [r.replace('b', '.', 1) if j in (1, 3) else r for j, r in enumerate(FISH)]
        sprite(im, x, y, rows, dict(a=c[0], b=c[1], w='ffffff', k='101030'), d < 0)
    for i in range(46):                                      # drifting plankton
        a, b, c = q.random(3)
        x, y = a * W + 6 * sin(tau * (p + c)), (b * H - p * H * (1 if i % 3 else 0)) % H
        if sin(tau * (p * 2 + c)) > -.3:
            dot(im, x, y, 'c8fff0' if i % 4 else 'ffe9a0')
    return im


# ---------------------------------------------------------------- 3. gardener

GROUND = lambda x: 176 + ((x - 250) / 62) ** 2 * .9


def planet(im, p):
    cx, cy, r = 338, 62, 40
    ca, sa = cos(-.36), sin(-.36)
    u, v = (X - cx) * ca + (Y - cy) * sa, -(X - cx) * sa + (Y - cy) * ca
    e = np.hypot(u, v / .24)
    ring = (e > 54) & (e < 82) & ~((e > 66) & (e < 69))
    ang = np.arctan2(v / .24, u)
    rl = .55 + .35 * np.sin(e * .9) + .12 * np.sin(ang * 14 + tau * p * 2)
    rr = ramp('7a3a4a b05a50 e08a5a f8bd78 ffe8b4')
    glow(im, .4 * np.exp(-np.clip(np.hypot(X - cx, Y - cy) - r, 0, 99) / 16), 'e0705a')
    shade(im, ring & (v < 0), rl - .2, rr, .7)
    m = np.hypot(X - cx, Y - cy) <= r
    z = np.sqrt(np.clip(1 - (u / r) ** 2 - (v / r) ** 2, 0, 1))
    lon = np.arcsin(np.clip(u / r / np.maximum(np.sqrt(1 - np.clip(v / r, -1, 1) ** 2), .05), -1, 1)) + tau * p
    band = .5 + .3 * np.sin(v * .42 + .5 * np.sin(lon * 3)) + .14 * np.sin(v * .95 + .7 * np.sin(lon * 5 + 1))
    lit = np.clip(.15 + 1.1 * (-.55 * u / r - .4 * v / r + .55 * z), 0, 1)
    shade(im, m, np.clip(band * .55 + lit * .75 - .28, 0, 1), ramp('2a1636 541f42 8c304a c94f4c ec8052 f9b36a ffe0a0 fff6d8'), .8)
    spot = m & (((np.mod(lon - 1, tau) - pi) / .42) ** 2 + ((v - 12) / 5) ** 2 < 1)
    shade(im, spot, lit * .8, ramp('541f42 a5323f e8553f ffb07a'))
    shadow = m & (np.abs(v + 6) < 3.5) & (BAYER < .6)
    fill(im, shadow, '541f42')
    shade(im, ring & (v >= 0), rl, rr, .7)


def flower(im, x, base, g, p, c, h=34, sway=0.):
    """g: 0 seed .. 1 full bloom."""
    if g <= 0:
        return x, base
    L = h * min(1, g * 1.35)
    for j in range(int(L)):
        k = x + (j / h) ** 2 * (4 * sin(tau * p * 2 + sway) + 2)
        dot(im, k, base - j, '2f9a6a', 2)
        dot(im, k + 1, base - j, '14604e')
    for y0, d in ((.28, -1), (.45, 1), (.62, -1)):
        if L > h * y0 + 3:
            s = min(1, (L / h - y0) * 3) * h * .27
            for i in range(int(s)):
                w = 1 + int(2.5 * sin(pi * (i + 1) / (s + 1)))
                kx = x + d * i + (1 if d > 0 else 0)
                dot(im, kx, base - h * y0 - i * .55, '56c878', 1, w)
                dot(im, kx, base - h * y0 - i * .55, 'b6f08a')
    hx, hy = x + (L / h) ** 2 * (4 * sin(tau * p * 2 + sway) + 2) + 1, base - L
    o = smooth(.5, 1, np.float64(g))
    if g < .55:
        fill(im, ell(hx, hy, 1.5 + 3 * g, 2 + 4 * g), c[1])
        return hx, hy
    R = h * .32 * (.35 + .65 * o)
    glow(im, .5 * o * np.exp(-np.hypot(X - hx, Y - hy) / (R * 1.3)), c[2])
    for ring, n, cc in ((1, 8, 1), (.68, 6, 2)):
        for i in range(n):
            a = tau * i / n + (.4 if ring < 1 else 0) + .06 * sin(tau * p * 2)
            px, py = hx + cos(a) * R * ring * .68, hy + sin(a) * R * ring * .6
            e = ell(px, py, R * .4, R * .36)
            fill(im, e, c[cc])
            fill(im, e & ~ell(px + 1, py + 1, R * .4, R * .36), c[min(cc + 1, 3)])
    fill(im, ell(hx, hy, R * .32, R * .3), 'ffd45a')
    dot(im, hx - 1, hy - 1, 'fff6c2', 2)
    return hx, hy


def robot(im, x, y, p, pour, joy, look):
    hop = abs(sin(tau * p * 10)) * 5 * joy
    y -= hop
    bob = round(.6 + .6 * sin(tau * p * 4))
    shell = ramp('4a5a7a 7a8ea0 b4c2c0 e2e4d4 fffaf0')
    line = '1a1a38'
    for lx in (-9, 4):                                       # legs
        fill(im, box(x + lx + 1, y - 9, x + lx + 5, y - 3), '4a5a7a')
        foot = box(x + lx - 1, y - 4, x + lx + 8, y + 1)
        fill(im, foot, 'e8703f')
        fill(im, foot & (Y < y - 3), 'ffb070')
        fill(im, edge(foot), line)
    ty = y - 28 + bob
    body = box(x - 11, ty, x + 11, ty + 20) & ~(np.abs(X - x + .5) + np.abs(Y - ty - 9.5) > 18.5)
    shade(im, body, .95 - (X - x + 11) / 30 - (Y - ty) / 50, shell, .5)
    fill(im, edge(body), line)
    fill(im, box(x - 6, ty + 8, x + 6, ty + 15), '2a3a5a')   # chest: a little garden dial
    for i in range(5):
        v = 1 + int(2.5 + 2.4 * sin(tau * p * 4 + i))
        fill(im, box(x - 5 + i * 2, ty + 14 - v, x - 4 + i * 2, ty + 14), '8ff0a8')
    hy = ty - 23 + bob * .5 - joy * 1
    head = box(x - 16, hy, x + 16, hy + 21) & ~(np.abs(X - x + .5) + np.abs(Y - hy - 10) > 23)
    fill(im, box(x - 4, hy + 20, x + 4, ty + 1), '4a5a7a')
    shade(im, head, 1 - (X - x + 16) / 46 - (Y - hy) / 60, shell, .5)
    fill(im, edge(head), line)
    for s in (-18, 16):
        fill(im, box(x + s, hy + 7, x + s + 3, hy + 14), 'e8703f')
    face = box(x - 11, hy + 4, x + 13, hy + 17)
    fill(im, face, '142040')
    fill(im, face & (X + Y < x + hy - 2), '26386a')
    e = '7ff6e0'
    lx = round(look)
    blink = any(abs(p - b) < .012 for b in (.12, .3, .52))
    for ex in (-5, 6):
        a, b = x + ex + lx, hy + 8
        if joy > .1:                                         # happy arcs
            fill(im, box(a, b, a + 3, b + 1) | box(a - 1, b + 1, a, b + 3) | box(a + 3, b + 1, a + 4, b + 3), e)
        elif blink:
            fill(im, box(a - 1, b + 2, a + 3, b + 3), e)
        else:
            fill(im, box(a, b - 1, a + 3, b + 4), e)
            dot(im, a, b - 1, 'ffffff')
    fill(im, box(x + lx, hy + 13, x + lx + 3, hy + 14) if joy < .1 else box(x + lx - 1, hy + 12, x + lx + 4, hy + 15), e if joy < .1 else 'ff8f8f')
    dot(im, x - 9, hy + 13, 'ff8f8f', 3)
    dot(im, x + 10, hy + 13, 'ff8f8f', 3)
    ax = x + 1.5 * sin(tau * p * 4)                          # antenna is a sprout
    for j in range(7):
        dot(im, x + (ax - x) * j / 7, hy - j, '2f9a6a')
    fill(im, ell(ax - 3, hy - 8, 3, 1.8) | ell(ax + 4, hy - 9, 3.4, 2), '56c878')
    dot(im, ax + 3, hy - 10, 'b6f08a', 3)
    # arms and watering can
    fill(im, box(x - 16, ty + 3 - joy * 10, x - 11, ty + 13 - joy * 10), '7a8ea0')
    fill(im, box(x - 17, ty + 12 - joy * 24, x - 11, ty + 17 - joy * 24), 'e8703f')
    cx, cy, a = x + 25, ty + 6 - pour * 3 + joy * 5, .55 * pour - .3 * joy
    fill(im, poly((x + 10, ty + 4), (x + 11, ty + 8), (cx - 6, cy + 3), (cx - 6, cy - 1)), '7a8ea0')
    rot = lambda px, py: (cx + px * cos(a) - py * sin(a), cy + px * sin(a) + py * cos(a))
    can = poly(*[rot(*q) for q in ((-6, -5), (6, -5), (7, 7), (-7, 7))])
    spout = poly(*[rot(*q) for q in ((5, 3), (15, -6), (17, -4), (7, 7))])
    rose = poly(*[rot(*q) for q in ((13, -8), (19, -3), (17, -1), (12, -6))])
    fill(im, edge(can | spout | rose), line)
    shade(im, can | spout, .8 - (Y - cy + 6) / 22, ramp('1a4a6a 2a7a90 4ab0b4 9ae6d4'), .4)
    fill(im, rose, 'ffd45a')
    fill(im, box(x + 16, cy - 1, x + 21, cy + 4), 'e8703f')
    return rot(17, -3)


def scene_gardener(f):
    p = f / N
    im = np.zeros((H, W, 3), np.uint8)
    shade(im, X >= 0, np.clip((Y / 178) ** 1.7 + .12 * np.sin(X * .012 + 2), 0, 1),
          ramp('060a1c 09122b 0c1c3c 102b4e 163f60 1f5a70 34797c 5f9c88'))
    milky = np.exp(-((Y - 30 - .42 * (X - 60) + 10 * noise(8, X, 40)) / 24) ** 2) * (.35 + .4 * noise(3, X + Y * .8, 17))
    glow(im, milky * .55, '3f7f94')
    stars(im, 77, 190, 165, p, ('ffffff', 'ffe9c8', '6fa0b0'))
    planet(im, p)
    a = tau * p                                              # a small moon in orbit
    mx, my = 338 + 98 * cos(a), 62 - 30 * cos(a) + 16 * sin(a)
    if sin(a) > 0 or np.hypot(mx - 338, my - 62) > 47:
        shade(im, ell(mx, my, 6, 6), ball(mx, my, 6, 6), ramp('1a4a6a 3a8a94 8fd6c0 eafff0'))
    hills = ridge(20, 176, 44, 48) + 14 * np.exp(-((X - 120) / 90) ** 2)
    shade(im, Y > hills, np.clip(.9 - (Y - hills) / 34 + .25 * np.sin(X * .35 + np.floor(Y / 5)), 0, 1),
          ramp('123048 1a4458 26606a 3c8078'), .9)

    g = GROUND(X)
    soil = ramp('151a34 23294a 3b3a5e 5f5270 8c6e7e bd938a e8c09c fbe3ba')
    shade(im, Y > g, np.clip(.98 - (Y - g) / 44 + .05 * np.sin(X * .23 + Y * .7), 0, 1), soil)
    for cx, cy, r in ((40, 196, 17), (118, 205, 12), (176, 193, 8), (300, 207, 16), (412, 205, 20), (232, 200, 6)):
        m = ell(cx, cy, r, r * .3)
        shade(im, m, .2 + .5 * (Y - cy + r * .3) / (r * .6), soil, .7)
        fill(im, edge(m) & (Y > cy), 'fbe3ba')
    # greenhouse
    gx, gy, R = 398, 180, 40
    d = ell(gx, gy, R, R * 1.05) & (Y < gy)
    glow(im, .5 * np.exp(-np.clip(np.hypot(X - gx, Y - gy + 14) - 26, 0, 99) / 15), '8ff0a8')
    shade(im, d, np.clip(.25 + (Y - gy + R) / R * .6, 0, 1), ramp('123c48 1a5a58 2f8a6c 6cc07c c6ee98'))
    q = np.random.default_rng(6)
    for i in range(40):
        t = q.uniform(-1, 1)
        x, y = gx + t * 32, gy - 4 - q.random() * 25 * (1 - t * t) - abs(sin(i * 2.4)) * 4
        w = 1.2 * sin(tau * p + i)
        c = (('0f4a44', '2f9a6a'), ('14604e', '56c878'), ('1f7a58', 'b6f08a'))[i % 3]
        e = ell(x + w, y, 5, 3.2)
        fill(im, e, c[0])
        fill(im, e & ~ell(x + w + 1, y + 1.2, 5, 3.2), c[1])
        if i % 4 == 0:
            dot(im, x + w, y - 1, ('ff8f8f', 'ffd45a', 'ffffff')[i % 3], 2, 2)
    frame = np.zeros((H, W), bool)
    for k in (.38, .78):
        frame |= np.abs(np.hypot((X - gx) / (R * k), (Y - gy) / (R * 1.05)) - 1) < .55 / (R * k) * 1.6
    frame |= (np.abs(Y - gy + 15) < .6) | (np.abs(Y - gy + 29) < .6)
    fill(im, frame & d, 'b8d8cc')
    rim = edge(d) | (d & ~ell(gx, gy, R - 1.5, R * 1.05 - 1.5))
    fill(im, rim & (Y < gy), 'e2f4e4')
    shine = d & (np.abs(np.hypot(X - gx - 2, Y - gy - 2) - R + 7) < 1.3) & (X < gx - 14) & (Y < gy - 14)
    fill(im, shine, 'ffffff')
    shade(im, box(gx - R - 3, gy - 3, gx + R + 4, gy + 5), .9 - (Y - gy + 3) / 9, ramp('4a5a7a 7a8ea0 b4c2c0 fffaf0'), .3)

    coral = ('7a2040', 'e8553f', 'ff8f6a', 'ffd0a0')
    blue = ('2a3a8a', '5a7ae8', '9ab8ff', 'e8f4ff')
    gold = ('9a5a1e', 'f7a838', 'ffd45a', 'fff6c2')
    for x, h, c, s in ((206, 21, blue, 1.), (190, 15, gold, 2.), (174, 19, coral, 3.), (160, 12, blue, 4.), (343, 16, gold, 5.)):
        flower(im, x, GROUND(x) + 2, 1, p, c, h, s)

    # the story: water, grow, bloom, celebrate, let the seeds go
    pour = float(smooth(.05, .1, np.float64(p)) * (1 - smooth(.46, .5, np.float64(p))))
    grow = float(smooth(.12, .6, np.float64(p)) * (1 - smooth(.86, .93, np.float64(p))))
    joy = float(smooth(.6, .63, np.float64(p)) * (1 - smooth(.79, .82, np.float64(p))))
    fx, fb = 308, GROUND(308) + 2
    fill(im, ell(fx + 1, fb + 1, 11, 3), '3b3a5e')
    fill(im, ell(fx + 1, fb, 8, 2), '5f5270' if pour < .5 else '2f3a58')
    top = flower(im, fx, fb, grow, p, coral, 46)
    tip = robot(im, 252, GROUND(252) + 1, p, pour, joy, 2 if p < .6 else 0)
    if pour > .6:
        for i in range(34):
            t = (p * 14 + i * .618) % 1
            x, y = tip[0] + 2 + (7 + i % 6 * 1.8) * t, tip[1] + 2 + 44 * t * t + 5 * t
            if y < fb - 1:
                dot(im, x, y, '9af0ff' if i % 3 else 'ffffff', 1, 2)
            elif i % 2:
                dot(im, x + (i % 5 - 2) * 2, fb - 2, 'c8faff')
    if .8 < p or p < .05:                                    # petals drift up and become stars
        t = p - .8 if p > .5 else p + .2
        for i in range(26):
            a = i * 2.4
            s = t / .25
            x = fx + 6 - s * (40 + i * 10) + 9 * sin(s * 8 + a) + cos(a) * 13
            y = fb - 46 - s * (24 + (i * 29 % 72)) + 7 * cos(s * 7 + a) + sin(a) * 10
            if s > .82 + .15 * sin(a):
                dot(im, x, y, 'ffffff')
            else:
                dot(im, x, y, coral[1 + i % 3], 2, 1 if (f + i) % 4 < 2 else 2)
    if joy > .3:
        for i in range(10):
            a = tau * i / 10 + p * 9
            r = 20 + 4 * sin(p * 60 + i)
            dot(im, top[0] + cos(a) * r, top[1] + sin(a) * r * .9, 'fff6c2' if i % 2 else 'ffd45a', 1 + (f + i) % 2, 1 + (f + i) % 2)
    for i, (rx, ry, r) in enumerate(((20, 207, 9), (74, 211, 7), (356, 212, 9), (443, 206, 12))):
        m = ell(rx, ry, r, r * .7)
        shade(im, m, ball(rx, ry, r, r * .7), ramp('0c1028 1c2242 3b3a5e 7a6478 c09a90'))
    return im


SCENES = dict(train=scene_train, deep=scene_deep, gardener=scene_gardener)


def save(name, gif=False):
    frames = [SCENES[name](f) for f in range(N)]
    sample = Image.fromarray(np.vstack([frames[i][::2, ::2] for i in range(0, N, 6)]))
    pal = sample.quantize(255, method=Image.Quantize.MEDIANCUT, kmeans=3)
    out = [Image.fromarray(a).quantize(palette=pal, dither=Image.Dither.NONE)
           .resize((W * 2, H * 2), Image.Resampling.NEAREST) for a in frames]
    path = Path(__file__).resolve().parent.parent / 'assets' / 'bio' / f'{name}.{"gif" if gif else "webp"}'
    path.parent.mkdir(parents=True, exist_ok=True)
    opts = dict(save_all=True, duration=MS, loop=0)
    if gif:
        out[0].save(path, append_images=out[1:], optimize=False, **opts)
    else:
        out = [o.convert('RGB') for o in out]
        out[0].save(path, append_images=out[1:], lossless=True, quality=40, method=2, **opts)
    print(path.name, path.stat().st_size // 1024, 'KB')


if __name__ == '__main__':
    args = sys.argv[1:]
    names = [a for a in args if a != '--gif'] or list(SCENES)
    with ProcessPoolExecutor() as pool:
        list(pool.map(save, names, ['--gif' in args] * len(names)))
