"""The blossom lake, as chunky retro pixel art: a cherry tree, a lake, falling
petals and small wildlife, from morning to a firefly night and back.

Usage: python3 blossom.py            writes ../assets/bio/blossom.webp
       python3 blossom.py 10 120     writes those frames to blossom-preview.png
"""
import sys
from math import cos, pi, sin, tau
from pathlib import Path

import numpy as np
from PIL import Image

import pixel_scenes as ps

W, H, PX = 180, 86, 5                     # art size, and screen pixels per art pixel
N, MS, HZ = 160, 125, 45                  # frames, ms a frame, far edge of the lake
Y, X = np.mgrid[0:H, 0:W].astype(float)
ps.W, ps.H, ps.X, ps.Y = W, H, X, Y       # point the shared helpers at the small canvas
from pixel_scenes import dot, ell, fill, noise, ramp, rgb, smooth, sprite  # noqa: E402

KEY = np.array([1, 2, 3], np.uint8)


def sm(a, b, v):
    return float(smooth(a, b, np.float64(v)))


def night(p):
    """0 day .. 1 night."""
    return sm(.38, .58, p) * (1 - sm(.8, 1, p))


def blend(day, dusk, dark, n):
    k = 4 * n * (1 - n)
    c = ramp(day).astype(float) * (1 - n) + ramp(dark) * n
    return (c * (1 - k) + ramp(dusk) * k).astype(np.uint8)


def grade(c, n):
    k = 4 * n * (1 - n)
    d = c * (1 - n) + (c * np.array([.42, .42, .66]) + [6, 10, 34]) * n
    return np.clip(d * (1 + k * np.array([.08, -.12, -.12])), 0, 255).astype(np.uint8)


def layer():
    return np.tile(KEY, (H, W, 1))


def put(im, lay, n):
    m = (lay != KEY).any(-1)
    im[m] = grade(lay[m].astype(float), n)


# ------------------------------------------------------------ still parts

SHORE = np.interp(Y, [45, 50, 57, 64, 70, 76, 86], [128, 114, 107, 106, 99, 86, 70])
BANK = (X > SHORE + np.sin(Y * 1.3)) & (Y > 48 - 5 * smooth(114, 170, X))
PINK = ['a84a7c', 'd878a4', 'f4a6c2', 'ffd6e0']


def make_far():
    im = layer()
    peak = np.minimum(17 + np.abs(X - 62) * .72, 27 + np.abs(X - 24) * .62) + 3 * noise(9, X, 5)
    peak = np.minimum(peak, 28 + np.abs(X - 94) * .6 + 2 * noise(3, X, 5))
    m = (Y > peak) & (Y < HZ)
    fill(im, m, '8e9cc4')
    fill(im, m & (((X > 62) & (X < 79)) | ((X > 24) & (X < 38)) | (X > 94)), '7482b0')
    snow = m & (Y < peak + 4 + 5 * noise(21, X, 3)) & (peak < 34)
    fill(im, snow, 'fff6f0')
    fill(im, snow & (((X > 62) & (X < 79)) | ((X > 24) & (X < 38)) | (X > 94)), 'c8d2ea')
    wood = 40 - 3 * noise(5, X, 6) - 1.5 * np.sin(X * .16)
    fill(im, (Y > wood) & (Y < HZ), '5f9a78')
    fill(im, (Y > wood + 3) & (Y < HZ), '437a62')
    for x in (12, 47, 83, 101):
        fill(im, ell(x, 43, 3, 2.6) & (Y < HZ), 'e894b4')
    return im


def make_bank():
    im = layer()
    fill(im, BANK, '4f9a4e')
    fill(im, BANK & (Y < 58 + 3 * np.sin(X * .1)) & (Y < 62), '7cbc58')
    fill(im, BANK & (Y > 73 + 2 * np.sin(X * .12 + 1)), '33784a')
    fill(im, BANK & ell(142, 77, 27, 4.5), '2a6444')
    fill(im, BANK & (X < SHORE + 2.6 + np.sin(Y * 1.3)), 'b0886a')
    q = np.random.default_rng(4)
    for _ in range(46):                                      # grass ticks
        x, y = int(q.uniform(100, W)), int(q.uniform(50, H))
        if BANK[y, x] and X[y, x] > SHORE[y, x] + 6:
            dot(im, x, y, '9ad06a' if y < 72 else '4f9a4e', 1, 2)
    for _ in range(44):                                      # fallen petals
        x, y = q.normal(140, 18), q.normal(77, 4)
        if 0 <= x < W and 0 <= y < H and BANK[int(y), int(x)]:
            dot(im, x, y, PINK[q.integers(2, 4)], q.integers(1, 3))
    for x, y, c in ((112, 78, 'ffffff'), (121, 82, 'ffe07a'), (168, 80, 'ffffff'), (175, 74, 'ffe07a'), (160, 66, 'ffe07a'), (118, 56, 'ffffff')):
        dot(im, x - 1, y, c, 3), dot(im, x, y - 1, c, 1, 3), dot(im, x, y, 'f08a3c')
    for x, y, r in ((102, 71, 3), (95, 75, 4), (84, 81, 4), (109, 53, 2)):
        fill(im, ell(x, y, r + .5, r * .7), '6c7688')
        fill(im, ell(x - .6, y - .8, r - .6, r * .42), 'aab2b8')
    return im


# tiers of blossom: x, y, half width, height above, depth below, in front of the limbs?
TIERS = [(141, 27, 30, 12, 6, 0), (112, 30, 20, 7, 4, 0), (166, 33, 16, 8, 5, 0),
         (140, 14, 20, 9, 5, 1), (157, 19, 15, 7, 4, 1), (123, 19, 15, 7, 4, 1),
         (166, 27, 15, 7, 4, 1), (111, 27, 18, 7, 4, 1),
         (95, 34, 14, 5, 3, 1), (170, 38, 13, 5, 3, 1), (140, 28, 13, 5, 3, 1)]
LIMBS = [[(143, 80, 5.2), (139, 72, 4), (136, 63, 3.4), (137, 54, 3.1), (140, 46, 2.8)],
         [(137, 55, 2.6), (130, 46, 2.2), (120, 40, 1.7), (108, 37, 1.3), (97, 36, .8)],
         [(140, 47, 2.6), (138, 37, 2), (141, 26, 1.4)], [(140, 47, 2.4), (149, 40, 1.9), (158, 32, 1.4), (163, 25, .9)],
         [(149, 40, 1.4), (160, 40, 1.1), (170, 40, .7)], [(120, 40, 1.2), (115, 32, .8)],
         [(141, 76, 3), (133, 79, 1.8), (126, 80, .8)], [(144, 76, 3), (152, 79, 1.8), (160, 80, .8)]]


def make_tree():
    trunk = layer()
    for limb in LIMBS:
        for (x0, y0, r0), (x1, y1, r1) in zip(limb, limb[1:]):
            dx, dy = x1 - x0, y1 - y0
            t = np.clip(((X - x0) * dx + (Y - y0) * dy) / (dx * dx + dy * dy), 0, 1)
            ox, oy, R = X - x0 - t * dx, Y - y0 - t * dy, r0 + (r1 - r0) * t
            m = ox * ox + oy * oy <= R * R
            s = (ox if abs(dy) > abs(dx) else oy) / R
            fill(trunk, m, '7a5048')
            fill(trunk, m & (s > .35), '543440')
            fill(trunk, m & (s < -.5), 'a87860')
    q = np.random.default_rng(5)
    out = []
    for cx, cy, rx, up, down, front in TIERS:
        lay = layer()
        col = (X // 2).astype(int)                           # leafy edges step in 2px sprigs
        jag = [q.integers(0, 3, W)[col] * .8 for _ in range(4)]
        u = np.clip(np.abs((X - cx) / rx), 0, 1)
        arch = (1 - u ** 2.4) ** .62
        top, low = cy - up * arch + jag[0] - .8, cy + down * arch ** .7 - jag[1] * 1.3 + 1.2 + .9 * np.sin(X * .75 + cx)
        m = (np.abs(X - cx) < rx) & (Y >= top) & (Y <= low)
        lean = (X - cx) / rx                                 # sun comes from the left
        fill(lay, m, PINK[1 if front else 0])
        if front:
            fill(lay, m & (Y < cy - up * .02 * (1 + lean) - lean * 1.6 + jag[2]), PINK[2])
            fill(lay, m & (Y < top + up * (.42 - .30 * lean) - .8 + jag[3] * .8) & (lean < .75), PINK[3])
        out.append((front, cx, lay))
    return trunk, out


FAR, GROUND, (TRUNK, MASSES) = make_far(), make_bank(), make_tree()


def tree(im, p):
    for front in (0, 1):
        for i, (fr, mx, lay) in enumerate(MASSES):
            if fr == front:                                  # whole clumps nod by one pixel
                dx = round(.8 * sin(tau * 4 * p + mx * .05))
                dy = round(.55 * sin(tau * 4 * p + mx * .05 + 1.3 + i))
                s = np.roll(lay, dy, 0)
                if dx > 0:
                    s = np.concatenate([np.tile(KEY, (H, dx, 1)), s[:, :-dx]], 1)
                elif dx < 0:
                    s = np.concatenate([s[:, -dx:], s[:, dx:]], 1)
                m = (s != KEY).any(-1)
                im[m] = s[m]
        if not front:
            m = (TRUNK != KEY).any(-1)
            im[m] = TRUNK[m]


# ------------------------------------------------------------ sprites

DEER_UP = ['a..a..............', '.aa...............', '.lll..............', 'lklb..............', 'nllbb.............', '...lbb............',
           '...lbbllllllll....', '...wbbbblbblbbb...', '...wbbbbbbbbbbbw..', '....bbbbbbbbbbbw..', '....bbwwwwwbbbb...', '....b.s....b.s....',
           '....b.s....b.s....', '....b.s....b.s....', '....d.d....d.d....']
DEER_MID = ['..................', '..................', '..................', '..................', 'a..a..............', '.aa...............',
            '.lll..llllllll....', 'lklbbbbblbblbbb...', 'nlwbbbbbbbbbbbbw..', '....bbbbbbbbbbbw..', '....bbwwwwwbbbb...', '....b.s....b.s....',
            '....b.s....b.s....', '....b.s....b.s....', '....d.d....d.d....']
DEER_DOWN = ['..................', '..................', '..................', '..................', '..................', '..................',
             '.....lllllllll....', '....bbbblbblbbb...', '...lbbbbbbbbbbbw..', '..lbbbbbbbbbbbbw..', '.albbbwwwwwbbbb...', 'a.lb..s....b.s....',
             '.llb..s....b.s....', 'lklb..s....b.s....', 'nl..d.d....d.d....']
DEER = dict(a='6a4434', l='e2a464', b='c07e44', s='85502f', w='fff0d8', k='22141c', n='22141c', d='4a2c24')
SQUIRREL = [['.....oo..', '.o..oooo.', 'ooo.oolo.', 'okoo.olo.', '.oooooo..', 'nowwooo..', '..wwoo...', '.ooooo...'],
            ['....ooo..', '....oloo.', '.o..oolo.', 'ooo..olo.', 'okooooo..', 'nowwooo..', '..wwoo...', '.ooooo...']]
SQ = dict(o='c4642e', l='f0a868', w='ffe6c4', k='22141c', n='7a4a20')
DUCK = ['.yy...', 'okyy.y', '.yyyyy', '..YYY.']
BIRD = ['.bb...', 'okbb..', '.rrbb.', '.wr.bb']
BIRD_FLY = [['.b..b..', '.bb.bb.', 'okrrbbb', '..ww...'], ['.......', '.......', 'okbbbbb', '.brrb..', 'b..b...']]
BLUE = dict(b='3f78cc', r='f0885a', w='fff6e8', k='141428', o='e8a83c')
FROG = ['g..g..', 'kggkg.', 'gggggg', 'wwwggg']


def animals(lay, p, f, n):
    for i, (x, y, r) in enumerate(((14, 72, 6), (30, 79, 7), (46, 73, 5), (9, 82, 5), (58, 81, 5))):   # lily pads
        fill(lay, ell(x, y + 1, r + .4, 2.3), '2c6e5a')
        fill(lay, ell(x, y, r, 2) & ~((X > x + 1) & (np.abs(Y - y) < .6)), '62ae58')
        if i in (0, 4):
            o = n < .6
            fill(lay, ell(x - 1, y - 2, 2.6 if o else 1.4, 1.8), 'f08cb4')
            fill(lay, ell(x - 1, y - 2.6, 1.2, 1.6), 'ffdce6')
    t = p * 2 % 1                                            # frog hops there and back
    go = sm(.4, .48, t)
    a, b = ((28, 76), (45, 70)) if p < .5 else ((45, 70), (28, 76))
    sprite(lay, a[0] + (b[0] - a[0]) * go - 2, a[1] + (b[1] - a[1]) * go - 11 * sin(pi * go) - 1, FROG,
           dict(g='8ad84e', k='14201c', w='e4f6a8'), p < .5)
    for i in range(3):                                       # ducklings
        x, y = 58 + i * 9 + 5 * sin(tau * p - i * .3), 57 + round(.6 * sin(tau * p * 5 + i * 2))
        sprite(lay, x, y, DUCK, dict(y='ffd84e', Y='e0a03a', o='f07a2e', k='22141c'))
        dot(lay, x + 1, y + 4, 'd8f0f4', 5)
    for t0 in (.07, .33):                                    # a fish leaps
        t = (p - t0) / .06
        if 0 < t < 1:
            x, y = 70 + 12 * t, 69 - 12 * sin(pi * t)
            s = -1 if t < .4 else 1 if t > .6 else 0
            dot(lay, x, y, 'ff8a3c', 4, 2), dot(lay, x - 2, y - s, 'e0562a', 2, 2), dot(lay, x + 3, y + s, 'fff0d8', 2, 1)
        for k, cx in ((t, 70), (t - 1, 84)):
            if 0 < k < 1.1:
                e = np.hypot(X - cx, (Y - 70) / .4)
                fill(lay, np.abs(e - 1 - k * 6) < .6, 'e4f8f8')


def bank_life(lay, p, f):
    d = sm(.05, .09, p) * (1 - sm(.3, .34, p)) + sm(.6, .64, p) * (1 - sm(.88, .92, p))
    sprite(lay, 108, 53, DEER_DOWN if d > .75 else DEER_MID if d > .25 else DEER_UP, DEER)
    up = sm(.36, .42, p) * (1 - sm(.8, .86, p))              # squirrel runs up the trunk to sleep
    if up < .97:
        sprite(lay, 123 + 8 * min(1, up * 3), 71 - 40 * max(0, up - .25), SQUIRREL[(f // 4) % 2], SQ)
    sprite(lay, 162, 62, SQUIRREL[(f // 5 + 1) % 2], SQ, True)
    hop = sin(tau * p * 12) > .8
    sprite(lay, 104, 17 - hop, BIRD, BLUE)
    t = (p - .14) / .22                                      # the other loops over the lake
    if 0 < t < 1:
        e = sm(0, 1, t)
        sprite(lay, 88 - 48 * sin(pi * e) - 8 * sin(tau * e), 25 + 14 * sin(tau * e) * sin(pi * e), BIRD_FLY[f // 2 % 2], BLUE, e > .5)
    else:
        sprite(lay, 88, 25, BIRD, BLUE)


def petals(im, p, n):
    q = np.random.default_rng(6)
    tone = [grade(rgb(c).astype(float), n * .7) for c in ('f4a6c2', 'ffd6e0', 'e07aa8', 'f4a6c2', 'ffd6e0', 'e8a23c', '9ccc50')]
    for i in range(64):
        x0, y0, ph, fall, dr, g, a = (q.uniform(82, 184), q.uniform(16, 42), q.random(), q.uniform(.24, .42), q.uniform(16, 100), q.random(), q.random())
        t, c = (p + ph) % 1, tone[i % 7]
        y1 = 49 + 36 * g
        path = lambda u: x0 - dr * u ** 1.3 + 3 * sin(tau * (2 * u + a))
        u = t / fall
        if u < 1:
            x, y = int(path(u)), int(y0 + (y1 - y0) * u)
            w, h = ((2, 1), (1, 1), (1, 2), (1, 1))[int(u * 10 + a * 4) % 4]
        else:
            age = (t - fall) / (1 - fall)
            x, y, w, h = path(1), int(y1), 2, 1
            if x < SHORE[min(y, H - 1), 0] - 2:              # float away on the lake
                if age < .12:
                    r = 1 + age * 22
                    for s in (-1, 1):
                        dot(im, x + s * (r + 1), y, '%02x%02x%02x' % tuple(grade(rgb('d8f4f4').astype(float), n)), 2)
                x -= 9 * age
            if age > .85:
                continue
            x = int(x)
        if 0 <= x < W and 0 <= y < H:
            im[y:y + h, x:x + w] = c


# ------------------------------------------------------------ one frame

def scene(f):
    p = f / N
    n = night(p)
    im = np.zeros((H, W, 3), np.uint8)
    sky = blend('5cb0dc 7cc4e0 a0d6e2 cce6dc f6e8c8 ffd8b4', '3c4490 6c54a4 a868a8 e07c98 f8a07c ffcc80', '0a1230 101c44 182a5a 223a70 304c84 426294', n)
    band = np.clip(((Y + 1.2 * (X % 2 < 1) * (Y % 2 < 1)) / 7.6).astype(int), 0, 5)
    im[:] = sky[band]
    if n >= .5:
        q = np.random.default_rng(8)
        for i in range(48):
            x, y = q.integers(0, W), q.integers(0, 38)
            if n > .5 + .4 * (i % 5) / 5:
                dot(im, x, y, 'ffffff' if sin(tau * (p * (4 + i % 4) + i * .37)) > -.2 else '6c84c0')
        t = (p - .7) / .05
        if 0 < t < 1:
            for i in range(9):
                dot(im, 12 + 40 * t - i, 4 + 11 * t - i * .28, ('ffffff', 'b8c8f4', '6c84c0')[i // 3])
    sy = 24 + 28 * sm(.27, .5, p) if p < .75 else 52 - 28 * sm(.9, 1, p)
    my = 50 - 34 * sm(.52, .66, p) + 34 * sm(.8, .9, p)
    if n < .9:
        fill(im, ell(40, sy, 8.4, 8.4), '%02x%02x%02x' % tuple(blend('fff0c0', 'ffb870', '304c84', n)[0]))
        fill(im, ell(40, sy, 6, 6), '%02x%02x%02x' % tuple(blend('fffbe6', 'ffe08c', 'ffe08c', n)[0]))
    if n > .8:
        fill(im, ell(40, my, 6, 6), 'f4f4ff')
        for x, y, r in ((38, -2, 1.6), (42, 1, 1.9), (39, 3, 1)):
            fill(im, ell(x, my + y, r, r), 'c4cce8')
    cl = blend('d4e6ea ffffff', 'd0789c ffc894', '24366a 38508a', n)
    for cx, cy, w in ((14, 13, 9), (72, 8, 12), (62, 22, 6)):
        cx = round(cx + 4 * sin(tau * p + cx))
        for ox, oy, r in ((-.5, 0, .5), (.45, 0, .55), (0, -.12, .55)):
            im[ell(cx + ox * w, cy + oy * w, r * w, r * w * .42) & (Y < cy + 1)] = cl[1]
        im[(np.abs(X - cx) < w) & (Y == cy + 1)] = cl[0]
    if .04 < p < .42:                                        # birds crossing
        for i in range(5):
            s = (i + 1) // 2 * (1 if i % 2 else -1)
            x, y = -14 + (p - .04) * 580 - abs(s) * 6, 13 - p * 14 + s * 3
            w = (f // 2 + i) % 3 - 1
            dot(im, x - 2, y - w, '34406e'), dot(im, x - 1, y, '34406e', 3), dot(im, x + 2, y - w, '34406e')
    put(im, FAR, n)

    # lake: flat bands, a simple mirror, moving dashes of light
    tl = layer()
    tree(tl, p)
    mir = im.copy()
    put(mir, tl, n)
    row = np.clip(2 * HZ - 1 - Y, 0, HZ - 1).astype(int)
    wob = np.round((Y - HZ) * .05 * np.sin(Y * 1.4 + tau * p * 4)).astype(int)
    ref = mir[row, np.clip(X.astype(int) + wob, 0, W - 1)].astype(float)
    base = blend('6cc4d0 48a8c0 348cac', 'c87c98 86609c 584c8c', '26407a 1a2e60 122248', n)
    b = base[np.clip(((Y - HZ) / 13).astype(int), 0, 2)].astype(float)
    k = np.clip(.62 - (Y - HZ) / 80, .22, .62)[..., None]
    k = np.round(k * 6) / 6
    water = Y >= HZ
    im[water] = (ref * k + b * (1 - k)).astype(np.uint8)[water]
    im[HZ] = base[0]
    lit = blend('fff6d0 a0e0e4', 'ffd890 e8a4a8', 'e4ecff 4c6cac', n)
    q = np.random.default_rng(2)
    for i in range(52):
        y = HZ + 2 + int(q.random() * 39)
        path = i % 2 == 0
        x = q.normal(40, 3 + (y - HZ) * .16) if path else q.uniform(0, 108)
        if sin(tau * (p * q.integers(3, 7) + q.random())) > .1:
            x = int(x)
            im[y, max(x, 0):max(x + 2 + (y > 62), 0)] = lit[0 if path else 1]

    lay = layer()
    animals(lay, p, f, n)
    m = (GROUND != KEY).any(-1)
    lay[m] = GROUND[m]
    m = (tl != KEY).any(-1)
    lay[m] = tl[m]
    bank_life(lay, p, f)
    for i in range(100, W + 4, 3):                           # near grass leaning in the wind
        h = 3 + i * 7 % 4
        for j in range(h):
            dot(lay, i + round((j / h) * 1.6 * sin(tau * 4 * p + i * .05)), H - 1 - j, '1f5a40' if j < h - 1 else '4f9a4e')
    for x, h in ((2, 23), (6, 30), (10, 18)):                # reeds
        for j in range(h):
            t = round((j / h) ** 2 * (1 + 1.4 * sin(tau * 4 * p + x * .1)))
            dot(lay, x + t, H - 1 - j, '3a8450')
            if h - 6 < j < h - 1:
                dot(lay, x + t, H - 1 - j, '7a4830', 2)
    put(im, lay, n)
    petals(im, p, n)
    if n < .5:
        for i, (x, y, c) in enumerate(((118, 66, 'ffe066'), (164, 74, 'ffffff'), (150, 58, '9cd0ff'))):
            x += 8 * sin(tau * (p * 2 + i * .3)) + 2 * sin(tau * p * 7)
            y += 4 * sin(tau * (p * 3 + i * .4))
            if (f // 2 + i) % 2:
                dot(im, x - 1, y - 1, c, 3), dot(im, x, y, '3a2a40')
            else:
                dot(im, x, y - 1, c, 1, 2)
    if n > .5:                                               # fireflies
        q = np.random.default_rng(13)
        for i in range(48):
            a, b, c = q.random(3)
            x = q.uniform(8, W - 4) + 6 * sin(tau * (p * 2 + a))
            y = q.uniform(50, 82) + 3 * sin(tau * (p * 3 + b))
            v = sin(tau * (p * (4 + i % 3) + c))
            if v > 0:
                if v > .6:
                    dot(im, x - 1, y, 'a8b850', 3), dot(im, x, y - 1, 'a8b850', 1, 3)
                dot(im, x, y, 'fffbb0')
    return im


def main():
    args = [int(a) for a in sys.argv[1:]]
    here = Path(__file__).resolve().parent
    frames = [scene(f) for f in args or range(N)]
    big = lambda a: Image.fromarray(a).resize((a.shape[1] * PX, a.shape[0] * PX), Image.Resampling.NEAREST)
    if args:
        big(np.vstack(frames)).save(here / 'blossom-preview.png')
        return
    path = here.parent / 'assets' / 'bio' / 'blossom.webp'
    out = [big(a) for a in frames]
    out[0].save(path, save_all=True, append_images=out[1:], duration=MS, loop=0, lossless=True, quality=40, method=2)
    print(path.name, path.stat().st_size // 1024, 'KB')


if __name__ == '__main__':
    main()
