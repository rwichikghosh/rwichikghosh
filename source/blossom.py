"""The blossom lake, as chunky retro pixel art: one cherry tree shedding petals
beside a still lake, from morning to a moonlit night and back.

The tree, cherry-tree.png, was generated with PixelLab; the rest is drawn here.

Usage: python3 blossom.py            writes ../assets/bio/blossom.webp
       python3 blossom.py 10 120     writes those frames to blossom-preview.png
"""
import sys
from math import cos, pi, sin, tau
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

import pixel_scenes as ps

W, H, PX = 180, 86, 5                     # art size, and screen pixels per art pixel
N, MS, HZ = 160, 125, 45                  # frames, ms a frame, far edge of the lake
Y, X = np.mgrid[0:H, 0:W].astype(float)
ps.W, ps.H, ps.X, ps.Y = W, H, X, Y       # point the shared helpers at the small canvas
from pixel_scenes import dot, ell, fill, noise, ramp, rgb, smooth  # noqa: E402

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
    fill(im, BANK & ell(137, 78, 26, 4), '2a6444')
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
    return im


TX, TY = 74, 1                            # where the tree picture sits


def make_tree():
    """Split the picture into still wood and blossom that can sway."""
    a = np.asarray(Image.open(Path(__file__).with_name('cherry-tree.png')).convert('RGBA')).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    solid = (a[..., 3] > 127) & ~((g > r) & (g > b))         # drop its patch of grass
    solid[78:] &= (r < 150)[78:]
    pink = solid & (b > 85) & (r > 120)
    # flatten the blossom to five clean pinks and smooth away the speckle
    a = a[..., :3]
    lum = a.sum(-1) / 3
    cuts = np.quantile(lum[pink], [.14, .32, .55, .78])
    tone = Image.fromarray(np.where(pink, np.digitize(lum, cuts), 5).astype(np.uint8))
    tone = np.asarray(tone.filter(ImageFilter.ModeFilter(3)))
    own = np.digitize(lum, cuts)
    tone = np.where(tone > 4, own, tone)
    a = np.where(pink[..., None], ramp('b84a80 dc7098 f49ab4 fcc0ce ffe2e6')[tone], a * .72 + np.array([34, 23, 22]))
    wood, bloom = layer(), layer()
    h, w = min(H - TY, a.shape[0]), min(W - TX, a.shape[1])
    for lay, m in ((wood, solid & ~pink), (bloom, pink)):
        part = lay[TY:TY + h, TX:TX + w]
        part[m[:h, :w]] = a[:h, :w, :3][m[:h, :w]]
    m = (bloom != KEY).any(-1)
    deep = m | (wood != KEY).any(-1)                                          # stays put behind moving blossom
    for _ in range(2):
        q = np.pad(deep, 1)
        deep = deep & q[:-2, 1:-1] & q[2:, 1:-1] & q[1:-1, :-2] & q[1:-1, 2:]
    under = layer()
    deep &= m
    under[deep] = bloom[deep]
    above = np.maximum.accumulate(m, 0)                      # close pinholes between branches
    below = np.maximum.accumulate(m[::-1], 0)[::-1]
    sides = np.maximum.accumulate(m, 1) & np.maximum.accumulate(m[:, ::-1], 1)[:, ::-1]
    fill(under, above & (below | sides & (Y < 57)) & ~m, 'b84a80')
    return wood, bloom, under


FAR, GROUND, (WOOD, BLOOM, UNDER) = make_far(), make_bank(), make_tree()


def tree(im, p):
    for lay in (UNDER, WOOD):
        m = (lay != KEY).any(-1)
        im[m] = lay[m]
    k = np.clip((66 - Y) / 40, 0, 1)                         # a slow breeze moves through it
    dx = np.round(.95 * k * np.sin(tau * 3 * p - X * .06 + Y * .05)).astype(int)
    dy = np.round(.6 * k * np.sin(tau * 3 * p - X * .08 + 1.4)).astype(int)
    s = BLOOM[np.clip(Y.astype(int) - dy, 0, H - 1), np.clip(X.astype(int) - dx, 0, W - 1)]
    m = (s != KEY).any(-1)
    im[m] = s[m]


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
    m = (GROUND != KEY).any(-1)
    lay[m] = GROUND[m]
    m = (tl != KEY).any(-1)
    lay[m] = tl[m]
    for i in range(100, W + 4, 3):                           # near grass leaning in the wind
        h = 3 + i * 7 % 4
        for j in range(h):
            dot(lay, i + round((j / h) * 1.6 * sin(tau * 4 * p + i * .05)), H - 1 - j, '1f5a40' if j < h - 1 else '4f9a4e')
    put(im, lay, n)
    petals(im, p, n)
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
