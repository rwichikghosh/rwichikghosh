"""Two quiet cherry-tree lakes, brought gently to life.

The still paintings (lake-dusk.png, lake-moon.png) were made with PixelLab. This
script adds the motion: swaying branches, water, a few petals, faint stars.

Usage: python3 lake.py [dusk|moon ...]    writes ../assets/bio/lake-<name>.webp and .gif
Needs numpy and Pillow.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from math import pi, sin, tau
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
W, H, PX, N, MS = 300, 144, 3, 140, 100
Y, X = np.mgrid[0:H, 0:W]

SCENES = dict(
    dusk=dict(horizon=95, open_x=132, petals=('f6b7a4', 'e39a94', 'c77f86', 'ffd3b0'), glint=26,
              spawn=(150, 262, 20, 92), path=(100, 40)),
    moon=dict(horizon=92, open_x=142, petals=('dfe6f2', 'c3b4cc', 'a9b9d6', 'f2ecf4'), glint=34,
              spawn=(158, 262, 12, 72), path=(108, 24)),
)


def ease(a, b, v):
    v = np.clip((v - a) / (b - a), 0, 1)
    return v * v * (3 - 2 * v)


def water_mask(im, hz, open_x):
    """Open water, plus anything right of it that shares the row's water colours."""
    m = np.zeros((H, W), bool)
    m[hz:, :open_x] = True
    for y in range(hz, H):
        tones = np.unique(im[max(hz, y - 1):y + 2, :open_x].reshape(-1, 3), axis=0).astype(int)
        d = np.abs(im[y, open_x:, None].astype(int) - tones[None]).sum(-1).min(-1)
        m[y, open_x:] = d < 12
    return m


def sway(name):
    """How far each part of the tree may move, in art pixels: tips most, trunk none."""
    if name == 'dusk':                                       # long hanging strands
        a = 3.6 * ease(4, 104, Y) * ease(128, 142, X) * (1 - ease(205, 250, X))
        return a * (Y < 126) * ~((X > 200) & (Y > 100))   # the bank stays put
    a = 2.1 * ease(140, 152, X) * (1 - ease(200, 262, X)) * (1 - ease(74, 84, Y))
    return a


def render(name):
    c = SCENES[name]
    base = np.asarray(Image.open(HERE / f'lake-{name}.png').convert('RGB'))
    hz = c['horizon']
    water = water_mask(base, hz, c['open_x'])
    amp = sway(name)
    lum = base.sum(-1) / 3
    q = np.random.default_rng(5)
    tone = [np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) for h in c['petals']]
    drops = [(q.uniform(*c['spawn'][:2]), q.uniform(*c['spawn'][2:]), q.random(), q.uniform(.38, .55), q.uniform(45, 150),
              q.uniform(hz + 6, H - 3), q.random(), q.integers(4)) for _ in range(80)]
    glints = [(q.normal(c['path'][0], c['path'][1]) if q.random() < .7 else q.uniform(4, c['open_x'] - 8),
               int(q.uniform(hz + 3, H - 2)), q.random(), int(q.integers(1, 4)), int(q.integers(3, 8))) for _ in range(c['glint'])]
    stars = [(y, x) for y in range(1, 52) for x in range(1, 140)
             if name == 'moon' and np.hypot(x - 108, y - 25) > 27 and lum[y, x] > lum[y - 1:y + 2, x - 1:x + 2].mean() + 24]
    out = []
    for f in range(N):
        p = f / N
        # branches: a slow swell travelling through the strands, with a lighter flutter on top
        wave = np.sin(tau * 2 * p - X * .045 - Y * .03) + .35 * np.sin(tau * 5 * p - X * .11 + Y * .05)
        dx = np.round(amp * wave).astype(int)
        # water: each row slides a little, more so nearer to us
        near = (Y - hz) / (H - hz)
        flow = np.sin(Y * 1.9 + tau * 3 * p) + .6 * np.sin(Y * .8 - tau * 2 * p + X * .035)
        wx = np.clip(X - np.round((1 + 2.4 * near) * flow).astype(int), 0, W - 1)
        im = base[Y, np.clip(X - dx, 0, W - 1)].copy()
        ok = water & water[Y, wx] & (dx == 0)
        im[ok] = base[Y, wx][ok]
        for x, y, ph, k, L in glints:                        # light catching small ripples
            v = sin(tau * (k * p + ph))
            if v > .35:
                a = int(x + 2 * sin(tau * (p + ph)))
                b = min(a + (L if v > .7 else L // 2), W)
                a = max(a, 0)
                if a < b and water[y, a:b].all():
                    im[y, a:b] = np.minimum(im[y, a:b] * 1.05 + (26 if v > .7 else 13), 255).astype(np.uint8)
        for i, (y, x) in enumerate(stars):
            if sin(tau * (p * (1 + i % 3) + i * .37)) < -.3:
                im[y, x] = (im[y, x] * .55 + base[y, (x + 4) % W] * .45).astype(np.uint8)
        for x0, y0, ph, fall, drift, y1, a, t in drops:      # petals: fall, touch down, float
            u = (p + ph) % 1
            if u < fall:
                s = u / fall
                x = x0 - drift * s ** 1.25 + 4 * sin(tau * (1.6 * s + a))
                y = y0 + (y1 - y0) * (.75 * s + .25 * s * s) + 1.6 * sin(tau * (3.2 * s + a))
                w = 2 if (s * 9 + a) % 1 < .7 else 1
                tall = a > .5 and w == 2                         # nearer petals are bigger
                fade = min(1, s * 9)
            else:
                s = (u - fall) / (1 - fall)
                x, y, w, tall = x0 - drift + 4 * sin(tau * (1.6 + a)) - 11 * s, y1, 2, False
                fade = .8 * min(1, (1 - s) * 4)
            x, y = int(round(x)), int(round(y))
            if 0 <= x < W - 1 and 0 <= y < H and (u < fall or water[y, x]):
                part = im[y:y + 1 + tall, x:x + w]
                part[:] = (part * (1 - fade) + tone[t] * fade).astype(np.uint8)
        out.append(Image.fromarray(im).resize((W * PX, H * PX), Image.Resampling.NEAREST))
    path = HERE.parent / 'assets' / 'bio' / f'lake-{name}.webp'
    out[0].save(path, save_all=True, append_images=out[1:], duration=MS, loop=0, lossless=True, quality=40, method=2)
    # a GIF too, for viewers that show WebP as a still
    sheet = Image.fromarray(np.vstack([np.asarray(o)[::PX, ::PX] for o in out[::14]]))
    pal = sheet.quantize(200, method=Image.Quantize.MEDIANCUT, kmeans=2)
    gif = [o.quantize(palette=pal, dither=Image.Dither.NONE) for o in out]
    gif[0].save(path.with_suffix('.gif'), save_all=True, append_images=gif[1:], duration=MS, loop=0, optimize=False)
    for q in (path, path.with_suffix('.gif')):
        print(q.name, q.stat().st_size // 1024, 'KB')


if __name__ == '__main__':
    with ProcessPoolExecutor() as pool:
        list(pool.map(render, sys.argv[1:] or SCENES))
