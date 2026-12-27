"""One cherry tree through four seasons, as a looping pixel-art animation.

seasons/<name>.png and seasons/<name>-empty.png (the same view without the tree)
were painted with PixelLab. Everything that moves is made here: the tree is cut
out as its own layer, bends in the wind, sheds, turns, goes bare and blooms again.

Usage: python3 seasons.py             writes ../assets/bio/seasons.webp and .gif
       python3 seasons.py 3.5 9 ...   saves those seconds to seasons-preview.png
Needs numpy and Pillow, and ffmpeg for the GIF.
"""
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from math import pi, sin, tau
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
NAMES = ('spring', 'summer', 'autumn', 'winter')
W, H, HZ = 300, 144, 91
FPS, HOLD, TURN = 12.5, 4., 3.2                 # seconds a season rests, seconds it takes to change
YEAR = 4 * (HOLD + TURN)
N = round(YEAR * FPS)
Y, X = np.mgrid[0:H, 0:W]


def ease(a, b, v):
    v = np.clip((v - a) / (b - a), 0, 1)
    return v * v * (3 - 2 * v)


def load(name):
    a = np.array(Image.open(HERE / 'seasons' / f'{name}.png').convert('RGB'))
    if name.startswith('summer'):               # its last rows came back blank
        a[142:] = a[141:139:-1]
    tuft = Image.fromarray(a[128:144, 224:254]).quantize(32)     # a tuft that looked like lettering
    a[131:141, 228:250] = np.asarray(tuft.filter(ImageFilter.ModeFilter(7)).convert('RGB'))[3:13, 4:26]
    return a


def cells(seed, size):
    r = np.random.default_rng(seed).random((H // size + 2, W // size + 2))
    return r[Y // size, X // size]


def cut_tree(name):
    full, empty = load(name), load(name + '-empty')
    m = np.abs(full.astype(int) - empty).sum(-1) > (62 if name == 'winter' else 44)
    m &= (X > 143) & ((Y < 95) | (X > 262)) & (Y < 137)
    p = np.pad(m, 1).astype(int)                # drop lone specks, fill lone holes
    near = sum(np.roll(np.roll(p, i, 0), j, 1) for i in (-1, 0, 1) for j in (-1, 0, 1))[1:-1, 1:-1]
    return full, empty, (m & (near > 2)) | (near > 6)


FULL, EMPTY, TREE = zip(*(cut_tree(n) for n in NAMES))
BARE = TREE[3]
LEAVES = [t & ~BARE for t in TREE[:3]] + [np.zeros((H, W), bool)]
# which parts of the tree change first: the wind comes from the right, in tufts
ORDER = .52 * np.clip((300 - X) / 155, 0, 1) + .30 * cells(3, 4) + .18 * cells(4, 2)
TUFT = cells(8, 3) * tau
REACH = np.clip(np.hypot(300 - X, 98 - Y) / 150, 0, 1.15) ** 1.7 * (Y < 112)


def find_water():
    votes = np.zeros((H, W), int)
    for e in EMPTY:
        for y in range(HZ, H):
            tones = np.unique(e[max(HZ, y - 1):y + 2, :140].reshape(-1, 3), axis=0).astype(int)
            votes[y, 140:] += np.abs(e[y, 140:, None].astype(int) - tones[None]).sum(-1).min(-1) < 14
    w = votes >= 3
    w[HZ:, :140] = True
    w &= ~((X > 145) & (Y > 107) & (EMPTY[3].max(-1) > 125))     # snowy planks
    # snow and moonlit water share colours, so rule the land out by its outline
    w &= ~((Y >= 114) & (X > np.interp(Y, [114, 120, 126, 132, 137, 143], [240, 236, 226, 214, 206, 198])))
    w &= ~((Y <= 105) & (X > np.interp(Y, [91, 95, 100, 105], [214, 196, 174, 262])))
    return w


WATER = find_water()


def clock(t):
    """Season index, and how far (0..1) it has turned into the next."""
    s, r = divmod(t % YEAR, HOLD + TURN)
    return int(s), max(0., (r - HOLD) / TURN)


def gust(t, x):
    """Breeze strength: calm, with a strong gust sweeping leftwards at every change."""
    r = (t - (300 - x) / 300 * .9) % (HOLD + TURN)
    swell = ease(HOLD - .9, HOLD + .7, r) * (1 - ease(HOLD + 1.9, HOLD + TURN, r))
    small = ease(.9, 1.7, r) * (1 - ease(1.8, 3., r))
    return .30 + .85 * swell + .30 * small


# ------------------------------------------------------------ things in the air

def make_bits():
    q = np.random.default_rng(21)
    bits = []
    span = HOLD + TURN

    def fall(born, x, y, col, kind, big):
        land = q.uniform(98, 141)
        bits.append(dict(born=born % YEAR, x=x, y=y, col=col, kind=kind, big=big, land=land,
                         vx=q.uniform(10, 26), vy=q.uniform(15, 27), a=q.random(), f=q.uniform(.5, 1.1), sw=q.uniform(2, 5)))

    def pick(s, k):
        ys, xs = np.nonzero(LEAVES[s] & (FULL[s].max(-1) > 135))
        i = q.integers(0, len(ys), k)
        return zip(ys[i], xs[i])

    for s, k in ((0, 210), (1, 60), (2, 280)):   # torn off exactly where the tree changes
        for y, x in pick(s, k):
            c = FULL[s][y, x].astype(float)
            fall(s * span + HOLD + ORDER[y, x] * TURN * .86 - .9 * q.random() ** 2, x, y, np.clip(c * 1.12 + 12, 0, 255), 'leaf', q.random() < (.75 if s == 2 else .45))
    for s, k in ((0, 46), (2, 60)):              # a steady few while the season rests
        for y, x in pick(s, k):
            fall(s * span + q.uniform(-1, HOLD), x, y, np.clip(FULL[s][y, x] * 1.15 + 14, 0, 255), 'leaf', q.random() < .5)
    for _ in range(46):                          # summer: pollen in the light
        bits.append(dict(born=(span + q.uniform(-1.4, HOLD - .6)) % YEAR, x=q.uniform(20, 285), y=q.uniform(70, 135), kind='mote',
                         col=np.array([255, 240, 170.]), a=q.random(), f=q.uniform(.25, .5), life=q.uniform(2.6, 4.2)))
    for _ in range(430):                         # winter: snow at three depths
        d = q.choice([0, 0, 1, 1, 2])
        bits.append(dict(born=(3 * span + q.uniform(-2.2, HOLD + .6)) % YEAR, x=q.uniform(-10, 360), y=-3., kind='snow', d=d,
                         col=np.array([[150, 178, 205.], [198, 218, 234.], [240, 247, 252.]][d]), a=q.random(), f=q.uniform(.2, .5),
                         vx=(5, 9, 14)[d], vy=(15, 23, 34)[d] * q.uniform(.85, 1.15)))
    return bits


BITS = make_bits()


def draw_bits(im, t):
    for b in BITS:
        u = (t - b['born']) % YEAR
        if b['kind'] == 'mote':
            if u > b['life']:
                continue
            x = b['x'] - 5 * u + 5 * sin(tau * (b['f'] * u + b['a']))
            y = b['y'] - 5 * u
            k, w, h = max(0, sin(pi * u / b['life'])) * (.55 + .45 * sin(tau * (1.1 * u + b['a']))), 1, 1
        elif b['kind'] == 'snow':
            if u > 11:
                continue
            x, y = b['x'] - b['vx'] * u + (1 + b['d']) * sin(tau * (b['f'] * u + b['a'])), b['y'] + b['vy'] * u
            if y > (HZ + 12 * b['d'] + 26 * b['a']):
                continue
            k, w, h = .9, 1 + (b['d'] == 2), 1 + (b['d'] == 2)
        else:
            down = (b['land'] - b['y']) / b['vy']
            v = min(u, down)
            x = b['x'] - b['vx'] * (v + .13 * v * v) + b['sw'] * (sin(tau * (b['f'] * v + b['a'])) - sin(tau * b['a']))
            y = b['y'] + b['vy'] * v + 1.4 * sin(tau * (2 * b['f'] * v + b['a']))
            if u <= down:
                pose = int(u * 7 + b['a'] * 4) % 4       # tumbling
                w, h = (((2, 1), (2, 2), (1, 2), (2, 2)) if b['big'] else ((1, 1), (2, 1), (1, 1), (1, 2)))[pose]
                k = 1
            else:                                        # settled: floats off, or rests on the bank
                rest = u - down
                yy, xx = int(np.clip(b['land'], 0, H - 1)), int(np.clip(x, 0, W - 1))
                k, w, h = .85 * (1 - ease(1., 2.4, rest)), 2, 1
                y = b['land']
                if WATER[yy, xx]:
                    x -= 4 * rest
                if k < .05:
                    continue
        x, y = int(round(x)), int(round(y))
        if x >= 0 and y >= 0 and x < W and y < H:
            part = im[y:y + h, x:x + w]
            part[:] = part * (1 - k) + b['col'] * k


# ------------------------------------------------------------ one frame

def frame(i, seconds=None):
    t = i / FPS if seconds is None else seconds
    s, g = clock(t)
    n = (s + 1) % 4
    mix = round(float(ease(0, 1, g)) * 24) / 24
    bg = EMPTY[s] * (1 - mix) + EMPTY[n] * mix

    # low mist slides along the far shore
    p = t / YEAR
    fog = .5 + .28 * np.sin(tau * (X * 2 / W + 3 * p)) + .22 * np.sin(tau * (X * 5 / W + 5 * p) + Y * .3)
    fog = np.floor(np.clip(fog, 0, 1) * np.exp(-((Y - 86) / 5.) ** 2) * 4) / 4 * (Y < HZ) * .34
    tone = bg[84:90, 4:60].mean((0, 1)) * .55 + 255 * .45 * np.array([.95, .95, 1])
    bg += (tone - bg) * fog[..., None]

    # water: rows slide past each other, wider toward us; broken light on the crests
    near = (Y - HZ) / (H - HZ)
    wide = 1.1 + 2.6 * near.clip(0)
    run = np.sin(Y * 1.9 + tau * t / 2.4 + X * .012) + .6 * np.sin(Y * .83 - tau * t / 3.6 + X * .03)
    wx = np.clip(X - np.round(wide * run).astype(int), 0, W - 1)
    ok = WATER & WATER[Y, wx]
    im = np.where(ok[..., None], bg[Y, wx], bg)
    crest = ok & (np.sin(X * .16 + Y * 2.3 + tau * t / 2.4) + np.sin(X * .06 - Y * 1.1 - tau * t / 3.6) > 1.72)
    im[crest] = im[crest] * .8 + 255 * .2

    if s == 3 or n == 3:                                 # stars
        amt = (1 - mix) if s == 3 else mix
        for k in range(26):
            a, b = (k * 73 + 11) % 290, (k * 37 + 5) % 48
            v = amt * (.5 + .5 * sin(tau * (t * (3 + k % 5) / YEAR * 4 + k * .37)))
            if np.hypot(a - 108, b - 25) > 30:
                im[b, a] = im[b, a] * (1 - .7 * v) + np.array([225, 236, 255]) * .7 * v

    # the tree, changing tuft by tuft
    late = g > ORDER * .86 + .02
    a, b = (TREE[s] & ~late), (TREE[n] & late)
    trunk = BARE & TREE[s] & TREE[n]                     # wood stays and just changes light
    pic = np.zeros((H, W, 3))
    pic[a] = FULL[s][a]
    pic[b] = FULL[n][b]
    solid = a | b | trunk
    pic[trunk] = (FULL[s] * (1 - mix) + FULL[n] * mix)[trunk]
    leafy = (LEAVES[s] & ~late) | (LEAVES[n] & late)

    # wind: limbs lean and recover, tips most; then every tuft shivers on its own
    wind = gust(t, X)
    lean = REACH * wind * (2.5 + 2.2 * np.sin(tau * t / 3.6 - (300 - X) * .018) + .8 * np.sin(tau * t / 1.44 - Y * .06))
    dx = np.round(-lean).astype(int)
    dy = np.round(REACH * wind * 1.2 * np.sin(tau * t / 3.6 - (300 - X) * .02 + 1)).astype(int)
    shiver = np.sin(tau * t / .72 + TUFT) * wind
    sx = np.clip(X - dx, 0, W - 1)
    sy = np.clip(Y - dy, 0, H - 1)
    fx = np.clip(sx + (shiver > .5) - (shiver < -.62), 0, W - 1)
    fy = np.clip(sy + (np.cos(tau * t / .96 + TUFT * 2) * wind > .74), 0, H - 1)
    wood = solid & ~leafy
    m = wood[sy, sx]                                     # limbs first, leaves over them
    im[m] = pic[sy, sx][m]
    m = leafy[fy, fx]
    im[m] = pic[fy, fx][m]
    flash = m & (np.sin(tau * t / 1.2 + TUFT * 3) * wind > .62)
    im[flash] = np.minimum(im[flash] * 1.13 + 5, 255)    # leaves turning to the light

    draw_bits(im, t)
    return np.clip(im, 0, 255).astype(np.uint8)


def big(a, k):
    return Image.fromarray(a).resize((W * k, a.shape[0] * k), Image.Resampling.NEAREST)


def write(job):
    kind, frames = job
    path = HERE.parent / 'assets' / 'bio' / f'seasons.{kind}'
    opts = dict(save_all=True, duration=round(1000 / FPS), loop=0)
    if kind == 'webp':
        out = [big(a // 4 * 4 + 2, 3) for a in frames]
        out[0].save(path, append_images=out[1:], lossless=True, quality=30, method=1, **opts)
    else:
        # ffmpeg keeps unchanged pixels transparent between frames, so files stay smaller
        chain = (f'scale={W * 2}:{H * 2}:flags=neighbor,split[a][b];[a]palettegen=max_colors=255[p];'
                 '[b][p]paletteuse=dither=none:diff_mode=rectangle')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                        '-i', '-', '-vf', chain, '-loop', '0', str(path)], input=np.stack(frames).tobytes(), check=True)
    return f'{path.name} {path.stat().st_size // 1024} KB'


if __name__ == '__main__':
    if len(sys.argv) > 1:
        big(np.vstack([frame(0, float(a)) for a in sys.argv[1:]]), 2).save(HERE / 'seasons-preview.png')
    else:
        with ProcessPoolExecutor() as pool:
            frames = list(pool.map(frame, range(N), chunksize=12))
            for line in pool.map(write, [('webp', frames), ('gif', frames)]):
                print(line)
