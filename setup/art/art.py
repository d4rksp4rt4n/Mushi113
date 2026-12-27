# Original art for the Mushi113 setup: banner, logo and icon, all drawn here.
import math, random, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageChops
rnd = random.Random(113); nr = np.random.default_rng(113)
F = 'C:/Windows/Fonts/'

def noise(w, h, octaves, seed, stretch=1):
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32); amp = 1.; tot = 0
    for o in octaves:
        g = Image.fromarray((r.random((max(2, h // o), max(2, int(w / o / stretch)))) * 255).astype('uint8')).resize((w, h), Image.BICUBIC)
        out += amp * np.asarray(g, np.float32) / 255; tot += amp; amp *= .62
    return out / tot

def bez(p, n=24):
    p = np.array(p, float); t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 2 * p[0] + 2 * t * (1 - t) * p[1] + t ** 2 * p[2]).tolist()

def leg(d, pts, w, c):
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]; ww = max(1, int(w * (1 - i / len(pts))))
        d.line([tuple(a), tuple(b)], fill=c, width=ww); d.ellipse([b[0] - ww / 2, b[1] - ww / 2, b[0] + ww / 2, b[1] + ww / 2], fill=c)

def shade(im, light=(-.5, -.8)):
    # rounded look from the outline: height by blurred alpha, lit from the top left
    a = np.asarray(im.split()[3], np.float32) / 255; r = max(2, im.width // 28)
    hgt = np.asarray(im.split()[3].filter(ImageFilter.GaussianBlur(r)), np.float32) / 255
    gy, gx = np.gradient(hgt); l = np.clip(1 + (gx * -light[0] + gy * -light[1]) * -r * 1.5, .25, 1.8)
    rgb = np.asarray(im.convert('RGB'), np.float32) * l[..., None]
    return Image.fromarray(np.dstack([np.clip(rgb, 0, 255), a * 255]).astype('uint8'), 'RGBA')

def roach(s, c=None):
    S = 4; n = int(s * S * 1.9); im = Image.new('RGBA', (n, n)); d = ImageDraw.Draw(im); u = s * S / 100; cx = n / 2
    c = c or rnd.choice([(116, 54, 20), (92, 40, 16), (134, 72, 28), (70, 34, 18)]); dk = tuple(int(x * .42) for x in c); P = lambda x, y: (cx + x * u, cx + y * u)
    for sx in (-1, 1):
        for y0, y1, y2, ln in ((-18, -34, -52, 34), (-4, 2, 14, 40), (8, 28, 60, 42)):
            j = rnd.uniform(-4, 4); leg(d, [P(sx * 8, y0), P(sx * (22 + j), y1), P(sx * ln, y2 + j)], 4.4 * u, dk + (255,))
        d.line([tuple(q) for q in bez([P(sx * 4, -44), P(sx * (22 + rnd.uniform(-6, 6)), -78), P(sx * (30 + rnd.uniform(-10, 10)), -92)])], fill=dk + (255,), width=max(1, int(1.3 * u)))
    d.ellipse([*P(-9, -50), *P(9, -33)], fill=dk + (255,)); body = Image.new('RGBA', im.size); b = ImageDraw.Draw(body)
    b.ellipse([*P(-18, -44), *P(18, -14)], fill=tuple(int(x * .8) for x in c) + (255,)); b.ellipse([*P(-19, -26), *P(19, 52)], fill=c + (255,))
    body = shade(body); b = ImageDraw.Draw(body)
    b.line([P(0, -18), P(0, 50)], fill=dk + (255,), width=max(1, int(1.4 * u)))
    for k in range(5):
        for sx in (-1, 1): b.line([tuple(q) for q in bez([P(sx * 1, -14 + k * 8), P(sx * (8 + k), 4 + k * 8), P(sx * (13 - k), 26 + k * 5)])], fill=dk + (110,), width=max(1, int(.7 * u)))
    b.ellipse([*P(-12, -38), *P(12, -20)], outline=dk + (140,), width=max(1, int(1.6 * u))); im.alpha_composite(body)
    return im.resize((n // S, n // S), Image.LANCZOS)

def spider(s):
    S = 4; n = int(s * S * 2.2); im = Image.new('RGBA', (n, n)); d = ImageDraw.Draw(im); u = s * S / 100; cx = n / 2; P = lambda x, y: (cx + x * u, cx + y * u); dk = (24, 20, 22)
    for sx in (-1, 1):
        for a, b, e in (((26, -44), (44, -66), (52, -98)), ((38, -22), (62, -34), (88, -52)), ((38, 4), (64, 10), (92, 30)), ((26, 22), (42, 48), (50, 88))):
            leg(d, [P(sx * 6, -10), P(sx * a[0], a[1]), P(sx * b[0], b[1]), P(sx * e[0], e[1])], 4.6 * u, dk + (255,))
    b = Image.new('RGBA', im.size); q = ImageDraw.Draw(b); q.ellipse([*P(-13, -28), *P(13, 0)], fill=(58, 48, 48, 255)); q.ellipse([*P(-22, -6), *P(22, 46)], fill=(74, 62, 58, 255)); b = shade(b); q = ImageDraw.Draw(b)
    for k in range(4): q.polygon([P(0, 4 + k * 9), P(-9 + k, 10 + k * 9), P(0, 8 + k * 9), P(9 - k, 10 + k * 9)], fill=(170, 24, 30, 230))
    for x, y in ((-5, -23), (5, -23), (-2, -26), (2, -26)): q.ellipse([*P(x - 1.6, y - 1.6), *P(x + 1.6, y + 1.6)], fill=(230, 40, 40, 255))
    im.alpha_composite(b); return im.resize((n // S, n // S), Image.LANCZOS)

def wasp(s):
    S = 4; n = int(s * S * 2); im = Image.new('RGBA', (n, n)); d = ImageDraw.Draw(im); u = s * S / 100; cx = n / 2; P = lambda x, y: (cx + x * u, cx + y * u); dk = (30, 18, 10)
    for sx in (-1, 1):
        for a, b in (((18, -28), (32, -46)), ((22, -6), (38, 10)), ((16, 6), (30, 40))): leg(d, [P(sx * 5, -14), P(sx * a[0], a[1]), P(sx * b[0], b[1])], 3 * u, dk + (255,))
        d.line([tuple(q) for q in bez([P(sx * 3, -42), P(sx * 12, -60), P(sx * 20, -58)])], fill=dk + (255,), width=max(1, int(1.6 * u)))
    b = Image.new('RGBA', im.size); q = ImageDraw.Draw(b); q.ellipse([*P(-9, -44), *P(9, -29)], fill=(196, 120, 24, 255)); q.ellipse([*P(-11, -30), *P(11, -4)], fill=(60, 34, 18, 255))
    q.polygon([P(-2, -5), P(2, -5), P(11, 14), P(8, 38), P(0, 54), P(-8, 38), P(-11, 14)], fill=(214, 138, 26, 255)); b = shade(b); q = ImageDraw.Draw(b)
    for k in range(4): q.line([P(-10 + k * 1.5, 14 + k * 8), P(0, 17 + k * 8), P(10 - k * 1.5, 14 + k * 8)], fill=dk + (235,), width=int(3.4 * u))
    im.alpha_composite(b); w = Image.new('RGBA', im.size); q = ImageDraw.Draw(w)
    for sx in (-1, 1):
        for tip, wd in (((52, 24), 12), ((36, 40), 9)):
            q.polygon([tuple(v) for v in bez([P(sx * 6, -20), P(sx * tip[0] * .7 + sx * wd, tip[1] * .2 - wd), P(sx * tip[0], tip[1])]) + bez([P(sx * tip[0], tip[1]), P(sx * tip[0] * .5, tip[1] * .9), P(sx * 6, -14)])], fill=(214, 190, 150, 96), outline=(80, 56, 36, 200))
    im.alpha_composite(w); return im.resize((n // S, n // S), Image.LANCZOS)

def put(im, bug, x, y, ang, sh=6, dim=1.):
    b = bug.rotate(ang, Image.BICUBIC, expand=True)
    if dim < 1: b = Image.merge('RGBA', [c.point(lambda v: int(v * dim)) for c in b.split()[:3]] + [b.split()[3]])
    s = Image.new('RGBA', b.size, (0, 0, 0, 0)); s.putalpha(b.split()[3].point(lambda v: int(v * .75))); s = s.filter(ImageFilter.GaussianBlur(sh * .7))
    x, y = int(x - b.width / 2), int(y - b.height / 2)
    for q, dx in ((s, sh), (b, 0)):
        t = Image.new('RGBA', im.size); t.paste(q, (x + dx, y + dx)); im.alpha_composite(t)

def stripes(w, h):
    y, x = np.mgrid[0:h, 0:w]; v = .62 + .38 * np.sin(y / h * 7 + 1.2) ** 2; l = np.where(((x + y) // 3) % 2 == 0, 1., .55) * v
    return np.dstack([168 * l, 22 * l, 24 * l])

def rough(mask, amt, seed):
    w, h = mask.size; a = np.asarray(mask, np.float32); n1 = noise(w, h, (22, 9, 4), seed) - .5; n2 = noise(w, h, (22, 9, 4), seed + 1) - .5
    y, x = np.mgrid[0:h, 0:w]; o = a[np.clip(y + n1 * amt, 0, h - 1).astype(int), np.clip(x + n2 * amt, 0, w - 1).astype(int)]
    return Image.fromarray(o.astype('uint8')).filter(ImageFilter.GaussianBlur(.8))

def lettering(w, h, items, glow=True):
    im = Image.new('RGBA', (w, h))
    for txt, font, size, x, y, idx in items:
        f = ImageFont.truetype(F + font, size, index=idx); m = Image.new('L', (w, h)); ImageDraw.Draw(m).text((x, y), txt, 255, f); m = rough(m, size * .045, len(txt) + size)
        o = m.filter(ImageFilter.MaxFilter(2 * max(2, size // 38) + 1)); k = o.filter(ImageFilter.MaxFilter(2 * max(2, size // 34) + 1)).filter(ImageFilter.GaussianBlur(size / 40))
        im.paste((0, 0, 0, 255), (0, 0), k); im.paste((236, 226, 220, 255), (0, 0), o)
        g = np.linspace(1.1, .62, h)[:, None] * (.72 + .5 * noise(w, h, (30, 10, 5), size))
        im.paste(Image.fromarray(np.dstack([np.clip(200 * g, 0, 255), 18 * g, 24 * g]).astype('uint8')), (0, 0), m)
    return im

def banner(w=2000, h=600):
    rock = noise(w, h, (190, 80, 34, 14, 6, 3), 5); gy, gx = np.gradient(rock); l = np.clip(.40 + (gx + gy) * 7 + (rock - .5) * 1.1, .03, 1)
    moss = np.clip((noise(w, h, (260, 110, 40), 9) - .5) * 5, 0, 1); plum = np.clip((noise(w, h, (300, 120), 21) - .5) * 5, 0, 1)
    base = np.dstack([150 - 70 * moss + 14 * plum, 128 + 4 * moss - 34 * plum, 112 - 62 * moss + 14 * plum]) * l[..., None]
    x = np.linspace(0, 1, w)[None, :]; y = np.linspace(0, 1, h)[:, None]; vig = np.clip(1.25 - 1.5 * ((x - .5) ** 2 + (y - .42) ** 2 * 1.2), .1, 1)
    im = base * vig[..., None] * .80; sp = np.clip(noise(w, h, (70, 24, 9), 33) - .60, 0, 1) * 6; sp = np.clip(sp, 0, 1)[..., None] * .55
    im = im * (1 - sp) + np.array([118, 8, 12]) * sp; s = stripes(w, h); e = 150
    side = np.clip(np.maximum((e - np.arange(w)) , np.arange(w) - (w - e)) / 6., 0, 1)[None, :, None]; im = im * (1 - side) + s * side
    for a in (e, w - e): im *= (1 - .85 * np.exp(-((np.arange(w) - a) / 16.) ** 2))[None, :, None]
    im = Image.fromarray(np.clip(im, 0, 255).astype('uint8')).convert('RGBA')
    kinds = (roach, roach, roach, wasp, spider)
    for i in range(150):  # thick at the bottom and the left, thin behind the logo
        t = rnd.random(); x = rnd.uniform(-20, w + 20); y = h * (1 - abs(rnd.gauss(0, .26)))
        if i % 3 == 0: x, y = abs(rnd.gauss(0, .16)) * w + 40, rnd.uniform(-10, h)
        if i % 9 == 0: x, y = w - abs(rnd.gauss(0, .10)) * w, rnd.uniform(60, h)
        if x > w * .44 and x < w * .93 and 90 < y < 420: continue
        k = rnd.choice(kinds); put(im, k(rnd.uniform(56, 128) * (1.25 if y > h * .7 else 1)), x, y, rnd.uniform(0, 360), 7, rnd.uniform(.55, 1))
    put(im, spider(250), 420, 270, 24, 14); put(im, roach(230), 200, 420, -52, 13); put(im, wasp(210), 660, 420, 62, 13); put(im, roach(170), 690, 160, 128, 10)
    return im.convert('RGB')

def logo():
    w, h = 1200, 470; im = lettering(w, h, [('虫地獄', 'YuGothB.ttc', 150, 330, 14, 0), ('MUSHI', 'timesbd.ttf', 215, 24, 190, 0), ('113', 'timesbd.ttf', 215, 800, 190, 0)])
    return im.crop(im.getbbox())

def icon():
    n = 512; a = np.zeros((n, n, 3)); a[:] = stripes(n, n) * .9; y, x = np.mgrid[0:n, 0:n]; r = np.hypot(x - n / 2, y - n / 2) / n; a *= np.clip(1.25 - r * 1.5, .15, 1)[..., None]
    im = Image.fromarray(a.astype('uint8')).convert('RGBA'); put(im, roach(300, (150, 84, 34)), n / 2, n / 2 + 8, -28, 16)
    m = Image.new('L', (n * 2, n * 2)); ImageDraw.Draw(m).rounded_rectangle([8, 8, n * 2 - 8, n * 2 - 8], 180, 255); im.putalpha(m.resize((n, n), Image.LANCZOS)); return im

out = sys.argv[1]; b = banner(); b.save(out + '/banner.jpg', quality=88); l = logo(); l.save(out + '/logo.png', optimize=True); i = icon(); i.save(out + '/icon.png'); i.save(out + '/icon.ico', sizes=[(k, k) for k in (16, 24, 32, 48, 64, 128, 256)])
p = b.convert('RGBA'); s = l.resize((l.width * 9 // 10, l.height * 9 // 10)); p.alpha_composite(s, (900, 60)); p.alpha_composite(i.resize((128, 128)), (1690, 30)); p.convert('RGB').resize((1400, 420)).save(out + '/preview.jpg')
