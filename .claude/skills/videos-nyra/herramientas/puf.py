# Nube de "¡puf!": 18 cuadros RGBA (0,6 s a 30 fps). Cuadros 0-7 la nube crece y tapa; 8-17 se disipa.
import random, math, sys
from PIL import Image, ImageDraw, ImageFilter
out = sys.argv[1]; W, H = 1080, 1920; cx, cy = 540, 800
random.seed(7)
blobs = [(random.uniform(-1, 1), random.uniform(-0.8, 0.8), random.uniform(0.35, 0.7), random.choice([255, 240, 225])) for _ in range(46)]
for f in range(18):
    p = f / 17
    grow = min(1, p / 0.42) ** 0.6
    spread = 1 + max(0, p - 0.42) * 1.6
    alpha = 1 if p < 0.45 else max(0, 1 - (p - 0.45) / 0.55)
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for bx, by, br, c in blobs:
        r = br * 420 * grow
        x, y = cx + bx * 430 * grow * spread, cy + by * 560 * grow * spread
        d.ellipse([x - r, y - r, x + r, y + r], fill=(c, c, min(255, c + 10), int(255 * alpha)))
    im = im.filter(ImageFilter.GaussianBlur(14))
    im.save(f"{out}/puf_{f:02d}.png")
