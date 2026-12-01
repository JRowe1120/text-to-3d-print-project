"""Creates the four placeholder images used by --mode sample (data/sample_images/).
They are simple shapes, NOT Stable Diffusion output. Run once; the PNGs are committed.
sample_3.png is deliberately cut off at the edge so Agent 2 has something to reject."""
from pathlib import Path

from PIL import Image, ImageDraw

out = Path(__file__).parent / "data" / "sample_images"
out.mkdir(parents=True, exist_ok=True)


def canvas():
    return Image.new("RGB", (768, 768), (255, 255, 255))


# 0: round object, centered
im = canvas(); d = ImageDraw.Draw(im)
d.ellipse((234, 234, 534, 534), fill=(180, 90, 60)); im.save(out / "sample_0.png")
# 1: boxy object, centered
im = canvas(); d = ImageDraw.Draw(im)
d.rectangle((250, 280, 520, 500), fill=(60, 120, 90)); d.rectangle((300, 220, 470, 280), fill=(90, 160, 120))
im.save(out / "sample_1.png")
# 2: tall object, centered
im = canvas(); d = ImageDraw.Draw(im)
d.rounded_rectangle((300, 180, 470, 580), radius=40, fill=(70, 90, 170)); im.save(out / "sample_2.png")
# 3: object cut off at the right edge (should be rejected)
im = canvas(); d = ImageDraw.Draw(im)
d.ellipse((520, 250, 900, 600), fill=(150, 60, 150)); im.save(out / "sample_3.png")
print("wrote", sorted(p.name for p in out.glob("*.png")))
