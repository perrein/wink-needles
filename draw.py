"""Draws dials with a needle, and disturbs photos of real ones, to train a model that tells where it points.

The answer is the angle of the tip from the top, clockwise, in turns, whatever is printed on the dial.
"""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

BIG = 128  # What is drawn, before it is reduced.
SIZE = 32  # What the model takes.

# How often each shape is drawn. Many needles carry a plate or a weight on the other side of their tip,
# which is larger and brighter than the tip itself.
SHAPES = {
    "drop": 0.10,
    "taper": 0.09,
    "bar": 0.07,
    "triangle": 0.06,
    "moon": 0.05,
    "arrow": 0.04,
    "tail": 0.06,
    "plate": 0.18,
    "head": 0.11,
    "box": 0.09,
    "crescent": 0.06,
    "stub": 0.05,
    "fan": 0.04,
}


def any_colour(rng, low=0, high=255):
    return tuple(int(v) for v in rng.integers(low, high + 1, 3))


def near(rng, base, spread):
    return tuple(int(np.clip(v + rng.normal(0, spread), 0, 255)) for v in base)


def polar(cx, cy, radius, turn):
    angle = 2 * math.pi * turn
    return cx + radius * math.sin(angle), cy - radius * math.cos(angle)


def needle_colour(rng):
    kind = rng.random()
    if kind < 0.6:  # Red to orange.
        return int(rng.integers(130, 256)), int(rng.integers(0, 110)), int(rng.integers(0, 90))
    if kind < 0.85:
        return near(rng, (int(rng.integers(0, 70)),) * 3, 8)
    if kind < 0.93:  # Blue.
        return int(rng.integers(0, 80)), int(rng.integers(20, 120)), int(rng.integers(110, 230))
    return any_colour(rng)


class Needle:
    """Draws one needle. Lengths are parts of its radius, `r`."""

    def __init__(self, draw, rng, center, r, turn, colour, base):
        self.draw, self.rng, self.r, self.turn, self.colour = draw, rng, r, turn, colour
        self.cx, self.cy = center
        self.degrees = turn * 360 - 90
        self.tip = rng.uniform(0.62, 1.0)
        # Plates are grey, or as light as the dial, or coloured.
        light, kind = (rng.uniform(150, 255),) * 3, rng.random()
        self.shiny = near(rng, light, 18) if kind < 0.5 else near(rng, base, 14) if kind < 0.8 else any_colour(rng, 60)

    def at(self, length, side=0.0):
        """A point along the needle, and beside it."""
        x, y = polar(self.cx, self.cy, length * self.r, self.turn)
        angle = 2 * math.pi * self.turn
        return x + side * self.r * math.cos(angle), y + side * self.r * math.sin(angle)

    def polygon(self, *points, fill=None):
        self.draw.polygon([self.at(*point) for point in points], fill=fill or self.colour)

    def disc(self, radius, center=None, fill=None):
        (x, y), q = center or (self.cx, self.cy), radius * self.r
        self.draw.ellipse([x - q, y - q, x + q, y + q], fill=fill or self.colour)

    def sector(self, radius, half, behind=True, center=None, fill=None):
        """Part of a disc, `half` degrees on both sides of the needle or of its other end."""
        (x, y), q = center or (self.cx, self.cy), radius * self.r
        middle = self.degrees + (180 if behind else 0)
        self.draw.pieslice([x - q, y - q, x + q, y + q], middle - half, middle + half, fill=fill or self.colour)

    def run(self):
        rng = self.rng
        shape = rng.choice(list(SHAPES), p=list(SHAPES.values()))
        hub = getattr(self, shape)()
        if hub > 0.02:
            self.disc(hub)
        if rng.random() < 0.45:
            self.disc(rng.uniform(0.04, 0.6) * max(hub, 0.1), fill=any_colour(rng))

    # Each of these returns the size of the hub.

    def drop(self):
        """A disc that ends in a tip."""
        hub = self.rng.uniform(0.25, 0.48)
        w = self.rng.uniform(0.75, 1) * hub
        self.polygon((0.15 * hub, -w), (self.tip, -self.rng.uniform(0, 0.04)), (self.tip, 0.02), (0.15 * hub, w))
        return hub

    def taper(self):
        w = self.rng.uniform(0.06, 0.16)
        self.polygon((-self.rng.uniform(0, 0.25), -w), (self.tip, 0), (-self.rng.uniform(0, 0.25), w))
        return self.rng.uniform(0.12, 0.3)

    def bar(self):
        w = self.rng.uniform(0.03, 0.09)
        self.polygon((0, -w), (self.tip, -w), (self.tip, w), (0, w))
        return self.rng.uniform(0.12, 0.3)

    def triangle(self):
        w, back = self.rng.uniform(0.18, 0.4), self.rng.uniform(0.1, 0.35)
        self.polygon((-back, -w), (self.tip, -self.rng.uniform(0, 0.05)), (self.tip, 0.03), (-back, w))
        return self.rng.uniform(0, 0.15)

    def moon(self):
        """Half a disc behind the tip."""
        w, big, half = self.rng.uniform(0.12, 0.26), self.rng.uniform(0.5, 0.9), self.rng.uniform(70, 110)
        self.sector(big, half)
        self.polygon((0, -w), (max(self.tip, 0.8), 0), (0, w))
        if self.rng.random() < 0.35:
            self.sector(big * 0.7, half, fill=any_colour(self.rng, 150))
        return self.rng.uniform(0.1, 0.25)

    def arrow(self):
        w, h, neck = self.rng.uniform(0.02, 0.05), self.rng.uniform(0.1, 0.2), self.tip * 0.6
        self.polygon((0, -w), (neck, -w), (neck, -h), (self.tip, 0), (neck, h), (neck, w), (0, w))
        return self.rng.uniform(0.12, 0.3)

    def tail(self):
        """A short, thick tail balances it."""
        w, back = self.rng.uniform(0.04, 0.1), self.rng.uniform(0.2, 0.45)
        self.polygon((0, -w), (max(self.tip, back + 0.3), 0), (0, w))
        self.polygon((0, -w * 1.2), (-back, -w * 1.6), (-back, w * 1.6), (0, w * 1.2))
        return self.rng.uniform(0.12, 0.3)

    def plate(self):
        """A reflecting plate for a pulse reader, between two edges of the needle."""
        rng = self.rng
        big, half = rng.uniform(0.6, 1.25), rng.uniform(50, 105)
        edge, w = rng.uniform(0, 0.14), rng.uniform(0.1, 0.3)
        self.sector(big, half, fill=self.colour if rng.random() < 0.8 else any_colour(rng))
        self.polygon((-0.02, -w), (self.tip, -rng.uniform(0, 0.04)), (self.tip, 0.02), (-0.02, w))
        # The needle is often a star: its other arms hold the plate.
        arm, end = w * rng.uniform(0.6, 1) if rng.random() < 0.4 else rng.uniform(0, 0.14), rng.uniform(0, 0.05)
        for side in (-1, 1):
            turn = self.turn + 0.5 + side * half / 360
            x, y = polar(self.cx, self.cy, big * self.r, turn)
            points = [
                polar(self.cx, self.cy, max(arm, end) * self.r, turn - 0.25),
                polar(x, y, end * self.r, turn - 0.25),
                polar(x, y, end * self.r, turn + 0.25),
                polar(self.cx, self.cy, max(arm, end) * self.r, turn + 0.25),
            ]
            self.draw.polygon(points, fill=self.colour)
        out = rng.uniform(0, 0.1)
        inner, size = self.at(-out - edge), big - out - edge
        self.sector(size, half - 2, center=inner, fill=self.shiny)
        if rng.random() < 0.5:  # A rivet.
            place = polar(*inner, size * self.r * rng.uniform(0.4, 0.8), self.turn + 0.5 + rng.uniform(-0.1, 0.1))
            self.disc(rng.uniform(0.03, 0.06), place)
        if rng.random() < 0.3:
            self.disc(rng.uniform(0.1, 0.28), fill=self.shiny)
            self.disc(rng.uniform(0.03, 0.09))
            return 0
        return rng.uniform(0, 0.2)

    def head(self):
        """A disc larger than the tip."""
        rng = self.rng
        big, center, w = rng.uniform(0.3, 0.7), self.at(-rng.uniform(0.35, 1.0)), rng.uniform(0.1, 0.35)
        self.tip *= rng.uniform(0.75, 1)
        self.disc(big, center)
        self.polygon((-0.5, -w * 1.4), (0.1, -w), (self.tip, 0), (0.1, w), (-0.5, w * 1.4))
        if rng.random() < 0.5:
            (x, y), q = center, big * self.r * rng.uniform(0.9, 1.3)
            box, shade = [x - q, y - q, x + q, y + q], near(rng, self.colour, 40)
            self.draw.arc(box, self.degrees - 80, self.degrees + 80, fill=shade, width=int(rng.integers(1, 5)))
        return rng.uniform(0.12, 0.3)

    def box(self):
        """A frame with a coloured piece in it."""
        rng = self.rng
        a, b, w = rng.uniform(0, 0.2), rng.uniform(0.6, 1.05), rng.uniform(0.3, 0.55)
        m = rng.uniform(0.06, 0.16)
        self.polygon((-a, -w), (-b, -w), (-b, w), (-a, w))
        self.polygon((-a - 0.02, -w * rng.uniform(0.6, 1)), (self.tip, 0), (-a - 0.02, w * rng.uniform(0.6, 1)))
        self.polygon((-a - m, m - w), (m - b, m - w), (m - b, w - m), (-a - m, w - m), fill=self.shiny)
        return rng.uniform(0, 0.2)

    def crescent(self):
        rng = self.rng
        big, half, w = rng.uniform(0.5, 0.85), rng.uniform(85, 135), rng.uniform(0.12, 0.3)
        self.sector(big, half)
        self.sector(big * rng.uniform(0.65, 0.85), half + 10, center=self.at(rng.uniform(0, 0.12)), fill=self.shiny)
        self.polygon((0, -w), (rng.uniform(0.4, 0.75), 0), (0, w))
        return rng.uniform(0.15, 0.3)

    def stub(self):
        rng = self.rng
        a, b = rng.uniform(0.15, 0.45), rng.uniform(0.4, 0.7)
        w, end = rng.uniform(0.25, 0.42), rng.uniform(0.05, 0.22)
        self.polygon((-a, -w), (b, -end), (b, end), (-a, w))
        return 0

    def fan(self):
        """Half a disc towards the tip, and a plate on the other half."""
        rng = self.rng
        big, half, dark = rng.uniform(0.55, 0.85), rng.uniform(60, 95), any_colour(rng, 0, 70)
        self.sector(big, half, behind=False)
        self.sector(big, 180 - half, fill=self.shiny)
        for _ in range(int(rng.integers(0, 4))):
            turn = self.turn + rng.uniform(-half, half) * 0.8 / 360
            points = [(big * 0.45, turn), (big, turn - 0.03), (big, turn + 0.03)]
            self.draw.polygon([polar(self.cx, self.cy, r * self.r, t) for r, t in points], fill=dark)
        return rng.uniform(0, 0.2)


FONTS = {}


def font(name, size):
    if (name, size) not in FONTS:
        made = ImageFont.truetype(name, size) if name else ImageFont.load_default(size=size)
        FONTS[name, size] = made
    return FONTS[name, size]


def draw_dial(rng, fonts):
    """A dial from nothing. Returns the picture and where the needle points."""
    light = rng.random() < 0.82
    base = near(rng, (225, 225, 220) if light else (35, 35, 38), 22 if light else 16)
    ink = near(rng, (30, 30, 35) if light else (225, 225, 225), 20)
    if light and rng.random() < 0.3:
        ink = int(rng.integers(140, 220)), int(rng.integers(20, 90)), int(rng.integers(20, 90))
    around = near(rng, base, 14) if rng.random() < 0.7 else any_colour(rng)
    image = Image.new("RGB", (BIG, BIG), around)
    draw = ImageDraw.Draw(image)
    center, r = BIG / 2, BIG / 2 * rng.uniform(0.8, 1.0)
    if rng.random() < 0.75:
        box = [center - r, center - r, center + r, center + r]
        outline = ink if rng.random() < 0.6 else None
        draw.ellipse(box, fill=base, outline=outline, width=int(rng.integers(1, 6)))

    if rng.random() < 0.9:
        parts = int(rng.choice([1, 1, 2, 5]))
        length, width, first = rng.uniform(0.08, 0.2), int(rng.integers(1, 5)), rng.uniform(0, 0.02)
        for i in range(10 * parts):
            whole = i % parts == 0
            turn, inner = i / 10 / parts + first, 0.98 - length * (1 if whole else 0.55)
            ends = [polar(center, center, r * 0.98, turn), polar(center, center, r * inner, turn)]
            draw.line(ends, fill=ink, width=width if whole else max(1, width - 1))
    if rng.random() < 0.75:
        name = fonts[rng.integers(len(fonts))]
        face = font(name, int(r * rng.uniform(0.26, 0.42)))
        way, far = 1 if rng.random() < 0.75 else -1, rng.uniform(0.58, 0.76)
        for i in range(10):
            draw.text(polar(center, center, r * far, way * i / 10), str(i), fill=ink, font=face, anchor="mm")

    # One that can be told from the dial.
    colours = (needle_colour(rng) for _ in range(20))
    distance = lambda colour: sum(abs(a - b) for a, b in zip(colour, base))
    colour = next((colour for colour in colours if distance(colour) > 130), ink)
    turn, r = rng.random(), r * rng.uniform(0.62, 1.0)
    x, y = center + rng.normal(0, 0.02, 2) * BIG
    if rng.random() < 0.4:
        # Its shadow has the same shape: the same draws are made twice.
        (dx, dy), dark, soft = rng.uniform(-6, 6, 2), rng.uniform(0.45, 0.8), rng.uniform(1, 4)
        state = rng.bit_generator.state
        shadow = Image.new("RGBA", (BIG, BIG))
        Needle(ImageDraw.Draw(shadow), rng, (x + dx, y + dy), r, turn, colour, base).run()
        rng.bit_generator.state = state
        mask = shadow.getchannel("A").filter(ImageFilter.GaussianBlur(soft))
        image = Image.composite(ImageEnhance.Brightness(image).enhance(dark), image, mask)
    Needle(ImageDraw.Draw(image), rng, (x, y), r, turn, colour, base).run()
    return image, turn


def disturb(rng, image, turn, any_angle):
    """Turned, moved, lit and blurred as a photo may be. The answer follows."""
    if any_angle and rng.random() < 0.5:
        image, turn = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), -turn
    degrees = rng.uniform(0, 360) if any_angle and rng.random() < 0.75 else rng.normal(0, 3)
    width, height = image.size
    double = 2 * SIZE
    zoom_x = rng.uniform(0.88, 1.18) * double / width
    zoom_y = zoom_x * rng.uniform(0.95, 1.05) * width / height
    # From the result back to the photo.
    cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    x, y = SIZE + rng.normal(0, 0.035, 2) * double
    back = (cos / zoom_x, sin / zoom_x, width / 2 - (cos * x + sin * y) / zoom_x)
    back += (-sin / zoom_y, cos / zoom_y, height / 2 - (cos * y - sin * x) / zoom_y)
    mean = tuple(int(v) for v in np.asarray(image.resize((1, 1), Image.BOX))[0, 0])
    size, affine = (double, double), Image.Transform.AFFINE
    image = image.convert("RGB").transform(size, affine, back, Image.Resampling.BILINEAR, fillcolor=mean)
    turn += degrees / 360

    pixels = np.asarray(image, np.float32) / 255
    if rng.random() < 0.5:  # Light from one side, or a reflection.
        gx, gy = np.meshgrid(np.linspace(-1, 1, double), np.linspace(-1, 1, double))
        a, b = rng.normal(0, 0.25, 2)
        pixels = pixels * (1 + a * gx + b * gy)[..., None]
        if rng.random() < 0.4:
            (px, py), spread = rng.uniform(-1, 1, 2), rng.uniform(0.05, 0.35)
            spot = np.exp(-((gx - px) ** 2 + (gy - py) ** 2) / spread**2)
            pixels = pixels + rng.uniform(0.2, 0.9) * spot[..., None]
    pixels = np.clip(pixels, 0, 1) ** math.exp(rng.normal(0, 0.3))
    if rng.random() < 0.5:  # Warm or cold light.
        warm = rng.normal(0, 0.25)
        pixels = pixels * np.array([1 + max(warm, 0) * 0.4, 1 - abs(warm) * 0.15, 1 - warm], np.float32)
    pixels = pixels * rng.normal(1, 0.06, 3).astype(np.float32)
    mean = pixels.mean()
    pixels = (pixels - mean) * rng.uniform(0.5, 1.35) + mean + rng.normal(0, 0.1)
    if rng.random() < 0.1:  # Too much light, often with a tint.
        pixels = pixels * rng.uniform(1.2, 1.8) * rng.uniform(0.8, 1.15, 3).astype(np.float32)
    if rng.random() < 0.12:  # A camera without colours.
        pixels = np.repeat(pixels.mean(-1, keepdims=True), 3, -1)
    image = Image.fromarray((np.clip(pixels, 0, 1) * 255).astype(np.uint8))
    if rng.random() < 0.5:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 2.2)))
    pixels = np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR), np.float32)
    pixels = pixels + rng.normal(0, rng.uniform(0, 9), pixels.shape)
    return np.clip(pixels, 0, 255).astype(np.uint8), turn % 1
