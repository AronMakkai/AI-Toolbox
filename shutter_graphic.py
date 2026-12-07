"""The shutter, drawn: a rotary film shutter you can turn, and a small
ball that shows the blur it makes.

  Disk -- a film camera's rotary shutter seen face on. The cut-out is
  the opening: 180 degrees is half the disk. Drag around the disk (or
  scroll on it) to set the angle; it snaps to 15 degrees, and to 5
  with Shift. Past 360 (more than a frame) the disk is all open and
  says how many frames the shutter spans.

  Ball -- a bright sphere moving left to right at a steady pace. The
  faint rings mark where it is on the frames either side; what is
  drawn on the middle frame is what that frame would record with this
  shutter: Samples copies of the ball, averaged, spread over the
  opening (so too few samples shows as steps), weighted Even or Soft.
  With a Retime speed the ball travels Speed times as far each frame.

Everything is drawn with PIL into one Tk canvas, redrawn on change.
"""
import math
import tkinter as tk

DISK = 112          # the disk's square, px
BALL_W, BALL_H = 236, 112
TRAVEL = 64         # px the ball moves per (source) frame
RADIUS = 11
BG = "#0D0D0D"


def angle_at(x, y, cx, cy):
    """The angle a point on the disk stands for: degrees clockwise
    from the top, 0..360."""
    a = math.degrees(math.atan2(x - cx, cy - y))
    return a % 360.0


def snap(a, step=15, lo=15, hi=360):
    a = int(round(a / step) * step)
    return max(lo, min(hi, a if a else hi))


def draw_disk(angle, size=DISK):
    """The shutter disk as a PIL image (RGB)."""
    from PIL import Image, ImageDraw, ImageFont
    sc = 3                                   # drawn big, scaled down: smooth
    S = size * sc
    im = Image.new("RGB", (S, S), BG)
    d = ImageDraw.Draw(im)
    pad = 6 * sc
    box = (pad, pad, S - pad, S - pad)
    # the gate behind: what the open part lets through
    d.ellipse(box, fill="#3D3218")          # light through the gate
    a = max(0.0, float(angle))
    if a < 360:
        # PIL angles: 0 = 3 o'clock, clockwise. The opening starts at
        # 12 o'clock and runs clockwise for `a` degrees; the blade is
        # the rest.
        d.pieslice(box, start=-90 + a, end=270, fill="#5A5A5A",
                   outline="#7A7A7A", width=sc)
        for edge in (0.0, a):                # the blade's two edges
            r = (S - 2 * pad) / 2
            ex = S / 2 + r * math.sin(math.radians(edge))
            ey = S / 2 - r * math.cos(math.radians(edge))
            d.line((S / 2, S / 2, ex, ey), fill="#E6C229", width=2 * sc)
    d.ellipse(box, outline="#9A9A9A", width=2 * sc)
    hub = 9 * sc
    d.ellipse((S / 2 - hub, S / 2 - hub, S / 2 + hub, S / 2 + hub),
              fill="#202020", outline="#9A9A9A", width=sc)
    im = im.resize((size, size), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 13)
    except Exception:
        font = ImageFont.load_default()
    text = f"{int(round(a))}°"
    w = d.textlength(text, font=font)
    d.text(((size - w) / 2 + 1, size - 19), text, fill="#000000", font=font)
    d.text(((size - w) / 2, size - 20), text, fill="#FFFFFF", font=font)
    if a > 360:
        sub = f"{a / 360:g} frames"
        w2 = d.textlength(sub, font=font)
        d.text(((size - w2) / 2, 4), sub, fill="#E6C229", font=font)
    return im


def _sprite(r):
    """A shaded ball, RGB float and its coverage, 2r+1 square."""
    import numpy as np
    n = 2 * r + 1
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    d = np.sqrt(x * x + y * y)
    cov = np.clip(r + 0.5 - d, 0, 1)
    z = np.sqrt(np.clip(1 - (d / max(r, 1)) ** 2, 0, 1))
    lx, ly, lz = -0.45, -0.55, 0.7
    nx, ny = x / max(r, 1), y / max(r, 1)
    shade = np.clip(nx * lx + ny * ly + z * lz, 0, 1)
    spec = np.clip(shade, 0, 1) ** 24 * 1.5
    shade = 0.25 + 0.95 * shade
    rgb = np.stack([1.0 * shade + spec, 0.66 * shade + spec,
                    0.2 * shade + spec], -1)
    return rgb.reshape(n, n, 3), cov


def draw_ball(angle, samples=5, weight="box", speed=1.0,
              w=BALL_W, h=BALL_H):
    """The ball on the middle frame with this shutter, as a PIL image."""
    import numpy as np
    from PIL import Image, ImageDraw
    try:
        import motionblur_node as mb
        n = int(samples)
        span = float(speed) * float(angle) / 360.0
        if span > 1:                  # as Retime does: more for a long smear
            import retime_node as rt
            n = min(rt.MAX_SAMPLES, max(n, int(math.ceil(span * (n - 1))) + 1))
        plan = mb.sample_plan(angle, n, weight)
    except Exception:
        plan = [(0.0, 1.0)]
    img = np.zeros((h, w, 3), np.float32) + np.array([0.05, 0.05, 0.05])
    cy = h // 2 + 4
    step = TRAVEL * float(speed)
    step = min(step, (w - 40) / 2.0)          # (keep both rings in view)
    cx = w / 2.0
    rgb, cov = _sprite(RADIUS)
    acc = np.zeros((h, w, 3), np.float32)
    alpha = np.zeros((h, w), np.float32)
    for o, wt in plan:
        x = cx + o * step
        x0, y0 = int(round(x)) - RADIUS, cy - RADIUS
        xs, ys = max(0, x0), max(0, y0)
        xe, ye = min(w, x0 + 2 * RADIUS + 1), min(h, y0 + 2 * RADIUS + 1)
        if xe <= xs or ye <= ys:
            continue
        sl = (slice(ys - y0, ye - y0), slice(xs - x0, xe - x0))
        acc[ys:ye, xs:xe] += rgb[sl] * cov[sl][..., None] * wt
        alpha[ys:ye, xs:xe] += cov[sl] * wt
    img = img * (1 - alpha[..., None]) + acc
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for k in (-1, 1):                         # the frames either side
        x = cx + k * step
        d.ellipse((x - RADIUS, cy - RADIUS, x + RADIUS, cy + RADIUS),
                  outline="#3A3A3A", width=1)
    d.line((8, cy + RADIUS + 10, w - 8, cy + RADIUS + 10), fill="#2A2A2A")
    for k in (-1, 0, 1):
        x = cx + k * step
        d.line((x, cy + RADIUS + 6, x, cy + RADIUS + 14),
               fill="#E6C229" if k == 0 else "#555555")
    lo = cx + min(o for o, _w in plan) * step
    hi = cx + max(o for o, _w in plan) * step
    if hi - lo > 1:
        d.line((lo, cy - RADIUS - 9, hi, cy - RADIUS - 9), fill="#E6C229")
        for x in (lo, hi):
            d.line((x, cy - RADIUS - 12, x, cy - RADIUS - 6), fill="#E6C229")
    d.text((8, 6), "frame before", fill="#555555")
    d.text((w - 70, 6), "frame after", fill="#555555")
    if abs(float(speed) - 1.0) > 1e-6:
        # where the source frames fall: Speed of them per output frame
        src = step / float(speed)
        k = -int(step / src)
        while k * src <= step + 0.5:
            x = cx + k * src
            d.line((x, cy + RADIUS + 8, x, cy + RADIUS + 12), fill="#777777")
            k += 1
        d.text((8, h - 16), f"speed {float(speed):g}x  \u00b7  ticks: "
               "source frames", fill="#777777")
    return im


class ShutterGraphic:
    """The disk and the ball side by side in `parent`. `get()` returns
    (angle, samples, weight, speed); `on_set(angle)` is called when the
    disk is let go of (or scrolled)."""

    def __init__(self, parent, get, on_set, bg="#111111"):
        self.get, self.on_set = get, on_set
        self.frame = tk.Frame(parent, bg=bg)
        self.disk = tk.Canvas(self.frame, width=DISK, height=DISK, bg=BG,
                              highlightthickness=0, cursor="hand2")
        self.disk.pack(side="left")
        self.ball = tk.Canvas(self.frame, width=BALL_W, height=BALL_H,
                              bg=BG, highlightthickness=0)
        self.ball.pack(side="left", padx=(6, 0))
        self._drag = None
        for seq in ("<Button-1>", "<B1-Motion>"):
            self.disk.bind(seq, self._move)
        self.disk.bind("<ButtonRelease-1>", self._release)
        self.disk.bind("<MouseWheel>", self._wheel)
        self.disk.bind("<Button-4>", lambda e: self._step(15))
        self.disk.bind("<Button-5>", lambda e: self._step(-15))
        self.redraw()

    def pack(self, **kw):
        self.frame.pack(**kw)
        return self

    def _vals(self):
        a, n, wt, sp = self.get()
        if self._drag is not None:
            a = self._drag
        return float(a), int(n), wt, float(sp)

    def redraw(self):
        from PIL import ImageTk
        a, n, wt, sp = self._vals()
        self._p1 = ImageTk.PhotoImage(draw_disk(a))
        self._p2 = ImageTk.PhotoImage(draw_ball(a, n, wt, sp))
        for cv, ph in ((self.disk, self._p1), (self.ball, self._p2)):
            cv.delete("all")
            cv.create_image(0, 0, image=ph, anchor="nw")

    def _move(self, e):
        a = angle_at(e.x, e.y, DISK / 2, DISK / 2)
        self._drag = snap(a, 5 if (e.state & 0x1) else 15)
        self.redraw()

    def _release(self, _e):
        a, self._drag = self._drag, None
        if a is not None:
            self.on_set(a)

    def _step(self, by):
        a = float(self.get()[0])
        self.on_set(int(max(15, min(720, a + by))))

    def _wheel(self, e):
        self._step(15 if e.delta > 0 else -15)
