"""Where a sticker layer goes on a photo or video frame.

Pure arithmetic, shared by the CPU and the GPU code paths, so both place the
layer on exactly the same pixels.

Two rules, both measured against copies that the Snapchat app saved itself
(with the stickers burned in):

* ``stretch``: when the layer and the picture have about the same shape, the
  app stretches the layer to the picture's exact size. This also holds when the
  shapes differ by a few percent (seen up to 12 %).
* ``bars``: when the shapes differ a lot (seen: 20 % to 68 %), the app shows the
  picture unscaled in the middle of a screen-shaped canvas with black bars and
  stretches the layer over that canvas.
"""
from dataclasses import dataclass

#: Largest shape difference (as a fraction) that is still handled by stretching.
STRETCH_LIMIT = 0.15


@dataclass(frozen=True)
class Placement:
    mode: str          # "stretch" or "bars"
    canvas_w: int      # size of the result
    canvas_h: int
    x: int             # where the unscaled picture sits on the canvas
    y: int
    w: int             # size of the picture itself
    h: int
    shape_diff: float  # how different the shapes are (0.0 = same shape)

    @property
    def changes_size(self):
        return (self.canvas_w, self.canvas_h) != (self.w, self.h)


def shape_difference(w, h, layer_w, layer_h):
    """Relative difference between the picture's and the layer's aspect ratio."""
    return abs((layer_w / layer_h) / (w / h) - 1.0)


def _round(v, even):
    if even:
        return int(round(v / 2.0)) * 2
    return int(round(v))


def plan(w, h, layer_w, layer_h, limit=STRETCH_LIMIT, even=False):
    """Decide how a ``layer_w x layer_h`` layer goes onto a ``w x h`` picture.

    ``even=True`` keeps every size and offset even, as 4:2:0 video needs.
    """
    if min(w, h, layer_w, layer_h) <= 0:
        raise ValueError("sizes must be positive")
    diff = shape_difference(w, h, layer_w, layer_h)
    if diff <= limit:
        return Placement("stretch", w, h, 0, 0, w, h, diff)
    aspect = layer_w / layer_h
    if w / h > aspect:   # picture is wider than the screen shape: bars above and below
        cw, ch = w, w / aspect
    else:                # picture is taller: bars left and right
        cw, ch = h * aspect, h
    cw = max(w, _round(cw, even))
    ch = max(h, _round(ch, even))
    if even:
        cw += cw % 2
        ch += ch % 2
    x = (cw - w) // 2
    y = (ch - h) // 2
    if even:
        x -= x % 2
        y -= y % 2
    return Placement("bars", cw, ch, x, y, w, h, diff)


def normalize_rotation(deg):
    """Map any rotation in degrees to one of 0, 90, -90, 180."""
    r = int(round(float(deg))) % 360
    r = ((r + 180) % 360) - 180
    if r == -180:
        r = 180
    return r


def rotation_quarter_turns(rotation):
    """Counter-clockwise quarter turns that bring a layer drawn on the *displayed*
    video into the orientation of the *stored* frames.

    ``rotation`` is the display rotation as ffprobe reports it (degrees
    counter-clockwise; a phone portrait video stored sideways shows ``-90``).
    """
    r = normalize_rotation(rotation)
    if r % 90:
        raise ValueError("only multiples of 90 degrees are supported, got %r" % rotation)
    return (-r // 90) % 4
