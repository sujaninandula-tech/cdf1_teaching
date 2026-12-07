"""A4 sand sheet (210 x 297 mm, origin bottom-left) divided into AIR, LAND and WATER
exactly like the group template: two parallel diagonal borders.

    AIR   top-left      (above border 1)
    LAND  middle band   (between border 1 and border 2)
    WATER bottom-right  (below border 2)

Every element asks zone_of(x, y) and only builds inside its own zone.
"""

import math
import random

WIDTH, HEIGHT = 210.0, 297.0
SEED = 7                 # change it to get a different uneven border
WOBBLE = 14.0            # how far (mm) the borders may bend away from the straight line

# Border 1 (air | land): left edge (0, 87)  -> top edge (180, 297)
BORDER_1 = ((0.0, 87.0), (180.0, 297.0))
# Border 2 (land | water): bottom edge (30, 0) -> right edge (210, 207)
BORDER_2 = ((30.0, 0.0), (210.0, 207.0))


def set_border_style(seed=None, wobble=None):
    global SEED, WOBBLE
    if seed is not None:
        SEED = int(seed)
    if wobble is not None:
        WOBBLE = float(wobble)


def _waves(border_index):
    rng = random.Random(SEED * 31 + border_index)
    return [(rng.uniform(0.4, 1.0) / (1.0 + 0.7 * k), rng.uniform(1.1, 3.6) + k,
             rng.uniform(0.0, 2.0 * math.pi)) for k in range(4)]


def _offset(border_index, t):
    """Uneven sideways shift (mm) along a border, t = 0..1. Zero at both ends so the
    borders still meet the sheet edges where the template puts them."""
    t = max(0.0, min(1.0, t))
    total = sum(a * math.sin(2.0 * math.pi * f * t + ph) for a, f, ph in _waves(border_index))
    return WOBBLE * math.sin(math.pi * t) ** 0.7 * total / 1.3


def _signed_distance(p, a, b, border_index=0):
    """Distance of p from the (uneven) border a-b in mm; positive on the upper-left side."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    d = (dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / length
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (length * length)
    return d - _offset(border_index, t)


def zone_of(x, y):
    """'air', 'land' or 'water' for a point on the sheet."""
    if _signed_distance((x, y), *BORDER_1, border_index=1) > 0.0:
        return "air"
    if _signed_distance((x, y), *BORDER_2, border_index=2) < 0.0:
        return "water"
    return "land"


def distance_to_border(x, y, zone):
    """How far (mm) a point is from the border that closes its zone; use it to keep
    shapes away from the edge. Positive inside the zone."""
    d1 = _signed_distance((x, y), *BORDER_1, border_index=1)
    d2 = _signed_distance((x, y), *BORDER_2, border_index=2)
    if zone == "air":
        return d1
    if zone == "water":
        return -d2
    return min(-d1, d2)


def _border_points(a, b, border_index, n=80):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    nx, ny = -dy / length, dx / length          # points to the upper-left
    pts = []
    for k in range(n + 1):
        t = k / float(n)
        o = _offset(border_index, t)
        pts.append((a[0] + dx * t + nx * o, a[1] + dy * t + ny * o))
    return pts


def border_curves():
    """Rhino polylines of the sheet outline and the two uneven borders (inside Grasshopper)."""
    import Rhino.Geometry as rg
    P = lambda p: rg.Point3d(p[0], p[1], 0.0)
    sheet = rg.PolylineCurve([P((0, 0)), P((WIDTH, 0)), P((WIDTH, HEIGHT)), P((0, HEIGHT)), P((0, 0))])
    b1 = rg.PolylineCurve([P(q) for q in _border_points(*BORDER_1, 1)])
    b2 = rg.PolylineCurve([P(q) for q in _border_points(*BORDER_2, 2)])
    return sheet, b1, b2


def _smooth(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def zone_weights(x, y, blend=12.0):
    """(air, land, water) weights that sum to 1; borders blend softly over `blend` mm."""
    d1 = _signed_distance((x, y), *BORDER_1, border_index=1)
    d2 = _signed_distance((x, y), *BORDER_2, border_index=2)
    air = _smooth((d1 + blend) / (2.0 * blend))
    water = _smooth((-d2 + blend) / (2.0 * blend))
    land = max(0.0, 1.0 - air - water)
    total = air + land + water
    return air / total, land / total, water / total
