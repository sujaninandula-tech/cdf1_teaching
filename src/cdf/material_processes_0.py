"""
Material processes 0 -- sand pouring as Rhino.Geometry functions for Grasshopper.

Python versions of exercises/material-processes-0/sand_pouring_geometric.ghx:

* sand_ridge_along_curve           -- a sand ridge poured along a curve
                                      (constant radius and height)
* sand_ridge_along_curve_variable  -- several ridges along the same curve, one
                                      per (radius, height) pair
* sand_cones_at_points             -- sand cones of a given volume poured at points,
                                      unioned into piles

Use in a GHPython 3 component, for example:

    from cdf.material_processes_0 import sand_ridge_along_curve
    a = sand_ridge_along_curve(curve, radius, height)

where `curve` is a Curve input (Item Access) and `radius` / `height` are sliders.
"""

import math
import Rhino.Geometry as rg

_BLEND_CONTINUITY = [
    rg.BlendContinuity.Position,
    rg.BlendContinuity.Tangency,
    rg.BlendContinuity.Curvature,
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _offset_curve(curve, distance, tolerance):
    """Offset a curve in World XY with sharp corners and return a single curve."""
    result = curve.Offset(
        rg.Plane.WorldXY, distance, tolerance, rg.CurveOffsetCornerStyle.Sharp
    )
    if not result:
        raise ValueError("Could not offset curve by {}.".format(distance))
    if len(result) > 1:
        result = rg.Curve.JoinCurves(result, tolerance)
    return result[0]


def _blend(curve_a, curve_b, continuity):
    """Blend from the end of curve_a to the start of curve_b (bulge 1, 1)."""
    index = max(0, min(2, int(continuity)))
    return rg.Curve.CreateBlendCurve(curve_a, curve_b, _BLEND_CONTINUITY[index], 1.0, 1.0)


def _flipped(curve):
    copy = curve.DuplicateCurve()
    copy.Reverse()
    return copy


def _loft(curve_a, curve_b, loft_type=rg.LoftType.Normal):
    breps = rg.Brep.CreateFromLoft(
        [curve_a, curve_b], rg.Point3d.Unset, rg.Point3d.Unset, loft_type, False
    )
    if not breps:
        raise ValueError("Loft failed.")
    return breps[0]


def _cap(curves, tolerance):
    """Join curves into a closed loop and fill it (planar if possible, else a patch)."""
    joined = rg.Curve.JoinCurves(curves, tolerance)
    if not joined:
        raise ValueError("Could not join cap curves.")
    loop = joined[0]
    planar = rg.Brep.CreatePlanarBreps(loop, tolerance)
    if planar:
        return planar[0]
    patch = rg.Brep.CreatePatch([loop], 10, 10, tolerance)
    if patch is None:
        raise ValueError("Could not fill cap curve.")
    return patch


def _ridge_brep(curve, heights, offset_left, offset_right, count, crest_width,
                continuity, tolerance):
    """
    Shared builder for the two curve functions.

    curve        : Rhino.Geometry.Curve -- pouring path (in World XY)
    heights      : list of float -- height per pour point (last value repeats)
    offset_left  : float -- base offset distance on the positive side
    offset_right : float -- base offset distance on the negative side
    """
    if curve is None:
        raise ValueError("curve must be provided.")
    if not heights:
        raise ValueError("At least one height must be given.")

    # Divide the curve into pour points and lift each one to its cone tip.
    params = curve.DivideByCount(int(count), True)
    tips = []
    for i, t in enumerate(params):
        point = curve.PointAt(t)
        h = heights[min(i, len(heights) - 1)]
        tips.append(rg.Point3d(point.X, point.Y, point.Z + h))

    # Crest: a curve through the tips, widened slightly so it can be capped.
    crest = rg.Curve.CreateInterpolatedCurve(tips, 3, rg.CurveKnotStyle.Chord)
    top_a = _offset_curve(crest, crest_width, tolerance)
    top_b = _offset_curve(crest, -crest_width, tolerance)

    # Base: the pouring curve offset to both sides.
    base_a = _offset_curve(curve, offset_left, tolerance)
    base_b = _offset_curve(curve, -offset_right, tolerance)

    # Rounded ends: blend the two sides together at the end and the start.
    base_end = _blend(base_a, _flipped(base_b), continuity)
    base_start = _blend(_flipped(base_a), base_b, continuity)
    top_end = _blend(top_a, _flipped(top_b), continuity)
    top_start = _blend(_flipped(top_a), top_b, continuity)

    parts = [
        _loft(base_a, top_a),                                  # side A
        _loft(base_b, top_b),                                  # side B
        _loft(base_end, top_end, rg.LoftType.Straight),        # end face
        _loft(base_start, top_start, rg.LoftType.Straight),    # start face
        _cap([base_end, base_start, base_a, base_b], tolerance),  # bottom
        _cap([top_end, top_start, top_a, top_b], tolerance),      # crest
    ]
    return list(rg.Brep.JoinBreps(parts, tolerance))


# ---------------------------------------------------------------------------
# 1. ridge along a curve
# ---------------------------------------------------------------------------


def sand_ridge_along_curve(
    curve,
    radius=19.0,
    height=25.0,
    count=10,
    crest_width=0.1,
    continuity=1,
    tolerance=0.001,
):
    """
    Build a sand ridge poured along a curve.

    curve       : Rhino.Geometry.Curve -- pouring path, lying in World XY
    radius      : float -- base half-width (offset to each side of the curve)
    height      : float -- height of the ridge above the curve
    count       : int   -- number of segments the curve is divided into
    crest_width : float -- half-width of the flat crest along the top
    continuity  : int   -- end blend continuity: 0 position, 1 tangency, 2 curvature
    tolerance   : float -- model tolerance for offsets and joins

    Returns a list of Rhino.Geometry.Brep (one closed Brep when the join succeeds).
    """
    return _ridge_brep(
        curve, [height], radius, radius, count, crest_width, continuity, tolerance
    )


# ---------------------------------------------------------------------------
# 2. ridge along a curve with varying widths / heights
# ---------------------------------------------------------------------------


def sand_ridge_along_curve_variable(
    curve,
    radii=None,
    heights=None,
    count=10,
    crest_width=0.1,
    continuity=1,
    tolerance=0.001,
):
    """
    Build several sand ridges along the same curve, one per (radius, height) pair.

    Each radius is used for both the left and the right side of its ridge, so
    radii [27, 18] with heights [22, 15] give a wide, tall ridge (r 27, h 22)
    and a narrower, lower one (r 18, h 15) poured along the same path.

    curve       : Rhino.Geometry.Curve -- pouring path, lying in World XY
    radii       : list of float -- base half-width of each ridge. Default [27, 18].
    heights     : list of float -- height of each ridge. Default [22, 15].
                  If radii and heights have different lengths, the last value of
                  the shorter list is repeated (Grasshopper "longest list").
    count       : int   -- number of segments the curve is divided into
    crest_width : float -- half-width of the crest along the top
    continuity  : int   -- end blend continuity: 0 position, 1 tangency, 2 curvature
    tolerance   : float -- model tolerance for offsets and joins

    Returns a list of Rhino.Geometry.Brep, one ridge per pair.
    """
    if radii is None:
        radii = [27.0, 18.0]
    if heights is None:
        heights = [22.0, 15.0]
    if not isinstance(radii, (list, tuple)):
        radii = [radii]
    if not isinstance(heights, (list, tuple)):
        heights = [heights]
    if not radii or not heights:
        raise ValueError("radii and heights must not be empty.")

    ridges = []
    for i in range(max(len(radii), len(heights))):
        radius = float(radii[min(i, len(radii) - 1)])
        height = float(heights[min(i, len(heights) - 1)])
        ridges.extend(
            _ridge_brep(
                curve, [height], radius, radius, count, crest_width, continuity,
                tolerance,
            )
        )
    return ridges


# ---------------------------------------------------------------------------
# 3. cones at points
# ---------------------------------------------------------------------------


def sand_cones_at_points(points, volumes, slope_angle=34.0, tolerance=0.001):
    """
    Pour a sand cone of a given volume at each point and union overlapping cones.

    points      : list of Rhino.Geometry.Point3d -- cone locations (Z is ignored,
                  every cone base sits on World XY at Z = 0)
    volumes     : list of float -- positive cone volume per point (model units cubed)
    slope_angle : float -- angle of repose of the sand, in degrees above horizontal
    tolerance   : float -- tolerance for the boolean union

    Returns a tuple (cones, breps, status):
        cones  : list of Rhino.Geometry.Brep -- individual capped cones
        breps  : list of Rhino.Geometry.Brep -- unioned result (the cones if the
                 union fails)
        status : str -- description of the union result
    """
    points = list(points or [])
    volumes = list(volumes or [])
    if len(points) != len(volumes):
        raise ValueError("points and volumes must have the same number of items.")

    slope = math.tan(math.radians(slope_angle))
    down = rg.Vector3d(0.0, 0.0, -1.0)

    cones = []
    for index, (point, volume) in enumerate(zip(points, volumes)):
        volume = float(volume)
        if not math.isfinite(volume) or volume <= 0.0:
            raise ValueError(
                "Volume at index {} must be positive and finite.".format(index)
            )

        # V = pi * r^2 * h / 3 with r = h / tan(slope)  ->  solve for h
        height = (3.0 * volume * slope * slope / math.pi) ** (1.0 / 3.0)
        radius = height / slope
        apex = rg.Point3d(point.X, point.Y, height)
        cone = rg.Cone(rg.Plane(apex, down), height, radius)
        if not cone.IsValid:
            raise ValueError("Could not create a valid cone for point {}.".format(index))
        cones.append(cone.ToBrep(True))

    union = rg.Brep.CreateBooleanUnion(cones, tolerance) if cones else None
    breps = [b for b in union if b is not None] if union else []

    if breps:
        status = "Solid union succeeded: {} Brep(s) from {} cone(s).".format(
            len(breps), len(cones)
        )
    elif cones:
        breps = cones
        status = "Warning: solid union failed; returning the {} cone(s).".format(
            len(cones)
        )
    else:
        status = "No cones to union."

    return cones, breps, status

"""All-in-one Clay Snake Relief (CDF1 Assignment 4 - Group 5).

Single self-contained module that combines:
  1. Edge-starting, non-self-intersecting grid Snake route that fills most
     of the board, with random stamps sized at 0.5..2x the snake width
  2. Volumetric clay voxel engine with matched U-loop grooves and clay
     physics (displaced rim, soft slump, dry edge tearing)
  3. Pulled U-profile loop tool & tilted ball stamp display geometry
  4. Baked-shading crevice-coloured clay mesh, wooden frame, and optional
     Rhino Brep tool solids (for course carving components)

Grasshopper Python 3 usage (only requires numpy: add `# r: numpy` at top of GH):
    import cdf.material_processes_0 as mp
    clay, frame, tool, substrate, tools, paths, pts, head_pt, tail_pt, status = (
        mp.simulate_clay_snake(
            grid_size=grid_size,
            seed=seed,
            depth_inc=depth_inc,
            stamp_angle=stamp_angle,
            plasticity=plasticity,
            t=t,
            show_tool=show_tool,
        )
    )
"""
import math
import traceback
import numpy as np

try:
    import System
    import Rhino.Geometry as rg
    _HAS_RHINO = True
except Exception:
    System = None
    rg = None
    _HAS_RHINO = False

VERSION = (
    "v16 randomized filling snake, rounded matched U-loop, "
    "0.5..2x snake-width stamps, no self-intersection"
)

DEFAULTS = dict(
    size=100.0,           # mm, inner wooden box 100 x 100
    thick=18.0,           # mm, clay slab thickness
    res=0.30,             # mm, volumetric voxel size
    grid_size=10,         # N -> N x N x ceil(N / 2) grid (10->10x10x5, 7->7x7x4)
    depth_inc=0.5,        # normalized depth growth over the planned stamps
    stamp_angle=15.0,     # deg, max angular deviation of stamp from vertical
    plasticity=0.5,       # 0 dry/stiff ... 1 very soft
    seed=7,               # deterministic layout, path, stamp sizes & angles
    tool_max_depth=14.0,  # mm, max carving depth allowed by wire loop length
    attack_deg=10.0,      # deg, loop tool angle of attack
    sigma0=0.066,         # N/mm2 clay strength constant
    max_items=None,       # None = auto based on grid_size
)

# U-profile superellipse exponent (high = flat floor, steep walls)
PROFILE_N = 8

# Vertex colours (R, G, B)
COL_CLAY = (206, 196, 182)
COL_STAMP = (182, 74, 52)
COL_GROOVE_LIGHT = (255, 242, 122)
COL_GROOVE_DARK = (72, 0, 8)
COL_WOOD = (178, 140, 96)

STAMP_SIZE_MIN_WIDTH = 0.5
STAMP_SIZE_MAX_WIDTH = 2.0
STAMP_DEPTH_CAP = 4.0
LOOP_WIRE_RADIUS = 0.5
MAX_ANIMATION_FRAMES = 10000


# ================================================================ HELPERS
def _blur(a, sigma_cells):
    """Separable Gaussian blur with edge padding (pure numpy, no scipy)."""
    if sigma_cells < 0.3 or a.size == 0:
        return a
    m = int(math.ceil(3.0 * sigma_cells))
    k = np.exp(-0.5 * (np.arange(-m, m + 1) / sigma_cells) ** 2)
    k /= k.sum()
    out = a
    for axis in (0, 1):
        pad = [(0, 0)] * 2
        pad[axis] = (m, m)
        p = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out)
        n = out.shape[axis]
        for i, w in enumerate(k):
            sl = [slice(None)] * 2
            sl[axis] = slice(i, i + n)
            acc += w * p[tuple(sl)]
        out = acc
    return out


def _lerp_rgb(c0, c1, u):
    u = max(0.0, min(1.0, float(u)))
    return (
        int(round(c0[0] + (c1[0] - c0[0]) * u)),
        int(round(c0[1] + (c1[1] - c0[1]) * u)),
        int(round(c0[2] + (c1[2] - c0[2]) * u)),
    )


def grid_dims(P):
    """Derive 3D grid dimensions and physical tool/depth limits from grid_size."""
    N = max(4, min(20, int(round(float(P["grid_size"])))))
    nz_grid = (N + 1) // 2                     # 10 -> 5, 7 -> 4  (ceil(N / 2))
    size = float(P["size"])
    thick = float(P["thick"])
    cell = size / float(N)
    max_depth = min(float(P["tool_max_depth"]), 0.78 * thick)
    z_unit = max_depth / float(nz_grid)
    d0 = min(max_depth, max(2.8, 0.5 * z_unit))
    w0 = cell / 3.0
    w_max = min(0.58 * cell, w0 * 1.8)
    return dict(
        N=N,
        nz_grid=nz_grid,
        cell=cell,
        max_depth=max_depth,
        z_unit=z_unit,
        d0=d0,
        w0=w0,
        w_max=w_max,
    )


def _node_xy(node, cell):
    """Center coordinates (mm) of grid cell (gx, gy) inside [0, size]."""
    return np.array([(node[0] + 0.5) * cell, (node[1] + 0.5) * cell], dtype=float)


# ============================================================ CLAY VOXELS
class ClaySlab(object):
    """Volumetric clay bed: vox[x, y, z] is True where there is clay."""

    def __init__(self, size, thick, res):
        self.res = float(res)
        self.nx = self.ny = int(round(size / self.res))
        self.nz = int(round((thick + 8.0) / self.res))   # headroom for rims
        self.size = float(size)
        self.top0 = float(thick)
        self.xs = (np.arange(self.nx) + 0.5) * self.res
        self.ys = (np.arange(self.ny) + 0.5) * self.res
        self.zs = (np.arange(self.nz) + 0.5) * self.res
        kmax = int(round(thick / self.res))
        self._h = np.full((self.nx, self.ny), kmax * self.res, dtype=float)
        self.vox = None
        self.label = np.zeros((self.nx, self.ny), dtype=np.uint16)  # 0 clay, 1 stamp, 2+ leg
        self.sync_voxels()

    def sync_voxels(self):
        """Materialize the 3D boolean voxel array from current quantized heights."""
        self.vox = self.zs[None, None, :] < self._h[:, :, None]

    def height(self):
        return self._h.copy()

    def set_height(self, h):
        h_max = (self.nz - 1) * self.res
        self._h = np.floor(np.clip(h, 0.0, h_max) / self.res + 0.5) * self.res

    def boolean_difference(self, floor):
        """Remove clay above the tool surface without exceeding its depth."""
        cut_z = np.where(
            np.isfinite(floor),
            np.ceil(np.maximum(floor, 0.0) / self.res - 1e-12) * self.res,
            np.inf,
        )
        np.minimum(self._h, cut_z, out=self._h)


# ============================================================== TOOL OPS
def _tool_floor(slab, samples, top):
    """Sweep the same U-profile used by the visible loop wire through the clay."""
    res = slab.res
    floor = np.full((slab.nx, slab.ny), np.inf)
    X = slab.xs[:, None]
    Y = slab.ys[None, :]
    for (px, py, tx, ty, hw, d, el) in samples:
        if hw <= 1e-6 or d <= 1e-6:
            continue
        along_reach = max(LOOP_WIRE_RADIUS, 0.5 * res * max(el, 1.0))
        reach = hw + along_reach + res
        i0 = max(int((px - reach) / res), 0)
        i1 = min(int((px + reach) / res) + 2, slab.nx)
        j0 = max(int((py - reach) / res), 0)
        j1 = min(int((py + reach) / res) + 2, slab.ny)
        if i0 >= i1 or j0 >= j1:
            continue
        dx = X[i0:i1] - px
        dy = Y[:, j0:j1] - py
        u = dx * tx + dy * ty
        v = -dx * ty + dy * tx
        r = np.abs(v) / hw
        inside = (r < 1.0) & (np.abs(u) <= along_reach)
        rr = np.where(inside, r, 0.0)
        zb = np.where(
            inside,
            top - d * (1.0 - rr ** PROFILE_N) ** (1.0 / PROFILE_N),
            np.inf,
        )
        sub = floor[i0:i1, j0:j1]
        np.minimum(sub, zb, out=sub)
    return floor


def _ball_sweep_floor(slab, c_end, R, d, travel, top):
    """Ball stamp pushed along unit vector `d` (pointing down) stopping at `c_end`."""
    res = slab.res
    floor = np.full((slab.nx, slab.ny), np.inf)
    c_end = np.asarray(c_end, float)
    d = np.asarray(d, float)
    step = max(0.5 * res, 0.25 * R)
    taus = np.arange(0.0, max(travel, 0.0) + 0.5 * step, step)
    if len(taus) == 0:
        taus = np.array([0.0])
    for tau in taus:
        c = c_end - d * tau
        i0 = max(int((c[0] - R) / res), 0)
        i1 = min(int((c[0] + R) / res) + 2, slab.nx)
        j0 = max(int((c[1] - R) / res), 0)
        j1 = min(int((c[1] + R) / res) + 2, slab.ny)
        if i0 >= i1 or j0 >= j1:
            continue
        r2 = (slab.xs[i0:i1, None] - c[0]) ** 2 + (slab.ys[None, j0:j1] - c[1]) ** 2
        zb = np.where(r2 < R * R, c[2] - np.sqrt(np.maximum(R * R - r2, 0.0)), np.inf)
        sub = floor[i0:i1, j0:j1]
        np.minimum(sub, zb, out=sub)
    return floor


# ========================================================== CLAY PHYSICS
def _apply_clay_response(slab, before, kind, plasticity, rim_w, rng, label=2,
                         push=None, swept_mask=None):
    """Localized clay physics: displaced rim, soft slump, dry edge tearing."""
    res = slab.res
    after = slab.height()
    removed = np.clip(before - after, 0.0, None)
    cut = removed > 1e-6
    if not cut.any():
        if swept_mask is not None and swept_mask.any():
            slab.label[swept_mask] = label
        return

    p = float(plasticity)
    sl = (0.12 + 0.65 * p) if kind == "stamp" else (0.04 + 0.26 * p)
    pad = int(math.ceil(max(rim_w * 3.5, sl * 3.5, 3.0) / res)) + 2

    xs_idx, ys_idx = np.nonzero(cut)
    bi0 = max(int(xs_idx.min()) - pad, 0)
    bi1 = min(int(xs_idx.max()) + pad + 1, slab.nx)
    bj0 = max(int(ys_idx.min()) - pad, 0)
    bj1 = min(int(ys_idx.max()) + pad + 1, slab.ny)

    sub_after = after[bi0:bi1, bj0:bj1]
    sub_removed = removed[bi0:bi1, bj0:bj1]
    sub_cut = cut[bi0:bi1, bj0:bj1]
    A = sub_cut.astype(float)

    # 1) Displaced clay rim (stamping displaces more volume than carving)
    rim_frac = (0.22 + 0.45 * p) if kind == "stamp" else (0.025 + 0.075 * p)
    ring = _blur(A, rim_w / res) * (~sub_cut)
    ring = np.where(ring > 0.02, ring, 0.0)
    if push is not None and (push[0] != 0.0 or push[1] != 0.0):
        X = slab.xs[bi0:bi1, None]
        Y = slab.ys[None, bj0:bj1]
        cx = float(np.mean(np.broadcast_to(X, sub_cut.shape)[sub_cut]))
        cy = float(np.mean(np.broadcast_to(Y, sub_cut.shape)[sub_cut]))
        proj = (X - cx) * push[0] + (Y - cy) * push[1]
        half = float(np.max(np.abs(proj[sub_cut]))) + 1e-6
        u = np.clip((proj / half + 0.75) / 1.15, 0.0, 1.0)
        ring = ring * (u * u * (3.0 - 2.0 * u))

    rsum = float(ring.sum())
    if rsum > 0.0:
        vol = rim_frac * float(sub_removed.sum())
        rim = ring * (vol / rsum)
        # Soft saturation so rims look realistic and never stack above the frame
        max_rim_h = 1.4 + 1.4 * p
        avail = np.maximum(slab.top0 + max_rim_h - sub_after, 0.0)
        rim = avail * np.tanh(rim / np.maximum(avail, 1e-6))
    else:
        rim = np.zeros_like(sub_after)
    h = sub_after + rim

    # 2) Localized slump (softens freshly disturbed clay, preserves older grooves)
    local_w = np.clip(_blur(A, max(rim_w, 0.8) / res) * 2.4, 0.0, 1.0)
    if sl / res >= 0.3:
        h_blur = _blur(h, sl / res)
        h = h * (1.0 - local_w) + h_blur * local_w

    # 3) Tearing at cut edges in drier clay
    edge_blur = _blur(A, 0.7 / res)
    edge = np.clip(4.0 * edge_blur * (1.0 - edge_blur), 0.0, 1.0)
    noise = _blur(rng.standard_normal(h.shape), 0.9 / res) * 2.6
    h = h + (1.0 - p) * 0.45 * edge * noise

    h_full = after
    h_full[bi0:bi1, bj0:bj1] = np.clip(h, 0.0, (slab.nz - 1) * res)
    slab.set_height(h_full)

    if swept_mask is not None:
        slab.label[cut | swept_mask] = label
    else:
        slab.label[cut] = label


# ========================================================= GRID SNAKE AI
_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _in_bounds(n, N):
    return 0 <= n[0] < N and 0 <= n[1] < N


def _bfs_reachable(start, N, blocked, forbidden_first=None):
    """Return dict {cell: distance} for all cells reachable without hitting blocked."""
    dist = {start: 0}
    queue = [start]
    head = 0
    while head < len(queue):
        cur = queue[head]
        head += 1
        d0 = dist[cur]
        for dx, dy in _DIRS:
            if d0 == 0 and forbidden_first is not None and (dx, dy) == forbidden_first:
                continue
            nxt = (cur[0] + dx, cur[1] + dy)
            if not _in_bounds(nxt, N) or nxt in dist or nxt in blocked:
                continue
            dist[nxt] = d0 + 1
            queue.append(nxt)
    return dist


def _bfs_path(start, target, N, blocked, forbidden_first=None):
    """Shortest orthogonal path from start to target avoiding blocked cells."""
    parent = {start: None}
    queue = [start]
    head = 0
    while head < len(queue):
        cur = queue[head]
        head += 1
        if cur == target:
            path = []
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            return path
        for dx, dy in _DIRS:
            if cur == start and forbidden_first is not None and (dx, dy) == forbidden_first:
                continue
            nxt = (cur[0] + dx, cur[1] + dy)
            if not _in_bounds(nxt, N) or nxt in parent:
                continue
            if nxt in blocked and nxt != target:
                continue
            parent[nxt] = cur
            queue.append(nxt)
    return None


def _random_filling_path(start, N, target_count, rng, max_nodes=10000):
    """Find a randomized self-avoiding route while flood-fill preserves runway."""
    path = [start]
    used = {start}
    best = [start]
    visited_nodes = [0]

    def search():
        if len(path) > len(best):
            best[:] = path
        if len(path) >= target_count:
            return True
        visited_nodes[0] += 1
        if visited_nodes[0] > max_nodes:
            return False

        remaining = target_count - len(path) - 1
        options = []
        for direction in rng.permutation(_DIRS):
            dx, dy = int(direction[0]), int(direction[1])
            nxt = (path[-1][0] + dx, path[-1][1] + dy)
            if not _in_bounds(nxt, N) or nxt in used:
                continue

            blocked = used | {nxt}
            reachable = _bfs_reachable(nxt, N, blocked)
            free_after = len(reachable) - 1
            if free_after < remaining:
                continue

            free_degree = sum(
                _in_bounds((nxt[0] + sx, nxt[1] + sy), N)
                and (nxt[0] + sx, nxt[1] + sy) not in blocked
                for sx, sy in _DIRS
            )
            if remaining and free_degree == 0:
                continue
            lost_cells = max(0, N * N - len(blocked) - free_after)
            occupied_neighbors = sum(
                (nxt[0] + sx, nxt[1] + sy) in used for sx, sy in _DIRS
            )
            options.append(
                (
                    free_degree,
                    lost_cells,
                    max(0, occupied_neighbors - 1),
                    float(rng.random()),
                    nxt,
                )
            )

        options.sort(key=lambda item: item[:4])
        for _, _, _, _, nxt in options:
            path.append(nxt)
            used.add(nxt)
            if search():
                return True
            used.remove(nxt)
            path.pop()
            if visited_nodes[0] > max_nodes:
                return False
        return False

    search()
    return best


def _find_non_intersecting_path(
    start, target, prev_dir, N, visited, rng, min_future=0
):
    """Find a randomized path to a free target without trapping the remaining grid."""
    if not _in_bounds(start, N) or not _in_bounds(target, N) or target in visited:
        return None

    path = [start]
    used = set(visited)
    used.add(start)
    cur = start
    cur_dir = prev_dir
    max_steps = N * N

    for _ in range(max_steps):
        if cur == target:
            return path
        rev = (-cur_dir[0], -cur_dir[1]) if cur_dir is not None else None
        cands = []
        for d in _DIRS:
            if rev is not None and d == rev:
                continue
            nxt = (cur[0] + d[0], cur[1] + d[1])
            if not _in_bounds(nxt, N):
                continue
            if nxt in used:
                continue
            test_blocked = used | {nxt}
            reach = _bfs_reachable(
                nxt, N, test_blocked, forbidden_first=(-d[0], -d[1])
            )
            if target not in reach:
                continue
            free_after_target = len(reach) - 1 - int(nxt != target)
            if free_after_target < min_future:
                continue
            occupied_neighbors = sum(
                (nxt[0] + dx, nxt[1] + dy) in used for dx, dy in _DIRS
            )
            man = abs(target[0] - nxt[0]) + abs(target[1] - nxt[1])
            straight_bonus = -0.35 if (cur_dir is not None and d == cur_dir) else 0.0
            trap_penalty = 2.5 * max(0, occupied_neighbors - 1)
            score = man + straight_bonus + trap_penalty + float(rng.uniform(0.0, 1.85))
            cands.append((score, d, nxt))
        if not cands:
            break
        cands.sort(key=lambda x: x[0])
        _, cur_dir, cur = cands[0]
        path.append(cur)
        used.add(cur)

    rev0 = (-prev_dir[0], -prev_dir[1]) if prev_dir is not None else None
    fb = _bfs_path(start, target, N, set(visited), forbidden_first=rev0)
    if fb is None:
        return None
    blocked = set(visited)
    for nxt in fb[1:]:
        if nxt in blocked:
            return None
        blocked.add(nxt)
        reach = _bfs_reachable(nxt, N, blocked)
        free_after_target = len(reach) - 1 - int(nxt != target)
        if target not in reach or free_after_target < min_future:
            return None
    return fb


def _nodes_to_filleted_curve(nodes, cell, step_mm, fillet_r):
    """Convert orthogonal grid node sequence into a micro-filleted linear path."""
    raw = [_node_xy(n, cell) for n in nodes]
    corners = [raw[0]]
    for i in range(1, len(raw) - 1):
        v1 = raw[i] - corners[-1]
        v2 = raw[i + 1] - raw[i]
        l1 = float(np.linalg.norm(v1))
        l2 = float(np.linalg.norm(v2))
        if l1 < 1e-9 or l2 < 1e-9:
            continue
        if abs(np.dot(v1 / l1, v2 / l2) - 1.0) > 1e-4:
            corners.append(raw[i])
    corners.append(raw[-1])

    poly = [corners[0]]
    n_arc = 7
    for i in range(1, len(corners) - 1):
        A, B, C = corners[i - 1], corners[i], corners[i + 1]
        vin = B - A
        vout = C - B
        lin = float(np.linalg.norm(vin))
        lout = float(np.linalg.norm(vout))
        if lin < 1e-6 or lout < 1e-6:
            continue
        uin = vin / lin
        uout = vout / lout
        r = min(fillet_r, 0.42 * lin, 0.42 * lout)
        if r < 1e-4 or abs(np.dot(uin, uout)) > 0.99:
            poly.append(B)
            continue
        t_in = B - uin * r
        center = B - uin * r + uout * r
        v0 = t_in - center
        v1 = uin * r
        for j in range(n_arc + 1):
            ang = 0.5 * math.pi * j / float(n_arc)
            poly.append(center + v0 * math.cos(ang) + v1 * math.sin(ang))
    poly.append(corners[-1])

    pts = np.asarray(poly, dtype=float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-6])
    pts = pts[keep]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    sa = np.concatenate([[0.0], np.cumsum(seg)])
    total_len = float(sa[-1])
    m = max(int(math.ceil(total_len / max(step_mm, 0.05))) + 1, 8)
    ss = np.linspace(0.0, total_len, m)
    pts = np.stack([np.interp(ss, sa, pts[:, 0]), np.interp(ss, sa, pts[:, 1])], axis=1)
    tang = np.gradient(pts, axis=0)
    norms = np.linalg.norm(tang, axis=1)[:, None]
    tang = tang / np.maximum(norms, 1e-12)
    return pts, tang


def _groove_dims_for_leg(P, G, k):
    """Width (mm) and depth (mm) of the snake on leg k (after k collected stamps)."""
    depth_steps = max(int(P.get("_depth_steps", 1)), 1)
    depth_progress = min(
        1.0,
        max(0.0, float(P["depth_inc"])) / 0.5 * k / float(depth_steps),
    )
    d_k = G["d0"] + (G["max_depth"] - G["d0"]) * depth_progress
    denom = max(G["max_depth"] - G["d0"], 1e-6)
    u = max(0.0, min(1.0, (d_k - G["d0"]) / denom))
    w_k = G["w0"] + (G["w_max"] - G["w0"]) * u
    return w_k, d_k


def _make_stamp_dict(P, G, pos, k, rng):
    """Create a stamp sized against the local snake width, then scale its depth."""
    top = float(P["thick"])
    p = float(P["plasticity"])

    snake_width, d_leg = _groove_dims_for_leg(P, G, k)
    size_factor = float(
        rng.uniform(STAMP_SIZE_MIN_WIDTH, STAMP_SIZE_MAX_WIDTH)
    )
    dia = snake_width * size_factor
    R = 0.5 * dia
    size_u = (size_factor - STAMP_SIZE_MIN_WIDTH) / (
        STAMP_SIZE_MAX_WIDTH - STAMP_SIZE_MIN_WIDTH
    )
    depth_cap = min(STAMP_DEPTH_CAP, max(1.8, 0.5 * d_leg))
    sv = min(R * (0.68 + 0.17 * size_u) * (0.85 + 0.15 * p), depth_cap)

    max_ang = max(0.0, min(70.0, float(P["stamp_angle"])))
    if max_ang <= 0.1:
        th = 0.0
        push_h = np.array([0.0, 0.0], dtype=float)
        d = np.array([0.0, 0.0, -1.0], dtype=float)
        travel = 0.0
        hl = 0.0
        kind = "food"
    else:
        tilt_deg = float(rng.uniform(0.0, max_ang))
        th = math.radians(tilt_deg)
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        push_h = np.array([math.cos(az), math.sin(az)], dtype=float)
        d = np.array([math.sin(th) * push_h[0], math.sin(th) * push_h[1], -math.cos(th)], dtype=float)
        travel = sv / max(math.cos(th), 0.3)
        hl = 0.5 * sv * math.tan(th)
        kind = "hole"

    rc = math.sqrt(max(2.0 * R * sv - sv * sv, 0.01))
    pos = np.asarray(pos, dtype=float)
    c_end = np.array([pos[0] + push_h[0] * hl, pos[1] + push_h[1] * hl, top - sv + R], dtype=float)
    return dict(
        name="stamp %d" % (k + 1),
        kind=kind,
        dia=dia,
        size_factor=size_factor,
        R=R,
        depth=sv,
        vdepth=sv,
        rc=rc,
        d=d,
        push_h=push_h,
        c_end=c_end,
        hl=hl,
        travel=travel,
        pos=pos,
        tilt=th,
    )


def plan(params=None):
    """Generate a seeded, randomized, non-self-intersecting route across the grid."""
    P = dict(DEFAULTS)
    P.update(params or {})
    G = grid_dims(P)
    N = G["N"]
    cell = G["cell"]
    rng = np.random.default_rng(int(P["seed"]))

    if P.get("max_items") is None:
        max_items = max(8, min(32, int(round(1.7 * N))))
    else:
        max_items = max(1, int(P["max_items"]))

    target_fraction = float(rng.uniform(0.88, 0.94))
    target_count = max(2, min(N * N, int(round(target_fraction * N * N))))
    best_path = []
    for _ in range(12):
        edge = int(rng.integers(0, 4))
        along = int(rng.integers(1, max(2, N - 1)))
        starts = (
            (0, along),
            (N - 1, along),
            (along, 0),
            (along, N - 1),
        )
        candidate = _random_filling_path(
            starts[edge], N, target_count, rng, max_nodes=10000
        )
        if len(candidate) > len(best_path):
            best_path = candidate
        if len(best_path) >= target_count:
            break
    path_cells = best_path
    stamp_cells = []
    stamp_positions = []
    legs = []
    step_mm = float(P["res"]) * 0.8
    # Keep fillet_r > 0.5 * w_max so 90-deg turns never self-intersect in Brep lofts
    fillet_r = min(0.40 * cell, max(0.32 * cell, 0.55 * G["w_max"]))
    desired_leg_cells = max(3.0, 0.55 * N)
    stamp_count = max(
        1,
        min(
            max_items,
            target_count - 1,
            int(round((target_count - 1) / desired_leg_cells)),
        ),
    )
    stamp_indices = [
        int(round((i + 1) * (target_count - 1) / float(stamp_count)))
        for i in range(stamp_count)
    ]

    previous_index = 0
    for stamp_index in stamp_indices:
        target = path_cells[stamp_index]
        node_path = path_cells[previous_index : stamp_index + 1]
        if len(node_path) < 2 or len(node_path) != len(set(node_path)):
            raise RuntimeError("Planner produced an invalid snake leg.")
        if any(
            abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1
            for a, b in zip(node_path, node_path[1:])
        ):
            raise RuntimeError("Planner produced a non-orthogonal snake step.")

        stamp_cells.append(target)
        stamp_positions.append(_node_xy(target, cell))
        pts, tang = _nodes_to_filleted_curve(node_path, cell, step_mm, fillet_r)
        legs.append((pts, tang))
        previous_index = stamp_index

    if len(path_cells) != len(set(path_cells)):
        raise RuntimeError("Planner produced a self-intersecting grid path.")
    if len(stamp_cells) != len(set(stamp_cells)) or any(
        stamp_cell not in path_cells for stamp_cell in stamp_cells
    ):
        raise RuntimeError("Planner placed a stamp on an invalid grid cell.")

    P["_depth_steps"] = max(stamp_count - 1, 1)
    P["_path_cells"] = tuple(path_cells)
    P["_stamp_cells"] = tuple(stamp_cells)
    stamp_rng = np.random.default_rng(int(P["seed"]) + 104729)
    imp = [
        _make_stamp_dict(P, G, position, k, stamp_rng)
        for k, position in enumerate(stamp_positions)
    ]
    P["_grid"] = G
    P["_tail"] = _node_xy(path_cells[0], cell)
    P["_head"] = _node_xy(path_cells[-1], cell)
    P["_coverage"] = round(100.0 * len(path_cells) / float(N * N), 1)
    return P, imp, legs


def leg_samples(P, legs, k, m=None, elong=1.0, f=1.0):
    """Tool samples (px, py, tx, ty, half_width, depth, elong) of leg k."""
    G = P.get("_grid") or grid_dims(P)
    pts, tang = legs[k]
    total_pts = len(pts)
    if m is None:
        m = total_pts
    m = max(1, min(m, total_pts))

    w_k, d_k = _groove_dims_for_leg(P, G, k)
    hw_k = 0.5 * w_k
    if k > 0:
        w_p, d_p = _groove_dims_for_leg(P, G, k - 1)
        hw_p = 0.5 * w_p
    else:
        hw_p, d_p = hw_k, d_k

    out = []
    for i in range(m):
        s = i / float(max(total_pts - 1, 1))
        if k == 0:
            u = min(s / 0.22, 1.0)
            u = u * u * (3.0 - 2.0 * u)
            hw = hw_k * (0.45 + 0.55 * u)
            d = d_k * (0.25 + 0.75 * u)
        else:
            b = min(s / 0.25, 1.0)
            b = b * b * (3.0 - 2.0 * b)
            hw = hw_p + (hw_k - hw_p) * b
            d = d_p + (d_k - d_p) * b
        out.append((
            float(pts[i][0]), float(pts[i][1]),
            float(tang[i][0]), float(tang[i][1]),
            float(hw), float(d), float(elong),
        ))
    return out


def u_profile(hw, d, top, n=28, up=6.0):
    """Closed U-shaped tool cross-section as (v, z) points (v across stroke)."""
    vs = [(-hw + 2.0 * hw * i / n) for i in range(n + 1)]
    low = [
        (v, top - d * (1.0 - min(abs(v) / max(hw, 1e-6), 1.0) ** PROFILE_N) ** (1.0 / PROFILE_N))
        for v in vs
    ]
    return [(-hw, top + up)] + low + [(hw, top + up)]


def tool_pose(result):
    """Pose of the active tool at the current step (for 3D display)."""
    last = result.get("last")
    if last is None:
        if not result.get("imp"):
            return None
        last = ("imp", 0, 0.0)
    kind, k, f = last
    P = result["P"]
    if kind == "imp":
        q = result["imp"][k]
        c = q["c_end"].copy()
        if f < 1.0:
            c = c - q["d"] * (q["travel"] + 4.0 * q["R"]) * (1.0 - f)
        return ("ball", c, q["R"], q["d"])
    legs = result["legs"]
    pts, _ = legs[k]
    m = max(int(round(len(pts) * f)), 2)
    sm = leg_samples(P, legs, k, m, 1.0, f)[-1]
    return ("loop", sm[0], sm[1], sm[2], sm[3], sm[4], sm[5])


def loop_tool_points(px, py, tx, ty, hw, dd, top, tilt_deg=42.0, n=28):
    """Return a pulled U-loop whose cutting edge follows the groove profile."""
    phi = math.radians(tilt_deg)
    axis = np.array(
        [tx * math.cos(phi), ty * math.cos(phi), math.sin(phi)],
        dtype=float,
    )
    axis /= max(float(np.linalg.norm(axis)), 1e-12)
    side = (-ty, tx)
    up = 6.0
    wire_clearance = LOOP_WIRE_RADIUS + 0.05
    profile = u_profile(hw, dd, top, n=max(8, n), up=up)
    out = [
        (
            px + side[0] * v,
            py + side[1] * v,
            z + wire_clearance,
        )
        for v, z in profile
    ]
    tip = (px, py, top + up + wire_clearance)
    return out, tip, axis, 0.0


def frame_mesh_data(P, wall=8.0, height=None):
    """Wooden frame around the clay slab (inner opening = slab size)."""
    S = float(P["size"])
    w = float(wall)
    H = float(P["thick"]) + 6.0 if height is None else float(height)
    bars = [
        (-w, -w, S + w, 0.0),
        (-w, S, S + w, S + w),
        (-w, 0.0, 0.0, S),
        (S, 0.0, S + w, S),
    ]
    verts, quads, cols = [], [], []

    def face(pts, f):
        base = len(verts)
        verts.extend(pts)
        quads.append((base, base + 1, base + 2, base + 3))
        col = (
            min(int(COL_WOOD[0] * f), 255),
            min(int(COL_WOOD[1] * f), 255),
            min(int(COL_WOOD[2] * f), 255),
        )
        cols.extend([col] * 4)

    for (x0, y0, x1, y1) in bars:
        face([(x0, y0, H), (x1, y0, H), (x1, y1, H), (x0, y1, H)], 1.00)
        face([(x0, y0, 0), (x1, y0, 0), (x1, y0, H), (x0, y0, H)], 0.80)
        face([(x1, y1, 0), (x0, y1, 0), (x0, y1, H), (x1, y1, H)], 0.70)
        face([(x0, y1, 0), (x0, y0, 0), (x0, y0, H), (x0, y1, H)], 0.85)
        face([(x1, y0, 0), (x1, y1, 0), (x1, y1, H), (x1, y0, H)], 0.75)
    return verts, quads, cols


def event_list(n_imp):
    """Story order: stamp 0 -> leg 0 -> stamp 1 -> leg 1 -> ..."""
    ev = []
    for k in range(n_imp):
        ev.append(("imp", k))
        ev.append(("leg", k))
    return ev


# ================================================================ BUILD
def build(params=None, progress=1.0):
    """Build at normalized float progress or integer frame index 0..20000."""
    P, imp, legs = plan(params)
    slab = ClaySlab(P["size"], P["thick"], P["res"])
    rng = np.random.default_rng(int(P["seed"]) + 101)
    top = float(P["thick"])
    p = float(P["plasticity"])
    elong = 1.0 / max(math.cos(math.radians(P["attack_deg"])), 0.5)

    events = event_list(len(imp))
    total = len(events)
    raw_progress = 0.5 if progress is None else float(progress)
    progress_hint = None
    integer_frame = (
        isinstance(progress, (int, np.integer))
        and not isinstance(progress, (bool, np.bool_))
    )
    if integer_frame or raw_progress > 1.0:
        requested_frame = int(round(raw_progress))
        frame = max(0, min(MAX_ANIMATION_FRAMES, requested_frame))
        prog = frame / float(MAX_ANIMATION_FRAMES)
        if frame != requested_frame:
            progress_hint = "Frame index clamped to 0..{}.".format(
                MAX_ANIMATION_FRAMES
            )
        else:
            progress_hint = "Frame {}/{}. Use an Integer t input and slider 0..{}.".format(
                frame, MAX_ANIMATION_FRAMES, MAX_ANIMATION_FRAMES
            )
    else:
        prog = max(0.0, min(1.0, raw_progress))
    x = prog * total
    done = int(x)
    frac = x - done
    if prog >= 1.0:
        done, frac = total, 0.0

    heads = []
    last = None
    for ev_i, (kind, k) in enumerate(events):
        if ev_i > done or (ev_i == done and frac <= 0.0):
            break
        f = 1.0 if ev_i < done else frac
        last = (kind, k, f)
        before = slab.height()

        if kind == "imp":
            q = imp[k]
            c = q["c_end"].copy()
            if f < 1.0:
                c = c - q["d"] * (q["travel"] + 4.0 * q["R"]) * (1.0 - f)
            fl = _ball_sweep_floor(slab, c, q["R"], q["d"], q["travel"] * f, top)
            slab.boolean_difference(fl)
            push = tuple(q["push_h"]) if q["travel"] > 1e-4 else None
            _apply_clay_response(
                slab, before, "stamp", p, max(0.8, 0.45 * q["R"]), rng, label=1, push=push
            )
        else:
            pts, _ = legs[k]
            m = max(int(round(len(pts) * f)), 2)
            samples = leg_samples(P, legs, k, m, elong, f)
            fl = _tool_floor(slab, samples, top)
            swept = fl <= (before + 0.05)
            slab.boolean_difference(fl)
            _apply_clay_response(
                slab, before, "leg", p, 0.55, rng, label=2 + k, swept_mask=swept
            )
            if f >= 1.0:
                slab.label[slab.label == 1] = 0
            heads.append(pts[min(m - 1, len(pts) - 1)])

    slab.sync_voxels()
    active_head = heads[-1] if heads else P["_tail"]
    return dict(
        H=slab.height(),
        label=slab.label,
        slab=slab,
        imp=imp,
        legs=legs,
        P=P,
        heads=heads,
        tail=P["_tail"],
        head=active_head,
        stage=(done, total),
        last=last,
        progress_hint=progress_hint,
    )


# ============================================================ MESH DATA
def _grid_mesh(result, stride=1, smooth=0.0):
    """Closed slab mesh from clay height: top surface + walls + base."""
    H = result["H"]
    lab = result["label"]
    res = result["slab"].res
    if smooth > 0.0:
        H = _blur(H, smooth / res)
    nx, ny = H.shape
    ix = list(range(0, nx, stride))
    iy = list(range(0, ny, stride))
    if ix[-1] != nx - 1:
        ix.append(nx - 1)
    if iy[-1] != ny - 1:
        iy.append(ny - 1)

    gx, gy = np.gradient(H, res, res)
    nrm = np.sqrt(gx * gx + gy * gy + 1.0)
    Lx, Ly, Lz = -0.45, 0.45, 0.77
    ndl = np.clip((-gx * Lx - gy * Ly + Lz) / nrm, 0.0, 1.0)
    fac = 0.30 + 0.85 * ndl

    verts, vl, vs = [], [], []
    for i in ix:
        for j in iy:
            verts.append(((i + 0.5) * res, (j + 0.5) * res, float(H[i, j])))
            vl.append(int(lab[i, j]))
            vs.append(float(fac[i, j]))

    NX, NY = len(ix), len(iy)
    quads = []
    for a in range(NX - 1):
        for b in range(NY - 1):
            quads.append((a * NY + b, (a + 1) * NY + b, (a + 1) * NY + b + 1, a * NY + b + 1))

    def vid(a, b):
        return a * NY + b

    border = (
        [(a, 0) for a in range(NX)]
        + [(NX - 1, b) for b in range(1, NY)]
        + [(a, NY - 1) for a in range(NX - 2, -1, -1)]
        + [(0, b) for b in range(NY - 2, 0, -1)]
    )
    base = {}
    for (a, b) in border:
        v = verts[vid(a, b)]
        base[(a, b)] = len(verts)
        verts.append((v[0], v[1], 0.0))
        vl.append(0)
        vs.append(0.80)
    for t in range(len(border)):
        a0, a1 = border[t], border[(t + 1) % len(border)]
        quads.append((vid(*a0), base[a0], base[a1], vid(*a1)))
    quads.append((base[(0, 0)], base[(NX - 1, 0)], base[(NX - 1, NY - 1)], base[(0, NY - 1)]))
    return verts, quads, vl, vs


def label_colour(l, n_legs=10):
    """Map label id to RGB: clay, active stamp, or progressive groove colour."""
    if l == 1:
        return COL_STAMP
    if l >= 2:
        u = (l - 2) / float(max(n_legs - 1, 1))
        return _lerp_rgb(COL_GROOVE_LIGHT, COL_GROOVE_DARK, u)
    return COL_CLAY


def mesh_data(result, stride=1, smooth=0.0):
    """Single mesh with baked lighting + depth-highlighted crevice colours."""
    verts, quads, vl, vs = _grid_mesh(result, stride, smooth)
    top = float(result["P"]["thick"])
    G = result["P"].get("_grid") or grid_dims(result["P"])
    max_d = max(G["max_depth"], 1e-6)
    n_legs = max(len(result["legs"]), 1)

    cols = []
    for v, l, f in zip(verts, vl, vs):
        if l >= 2:
            leg_u = (l - 2) / float(max(n_legs - 1, 1))
            depth_u = max(0.0, min(1.0, (top - v[2]) / max_d))
            color_u = 0.75 * depth_u + 0.25 * leg_u
            c = _lerp_rgb(COL_GROOVE_LIGHT, COL_GROOVE_DARK, color_u)
            ao = 1.0 - 0.35 * depth_u
        else:
            c = label_colour(l, n_legs)
            ao = 1.0
        cols.append((
            min(int(c[0] * f * ao), 255),
            min(int(c[1] * f * ao), 255),
            min(int(c[2] * f * ao), 255),
        ))
    return verts, quads, cols


def stats(result):
    H = result["H"]
    res = result["slab"].res
    P = result["P"]
    G = P.get("_grid") or grid_dims(P)
    top = float(P["thick"])
    removed = float(np.clip(top - H, 0, None).sum() * res * res)
    added = float(np.clip(H - top, 0, None).sum() * res * res)
    return dict(
        grid="%dx%dx%d" % (G["N"], G["N"], G["nz_grid"]),
        items=len(result["imp"]),
        coverage_pct=P.get("_coverage", 0.0),
        removed_mm3=round(removed),
        rim_mm3=round(added),
        max_depth=round(float(top - H.min()), 2),
        cap_depth=round(G["max_depth"], 2),
        max_rim=round(float(H.max() - top), 2),
        event="%d/%d" % result["stage"],
    )


# ========================================== RHINO / GRASSHOPPER BUILDERS
def _to_rhino_mesh(verts, faces, cols):
    m = rg.Mesh()
    for v in verts:
        m.Vertices.Add(float(v[0]), float(v[1]), float(v[2]))
    for c in cols:
        m.VertexColors.Add(System.Drawing.Color.FromArgb(int(c[0]), int(c[1]), int(c[2])))
    for face in faces:
        if len(face) == 3:
            m.Faces.AddFace(int(face[0]), int(face[1]), int(face[2]))
        else:
            m.Faces.AddFace(
                int(face[0]), int(face[1]), int(face[2]), int(face[3])
            )
    m.Normals.ComputeNormals()
    m.Compact()
    return m


def _colored_tool_mesh(verts, faces, color):
    return _to_rhino_mesh(verts, faces, [color] * len(verts))


def _sphere_tool_mesh(center, radius, color, lat_count=12, lon_count=20):
    center = np.asarray(center, dtype=float)
    verts = [(center[0], center[1], center[2] + radius)]
    for i in range(1, lat_count):
        phi = 0.5 * math.pi - math.pi * i / float(lat_count)
        ring_radius = radius * math.cos(phi)
        z = center[2] + radius * math.sin(phi)
        for j in range(lon_count):
            theta = 2.0 * math.pi * j / float(lon_count)
            verts.append((
                center[0] + ring_radius * math.cos(theta),
                center[1] + ring_radius * math.sin(theta),
                z,
            ))

    south = len(verts)
    verts.append((center[0], center[1], center[2] - radius))
    faces = []
    first_ring = 1
    for j in range(lon_count):
        j_next = (j + 1) % lon_count
        faces.append((0, first_ring + j, first_ring + j_next))
    for ring in range(lat_count - 2):
        a = 1 + ring * lon_count
        b = a + lon_count
        for j in range(lon_count):
            j_next = (j + 1) % lon_count
            faces.append((a + j, b + j, b + j_next, a + j_next))
    last_ring = 1 + (lat_count - 2) * lon_count
    for j in range(lon_count):
        j_next = (j + 1) % lon_count
        faces.append((south, last_ring + j_next, last_ring + j))
    return _colored_tool_mesh(verts, faces, color)


def _cylinder_tool_mesh(start, axis, radius, length, color, sides=16):
    start = np.asarray(start, dtype=float)
    axis = np.asarray(axis, dtype=float)
    axis /= max(float(np.linalg.norm(axis)), 1e-12)
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(axis, reference))) > 0.95:
        reference = np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, reference)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    v = np.cross(axis, u)

    verts = []
    for offset in (0.0, float(length)):
        center = start + axis * offset
        for j in range(sides):
            theta = 2.0 * math.pi * j / float(sides)
            point = center + radius * (math.cos(theta) * u + math.sin(theta) * v)
            verts.append(tuple(point))
    start_center = len(verts)
    verts.append(tuple(start))
    end_center = len(verts)
    verts.append(tuple(start + axis * float(length)))

    faces = []
    for j in range(sides):
        j_next = (j + 1) % sides
        faces.append((j, j_next, sides + j_next, sides + j))
        faces.append((start_center, j_next, j))
        faces.append((end_center, sides + j, sides + j_next))
    return _colored_tool_mesh(verts, faces, color)


def _tube_tool_mesh(points, radius, color, sides=12):
    points = np.asarray(points, dtype=float)
    if len(points) < 3:
        return None

    verts = []
    count = len(points)
    for i, point in enumerate(points):
        tangent = points[(i + 1) % count] - points[(i - 1) % count]
        tangent /= max(float(np.linalg.norm(tangent)), 1e-12)
        reference = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(tangent, reference))) > 0.95:
            reference = np.array([1.0, 0.0, 0.0])
        u = np.cross(tangent, reference)
        u /= max(float(np.linalg.norm(u)), 1e-12)
        v = np.cross(tangent, u)
        for j in range(sides):
            theta = 2.0 * math.pi * j / float(sides)
            ring_point = point + radius * (math.cos(theta) * u + math.sin(theta) * v)
            verts.append(tuple(ring_point))

    faces = []
    for i in range(count):
        next_i = (i + 1) % count
        for j in range(sides):
            next_j = (j + 1) % sides
            faces.append((
                i * sides + j,
                i * sides + next_j,
                next_i * sides + next_j,
                next_i * sides + j,
            ))
    return _colored_tool_mesh(verts, faces, color)


def _build_active_tool_meshes(result):
    """Build vertex-colored meshes for the active stamp or pulled loop tool."""
    pose = tool_pose(result)
    if pose is None:
        return []
    top = float(result["P"]["thick"])
    if pose[0] == "ball":
        _, c, R, d = pose
        up = -np.asarray(d, dtype=float)
        up /= max(float(np.linalg.norm(up)), 1e-12)
        center = np.asarray(c, dtype=float)
        return [
            _sphere_tool_mesh(center, float(R), (82, 132, 100)),
            _cylinder_tool_mesh(
                center + up * float(R),
                up,
                max(1.0, 0.45 * float(R)),
                55.0,
                (132, 88, 52),
            ),
        ]

    _, px, py, tx, ty, hw, dd = pose
    loop_points, tip, axis, length = loop_tool_points(px, py, tx, ty, hw, dd, top)
    tip = np.asarray(tip, dtype=float)
    axis = np.asarray(axis, dtype=float)
    ferrule_start = tip + axis * length
    loop_mesh = _tube_tool_mesh(
        loop_points, LOOP_WIRE_RADIUS, (176, 184, 188)
    )
    return [
        loop_mesh,
        _cylinder_tool_mesh(ferrule_start, axis, 1.6, 14.0, (150, 158, 162)),
        _cylinder_tool_mesh(
            ferrule_start + axis * 14.0, axis, 2.8, 55.0, (132, 88, 52)
        ),
    ]


def _build_course_tool_solids(result, spacing=3.0, build_breps=False):
    """Build paths, stamp points, and optionally Brep substrate + swept tool solids."""
    P = result["P"]
    imp = result["imp"]
    legs = result["legs"]
    top = float(P["thick"])
    size = float(P["size"])

    pts = [rg.Point3d(float(q["pos"][0]), float(q["pos"][1]), top) for q in imp]
    paths = []
    for k in range(len(legs)):
        l_pts, _ = legs[k]
        paths.append(
            rg.PolylineCurve([rg.Point3d(float(p[0]), float(p[1]), top) for p in l_pts])
        )

    if not build_breps:
        return None, [], paths, pts

    substrate = rg.Brep.CreateFromBox(
        rg.BoundingBox(0.0, 0.0, 0.0, size, size, top)
    )

    imp_breps = []
    for q in imp:
        c1 = rg.Point3d(float(q["c_end"][0]), float(q["c_end"][1]), float(q["c_end"][2]))
        if q["travel"] > 1e-4:
            d = q["d"]
            c0 = rg.Point3d(
                c1.X - float(d[0]) * float(q["travel"]),
                c1.Y - float(d[1]) * float(q["travel"]),
                c1.Z - float(d[2]) * float(q["travel"]),
            )
            rail = rg.LineCurve(c0, c1)
            pipe = rg.Brep.CreatePipe(
                rail, float(q["R"]), False, rg.PipeCapMode.Round, True, 0.01, 0.01
            )
            imp_breps.append(pipe[0] if pipe else rg.Sphere(c1, float(q["R"])).ToBrep())
        else:
            imp_breps.append(rg.Sphere(c1, float(q["R"])).ToBrep())

    leg_breps = []
    sp = max(0.8, float(spacing))
    for k in range(len(legs)):
        samples = leg_samples(P, legs, k)
        stp = max(1, int(round(sp / (0.8 * float(P["res"])))))
        idx = list(range(0, len(samples), stp))
        if idx[-1] != len(samples) - 1:
            idx.append(len(samples) - 1)
        secs = []
        for i in idx:
            px, py, tx, ty, hw, dd, _ = samples[i]
            nx, ny = -ty, tx
            pp = [
                rg.Point3d(px + v * nx, py + v * ny, z)
                for (v, z) in u_profile(hw, dd, top)
            ]
            pp.append(pp[0])
            secs.append(rg.PolylineCurve(pp))
        loft = rg.Brep.CreateFromLoft(
            secs, rg.Point3d.Unset, rg.Point3d.Unset, rg.LoftType.Normal, False
        )
        if loft:
            b = loft[0]
            capped = b.CapPlanarHoles(0.01)
            leg_breps.append(capped if capped else b)

    tools = []
    for kind, k in event_list(len(imp)):
        if kind == "imp" and k < len(imp_breps):
            tools.append(imp_breps[k])
        elif kind == "leg" and k < len(leg_breps):
            tools.append(leg_breps[k])

    return substrate, tools, paths, pts


# ============================================== SINGLE GH ENTRY POINT
def simulate_clay_snake(
    grid_size=10,
    seed=7,
    depth_inc=0.5,
    stamp_angle=15.0,
    plasticity=0.5,
    t=0.5,
    show_tool=True,
    res=0.30,
    build_breps=False,
):
    """
    Single Grasshopper entry point: builds clay relief mesh, wooden frame,
    active pulled tool / tilted stamp, paths, stamp points, Head/Tail, and
    optional Brep tool solids.

    Returns a 10-tuple:
        (clay, frame, tool, substrate, tools, paths, pts, head_pt, tail_pt, status)
    """
    if not _HAS_RHINO:
        raise RuntimeError(
            "simulate_clay_snake requires Rhino.Geometry (run inside Rhino/Grasshopper, "
            "or call build() / mesh_data() for headless numpy testing)."
        )

    try:
        P = dict(
            res=0.30 if res is None else max(0.15, float(res)),
            grid_size=10 if grid_size is None else int(round(float(grid_size))),
            depth_inc=0.5 if depth_inc is None else max(0.0, float(depth_inc)),
            stamp_angle=15.0 if stamp_angle is None else max(0.0, min(70.0, float(stamp_angle))),
            plasticity=0.5 if plasticity is None else max(0.0, min(1.0, float(plasticity))),
            seed=7 if seed is None else int(round(float(seed))),
        )
        prog = 0.5 if t is None else t
        show_t = True if show_tool is None else bool(show_tool)
        mk_breps = False if build_breps is None else bool(build_breps)

        result = build(P, prog)

        verts, quads, cols = mesh_data(result, stride=2, smooth=0.35)
        clay = _to_rhino_mesh(verts, quads, cols)

        fv, fq, fc = frame_mesh_data(result["P"])
        frame = _to_rhino_mesh(fv, fq, fc)

        tool = _build_active_tool_meshes(result) if show_t else []
        substrate, tools, paths, pts = _build_course_tool_solids(
            result, spacing=3.0, build_breps=mk_breps
        )

        top = float(result["P"]["thick"])
        head_pt = rg.Point3d(float(result["head"][0]), float(result["head"][1]), top)
        tail_pt = rg.Point3d(float(result["tail"][0]), float(result["tail"][1]), top)

        status = "%s\n%s  valid=%s  %s" % (
            VERSION, result["stage"], clay.IsValid, stats(result)
        )
        if result["progress_hint"]:
            status += "\n" + result["progress_hint"]
        return clay, frame, tool, substrate, tools, paths, pts, head_pt, tail_pt, status
    except Exception:
        return None, None, [], None, [], [], [], None, None, traceback.format_exc()
