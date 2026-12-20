"""Clay relief - volumetric clay slab with two fabrication techniques.

Group 5 "Serpentine Impressions" (CDF1 Assignment 4).

Representation chain
    curves / points  ->  tool solids  ->  VOLUMETRIC clay grid  ->  mesh
    (snake path,        (ball stamp,      (bool array x,y,z:       (for render
     food positions)     U-profile loop    True = clay)             and slides)
                         tool, swept)

Techniques
    IMPACT  (point / vector toolpath): ball tool pressed down at each food.
    CARVING (curve toolpath):          U-profile loop tool swept along the
                                       snake path from head to food.
Both are Boolean differences on the voxel grid. The clay behaviour
(plasticity) is added on top: displaced clay forms a rim, soft clay slumps,
dry clay tears at the cut edges.

Needs only numpy (Rhino 8:  # r: numpy  at the top of the GH script).
"""
import math
import random
import numpy as np

VERSION = "v11 wooden frame, v10 loop tool display, v9 no bulge at entry, baked shading, angled ramp 65deg, widths 5-8.7, depth 2.5-5.5"

DEFAULTS = dict(
    size=100.0,          # mm, inner box 100 x 100
    thick=18.0,          # mm, clay thickness (15-20)
    res=0.25,            # mm, voxel size
    plasticity=0.5,      # 0 dry/stiff ... 1 very soft  (medium)
    seed=7,
    groove_w0=5.0,       # mm, loop-tool width of the first stroke
    groove_dw=0.9,       # mm, width gained per food eaten
    groove_d0=2.5,       # mm, depth of the first stroke
    groove_dd=1.0,       # mm, depth gained per food (heavier snake presses deeper)
    attack_deg=10.0,     # tool angle of attack (0-15)
    tilt_deg=65.0,       # angle of the two angled holes from vertical
    wave=5.0,            # mm, sideways wave of the snake path
    sigma0=0.066,        # N/mm2 clay strength constant: sigma = sigma0 * (1.3 - plasticity)
)

# The five impacts in story order (x, y in mm, ball diameter in mm, force in N)
#   hole  = angled impact: the snake comes out of it / goes back into it
#   food  = vertical impact, ball gets bigger every time
LAYOUT = [
    dict(name="start hole", kind="hole", pos=(80.0, 20.0), dia=10.0, force=12.0),
    dict(name="food 1 small", kind="food", pos=(70.0, 83.0), dia=8.0, force=4.0),
    dict(name="food 2 medium", kind="food", pos=(51.0, 17.0), dia=12.0, force=9.0),
    dict(name="food 3 big", kind="food", pos=(30.0, 83.0), dia=16.0, force=16.0),
    dict(name="end hole", kind="hole", pos=(15.0, 20.0), dia=15.0, force=30.0),
]
# headings (unit vectors) with which the head arrives at / leaves each impact
ARRIVE = {1: (-0.80, 0.55), 2: (-0.80, -0.55), 3: (-0.80, 0.55), 4: (-0.15, -1.0)}
LEAVE = {0: (-0.10, 1.0), 1: (-0.45, -0.90), 2: (-0.45, 0.90), 3: (-0.45, -0.90)}
# side of the dent where the head leaves (unit vector from the food centre)
EXIT_SIDE = {1: (-0.80, -0.40), 2: (-0.80, 0.40), 3: (-0.80, -0.40)}

# U profile of the loop tool: superellipse exponent (high = flat floor, steep walls)
PROFILE_N = 8

# vertex colours (R, G, B)
COL_CLAY = (186, 180, 172)
COL_GROOVES = [(168, 176, 184), (140, 150, 162), (112, 124, 140), (86, 98, 116)]
COL_GROOVE = COL_GROOVES[0]
COL_STAMP = (112, 96, 90)


# ---------------------------------------------------------------- helpers
def _blur(a, sigma_cells):
    """Separable gaussian blur with edge padding (no scipy needed)."""
    if sigma_cells < 0.3:
        return a
    m = int(math.ceil(3 * sigma_cells))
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


class ClaySlab(object):
    """Volumetric clay bed: vox[x, y, z] is True where there is clay."""

    def __init__(self, size, thick, res):
        self.res = res
        self.nx = self.ny = int(round(size / res))
        self.nz = int(round((thick + 8.0) / res))   # headroom for rims
        self.size = size
        self.top0 = thick
        self.vox = np.zeros((self.nx, self.ny, self.nz), dtype=bool)
        kmax = int(round(thick / res))
        self.vox[:, :, :kmax] = True
        self.xs = (np.arange(self.nx) + 0.5) * res
        self.ys = (np.arange(self.ny) + 0.5) * res
        self.zs = (np.arange(self.nz) + 0.5) * res
        self.label = np.zeros((self.nx, self.ny), dtype=np.uint8)  # 1 stamp 2 groove

    def height(self):
        return self.vox.sum(axis=2) * self.res

    def set_height(self, h):
        self.vox = self.zs[None, None, :] < h[:, :, None]

    def boolean_difference(self, floor):
        """Remove every voxel above the tool surface `floor` (x,y -> z)."""
        self.vox &= self.zs[None, None, :] < floor[:, :, None]


# ---------------------------------------------------------------- tools
def _tool_floor(slab, samples, top, ball=None):
    """Swept tool solid -> lowest z of the tool in every column.

    samples: list of (px, py, tx, ty, half_width, depth, elong)
    The loop tool has a U profile (superellipse exponent 3): flat-ish
    bottom, steep sides. `elong` stretches the footprint along the stroke
    direction - this is how the angle of attack enters (1/cos).
    """
    res = slab.res
    floor = np.full((slab.nx, slab.ny), np.inf)
    X = slab.xs[:, None]
    Y = slab.ys[None, :]
    for (px, py, tx, ty, hw, d, el) in samples:
        reach = hw * max(el, 1.0) + res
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
        r = np.sqrt((u / el) ** 2 + v ** 2) / hw
        inside = r < 1.0
        zb = np.full(r.shape, np.inf)
        rr = np.where(inside, r, 0.0)
        zb = np.where(inside, top - d * (1.0 - rr ** PROFILE_N) ** (1.0 / PROFILE_N), np.inf)
        sub = floor[i0:i1, j0:j1]
        np.minimum(sub, zb, out=sub)
    return floor


def _ball_floor(slab, cx, cy, rc, depth, top):
    """Ball tool pressed vertically: sphere bottom surface."""
    R = (rc * rc + depth * depth) / (2.0 * depth)
    zc = top - depth + R
    X = slab.xs[:, None]
    Y = slab.ys[None, :]
    r2 = (X - cx) ** 2 + (Y - cy) ** 2
    ok = r2 < rc * rc
    return np.where(ok, zc - np.sqrt(np.maximum(R * R - r2, 0.0)), np.inf)


# ---------------------------------------------------------------- material
def _apply_clay_response(slab, before, kind, plasticity, rim_w, rng, label=2, push=None):
    """Displaced clay -> rim, soft clay -> slump, dry clay -> tearing."""
    res = slab.res
    after = slab.height()
    removed = np.clip(before - after, 0.0, None)
    cut = removed > 1e-6
    if not cut.any():
        return
    p = plasticity
    # 1) rim: part of the removed volume is pushed up next to the cut.
    #    impact displaces/compacts clay -> bigger rim than carving
    rim_frac = (0.20 + 0.50 * p) if kind == "stamp" else (0.03 + 0.10 * p)
    A = cut.astype(float)
    ring = _blur(A, rim_w / res) * (~cut)
    ring = np.where(ring > 0.02, ring, 0.0)
    if push is not None and cut.any():
        # angled impact: the tool comes in from behind, so the displaced clay
        # is pushed ahead (and to the sides); no bulge at the entry end
        X = slab.xs[:, None]
        Y = slab.ys[None, :]
        cx = float(np.mean(np.broadcast_to(X, cut.shape)[cut]))
        cy = float(np.mean(np.broadcast_to(Y, cut.shape)[cut]))
        proj = (X - cx) * push[0] + (Y - cy) * push[1]
        half = float(np.max(np.abs(proj[cut]))) + 1e-6
        u = np.clip((proj / half + 0.8) / 1.0, 0.0, 1.0)
        ring = ring * (0.0 + u * u * (3 - 2 * u))
    if ring.sum() > 0:
        vol = rim_frac * removed.sum()
        rim = ring * (vol / ring.sum())
    else:
        rim = np.zeros_like(after)
    h = after + rim
    # 2) slump: soft clay relaxes, the wall steepness drops
    sl = (0.15 + 0.9 * p) if kind == "stamp" else (0.04 + 0.30 * p)
    h = _blur(h, sl / res)
    # 3) tearing: dry clay breaks at the edge of the cut
    edge = np.clip(4.0 * _blur(A, 0.8 / res) * (1.0 - _blur(A, 0.8 / res)), 0, 1)
    noise = _blur(rng.standard_normal(h.shape), 1.0 / res) * 3.0
    h = h + (1.0 - p) * 0.55 * edge * noise
    h = np.clip(h, 0.0, slab.vox.shape[2] * res - res)
    slab.set_height(h)
    changed = cut | (edge > 0.5)
    slab.label[cut] = label



def _ball_sweep_floor(slab, c_end, R, d, travel, top):
    """Ball tool pushed along direction d (unit, pointing down) and stopped at
    c_end. The tool solid is the swept ball (a capsule); for a vertical push
    it is just a ball. Returns the lowest z of the tool in every column."""
    res = slab.res
    floor = np.full((slab.nx, slab.ny), np.inf)
    c_end = np.asarray(c_end, float)
    d = np.asarray(d, float)
    for tau in np.arange(0.0, travel + 0.5 * res, 0.7 * res):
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


# ---------------------------------------------------------------- impacts
def impact_params(P, k):
    """Ball tool of impact k: radius, penetration depth, surface radius,
    push direction, final centre. depth = force / (2 pi R sigma): the same
    force goes deeper in softer clay and shallower with a bigger ball.

    Angled impact (hole): the ball is pushed obliquely (tilt from vertical)
    toward the tail of the snake, so its lowest point slides from the
    surface down to depth sv along the push direction - a ramp that
    gets deeper toward the tail. The snake joins at the shallow end.
    """
    it = LAYOUT[k]
    R = 0.5 * it["dia"]
    sigma = P["sigma0"] * (1.3 - float(P["plasticity"]))
    s = it["force"] / (2.0 * math.pi * R * sigma)
    top = P["thick"]
    if it["kind"] == "hole":
        th = math.radians(P["tilt_deg"])
        s = min(s, 0.8 * R)                               # vertical depth at the deep end
        push_h = np.array([0.0, -1.0])                    # ball moves toward the tail (south)
        d = np.array([math.sin(th) * push_h[0], math.sin(th) * push_h[1], -math.cos(th)])
        sv = s
        travel = sv / math.cos(th) + 0.2 * R              # distance along the push
        hl = 0.5 * sv * math.tan(th)                      # half of the ramp length
    else:
        th = 0.0
        s = min(s, 0.9 * R)
        d = np.array([0.0, 0.0, -1.0])
        push_h = np.array([0.0, 0.0])
        sv = s
        travel = 0.0
        hl = 0.0
    rc = math.sqrt(max(2 * R * sv - sv * sv, 0.01))       # footprint radius at the surface
    pos = np.array(it["pos"], float)
    c_end = np.array([pos[0] + push_h[0] * hl, pos[1] + push_h[1] * hl, top - sv + R])
    return dict(R=R, depth=s, vdepth=sv, rc=rc, d=d, c_end=c_end, hl=hl,
                travel=travel, pos=pos, tilt=th, kind=it["kind"])


def _bezier(p0, p1, p2, p3, n):
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1
            + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3)


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def plan(params):
    """Game logic in curves only: impacts, and the four snake legs.

    The head leaves the start hole, is led to each food in turn, stops at
    the edge of the dent (so dent and groove stay readable), eats it,
    leaves on the other side of the dent and goes on. Each leg is a smooth
    S-curve (cubic Bezier whose end tangents are the head headings).
    """
    P = dict(DEFAULTS)
    P.update(params or {})
    rng = np.random.default_rng(int(P["seed"]))
    imp = [impact_params(P, k) for k in range(len(LAYOUT))]
    n_leg = len(LAYOUT) - 1
    step = P["res"] * 0.8
    legs = []
    for k in range(n_leg):
        hw_k = 0.5 * (P["groove_w0"] + P["groove_dw"] * k)
        a, b = imp[k], imp[k + 1]
        # start of the leg
        if k == 0:
            hs = _unit(LEAVE[0])
            S = a["pos"] + hs * (a["rc"] * 0.8 + a["hl"])
        else:
            u = _unit(EXIT_SIDE[k])
            hs = _unit(LEAVE[k])
            S = a["pos"] + u * (a["rc"] + 0.9 * hw_k)
        # end of the leg
        he = _unit(ARRIVE[k + 1])
        if b["kind"] == "food":
            E = b["pos"] - he * (b["rc"] + 0.9 * hw_k)
        else:
            E = b["pos"] - he * (b["rc"] * 0.8 + b["hl"])
        L = np.linalg.norm(E - S)
        chord = (E - S) / L
        nrm = np.array([-chord[1], chord[0]])
        sgn = 1.0 if k % 2 == 0 else -1.0
        amp = P["wave"] * (0.85 + 0.3 * rng.random()) * sgn
        p1 = S + hs * L * 0.33 + nrm * amp
        p2 = E - he * L * 0.33 - nrm * amp
        pts = _bezier(S, p1, p2, E, max(int(L * 2.5 / step), 20))
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        sa = np.concatenate([[0], np.cumsum(seg)])
        m = max(int(sa[-1] / step), 6)
        ss = np.linspace(0, sa[-1], m)
        pts = np.stack([np.interp(ss, sa, pts[:, 0]), np.interp(ss, sa, pts[:, 1])], axis=1)
        tang = np.gradient(pts, axis=0)
        tang /= np.linalg.norm(tang, axis=1)[:, None] + 1e-12
        legs.append((pts, tang))
    return P, imp, legs


def leg_samples(P, legs, k, m=None, elong=1.0, f=1.0):
    """Tool samples (px, py, tx, ty, half_width, depth, elong) of leg k.

    Width and depth belong to the snake size after k foods (heavier snake
    -> wider and deeper groove); a smooth blend over the first 20 % of the
    leg avoids a jump. The tool lifts at both ends. Used by the voxel
    carving and by the Brep tool solids, so all representations get the
    same stroke.
    """
    pts, tang = legs[k]
    if m is None:
        m = len(pts)
    hw_k = 0.5 * (P["groove_w0"] + P["groove_dw"] * k)
    d_k = P["groove_d0"] + P["groove_dd"] * k
    if k > 0:
        hw_p = 0.5 * (P["groove_w0"] + P["groove_dw"] * (k - 1))
        d_p = P["groove_d0"] + P["groove_dd"] * (k - 1)
    else:
        hw_p, d_p = hw_k, d_k
    out = []
    for i in range(m):
        s = i / max(len(pts) - 1, 1)
        b = min(s / 0.2, 1.0)
        b = b * b * (3 - 2 * b)
        hw = hw_p + (hw_k - hw_p) * b
        d = d_p + (d_k - d_p) * b
        tl = min(s / 0.06, (1 - s) / 0.04 if f >= 1 else 1.0, 1.0)
        d *= 0.35 + 0.65 * max(tl, 0.0)
        out.append((float(pts[i][0]), float(pts[i][1]), float(tang[i][0]),
                    float(tang[i][1]), float(hw), float(d), elong))
    return out


def u_profile(hw, d, top, n=12, up=6.0):
    """Closed U-shaped tool cross-section as (v, z) points (v across the stroke)."""
    vs = [(-hw + 2.0 * hw * i / n) for i in range(n + 1)]
    low = [(v, top - d * (1.0 - min(abs(v) / hw, 1.0) ** PROFILE_N) ** (1.0 / PROFILE_N)) for v in vs]
    return [(-hw, top + up)] + low + [(hw, top + up)]


def tool_pose(result):
    """Pose of the tool at the current step, for display.

    ('ball', centre, radius, push_dir)            impact (ball + handle)
    ('loop', x, y, tx, ty, half_width, depth)     carving (loop tool at the head)
    """
    last = result.get("last")
    if last is None:
        return None
    kind, k, f = last
    P = result["P"]
    if kind == "imp":
        q = result["imp"][k]
        c = q["c_end"].copy()
        if f < 1.0:
            c = c - q["d"] * (q["travel"] + 3.0 * q["R"]) * (1.0 - f)
        return ("ball", c, q["R"], q["d"])
    legs = result["legs"]
    pts, tang = legs[k]
    m = max(int(len(pts) * f), 2)
    sm = leg_samples(P, legs, k, m, 1.0, f)[-1]
    return ("loop", sm[0], sm[1], sm[2], sm[3], sm[4], sm[5])


def loop_tool_points(px, py, tx, ty, hw, dd, top, tilt_deg=35.0, n=14):
    """Teardrop wire loop of the clay carving tool, for display.

    The loop lies in a plane that rises backwards from the cutting tip at
    tilt_deg (the tool is held leaning back). Its round leading end has the
    width of the groove (2 hw) and it narrows toward the handle.
    Returns (outline points [(x,y,z)], tip, axis, length): `axis` is the unit
    vector from the tip along the loop toward the handle (back and up).
    """
    phi = math.radians(tilt_deg)
    a = (-tx * math.cos(phi), -ty * math.cos(phi), math.sin(phi))   # back and up
    c = (-ty, tx, 0.0)                                               # across the stroke
    tip = (px, py, top - dd)
    L = 5.0 * hw
    prof = []                                  # (s, half width) from the tip to the handle
    for i in range(n + 1):                     # round leading end (half circle, radius hw)
        ang = math.pi * i / (2 * n)
        prof.append((hw - hw * math.cos(ang), hw * math.sin(ang)))
    for i in range(1, n + 1):                  # straight taper to the ferrule
        u = i / float(n)
        prof.append((hw + (L - hw) * u, hw + (0.28 * hw - hw) * u))
    pts_r = [(s, w) for (s, w) in prof]
    pts_l = [(s, -w) for (s, w) in reversed(prof[1:])]
    out = []
    for (s, w) in pts_r + pts_l:
        out.append((tip[0] + a[0] * s + c[0] * w, tip[1] + a[1] * s + c[1] * w,
                    tip[2] + a[2] * s + c[2] * w))
    return out, tip, a, L


COL_WOOD = (178, 140, 96)


def frame_mesh_data(P, wall=8.0, height=24.0):
    """Wooden frame around the clay slab (inner opening = slab size).

    Four bars (top and sides, no bottom face), every face with its own
    vertices so the baked shading is flat per face.
    Returns (verts, quads, colours).
    """
    S = float(P["size"])
    w = float(wall)
    H = float(height)
    bars = [(-w, -w, S + w, 0.0),          # front bar  (x0, y0, x1, y1)
            (-w, S, S + w, S + w),         # back bar
            (-w, 0.0, 0.0, S),             # left bar
            (S, 0.0, S + w, S)]            # right bar
    verts, quads, cols = [], [], []

    def face(pts, f):
        base = len(verts)
        verts.extend(pts)
        quads.append((base, base + 1, base + 2, base + 3))
        c = (min(int(COL_WOOD[0] * f), 255), min(int(COL_WOOD[1] * f), 255),
             min(int(COL_WOOD[2] * f), 255))
        cols.extend([c] * 4)

    for (x0, y0, x1, y1) in bars:
        face([(x0, y0, H), (x1, y0, H), (x1, y1, H), (x0, y1, H)], 1.00)       # top
        face([(x0, y0, 0), (x1, y0, 0), (x1, y0, H), (x0, y0, H)], 0.80)       # -y side
        face([(x1, y1, 0), (x0, y1, 0), (x0, y1, H), (x1, y1, H)], 0.70)       # +y side
        face([(x0, y1, 0), (x0, y0, 0), (x0, y0, H), (x0, y1, H)], 0.85)       # -x side
        face([(x1, y0, 0), (x1, y1, 0), (x1, y1, H), (x1, y0, H)], 0.75)       # +x side
    return verts, quads, cols


def event_list(n_imp):
    """Story order: impact 0, impact 1, leg 0, impact 2, leg 1, ..."""
    ev = [("imp", 0), ("imp", 1), ("leg", 0)]
    for k in range(2, n_imp):
        ev += [("imp", k), ("leg", k - 1)]
    return ev


# ---------------------------------------------------------------- build
def build(params=None, progress=1.0):
    """Run the process (or part of it: progress 0..1) on the voxel clay.

    Returns dict(H, label, slab, imp, legs, P, heads, stage).
    """
    P, imp, legs = plan(params)
    slab = ClaySlab(P["size"], P["thick"], P["res"])
    rng = np.random.default_rng(int(P["seed"]) + 1)
    top = P["thick"]
    p = float(P["plasticity"])
    elong = 1.0 / max(math.cos(math.radians(P["attack_deg"])), 0.5)
    events = event_list(len(imp))
    total = len(events)
    x = max(0.0, min(1.0, progress)) * total
    done = int(x)
    frac = x - done
    if progress >= 1.0:
        done, frac = total, 0.0
    heads = []
    last = None
    for ev_i, (kind, k) in enumerate(events):
        if ev_i > done or (ev_i == done and frac <= 0):
            break
        f = 1.0 if ev_i < done else frac
        last = (kind, k, f)
        before = slab.height()
        if kind == "imp":
            q = imp[k]
            c = q["c_end"].copy()
            # press the ball in: the centre moves along d, only f of the way
            c = c - q["d"] * (q["travel"] + 3.0 * q["R"]) * (1.0 - f) if f < 1.0 else c
            fl = _ball_sweep_floor(slab, c, q["R"], q["d"], q["travel"] * f, top)
            slab.boolean_difference(fl)
            _apply_clay_response(slab, before, "stamp", p, 1.4, rng, label=1,
                                 push=(0.0, -1.0) if q["kind"] == "hole" else None)
        else:
            pts, tang = legs[k]
            m = max(int(len(pts) * f), 2)
            samples = leg_samples(P, legs, k, m, elong, f)
            fl = _tool_floor(slab, samples, top)
            slab.boolean_difference(fl)
            _apply_clay_response(slab, before, "leg", p, 0.6, rng, label=2 + k)
            heads.append(pts[m - 1])
    return dict(H=slab.height(), label=slab.label, slab=slab, imp=imp,
                legs=legs, P=P, heads=heads, stage=(done, total), last=last)


# ---------------------------------------------------------------- mesh data
def _grid_mesh(result, stride=1, smooth=0.0):
    """Closed slab mesh from the clay height: top surface + walls + base.

    Returns (verts, quads, vlabel): (x,y,z) tuples, 4-index quads and one
    label per vertex (0 clay, 1 impact, 2.. groove of stroke k).
    `smooth` (mm) lightly rounds the 0.25 mm voxel steps for display.
    """
    H = result["H"]
    lab = result["label"]
    res = result["slab"].res
    if smooth > 0:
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
    Lx, Ly, Lz = -0.45, 0.45, 0.77                         # light from the upper left
    ndl = np.clip((-gx * Lx - gy * Ly + Lz) / nrm, 0.0, 1.0)
    fac = 0.30 + 0.85 * ndl                                # baked shading, flat = 0.95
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
    border = ([(a, 0) for a in range(NX)] + [(NX - 1, b) for b in range(1, NY)]
              + [(a, NY - 1) for a in range(NX - 2, -1, -1)]
              + [(0, b) for b in range(NY - 2, 0, -1)])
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


def label_colour(l):
    if l == 1:
        return COL_STAMP
    if l >= 2:
        return COL_GROOVES[min(l - 2, len(COL_GROOVES) - 1)]
    return COL_CLAY


def mesh_data(result, stride=1, smooth=0.0):
    """One mesh with vertex colours, lighting baked in: (verts, quads, colours).
    Shows depth in any preview, no material or Custom Preview needed."""
    verts, quads, vl, vs = _grid_mesh(result, stride, smooth)
    cols = []
    for l, f in zip(vl, vs):
        c = label_colour(l)
        cols.append((min(int(c[0] * f), 255), min(int(c[1] * f), 255), min(int(c[2] * f), 255)))
    return verts, quads, cols


def mesh_parts(result, stride=2, smooth=0.4):
    """Mesh split by material: lit, separately coloured parts.

    Returns a list of (label, colour, verts, quads); every part has its own
    vertex list (only what its quads use). Label 0 clay (with walls and base),
    1 impacts, 2.. groove of stroke k. Show them with Custom Preview and one
    colour each, so Rhino lights them and the depth reads.
    """
    verts, quads, vl, vs = _grid_mesh(result, stride, smooth)
    groups = {}
    for q in quads:
        l = max(vl[q[0]], vl[q[1]], vl[q[2]], vl[q[3]])
        groups.setdefault(l, []).append(q)
    parts = []
    for l in sorted(groups):
        used = {}
        vv, qq = [], []
        for q in groups[l]:
            nq = []
            for i in q:
                if i not in used:
                    used[i] = len(vv)
                    vv.append(verts[i])
                nq.append(used[i])
            qq.append(tuple(nq))
        parts.append((l, label_colour(l), vv, qq))
    return parts


def stats(result):
    H = result["H"]
    res = result["slab"].res
    top = result["P"]["thick"]
    removed = float(np.clip(top - H, 0, None).sum() * res * res)
    added = float(np.clip(H - top, 0, None).sum() * res * res)
    return dict(removed_mm3=round(removed), rim_mm3=round(added),
                max_depth=round(float(top - H.min()), 2),
                max_rim=round(float(H.max() - top), 2),
                event="%d/%d" % result["stage"])
