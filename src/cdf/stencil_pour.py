"""Sand poured through a ring stencil: 2D side-view grain simulation (cross-section
through the centre of the sun).

Process (what we do with real sand):
  1. A stencil with concentric ring slits is held at a height above the ground.
  2. Sand is poured through the slits and piles up under each slit.
  3. The stencil is lifted away: the piles slump to the repose angle of dry sand.
  4. The final pile profile is revolved around the sun centre -> concentric ridges.

Units: millimetres on the A4 sheet. Position-based grain solver with friction.
State lives in a plain dict, so a Grasshopper Timer can call step() repeatedly.
"""

import math
import random

GRAVITY = 9810.0          # mm/s^2
DT = 1.0 / 1000.0
SOLVER_ITERATIONS = 6


def new_state(hole_width=20.0, ring_radius=34.0, ring_width=4.5, stencil_height=5.0,
              grain_radius=0.33, grains_per_mm=12.0, friction=1.0, seed=1, scale=3.0):
    """Sun stencil in cross-section: one big hole in the centre + one ring slit
    (the ring shows up twice, at y = -ring_radius and +ring_radius).
    All sizes are in sheet millimetres; the grains are simulated `scale` times larger
    (sand piles look the same at any scale) and profile() scales back."""
    k = scale
    hole_width, ring_radius, ring_width, stencil_height, grain_radius = (
        hole_width * k, ring_radius * k, ring_width * k, stencil_height * k, grain_radius * k)
    slits = [(-ring_radius, ring_width), (0.0, hole_width), (ring_radius, ring_width)]
    y_max = ring_radius + 18.0 * k
    solids = []
    edge = -y_max
    for c, w in slits:
        if c - w * 0.5 > edge:
            solids.append((edge, c - w * 0.5))
        edge = c + w * 0.5
    if y_max > edge:
        solids.append((edge, y_max))
    quota = [int(grains_per_mm * w / k) for _, w in slits]
    return {
        "scale": k, "R": grain_radius, "mu": friction, "rng": random.Random(int(seed)),
        "centres": [c for c, _ in slits], "widths": [w for _, w in slits], "solids": solids,
        "H": stencil_height, "plate_t": 2.0 * k / 3.0, "plate_dz": 0.0, "plate_on": True,
        "y": [], "z": [], "py": [], "pz": [], "vy": [], "vz": [],
        "released": 0, "target": sum(quota), "quota": quota,
        "slit_count": [0] * len(slits),
        "stage": "pouring", "tick": 0, "calm": 0, "finished": False,
        "y_max": y_max,
    }


def _add_grain(s, y, z):
    s["y"].append(y); s["z"].append(z)
    s["py"].append(y); s["pz"].append(z)
    s["vy"].append(0.0); s["vz"].append(-200.0)


def _release(s):
    """One grain from each funnel above the slits, every few steps."""
    if s["tick"] % 3 != 0:
        return
    R = s["R"]
    z0 = s["H"] + s["plate_dz"] + 5.0
    for idx, c in enumerate(s["centres"]):
        if s["slit_count"][idx] >= s["quota"][idx]:
            continue
        span = s["widths"][idx] * 0.5 - 1.3 * R
        y = c + s["rng"].uniform(-span, span)
        if any((y - s["y"][k]) ** 2 + (z0 - s["z"][k]) ** 2 < 4.4 * R * R
               for k in range(len(s["y"]) - 1, max(-1, len(s["y"]) - 60), -1)):
            continue
        _add_grain(s, y, z0)
        s["slit_count"][idx] += 1
        s["released"] += 1


def _hold_friction(dy, dz, nx, nz, depth, mu):
    """Static/kinetic friction on a displacement (dy, dz) at a contact.
    Returns the tangential correction to subtract."""
    dn = dy * nx + dz * nz
    ty, tz = dy - dn * nx, dz - dn * nz
    tl = math.hypot(ty, tz)
    if tl < 1e-12:
        return 0.0, 0.0
    f = 1.0 if tl < mu * depth else (mu * depth) / tl
    return ty * f, tz * f


def _plate_rects(s):
    if not s["plate_on"]:
        return []
    top = s["H"] + s["plate_dz"]
    bot = top - s["plate_t"]
    return [(a, b, bot, top) for a, b in s["solids"]]


def _solve(s):
    R, mu = s["R"], s["mu"]
    y, z, py, pz = s["y"], s["z"], s["py"], s["pz"]
    n = len(y)
    rects = _plate_rects(s)
    d2 = 2.0 * R
    for _ in range(SOLVER_ITERATIONS):
        # ground
        for i in range(n):
            if z[i] < R:
                depth = R - z[i]
                z[i] = R
                fy, _fz = _hold_friction(y[i] - py[i], 0.0, 0.0, 1.0, depth, mu)
                y[i] -= fy
        # stencil plate (solid rectangles)
        for a, b, lo, hi in rects:
            for i in range(n):
                cy = min(max(y[i], a), b)
                cz = min(max(z[i], lo), hi)
                dy, dz = y[i] - cy, z[i] - cz
                dist = math.hypot(dy, dz)
                if dist < R:
                    if dist < 1e-9:           # centre inside the plate: push up
                        y[i], z[i] = y[i], hi + R
                        continue
                    k = (R - dist) / dist
                    y[i] += dy * k
                    z[i] += dz * k
        # grain-grain contacts (spatial hash)
        cells = {}
        for i in range(n):
            cells.setdefault((int(y[i] // d2), int(z[i] // d2)), []).append(i)
        for (cy, cz), members in cells.items():
            for oy in (-1, 0, 1):
                for oz in (-1, 0, 1):
                    other = cells.get((cy + oy, cz + oz))
                    if not other:
                        continue
                    for i in members:
                        for j in other:
                            if j <= i:
                                continue
                            dy, dz = y[j] - y[i], z[j] - z[i]
                            dist2 = dy * dy + dz * dz
                            if dist2 >= d2 * d2 or dist2 < 1e-18:
                                continue
                            dist = math.sqrt(dist2)
                            nx_, nz_ = dy / dist, dz / dist
                            depth = d2 - dist
                            push = 0.5 * depth
                            y[i] -= nx_ * push; z[i] -= nz_ * push
                            y[j] += nx_ * push; z[j] += nz_ * push
                            rdy = (y[j] - py[j]) - (y[i] - py[i])
                            rdz = (z[j] - pz[j]) - (z[i] - pz[i])
                            fy, fz = _hold_friction(rdy, rdz, nx_, nz_, depth, mu)
                            y[i] += 0.5 * fy; z[i] += 0.5 * fz
                            y[j] -= 0.5 * fy; z[j] -= 0.5 * fz


def step(s, substeps=6):
    """Advance the simulation by some substeps; manages the pouring/lifting stages."""
    if s["finished"]:
        return
    for _ in range(substeps):
        s["tick"] += 1
        if s["stage"] == "pouring":
            _release(s)
            if s["released"] >= s["target"]:
                s["stage"] = "filled"
                s["stage_tick"] = s["tick"]
        elif s["stage"] == "filled" and s["tick"] - s["stage_tick"] > 200:
            s["stage"] = "lifting"
            s["stage_tick"] = s["tick"]
        elif s["stage"] == "lifting":
            s["plate_dz"] += 180.0 * DT                    # stencil rises
            if s["plate_dz"] > 3.0 * s["H"] + 20.0:
                s["plate_on"] = False
                s["stage"] = "settling"
                s["stage_tick"] = s["tick"]

        n = len(s["y"])
        for i in range(n):
            s["py"][i], s["pz"][i] = s["y"][i], s["z"][i]
            s["vz"][i] -= GRAVITY * DT
            s["y"][i] += s["vy"][i] * DT
            s["z"][i] += s["vz"][i] * DT
        _solve(s)
        fastest = 0.0
        for i in range(n):
            s["vy"][i] = (s["y"][i] - s["py"][i]) / DT * 0.995
            s["vz"][i] = (s["z"][i] - s["pz"][i]) / DT * 0.995
            fastest = max(fastest, abs(s["vy"][i]) + abs(s["vz"][i]))
        if s["stage"] == "settling":
            s["calm"] = s["calm"] + 1 if fastest < 25.0 else 0
            if s["calm"] > 120 or s["tick"] - s["stage_tick"] > 6000:
                s["finished"] = True
                s["stage"] = "finished"
                return


def profile(s, bin_mm=1.0):
    """Top surface of the sand in SHEET mm: list of (y, height), left to right."""
    R = s["R"]
    lo, hi = -s["y_max"], s["y_max"]
    nb = int((hi - lo) / bin_mm) + 1
    h = [0.0] * nb
    for gy, gz in zip(s["y"], s["z"]):
        i0 = max(0, int((gy - R - lo) / bin_mm))
        i1 = min(nb - 1, int((gy + R - lo) / bin_mm) + 1)
        for i in range(i0, i1 + 1):
            dy = lo + i * bin_mm - gy
            if abs(dy) <= R:
                top = gz + math.sqrt(R * R - dy * dy)
                if top > h[i]:
                    h[i] = top
    k = 1.0 / s["scale"]
    return [((lo + i * bin_mm) * k, h[i] * k) for i in range(nb)]


def radial_profile(s, bin_mm=1.0):
    """Average of the left and right halves: height versus distance r from the centre."""
    prof = profile(s, bin_mm)
    n = len(prof)
    mid = n // 2
    out = []
    for k in range(mid + 1):
        left = prof[mid - k][1] if mid - k >= 0 else 0.0
        right = prof[mid + k][1] if mid + k < n else 0.0
        out.append((k * bin_mm / s["scale"], 0.5 * (left + right)))
    return out


def radial_height(s):
    """Return f(r): height (sheet mm) of the finished sun at distance r from the centre."""
    rp = radial_profile(s)
    step = rp[1][0] - rp[0][0]
    hs = [h for _, h in rp]

    def f(r):
        x = r / step
        i = int(x)
        if i >= len(hs) - 1:
            return 0.0
        t = x - i
        return hs[i] + (hs[i + 1] - hs[i]) * t

    return f, rp[-1][0]


def sun_mesh(s, cx=0.0, cy=0.0, cell=0.8):
    """Top view of the sun: the poured profile turned around the centre (cx, cy).
    Returns a Rhino mesh (the sand relief seen from above)."""
    import Rhino.Geometry as rg
    f, r_max = radial_height(s)
    n = int(2.0 * r_max / cell) + 1
    mesh = rg.Mesh()
    for i in range(n):
        x = -r_max + i * cell
        for j in range(n):
            y = -r_max + j * cell
            mesh.Vertices.Add(cx + x, cy + y, f(math.hypot(x, y)))
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            mesh.Faces.AddFace(a, a + n, a + n + 1, a + 1)
    mesh.Normals.ComputeNormals()
    mesh.Compact()
    return mesh


def _smooth_profile(values, window=2):
    out = []
    n = len(values)
    for i in range(n):
        lo, hi = max(0, i - window), min(n, i + window + 1)
        out.append(sum(values[lo:hi]) / float(hi - lo))
    return out


def sun_sheet_data(s, width=210.0, height=297.0, cx=60.0, cy=235.0, cell=1.0, seed=3):
    """Full A4 sand sheet with the poured sun relief embedded (pure Python).
    Returns nx, ny, z grid, colour grid (r, g, b) per vertex."""
    rp = radial_profile(s)
    step = rp[1][0] - rp[0][0]
    hs = _smooth_profile([h for _, h in rp], 2)
    r_max = rp[-1][0]
    rng = random.Random(int(seed))

    def f(r):
        x = r / step
        i = int(x)
        if i >= len(hs) - 1:
            return 0.0, 0.0
        t = x - i
        return hs[i] + (hs[i + 1] - hs[i]) * t, (hs[i + 1] - hs[i]) / step

    nx = int(width / cell) + 1
    ny = int(height / cell) + 1
    bed = 0.0
    z = [[bed] * ny for _ in range(nx)]
    col = [[None] * ny for _ in range(nx)]
    base = (222, 198, 158)
    for i in range(nx):
        x = i * cell - cx
        for j in range(ny):
            y = j * cell - cy
            r = math.hypot(x, y)
            h, dh = f(r) if r < r_max else (0.0, 0.0)
            z[i][j] = bed + h
            if r > 1e-6:
                gx, gy = dh * x / r, dh * y / r
            else:
                gx = gy = 0.0
            shade = 1.0 - 0.9 * (gx * -0.7 + gy * 0.7)       # light from the upper left
            shade = max(0.6, min(1.35, shade)) * rng.gauss(1.0, 0.04)
            col[i][j] = tuple(max(0, min(255, int(c * shade))) for c in base)
    return nx, ny, z, col


def sun_sheet(s, width=210.0, height=297.0, cx=60.0, cy=235.0, cell=1.0):
    """Rhino mesh of the A4 sand sheet with the sun, with sand-coloured vertices."""
    import Rhino.Geometry as rg
    import System.Drawing as sd
    nx, ny, z, col = sun_sheet_data(s, width, height, cx, cy, cell)
    mesh = rg.Mesh()
    for i in range(nx):
        for j in range(ny):
            mesh.Vertices.Add(i * cell, j * cell, z[i][j])
            r, g, b = col[i][j]
            mesh.VertexColors.Add(sd.Color.FromArgb(r, g, b))
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            mesh.Faces.AddFace(a, a + ny, a + ny + 1, a + 1)
    mesh.Normals.ComputeNormals()
    mesh.Compact()
    return mesh


# ---------------------------------------------------------------------------
# Live 3D view on the A4 sheet (called every Timer tick)
# ---------------------------------------------------------------------------

def _speed(s, i):
    return math.hypot(s["vy"][i], s["vz"][i])


def resting_radial_profile(s, bin_mm=1.0, resting_speed=60.0):
    """Like radial_profile(), but only grains that lie still count (not those in flight)."""
    R = s["R"]
    nb = int(s["y_max"] / bin_mm) + 2
    h = [0.0] * nb
    for i, (gy, gz) in enumerate(zip(s["y"], s["z"])):
        if _speed(s, i) > resting_speed:
            continue
        r = abs(gy)
        for b in range(max(0, int((r - R) / bin_mm)), min(nb - 1, int((r + R) / bin_mm) + 1) + 1):
            d = b * bin_mm - r
            if abs(d) <= R:
                top = gz + math.sqrt(R * R - d * d)
                if top > h[b]:
                    h[b] = top
    k = 1.0 / s["scale"]
    return [(b * bin_mm * k, h[b] * k) for b in range(nb)]


def live_patch_data(s, cx, cy, half=58.0, cell=1.5, seed=3):
    """Heights and sand colours of the square patch around the sun (current state)."""
    rp = resting_radial_profile(s)
    step = rp[1][0] - rp[0][0]
    hs = _smooth_profile([h for _, h in rp], 1)
    rng = random.Random(int(seed))

    def f(r):
        x = r / step
        i = int(x)
        if i >= len(hs) - 1:
            return 0.0, 0.0
        t = x - i
        return hs[i] + (hs[i + 1] - hs[i]) * t, (hs[i + 1] - hs[i]) / step

    n = int(2.0 * half / cell) + 1
    base = (222, 198, 158)
    z = [[0.0] * n for _ in range(n)]
    col = [[None] * n for _ in range(n)]
    for i in range(n):
        x = -half + i * cell
        for j in range(n):
            y = -half + j * cell
            r = math.hypot(x, y)
            h, dh = f(r)
            z[i][j] = h
            gx, gy = (dh * x / r, dh * y / r) if r > 1e-6 else (0.0, 0.0)
            shade = max(0.6, min(1.35, 1.0 - 0.9 * (gx * -0.7 + gy * 0.7))) * rng.gauss(1.0, 0.04)
            col[i][j] = tuple(max(0, min(255, int(c * shade))) for c in base)
    return n, z, col


def live_patch_mesh(s, cx, cy, half=58.0, cell=1.5):
    import Rhino.Geometry as rg
    import System.Drawing as sd
    n, z, col = live_patch_data(s, cx, cy, half, cell)
    mesh = rg.Mesh()
    for i in range(n):
        for j in range(n):
            mesh.Vertices.Add(cx - half + i * cell, cy - half + j * cell, z[i][j])
            r, g, b = col[i][j]
            mesh.VertexColors.Add(sd.Color.FromArgb(r, g, b))
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            mesh.Faces.AddFace(a, a + n, a + n + 1, a + 1)
    mesh.Normals.ComputeNormals()
    mesh.Compact()
    return mesh


def flat_sheet_mesh(width=210.0, height=297.0, hole_cx=60.0, hole_cy=235.0, half=58.0):
    """A4 sand sheet as one flat sand-coloured quad (the live patch sits on top of it)."""
    import Rhino.Geometry as rg
    import System.Drawing as sd
    mesh = rg.Mesh()
    for x, y in ((0, 0), (width, 0), (width, height), (0, height)):
        mesh.Vertices.Add(x, y, -0.05)
        mesh.VertexColors.Add(sd.Color.FromArgb(214, 190, 150))
    mesh.Faces.AddFace(0, 1, 2, 3)
    mesh.Normals.ComputeNormals()
    return mesh


def falling_points(s, cx, cy, copies=36):
    """3D points of the grains in flight: each side-view grain is spread around the
    circle (the stencil slits are rings), so it looks like sand falling from the stencil.
    Returns list of (x, y, z)."""
    k = 1.0 / s["scale"]
    pts = []
    for i, (gy, gz) in enumerate(zip(s["y"], s["z"])):
        if _speed(s, i) <= 60.0:
            continue
        rho = abs(gy) * k
        phase = ((i * 2654435761) % 1000) / 1000.0
        for c in range(copies):
            a = 2.0 * math.pi * (c + phase) / copies
            pts.append((cx + rho * math.cos(a), cy + rho * math.sin(a), gz * k))
    return pts


def stencil_circles(s):
    """Edges of the slits as (radius, height) circles, in sheet mm."""
    k = 1.0 / s["scale"]
    top = (s["H"] + s["plate_dz"]) * k
    out = []
    if not s["plate_on"]:
        return out
    for c, w in zip(s["centres"], s["widths"]):
        if c < -1e-9:
            continue                       # ring is stored twice (left/right): use one
        r0 = abs(c) * k
        half = w * 0.5 * k
        if r0 < 1e-9:
            out.append((half, top))        # the big hole
        else:
            out += [(r0 - half, top), (r0 + half, top)]
    out.append((s["y_max"] * k, top))      # outer edge of the stencil
    return out
