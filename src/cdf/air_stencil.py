"""AIR element: sand poured through the group stencil (5 arch-shaped slits).

Extractive technique: a board with cut-out slits lies above the sand tray; sand is
poured on it and falls through the slits. Under every slit a LINEAR SAND HILL forms.

Representation (as in the lecture, "Creating sand hills - Linear"):
    parameters : list of curves (the slit centre lines), list of angles of repose,
                 list of heights of the sand hill
    algorithm  : height(p) = max over slits of  max(0, H - d(p) * tan(angle))
                 where d(p) = distance from p to the slit opening (0 inside the slit)
All sizes in millimetres on the A4 sheet (210 x 297, origin bottom-left).
"""

import math
import random

# (centre x, centre y, inner radius, outer radius, start angle, end angle) -- degrees,
# counter-clockwise from start to end. Taken from the stencil drawing.
SLITS = [
    (89.9, 192.1, 38.1, 50.8, 49.0, 229.0),
    (126.0, 244.2, 36.2, 48.9, 39.0, 182.0),
    (20.7, 177.7, 36.0, 48.7, 55.0, 125.0),
    (44.1, 144.3, 30.4, 43.1, 94.0, 236.0),
    (68.7, 241.3, 41.6, 54.3, 59.0, 203.0),
]

DEFAULT_HEIGHTS = [5.0, 4.0, 4.5, 3.5, 5.0]       # mm
DEFAULT_ANGLES = [33.0, 33.0, 33.0, 33.0, 33.0]   # degrees (angle of repose, dry sand)


def _distance_to_slit(px, py, slit):
    """Distance (mm) from a point to the slit opening; 0 if the point is inside it."""
    cx, cy, r_in, r_out, a0, a1 = slit
    r_mid = 0.5 * (r_in + r_out)
    half = 0.5 * (r_out - r_in)
    dx, dy = px - cx, py - cy
    rho = math.hypot(dx, dy)
    ang = math.degrees(math.atan2(dy, dx))
    span = a1 - a0
    rel = (ang - a0) % 360.0
    if rel <= span:                              # inside the angular range of the arch
        return max(0.0, abs(rho - r_mid) - half)
    # beyond the ends of the arch: distance to the nearest end of the centre line
    best = 1e9
    for a in (a0, a1):
        ex = cx + r_mid * math.cos(math.radians(a))
        ey = cy + r_mid * math.sin(math.radians(a))
        best = min(best, math.hypot(px - ex, py - ey))
    return max(0.0, best - half)


def hill_height(px, py, heights=None, angles=None):
    heights = heights or DEFAULT_HEIGHTS
    angles = angles or DEFAULT_ANGLES
    top = 0.0
    for slit, h, a in zip(SLITS, heights, angles):
        d = _distance_to_slit(px, py, slit)
        v = h - d * math.tan(math.radians(a))
        if v > top:
            top = v
    return top


def air_heights(width=210.0, height=297.0, cell=1.0, heights=None, angles=None, zone_fn=None):
    """Height grid (mm) of the air element. zone_fn(x, y) -> weight 0..1 limits it to the air zone."""
    nx = int(width / cell) + 1
    ny = int(height / cell) + 1
    z = [[0.0] * ny for _ in range(nx)]
    for i in range(nx):
        x = i * cell
        for j in range(ny):
            y = j * cell
            h = hill_height(x, y, heights, angles)
            if h > 0.0 and zone_fn is not None:
                h *= zone_fn(x, y)
            z[i][j] = h
    return nx, ny, z


def slit_outline_points(slit, n=40):
    """Closed outline of one slit opening (the hatched part of the stencil)."""
    cx, cy, r_in, r_out, a0, a1 = slit
    outer = [(cx + r_out * math.cos(math.radians(a0 + (a1 - a0) * k / n)),
              cy + r_out * math.sin(math.radians(a0 + (a1 - a0) * k / n))) for k in range(n + 1)]
    inner = [(cx + r_in * math.cos(math.radians(a1 - (a1 - a0) * k / n)),
              cy + r_in * math.sin(math.radians(a1 - (a1 - a0) * k / n))) for k in range(n + 1)]
    return outer + inner + [outer[0]]


def sand_colours(nx, ny, z, cell, seed=3):
    rng = random.Random(seed)
    base = (222, 198, 158)
    col = [[None] * ny for _ in range(nx)]
    for i in range(nx):
        for j in range(ny):
            ip, im = min(nx - 1, i + 1), max(0, i - 1)
            jp, jm = min(ny - 1, j + 1), max(0, j - 1)
            gx = (z[ip][j] - z[im][j]) / ((ip - im) * cell)
            gy = (z[i][jp] - z[i][jm]) / ((jp - jm) * cell)
            shade = max(0.6, min(1.35, 1.0 - 0.9 * (gx * -0.7 + gy * 0.7))) * rng.gauss(1.0, 0.04)
            col[i][j] = tuple(max(0, min(255, int(c * shade))) for c in base)
    return col


def build_air_mesh(heights=None, angles=None, cell=1.0, zone_fn=None, colours=True):
    """Rhino mesh of the air element on the A4 sheet, with sand-coloured vertices."""
    import Rhino.Geometry as rg
    import System.Drawing as sd
    nx, ny, z = air_heights(cell=cell, heights=heights, angles=angles, zone_fn=zone_fn)
    col = sand_colours(nx, ny, z, cell) if colours else None
    mesh = rg.Mesh()
    for i in range(nx):
        for j in range(ny):
            mesh.Vertices.Add(i * cell, j * cell, z[i][j])
            if colours:
                r, g, b = col[i][j]
                mesh.VertexColors.Add(sd.Color.FromArgb(r, g, b))
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            mesh.Faces.AddFace(a, a + ny, a + ny + 1, a + 1)
    mesh.Normals.ComputeNormals()
    mesh.Compact()
    return mesh


def stencil_curves(z=15.0):
    """The slit openings as closed Rhino polylines (the hatched parts of the stencil),
    held at height z (mm) above the sand."""
    import Rhino.Geometry as rg
    return [rg.PolylineCurve([rg.Point3d(x, y, z) for x, y in slit_outline_points(s)]) for s in SLITS]


def hill_meshes(heights=None, angles=None, sections=60):
    """One ridge mesh per slit ("linear sand hill" of the lecture): flat top as wide as the
    slit, sides sloping down at the angle of repose, standing on the sheet (z = 0)."""
    import Rhino.Geometry as rg
    heights = heights or DEFAULT_HEIGHTS
    angles = angles or DEFAULT_ANGLES
    meshes = []
    for slit, h, a in zip(SLITS, heights, angles):
        cx, cy, r_in, r_out, a0, a1 = slit
        r_mid = 0.5 * (r_in + r_out)
        half = 0.5 * (r_out - r_in)
        slope = h / math.tan(math.radians(a))
        radii = (r_mid - half - slope, r_mid - half, r_mid + half, r_mid + half + slope)
        zs = (0.0, h, h, 0.0)
        mesh = rg.Mesh()
        for k in range(sections + 1):
            th = math.radians(a0 + (a1 - a0) * k / sections)
            c, s = math.cos(th), math.sin(th)
            for r, z in zip(radii, zs):
                mesh.Vertices.Add(cx + r * c, cy + r * s, z)
        for k in range(sections):
            b = k * 4
            for m in range(3):
                mesh.Faces.AddFace(b + m, b + m + 1, b + 4 + m + 1, b + 4 + m)
        last = sections * 4
        mesh.Faces.AddFace(0, 1, 2, 3)                         # flat end caps
        mesh.Faces.AddFace(last + 3, last + 2, last + 1, last)
        mesh.Normals.ComputeNormals()
        mesh.Compact()
        meshes.append(mesh)
    return meshes
