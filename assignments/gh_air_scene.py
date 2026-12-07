import importlib
importlib.invalidate_caches()
import math, random
import Rhino.Geometry as rg
import cdf.air_stencil as st
import cdf.zones as zn
importlib.reload(st)
importlib.reload(zn)

# Inputs : t (0..1), angle (33), show_stencil (True/False)
# Outputs: sheet, borders, plate, sand, hills, grains, status
# Colour tip: send plate / sand / hills through "Custom Preview" components (different swatches)
t = 0.0 if t is None else max(0.0, min(1.0, float(t)))
a = 33.0 if angle is None else float(angle)
show = True if show_stencil is None else bool(show_stencil)
Z0, THICK = 15.0, 2.0
FALL, N, R = 0.12, 30, 0.6


def bump(x, y, k=0.0):
    """small smooth 'grain' unevenness in mm, about +-0.4"""
    return 0.18 * math.sin(1.9 * x + 0.7 * y + k) + 0.14 * math.sin(0.9 * x - 2.3 * y + 2 * k) \
        + 0.10 * math.sin(3.7 * x + 3.1 * y + 3 * k)


def ridge(slit, h, ang, k, sections=70, M=14):
    """linear sand hill: trapezoid cross-section (flat top = slit width, sides at repose angle)
    with an uneven, grainy surface"""
    cx, cy, r_in, r_out, a0, a1 = slit
    rm, half = 0.5 * (r_in + r_out), 0.5 * (r_out - r_in)
    slope = h / math.tan(math.radians(ang))
    r0, r1 = rm - half - slope, rm + half + slope
    mesh = rg.Mesh()
    for i in range(sections + 1):
        th = math.radians(a0 + (a1 - a0) * i / sections)
        c, s = math.cos(th), math.sin(th)
        for j in range(M):
            r = r0 + (r1 - r0) * j / (M - 1)
            d = max(0.0, abs(r - rm) - half)
            z = max(0.0, h - d * math.tan(math.radians(ang)))
            if 0 < j < M - 1:
                z = max(0.0, z + bump(cx + r * c, cy + r * s, k) * min(1.0, z / 1.0 + 0.2))
            mesh.Vertices.Add(cx + r * c, cy + r * s, z)
    for i in range(sections):
        for j in range(M - 1):
            b = i * M + j
            mesh.Faces.AddFace(b, b + 1, b + M + 1, b + M)
    for j in range(1, M - 1):                      # close both ends
        mesh.Faces.AddFace(0, j, j + 1)
        e = sections * M
        mesh.Faces.AddFace(e, e + j + 1, e + j)
    mesh.Normals.ComputeNormals()
    mesh.Compact()
    return mesh


def sand_top(ztop, layer, cell=3.5):
    """uneven sand surface lying on the plate, open above the slits"""
    nx, ny = int(math.ceil(210.0 / cell)), int(math.ceil(297.0 / cell))
    m = rg.Mesh()
    for j in range(ny + 1):
        for i in range(nx + 1):
            x, y = min(i * cell, 210.0), min(j * cell, 297.0)
            m.Vertices.Add(x, y, ztop + layer + bump(x, y, 5.0))
    for j in range(ny):
        for i in range(nx):
            cx_, cy_ = min((i + 0.5) * cell, 210.0), min((j + 0.5) * cell, 297.0)
            if any(st._distance_to_slit(cx_, cy_, s) <= 0.0 for s in st.SLITS):
                continue                              # hole = slit opening
            b = j * (nx + 1) + i
            m.Faces.AddFace(b, b + 1, b + nx + 2, b + nx + 1)
    m.Normals.ComputeNormals()
    m.Compact()
    return m


try:
    # 1) A4 sheet (210 x 297 mm) with the two uneven zone borders
    sheet_c, b1, b2 = zn.border_curves()
    sb = rg.Brep.CreatePlanarBreps(sheet_c, 0.01)
    sheet = sb[0] if sb else sheet_c
    borders = [b1, b2]

    ease = 1.0 - (1.0 - t) ** 2
    heights = [max(h * ease, 0.05) for h in st.DEFAULT_HEIGHTS]

    plate, sand = None, None
    ztop = Z0 + THICK
    layer = 4.0 * (1.0 - 0.7 * ease)
    if show:
        # 2) solid stencil plate, 5 arc slits cut out
        outer = rg.Rectangle3d(rg.Plane(rg.Point3d(0, 0, Z0), rg.Vector3d.ZAxis), 210.0, 297.0).ToNurbsCurve()
        plate = rg.Brep.CreatePlanarBreps([outer] + st.stencil_curves(Z0), 0.01)[0]
        try:
            ext = plate.Faces[0].CreateExtrusion(rg.LineCurve(rg.Point3d(0, 0, 0), rg.Point3d(0, 0, THICK)), True)
            if ext:
                plate = ext
        except Exception:
            pass
        # 2b) uneven sand layer lying on the plate (drains as t grows)
        sand = sand_top(ztop, layer)

    # 3) ridges (linear sand hills, uneven surface) and falling grains
    hills = [ridge(s, h, a, 1.7 * i) for i, (s, h) in enumerate(zip(st.SLITS, heights))]
    grains = []
    if show:
        for si, (cx, cy, r_in, r_out, a0, a1) in enumerate(st.SLITS):
            rnd = random.Random(100 + si)
            for i in range(N):
                start = rnd.random() * (1.0 - FALL)
                th = math.radians(a0 + (a1 - a0) * rnd.random())
                r = r_in + (r_out - r_in) * rnd.random()
                if start <= t < start + FALL:
                    f = (t - start) / FALL
                    z = Z0 - (Z0 - heights[si]) * f * f
                    grains.append(rg.Sphere(rg.Point3d(cx + r * math.cos(th), cy + r * math.sin(th), z), R).ToBrep())
    status = "t={:.2f} | stencil {} | grains {} | heights {}".format(
        t, "ON" if show else "OFF", len(grains), [round(h, 1) for h in heights])
except Exception as e:
    sheet, borders, plate, sand, hills, grains = None, [], None, None, [], []
    status = "ERROR: " + str(e)
