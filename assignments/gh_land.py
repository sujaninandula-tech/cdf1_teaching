import importlib
importlib.invalidate_caches()
import math, random
import Rhino.Geometry as rg
import cdf.zones as zn
import cdf.air_stencil as st
importlib.reload(zn)
importlib.reload(st)

# Inputs : t (0..1, same slider as air), angle (33), count (7), seed (7)
# Outputs: layer, cones (hills poured on it), grains, status, layer2 (copy of layer), contours (hill contour lines)
t = 0.0 if t is None else max(0.0, min(1.0, float(t)))
a = 33.0 if angle is None else float(angle)
count = 4 if count is None else int(count)
seed = 7 if seed is None else int(seed)
Z0, FALL, N, R = 40.0, 0.12, 25, 0.6
BASE = 1.5          # thickness of the flat sand layer (mm)


def bump(x, y, k=0.0):
    return 0.18 * math.sin(1.9 * x + 0.7 * y + k) + 0.14 * math.sin(0.9 * x - 2.3 * y + 2 * k) \
        + 0.10 * math.sin(3.7 * x + 3.1 * y + 3 * k)


def land_points(count, seed):
    """pour points inside the land zone, away from borders, the air arches, the sheet edge
    and each other (the whole cone base must stay on the sheet)"""
    rng = random.Random(seed + 11)
    pts, tries = [], 0
    while len(pts) < count and tries < 8000:
        tries += 1
        h = rng.uniform(11.0, 18.0)
        rad = h / math.tan(math.radians(33.0)) + 6.0
        x, y = rng.uniform(rad, 210.0 - rad), rng.uniform(rad, 297.0 - rad)
        if zn.zone_of(x, y) != "land" or zn.distance_to_border(x, y, "land") < 28.0:
            continue
        if min(st._distance_to_slit(x, y, s) for s in st.SLITS) < 30.0:
            continue
        if any(math.hypot(x - p[0], y - p[1]) < 46.0 for p in pts):
            continue
        pts.append((x, y, h))
    return pts


def land_layer(cell=3.0, band=8):
    """flat, slightly uneven sand layer over the land strip, as a list of small strip meshes"""
    nx, ny = int(math.ceil(210.0 / cell)), int(math.ceil(297.0 / cell))
    strips = []
    for j0 in range(0, ny, band):
        j1 = min(j0 + band, ny)
        m = rg.Mesh()
        for j in range(j0, j1 + 1):
            for i in range(nx + 1):
                x, y = min(i * cell, 210.0), min(j * cell, 297.0)
                m.Vertices.Add(x, y, BASE + bump(x, y, 9.0))
        n = 0
        for j in range(j0, j1):
            for i in range(nx):
                if zn.zone_of(min((i + 0.5) * cell, 210.0), min((j + 0.5) * cell, 297.0)) != "land":
                    continue
                b = (j - j0) * (nx + 1) + i
                m.Faces.AddFace(b, b + 1, b + nx + 2, b + nx + 1)
                n += 1
        if n:
            m.Normals.ComputeNormals()
            m.Compact()
            strips.append(m)
    return strips


def cone(cx, cy, h, ang, k, rings=14, segs=48):
    """cone hill: pour point, height h, sides at the angle of repose, grainy surface"""
    rad = h / math.tan(math.radians(ang))
    m = rg.Mesh()
    m.Vertices.Add(cx, cy, BASE + h)
    for i in range(1, rings + 1):
        r = rad * i / rings
        for j in range(segs):
            th = 2 * math.pi * j / segs
            x, y = cx + r * math.cos(th), cy + r * math.sin(th)
            z = h * (1.0 - i / rings)
            if i < rings:
                z += bump(x, y, k) * min(1.0, z / 1.5)
            m.Vertices.Add(x, y, BASE + max(0.0, z) + (bump(x, y, 9.0) if i == rings else 0.0))
    for j in range(segs):
        m.Faces.AddFace(0, 1 + j, 1 + (j + 1) % segs)
    for i in range(1, rings):
        for j in range(segs):
            b = 1 + (i - 1) * segs
            n = 1 + i * segs
            m.Faces.AddFace(b + j, n + j, n + (j + 1) % segs, b + (j + 1) % segs)
    m.Normals.ComputeNormals()
    m.Compact()
    return m


try:
    ease = 1.0 - (1.0 - t) ** 2
    layer = land_layer()
    layer_info = "layer strips={}".format(len(layer))
    pts = land_points(count, seed)
    cones, grains = [], []
    for i, (x, y, h) in enumerate(pts):
        hh = max(h * ease, 0.05)
        cones.append(cone(x, y, hh, a, 1.3 * i))
        rnd = random.Random(300 + i)
        for g in range(N):
            start = rnd.random() * (1.0 - FALL)
            if start <= t < start + FALL:
                f = (t - start) / FALL
                z = Z0 - (Z0 - BASE - hh) * f * f
                gx, gy = x + rnd.uniform(-1.5, 1.5), y + rnd.uniform(-1.5, 1.5)
                grains.append(rg.Sphere(rg.Point3d(gx, gy, z), R).ToBrep())
    contours = []
    try:
        for m in cones:
            zs = [v[2] for v in (m.Vertices[k] for k in range(m.Vertices.Count))]
            ztop = max(zs)
            if ztop > BASE + 1.0:
                cs = rg.Mesh.CreateContourCurves(m, rg.Point3d(0, 0, BASE + 1.0), rg.Point3d(0, 0, ztop), 2.0)
                if cs:
                    contours.extend(cs)
    except Exception:
        pass
    status = "t={:.2f} | {} cones | grains {} | {} | heights {}".format(
        t, len(cones), len(grains), layer_info, [round(p[2] * ease, 1) for p in pts])
except Exception as e:
    layer, cones, grains, contours = None, [], [], []
    status = "ERROR: " + str(e)

layer2 = layer
