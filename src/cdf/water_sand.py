import math
import random
import Rhino
import Rhino.Geometry as rg

# Water element: Dominik's ripple code (his latest version), unchanged.

def _normalize_time_phase(time_val):
    """Map a time slider value to morning (1), noon (2), or evening (3)."""
    if time_val is None:
        return None
    value = float(time_val)
    if not math.isfinite(value):
        raise ValueError("time must be a finite value from 1 to 3, or None.")
    return max(1, min(3, int(math.floor(value + 0.5))))


def _time_profile(time_phase):
    """Return assumed vibration settings for a dry-sand day-phase scenario."""
    profiles = {
        1: {"name": "Morning", "frequency_hz": 25.0, "acceleration_g": 0.6},
        2: {"name": "Noon", "frequency_hz": 35.0, "acceleration_g": 1.1},
        3: {"name": "Evening", "frequency_hz": 50.0, "acceleration_g": 2.0},
    }
    return profiles[time_phase]


def _make_noise_lattice(seed, divisions):
    """Create a deterministic smooth-noise lattice in [-1, 1]."""
    rng = random.Random(int(seed) + 5801)
    return [
        [rng.uniform(-1.0, 1.0) for _ in range(divisions + 1)]
        for _ in range(divisions + 1)
    ]


def _sample_noise_lattice(lattice, x, y):
    """Bilinearly sample a smoothstep-interpolated noise lattice."""
    divisions = len(lattice) - 1
    x = max(0.0, min(1.0, x)) * divisions
    y = max(0.0, min(1.0, y)) * divisions
    ix = min(divisions - 1, int(math.floor(x)))
    iy = min(divisions - 1, int(math.floor(y)))
    tx = x - ix
    ty = y - iy
    tx = tx * tx * (3.0 - 2.0 * tx)
    ty = ty * ty * (3.0 - 2.0 * ty)
    a = lattice[ix][iy] + (lattice[ix + 1][iy] - lattice[ix][iy]) * tx
    b = lattice[ix][iy + 1] + (
        lattice[ix + 1][iy + 1] - lattice[ix][iy + 1]
    ) * tx
    return a + (b - a) * ty


def _make_tap_strength_scales(seed, tap_count, minimum, maximum, randomize):
    """Create reproducible, bounded per-tap strength multipliers."""
    if not randomize:
        return [1.0] * tap_count
    rng = random.Random(int(seed) + 8671)
    return [
        rng.uniform(minimum, maximum)
        for _ in range(tap_count)
    ]


def _mm_to_model_units():
    """Return scale factor to convert millimeters into active Rhino model units."""
    try:
        doc = Rhino.RhinoDoc.ActiveDoc
        if doc is not None:
            scale = Rhino.RhinoMath.UnitScale(
                Rhino.UnitSystem.Millimeters, doc.ModelUnitSystem
            )
            if math.isfinite(scale) and scale > 0.0:
                return scale
    except Exception:
        pass
    return 1.0


def _normalize_representation(rep):
    """Map int or string representation input to 'mesh', 'voxel', or 'particle'."""
    if isinstance(rep, str):
        key = rep.strip().lower()
        if key in ("0", "mesh", "cones", "heightfield"):
            return "mesh"
        if key in ("1", "voxel", "voxels"):
            return "voxel"
        if key in ("2", "particle", "particles", "sand", "quartz"):
            return "particle"
    else:
        idx = int(round(float(rep)))
        if idx == 0:
            return "mesh"
        if idx == 1:
            return "voxel"
        if idx == 2:
            return "particle"
    raise ValueError(
        "representation must be 0/'mesh', 1/'voxel', or 2/'particle'."
    )


def _extract_boundary(container, tolerance):
    """
    Extract the interior planar boundary curve, floor Z, and wall height
    from a wall Brep (hollow frame like the glass box), solid Brep, planar
    surface, or closed Curve.
    """
    items = []
    if isinstance(container, (rg.Brep, rg.Surface, rg.Extrusion, rg.Curve)):
        items = [container]
    elif hasattr(container, "__iter__") and not isinstance(container, (str, bytes)):
        items = [item for item in container if item is not None]
    else:
        raise ValueError("container must be a Brep, Surface, Extrusion, or closed Curve.")

    if not items:
        raise ValueError("container input is empty.")

    if len(items) == 1 and isinstance(items[0], rg.Curve):
        crv = items[0]
        if not crv.IsClosed:
            raise ValueError("Container curve must be closed.")
        bbox = crv.GetBoundingBox(True)
        base_z = bbox.Min.Z
        plane = rg.Plane(rg.Point3d(0.0, 0.0, base_z), rg.Vector3d.ZAxis)
        proj = rg.Curve.ProjectToPlane(crv, plane)
        if proj is None or not proj.IsClosed:
            raise ValueError("Could not project container curve onto horizontal plane.")
        return proj, base_z, 0.0

    breps = []
    for item in items:
        if isinstance(item, rg.Brep):
            breps.append(item)
        elif isinstance(item, (rg.Surface, rg.Extrusion)):
            b = item.ToBrep()
            if b is not None:
                breps.append(b)
    if not breps:
        raise ValueError("No valid Brep geometry found in container input.")

    bbox = rg.BoundingBox.Empty
    for b in breps:
        bbox.Union(b.GetBoundingBox(True))

    base_z = bbox.Min.Z
    wall_height = max(0.0, bbox.Max.Z - bbox.Min.Z)
    base_plane = rg.Plane(rg.Point3d(0.0, 0.0, base_z), rg.Vector3d.ZAxis)
    join_tol = max(tolerance * 10.0, 1e-4)

    closed_loops = []

    if wall_height <= tolerance * 20.0:
        raw_edges = []
        for b in breps:
            edges = b.DuplicateNakedEdgeCurves(True, False)
            if edges:
                raw_edges.extend(edges)
        joined = rg.Curve.JoinCurves(raw_edges, join_tol) if raw_edges else []
        for c in joined:
            if c is not None and c.IsClosed:
                proj = rg.Curve.ProjectToPlane(c, base_plane)
                if proj is not None and proj.IsClosed:
                    closed_loops.append(proj)
    else:
        for frac in (0.5, 0.72, 0.28):
            z_slice = base_z + wall_height * frac
            slice_plane = rg.Plane(rg.Point3d(0.0, 0.0, z_slice), rg.Vector3d.ZAxis)
            section_crvs = []
            for b in breps:
                rc, crvs, _ = rg.Intersect.Intersection.BrepPlane(b, slice_plane, tolerance)
                if rc and crvs:
                    section_crvs.extend(crvs)
            if not section_crvs:
                continue
            joined = rg.Curve.JoinCurves(section_crvs, join_tol)
            loops = []
            for c in joined:
                if c is not None and c.IsClosed:
                    proj = rg.Curve.ProjectToPlane(c, base_plane)
                    if proj is not None and proj.IsClosed:
                        loops.append(proj)
            if loops:
                closed_loops = loops
                break

    if not closed_loops:
        raise ValueError(
            "Could not extract a closed horizontal boundary from the container Brep."
        )

    scored = []
    for loop in closed_loops:
        amp = rg.AreaMassProperties.Compute(loop)
        area = amp.Area if amp is not None else 0.0
        centroid = amp.Centroid if amp is not None else loop.GetBoundingBox(True).Center
        if area > tolerance * tolerance:
            scored.append((area, loop, centroid))
    scored.sort(key=lambda x: x[0], reverse=True)

    if not scored:
        raise ValueError("Extracted container loops have zero area.")

    # Pick inner loop when wall Brep is a hollow frame (outer + inner wall)
    outer_area, outer_loop, _ = scored[0]
    for _, cand_loop, cand_centroid in scored[1:]:
        sample_pt = cand_loop.PointAtNormalizedLength(0.25)
        in_sample = (
            outer_loop.Contains(sample_pt, base_plane, tolerance)
            == rg.PointContainment.Inside
        )
        in_center = (
            outer_loop.Contains(cand_centroid, base_plane, tolerance)
            == rg.PointContainment.Inside
        )
        if in_sample or in_center:
            return cand_loop, base_z, wall_height

    return outer_loop, base_z, wall_height


def _sample_tap_points(boundary_curve, base_plane, count, seed, span, tolerance):
    """Deterministically place excitation/tapping points strictly inside the sand zone."""
    rng = random.Random(int(seed))
    bbox = boundary_curve.GetBoundingBox(True)
    amp = rg.AreaMassProperties.Compute(boundary_curve)
    centroid = amp.Centroid if amp is not None else bbox.Center
    centroid = rg.Point3d(centroid.X, centroid.Y, base_plane.OriginZ)

    if count <= 1:
        if boundary_curve.Contains(centroid, base_plane, tolerance) == rg.PointContainment.Inside:
            return [centroid]

    margin = 0.04 * span
    min_sep = span * min(0.16, max(0.02, 0.45 / math.sqrt(max(count, 1))))
    pts = []

    for attempt in range(max(800, count * 80)):
        if len(pts) >= count:
            break
        x = rng.uniform(bbox.Min.X, bbox.Max.X)
        y = rng.uniform(bbox.Min.Y, bbox.Max.Y)
        pt = rg.Point3d(x, y, base_plane.OriginZ)
        if boundary_curve.Contains(pt, base_plane, tolerance) != rg.PointContainment.Inside:
            continue

        rc, t = boundary_curve.ClosestPoint(pt)
        if rc and pt.DistanceTo(boundary_curve.PointAt(t)) < margin and attempt < 500:
            continue

        if attempt < 600 and any(pt.DistanceTo(p) < min_sep for p in pts):
            continue
        pts.append(pt)

    while len(pts) < count:
        pts.append(centroid)
    return pts


def _compute_heightfield(
    boundary_curve,
    base_z,
    wall_height,
    time_val,
    frequency,
    amplitude,
    tap_count,
    tap_size,
    wave_angle_deg,
    max_slope_deg,
    seed,
    resolution,
    base_height_input,
    tolerance,
    wall_fade_wavelengths,
    randomize_tap_strengths,
    vibration_frequency_hz,
    vibration_acceleration_g,
):
    """
    Build a deterministic vibration-inspired target and relax it into a
    mass-conserving static surface. Pattern responses to Gamma and frequency
    are phenomenological scalings, not calibrated granular constitutive laws.
    """
    base_plane = rg.Plane(rg.Point3d(0.0, 0.0, base_z), rg.Vector3d.ZAxis)
    bbox = boundary_curve.GetBoundingBox(True)
    dx_box = max(bbox.Max.X - bbox.Min.X, tolerance * 100.0)
    dy_box = max(bbox.Max.Y - bbox.Min.Y, tolerance * 100.0)
    span = math.hypot(dx_box, dy_box)

    vibration_mobility = max(
        0.0, min(1.5, (vibration_acceleration_g - 0.25) / 1.25)
    )
    frequency_scale = math.sqrt(vibration_frequency_hz / 35.0)
    acceleration_frequency_scale = max(
        0.75, min(1.25, 1.0 + 0.12 * (vibration_acceleration_g - 1.0))
    )
    eff_input_freq = max(
        0.5,
        min(
            20.0,
            float(frequency) * frequency_scale * acceleration_frequency_scale,
        ),
    )
    ripple_count = 2.6 * eff_input_freq + 3.0
    amp_mult = math.sqrt(max(vibration_acceleration_g, 0.02) / 1.1)
    eff_amp_ratio = max(0.02, min(1.0, float(amplitude) * amp_mult))
    cross_weight = 0.04 + 0.20 * vibration_mobility
    warp_strength = 0.35 + 0.70 * math.sqrt(
        max(vibration_acceleration_g, 0.0) / 1.1
    )
    tap_strength = 0.08 + 0.20 * vibration_acceleration_g
    tap_variation = min(0.70, 0.12 + 0.28 * vibration_mobility)
    tap_strength_min = 1.0 - tap_variation
    tap_strength_max = 1.0 + tap_variation
    noise_divisions = max(
        4,
        min(
            12,
            int(
                round(
                    3.0
                    + 2.0 * math.sqrt(vibration_frequency_hz / 25.0)
                    + vibration_mobility
                )
            ),
        ),
    )
    eff_tap_count = max(1, int(round(float(tap_count))))
    eff_tap_radius = max(span * 0.025, float(tap_size) * span)
    eff_wave_angle_deg = float(wave_angle_deg) % 180.0
    eff_wave_angle = math.radians(eff_wave_angle_deg)

    if wall_height > tolerance * 20.0:
        max_height = wall_height * 0.95
        base_limit = max_height - max(wall_height * 0.04, tolerance * 2.0)
        if base_height_input is not None and float(base_height_input) > 0.0:
            base_height = min(float(base_height_input), base_limit)
        else:
            base_height = wall_height * 0.30
    else:
        base_height = (
            float(base_height_input)
            if base_height_input is not None and float(base_height_input) > 0.0
            else span * 0.045
        )
        max_height = base_height + span * 0.14

    available_height = max(max_height - base_height, tolerance * 10.0)
    amp_height = available_height * eff_amp_ratio

    effective_slope = max(15.0, min(35.0, float(max_slope_deg)))
    max_tan = math.tan(math.radians(effective_slope - 0.05))

    resolution = max(10, min(160, int(resolution)))
    cell_size = max(dx_box, dy_box) / float(resolution)
    wavelength = span / max(ripple_count, 1.0)
    wall_fade_distance = max(
        cell_size * 2.0, wavelength * max(0.0, min(2.0, wall_fade_wavelengths))
    )
    pad = cell_size * 2.0
    x0 = bbox.Min.X - pad
    y0 = bbox.Min.Y - pad
    nx = int(math.ceil((dx_box + 2.0 * pad) / cell_size)) + 1
    ny = int(math.ceil((dy_box + 2.0 * pad) / cell_size)) + 1

    tap_points = _sample_tap_points(
        boundary_curve, base_plane, eff_tap_count, seed, span, tolerance
    )
    rng = random.Random(int(seed) + 991)
    tap_phases = [rng.uniform(0.0, 2.0 * math.pi) for _ in tap_points]
    tap_strength_scales = _make_tap_strength_scales(
        seed,
        len(tap_points),
        tap_strength_min,
        tap_strength_max,
        randomize_tap_strengths,
    )
    min_tap_strength_scale = min(tap_strength_scales) if tap_strength_scales else 1.0
    max_tap_strength_scale = max(tap_strength_scales) if tap_strength_scales else 1.0
    warp_rng = random.Random(int(seed) + 4099)
    warp_phases = [warp_rng.uniform(0.0, 2.0 * math.pi) for _ in range(3)]
    noise_lattice = _make_noise_lattice(int(seed) + int(time_val or 0), noise_divisions)

    inside = [[False] * ny for _ in range(nx)]
    raw_nodal = [[0.0] * ny for _ in range(nx)]
    wall_fade_grid = [[1.0] * ny for _ in range(nx)]

    k_wave = math.pi * ripple_count / max(span, tolerance)
    ca, sa = math.cos(eff_wave_angle), math.sin(eff_wave_angle)
    cx_ang = eff_wave_angle + math.radians(60.0)
    cc, sc = math.cos(cx_ang), math.sin(cx_ang)
    center_x = bbox.Center.X
    center_y = bbox.Center.Y

    for i in range(nx):
        px = x0 + i * cell_size
        for j in range(ny):
            py = y0 + j * cell_size
            pt = rg.Point3d(px, py, base_z)
            c_state = boundary_curve.Contains(pt, base_plane, tolerance)
            is_in = c_state in (rg.PointContainment.Inside, rg.PointContainment.Coincident)
            inside[i][j] = is_in
            if not is_in:
                continue

            if wall_fade_wavelengths > 0.0:
                closest_ok, closest_t = boundary_curve.ClosestPoint(pt)
                if not closest_ok:
                    raise ValueError(
                        "Could not measure distance from the sand grid to its boundary."
                    )
                wall_distance = pt.DistanceTo(boundary_curve.PointAt(closest_t))
                wall_ratio = min(1.0, max(0.0, wall_distance / wall_fade_distance))
                wall_fade_grid[i][j] = wall_ratio * wall_ratio * (
                    3.0 - 2.0 * wall_ratio
                )

            u = (px - center_x) / span
            v = (py - center_y) / span
            noise = (
                0.72
                * _sample_noise_lattice(
                    noise_lattice,
                    (px - bbox.Min.X) / dx_box,
                    (py - bbox.Min.Y) / dy_box,
                )
                + 0.18
                * math.sin(
                    2.0 * math.pi * (1.15 * u + 0.30 * v) + warp_phases[0]
                )
                * math.cos(
                    2.0 * math.pi * (0.85 * v - 0.20 * u) + warp_phases[1]
                )
                + 0.10
                * math.sin(
                    2.0 * math.pi * (0.55 * u - 0.95 * v) + warp_phases[2]
                )
            )
            v_coord = -px * sa + py * ca
            c_coord = -px * sc + py * cc
            phase_warp = warp_strength * noise
            tap_phase_warp = 0.0
            for tp, phase, strength_scale in zip(
                tap_points, tap_phases, tap_strength_scales
            ):
                dist = math.hypot(px - tp.X, py - tp.Y)
                falloff = math.exp(
                    -0.5 * (dist / max(eff_tap_radius, tolerance)) ** 2
                )
                tap_phase_warp += (
                    strength_scale * math.sin(phase) * falloff
                )
            tap_phase_warp /= math.sqrt(float(max(1, len(tap_points))))
            phase_warp += tap_strength * tap_phase_warp

            w_dir = math.sin(k_wave * v_coord + phase_warp)
            w_cross = math.sin(k_wave * c_coord + 0.55 * phase_warp)
            wave = 0.78 * w_dir + cross_weight * 0.42 * w_cross
            wave = max(-1.0, min(1.0, wave))
            nodal = 1.0 - abs(wave) ** 0.75
            raw_nodal[i][j] = nodal

    z_grid = [[base_height] * ny for _ in range(nx)]
    floor_min = max(base_height * 0.15, 0.0)
    inside_cells = [
        (i, j)
        for i in range(nx)
        for j in range(ny)
        if inside[i][j]
    ]
    if not inside_cells:
        raise ValueError(
            "The container boundary is too small for the selected grid resolution."
        )

    nodal_mean = sum(raw_nodal[i][j] for i, j in inside_cells) / float(
        len(inside_cells)
    )
    for i, j in inside_cells:
        z_grid[i][j] = base_height + amp_height * (
            raw_nodal[i][j] - nodal_mean
        ) * wall_fade_grid[i][j]

    target_volume = base_height * len(inside_cells)

    def restore_volume():
        lower = min(floor_min - z_grid[i][j] for i, j in inside_cells)
        upper = max(max_height - z_grid[i][j] for i, j in inside_cells)
        for _ in range(32):
            offset = 0.5 * (lower + upper)
            volume = sum(
                max(floor_min, min(max_height, z_grid[i][j] + offset))
                for i, j in inside_cells
            )
            if volume < target_volume:
                lower = offset
            else:
                upper = offset
        offset = 0.5 * (lower + upper)
        for i, j in inside_cells:
            z_grid[i][j] = max(
                floor_min, min(max_height, z_grid[i][j] + offset)
            )

    restore_volume()

    # Relax a static snapshot in-place; the pairwise transfers conserve sand.
    relaxation_neighbors = (
        (1, 0, cell_size),
        (0, 1, cell_size),
        (1, 1, cell_size * math.sqrt(2.0)),
        (1, -1, cell_size * math.sqrt(2.0)),
    )
    fill_neighbors = (
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    )
    relaxation_iterations = min(64, max(32, 24 + resolution // 4))
    relaxation_steps = 0
    relaxation_converged = False
    relaxation_epsilon = max(tolerance * 0.5, cell_size * max_tan * 1e-3)

    for step in range(1, relaxation_iterations + 1):
        for i, j in inside_cells:
            if i <= 0 or i >= nx - 1 or j <= 0 or j >= ny - 1:
                continue
            for di, dj, distance in relaxation_neighbors:
                ni, nj = i + di, j + dj
                if not inside[ni][nj]:
                    continue
                difference = z_grid[i][j] - z_grid[ni][nj]
                excess = abs(difference) - distance * max_tan
                if excess <= 0.0:
                    continue

                if difference > 0.0:
                    high_i, high_j = i, j
                    low_i, low_j = ni, nj
                else:
                    high_i, high_j = ni, nj
                    low_i, low_j = i, j

                transfer = min(
                    0.5 * excess,
                    z_grid[high_i][high_j] - floor_min,
                    max_height - z_grid[low_i][low_j],
                )
                if transfer > 0.0:
                    z_grid[high_i][high_j] -= transfer
                    z_grid[low_i][low_j] += transfer

        relaxation_steps = step
        max_excess = 0.0
        for i, j in inside_cells:
            if i <= 0 or i >= nx - 1 or j <= 0 or j >= ny - 1:
                continue
            for di, dj, distance in relaxation_neighbors:
                ni, nj = i + di, j + dj
                if inside[ni][nj]:
                    excess = (
                        abs(z_grid[i][j] - z_grid[ni][nj])
                        - distance * max_tan
                    )
                    max_excess = max(max_excess, excess)
        if max_excess <= relaxation_epsilon:
            relaxation_converged = True
            break

    restore_volume()
    max_grid_slope = 0.0
    for i, j in inside_cells:
        if i <= 0 or i >= nx - 1 or j <= 0 or j >= ny - 1:
            continue
        for di, dj, distance in relaxation_neighbors:
            ni, nj = i + di, j + dj
            if inside[ni][nj]:
                slope = math.degrees(
                    math.atan(abs(z_grid[i][j] - z_grid[ni][nj]) / distance)
                )
                max_grid_slope = max(max_grid_slope, slope)

    # Extrapolate valid edge heights outward so glass-wall interpolation is seamless
    filled = [[inside[i][j] for j in range(ny)] for i in range(nx)]
    for _ in range(3):
        next_filled = [row[:] for row in filled]
        next_z = [row[:] for row in z_grid]
        for i in range(nx):
            for j in range(ny):
                if filled[i][j]:
                    continue
                acc = 0.0
                cnt = 0
                for di, dj in fill_neighbors:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < nx and 0 <= nj < ny and filled[ni][nj]:
                        acc += z_grid[ni][nj]
                        cnt += 1
                if cnt > 0:
                    next_z[i][j] = acc / float(cnt)
                    next_filled[i][j] = True
        filled = next_filled
        z_grid = next_z

    meta = {
        "x0": x0,
        "y0": y0,
        "nx": nx,
        "ny": ny,
        "cell_size": cell_size,
        "base_z": base_z,
        "base_height": base_height,
        "wall_height": wall_height,
        "width": dx_box,
        "depth": dy_box,
        "span": span,
        "eff_freq": eff_input_freq,
        "ripple_count": ripple_count,
        "eff_amplitude": eff_amp_ratio,
        "amp_height": amp_height,
        "eff_tap_count": eff_tap_count,
        "eff_tap_radius": eff_tap_radius,
        "tap_strength_scale_min": min_tap_strength_scale,
        "tap_strength_scale_max": max_tap_strength_scale,
        "vibration_frequency_hz": vibration_frequency_hz,
        "vibration_acceleration_g": vibration_acceleration_g,
        "vibration_amplitude_mm": (
            9806.65 * vibration_acceleration_g
            / (2.0 * math.pi * vibration_frequency_hz) ** 2
        ),
        "vibration_mobility": vibration_mobility,
        "eff_wave_angle_deg": eff_wave_angle_deg,
        "wall_fade_wavelengths": wall_fade_wavelengths,
        "effective_slope": effective_slope,
        "relaxation_steps": relaxation_steps,
        "relaxation_converged": relaxation_converged,
        "max_grid_slope": max_grid_slope,
        "relief_height": max(z_grid[i][j] for i, j in inside_cells)
        - min(z_grid[i][j] for i, j in inside_cells),
    }
    return z_grid, inside, tap_points, meta


def _sample_z(z_grid, meta, x, y):
    """Bilinearly interpolate sand height above base_z at any (x, y)."""
    fx = (x - meta["x0"]) / meta["cell_size"]
    fy = (y - meta["y0"]) / meta["cell_size"]
    nx = meta["nx"]
    ny = meta["ny"]

    i0 = max(0, min(nx - 2, int(math.floor(fx))))
    j0 = max(0, min(ny - 2, int(math.floor(fy))))
    tx = max(0.0, min(1.0, fx - i0))
    ty = max(0.0, min(1.0, fy - j0))

    z00 = z_grid[i0][j0]
    z10 = z_grid[i0 + 1][j0]
    z01 = z_grid[i0][j0 + 1]
    z11 = z_grid[i0 + 1][j0 + 1]

    z0 = z00 + (z10 - z00) * tx
    z1 = z01 + (z11 - z01) * tx
    return z0 + (z1 - z0) * ty


def _build_top_surface_mesh(boundary_curve, z_grid, inside, meta, resolution, tolerance):
    """Create a boundary-conforming top ripple surface mesh."""
    top_mesh = None
    planar_breps = rg.Brep.CreatePlanarBreps(boundary_curve, tolerance)
    if planar_breps:
        mp = rg.MeshingParameters()
        mp.SimplePlanes = False
        mp.MaximumEdgeLength = meta["cell_size"]
        mp.MinimumEdgeLength = meta["cell_size"] * 0.35
        mp.GridAspectRatio = 1.0
        mp.RefineGrid = True
        mp.GridMinCount = resolution
        mp.GridMaxCount = resolution * 4
        pieces = rg.Mesh.CreateFromBrep(planar_breps[0], mp)
        if pieces:
            combined = rg.Mesh()
            for p in pieces:
                combined.Append(p)
            combined.Vertices.CombineIdentical(True, True)
            if combined.Vertices.Count >= 16:
                top_mesh = combined

    if top_mesh is None:
        top_mesh = rg.Mesh()
        nx, ny = meta["nx"], meta["ny"]
        v_map = {}
        for i in range(nx):
            for j in range(ny):
                if inside[i][j]:
                    px = meta["x0"] + i * meta["cell_size"]
                    py = meta["y0"] + j * meta["cell_size"]
                    v_map[(i, j)] = top_mesh.Vertices.Add(px, py, meta["base_z"])
        for i in range(nx - 1):
            for j in range(ny - 1):
                keys = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
                if all(k in v_map for k in keys):
                    top_mesh.Faces.AddFace(
                        v_map[keys[0]], v_map[keys[1]], v_map[keys[2]], v_map[keys[3]]
                    )

    top_mesh.FaceNormals.ComputeFaceNormals()
    if top_mesh.FaceNormals.Count > 0:
        avg_nz = sum(n.Z for n in top_mesh.FaceNormals) / float(top_mesh.FaceNormals.Count)
        if avg_nz < 0.0:
            top_mesh.Flip(True, True, True)

    base_z = meta["base_z"]
    for idx in range(top_mesh.Vertices.Count):
        v = top_mesh.Vertices[idx]
        z_local = _sample_z(z_grid, meta, float(v.X), float(v.Y))
        top_mesh.Vertices.SetVertex(idx, float(v.X), float(v.Y), base_z + z_local)

    top_mesh.Normals.ComputeNormals()
    top_mesh.Compact()
    return top_mesh


def _build_solid_sand_mesh(top_mesh, base_z):
    """Close the top sand surface with a flat bottom cap and vertical wall skirt."""
    solid = rg.Mesh()
    n_top = top_mesh.Vertices.Count

    for i in range(n_top):
        v = top_mesh.Vertices[i]
        solid.Vertices.Add(float(v.X), float(v.Y), float(v.Z))
    for i in range(n_top):
        v = top_mesh.Vertices[i]
        solid.Vertices.Add(float(v.X), float(v.Y), base_z)

    edge_counts = {}
    directed_edges = []
    for f in top_mesh.Faces:
        if f.IsQuad:
            verts = (f.A, f.B, f.C, f.D)
            solid.Faces.AddFace(f.A, f.B, f.C, f.D)
            solid.Faces.AddFace(f.D + n_top, f.C + n_top, f.B + n_top, f.A + n_top)
        else:
            verts = (f.A, f.B, f.C)
            solid.Faces.AddFace(f.A, f.B, f.C)
            solid.Faces.AddFace(f.C + n_top, f.B + n_top, f.A + n_top)

        m = len(verts)
        for k in range(m):
            u = verts[k]
            w = verts[(k + 1) % m]
            key = (u, w) if u < w else (w, u)
            edge_counts[key] = edge_counts.get(key, 0) + 1
            directed_edges.append((u, w, key))

    for u, w, key in directed_edges:
        if edge_counts[key] == 1:
            solid.Faces.AddFace(w, u, u + n_top, w + n_top)

    solid.Normals.ComputeNormals()
    solid.Compact()
    return solid


def _build_voxel_mesh(z_grid, inside, meta):
    """Build a face-culled 3D cubic voxel mesh matching the sand heightfield."""
    v = meta["cell_size"]
    half = 0.5 * v
    base_z = meta["base_z"]
    nx, ny = meta["nx"], meta["ny"]

    col_h = {}
    total_voxels = 0
    for i in range(nx):
        for j in range(ny):
            if inside[i][j]:
                nz = max(1, int(round(z_grid[i][j] / v)))
                col_h[(i, j)] = nz
                total_voxels += nz

    mesh = rg.Mesh()

    def add_quad(p0, p1, p2, p3):
        a = mesh.Vertices.Add(p0[0], p0[1], p0[2])
        b = mesh.Vertices.Add(p1[0], p1[1], p1[2])
        c = mesh.Vertices.Add(p2[0], p2[1], p2[2])
        d = mesh.Vertices.Add(p3[0], p3[1], p3[2])
        mesh.Faces.AddFace(a, b, c, d)

    for (i, j), nz in col_h.items():
        cx = meta["x0"] + i * v
        cy = meta["y0"] + j * v
        x0, x1 = cx - half, cx + half
        y0, y1 = cy - half, cy + half
        z_bot = base_z
        z_top = base_z + nz * v

        add_quad((x0, y0, z_top), (x1, y0, z_top), (x1, y1, z_top), (x0, y1, z_top))
        add_quad((x0, y0, z_bot), (x0, y1, z_bot), (x1, y1, z_bot), (x1, y0, z_bot))

        h_e = col_h.get((i + 1, j), 0)
        if nz > h_e:
            for k in range(h_e, nz):
                z0, z1 = base_z + k * v, base_z + (k + 1) * v
                add_quad((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1))

        h_w = col_h.get((i - 1, j), 0)
        if nz > h_w:
            for k in range(h_w, nz):
                z0, z1 = base_z + k * v, base_z + (k + 1) * v
                add_quad((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1))

        h_n = col_h.get((i, j + 1), 0)
        if nz > h_n:
            for k in range(h_n, nz):
                z0, z1 = base_z + k * v, base_z + (k + 1) * v
                add_quad((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1))

        h_s = col_h.get((i, j - 1), 0)
        if nz > h_s:
            for k in range(h_s, nz):
                z0, z1 = base_z + k * v, base_z + (k + 1) * v
                add_quad((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))

    mesh.Normals.ComputeNormals()
    mesh.Compact()
    return mesh, total_voxels, v


def _unit_sphere_template(u_segs=6, v_segs=4):
    """Lightweight unit sphere (vertices, faces) with outward normals."""
    verts = [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
    rings = []
    for r in range(1, v_segs):
        phi = math.pi * float(r) / float(v_segs)
        z = math.cos(phi)
        rho = math.sin(phi)
        ring = []
        for c in range(u_segs):
            theta = 2.0 * math.pi * float(c) / float(u_segs)
            ring.append(len(verts))
            verts.append((rho * math.cos(theta), rho * math.sin(theta), z))
        rings.append(ring)

    faces = []
    first = rings[0]
    for c in range(u_segs):
        faces.append((0, first[c], first[(c + 1) % u_segs]))
    for r in range(len(rings) - 1):
        r0, r1 = rings[r], rings[r + 1]
        for c in range(u_segs):
            cn = (c + 1) % u_segs
            faces.append((r0[c], r1[c], r1[cn], r0[cn]))
    last = rings[-1]
    for c in range(u_segs):
        faces.append((1, last[(c + 1) % u_segs], last[c]))
    return verts, faces


def _build_particle_mesh(
    boundary_curve, z_grid, meta, grain_size_mm, seed, tolerance, max_particles=6000
):
    """
    Build a granular particle representation of equal-sized quartz sand spheres
    packed in a 3D hexagonal close-packed (HCP) surface shell inside the container.
    Requested grain size is enlarged when needed to keep the particle count capped.
    """
    base_z = meta["base_z"]
    base_plane = rg.Plane(rg.Point3d(0.0, 0.0, base_z), rg.Vector3d.ZAxis)
    amp = rg.AreaMassProperties.Compute(boundary_curve)
    area = amp.Area if amp is not None else (meta["span"] ** 2) * 0.25

    unit_scale = _mm_to_model_units()
    d_quartz = float(grain_size_mm) * unit_scale
    max_height = max(max(row) for row in z_grid)
    particle_cell_volume = math.sqrt(3.0) * 0.5 * math.sqrt(2.0 / 3.0) * d_quartz ** 3
    estimated_particles = area * max_height / max(particle_cell_volume, 1e-18)
    target_particles = max(1, int(max_particles * 0.9))
    if estimated_particles > target_particles:
        scale_factor = (estimated_particles / float(target_particles)) ** (1.0 / 3.0)
        d_used = d_quartz * scale_factor
    else:
        scale_factor = 1.0
        d_used = d_quartz

    radius = 0.5 * d_used
    dx = d_used
    dy = d_used * math.sqrt(3.0) * 0.5
    dz = d_used * math.sqrt(2.0 / 3.0)

    bbox = boundary_curve.GetBoundingBox(True)
    nx = int(math.ceil((bbox.Max.X - bbox.Min.X) / dx)) + 1
    ny = int(math.ceil((bbox.Max.Y - bbox.Min.Y) / dy)) + 1

    nz_max = max(1, int(math.ceil(max_height / dz)) + 1)

    rng = random.Random(int(seed) + 313)
    jitter = radius * 0.08
    centers = []

    for k in range(nz_max):
        if len(centers) >= max_particles:
            break
        pz_layer = base_z + radius + k * dz
        layer_ox = (0.5 * dx) if (k % 2 == 1) else 0.0
        layer_oy = (d_used / (2.0 * math.sqrt(3.0))) if (k % 2 == 1) else 0.0

        for j in range(ny):
            if len(centers) >= max_particles:
                break
            row_ox = (0.5 * dx) if (j % 2 == 1) else 0.0
            py = bbox.Min.Y + j * dy + layer_oy
            for i in range(nx):
                if len(centers) >= max_particles:
                    break
                px = bbox.Min.X + i * dx + row_ox + layer_ox
                pt2d = rg.Point3d(px, py, base_z)
                if boundary_curve.Contains(pt2d, base_plane, tolerance) != rg.PointContainment.Inside:
                    continue

                rc, t = boundary_curve.ClosestPoint(pt2d)
                dist_wall = pt2d.DistanceTo(boundary_curve.PointAt(t)) if rc else radius
                if dist_wall < radius * 0.85:
                    continue

                z_surf = base_z + _sample_z(z_grid, meta, px, py)
                is_near_wall = dist_wall < d_used * 1.4
                if pz_layer > z_surf - radius * 0.25:
                    if k == 0 and z_surf > base_z:
                        pz = max(base_z + radius, z_surf - radius)
                    else:
                        continue
                elif (not is_near_wall) and (pz_layer < z_surf - 2.1 * dz):
                    continue
                else:
                    pz = pz_layer

                centers.append(
                    (
                        px + rng.uniform(-jitter, jitter),
                        py + rng.uniform(-jitter, jitter),
                        pz,
                    )
                )

    s_verts, s_faces = _unit_sphere_template(u_segs=6, v_segs=4)
    mesh = rg.Mesh()
    for cx, cy, cz in centers:
        offset = mesh.Vertices.Count
        for vx, vy, vz in s_verts:
            mesh.Vertices.Add(cx + vx * radius, cy + vy * radius, cz + vz * radius)
        for f in s_faces:
            if len(f) == 4:
                mesh.Faces.AddFace(
                    offset + f[0], offset + f[1], offset + f[2], offset + f[3]
                )
            else:
                mesh.Faces.AddFace(offset + f[0], offset + f[1], offset + f[2])

    mesh.Normals.ComputeNormals()
    mesh.Compact()
    return mesh, len(centers), d_used, scale_factor


def _extract_contours(top_mesh, base_z, tolerance):
    """Extract horizontal contour curves highlighting the sand ripple ridges."""
    bbox = top_mesh.GetBoundingBox(True)
    z_min = bbox.Min.Z
    z_max = bbox.Max.Z
    z_span = z_max - z_min
    if z_span <= tolerance * 5.0:
        return []
    interval = z_span / 12.0
    start = rg.Point3d(0.0, 0.0, max(base_z, z_min) + 0.01 * z_span)
    end = rg.Point3d(0.0, 0.0, z_max)
    crvs = rg.Mesh.CreateContourCurves(top_mesh, start, end, interval)
    return list(crvs) if crvs else []


def simulate_water_ripples(
    container,
    time=2,
    frequency=10.0,
    amplitude=0.25,
    tap_count=3,
    tap_size=0.12,
    wave_angle=45.0,
    max_slope=35.0,
    seed=42,
    representation=0,
    resolution=160,
    grain_size_mm=0.35,
    base_height=None,
    tolerance=0.001,
    wall_fade=0.75,
    randomize_tap_strengths=1,
    vibration_frequency_hz=None,
    vibration_acceleration_g=None,
):
    """
    Generate a static final sand-ripple representation inside a container.

    The dry quartz-sand pattern is relaxed internally to a mass-conserving
    quasi-static surface; only the final geometry is returned (no animation or
    intermediate frames). Vibration inputs describe vertical sinusoidal base
    motion; day-phase defaults are scenarios, not measured conditions.

    container      : Rhino.Geometry.Brep (hollow wall frame / planar base) or closed Curve
    time           : slider value 1/2/3 or None -- 1 morning, 2 noon, 3 evening.
                     Preset vibration: 25 Hz/0.6 g, 35 Hz/1.1 g, 50 Hz/2.0 g.
                     These are assumed scenarios; None uses 35 Hz/1.1 g unless
                     explicit vibration inputs are connected.
    frequency      : float in [0.5, 20.0] -- spatial ripple density, not Hz (default 10)
    amplitude      : float in [0.02, 1.0] -- target relief fraction before relaxation (default 0.25)
    tap_count      : int -- number of localized tap-distortion centers (default 3)
    tap_size       : float in [0.05, 2.0] -- influence radius as a fraction of container span (default 0.12)
    wave_angle     : float -- dominant ridge-axis angle in degrees
    max_slope      : float -- effective repose/relaxation angle in degrees (15..35)
    seed           : int -- seed for tap placement, phases, and strength variation
    randomize_tap_strengths : int in [0, 1] -- vary tap strengths deterministically
                     from seed (0 equal; 1 varies the local phase perturbation)
    vibration_frequency_hz : float in [1, 200] -- vertical vibration frequency;
                     overrides the time preset when connected
    vibration_acceleration_g : float in [0, 5] -- peak base acceleration / gravity;
                     overrides the time preset when connected
    representation : int or str -- 0/'mesh' (constant-slope heightfield),
                     1/'voxel' (3D cubic grid), 2/'particle' (equal-sized quartz grains)
    resolution     : int -- grid resolution for mesh & voxel representations (10..160, default 160)
    grain_size_mm  : float -- quartz sand grain diameter in mm (0.05..15, default 0.35)
    base_height    : float or None -- mean initial sand thickness (auto if None)
    tolerance      : float -- geometric intersection and meshing tolerance
    wall_fade      : float in [0, 2] -- ripple fade distance from walls in wavelengths

    Returns a tuple (geometry, contours, tap_points, boundary, status):
        geometry   : Rhino.Geometry.Mesh -- 3D sand representation
        contours   : list of Rhino.Geometry.Curve -- ripple ridge contour curves
        tap_points : list of Rhino.Geometry.Point3d -- active excitation points
        boundary   : Rhino.Geometry.Curve -- extracted inner container boundary
        status     : str -- summary of active parameters and geometry output
    """
    if container is None:
        return (
            None,
            [],
            [],
            None,
            "Waiting for container input (connect your glass wall Brep or closed Curve).",
        )

    # Safe defaults if any GH input is left unconnected (None)
    t_val = _normalize_time_phase(time)
    freq_val = 10.0 if frequency is None else max(0.5, min(20.0, float(frequency)))
    amp_val = 0.25 if amplitude is None else max(0.02, min(1.0, float(amplitude)))
    taps_val = 3 if tap_count is None else max(1, min(32, int(round(float(tap_count)))))
    tsize_val = 0.12 if tap_size is None else max(0.05, min(2.0, float(tap_size)))
    angle_val = 45.0 if wave_angle is None else float(wave_angle)
    slope_val = 35.0 if max_slope is None else float(max_slope)
    seed_val = 42 if seed is None else int(round(float(seed)))
    vibration_preset = (
        _time_profile(t_val)
        if t_val is not None
        else {"frequency_hz": 35.0, "acceleration_g": 1.1}
    )
    vibration_frequency_val = (
        vibration_preset["frequency_hz"]
        if vibration_frequency_hz is None
        else float(vibration_frequency_hz)
    )
    vibration_acceleration_val = (
        vibration_preset["acceleration_g"]
        if vibration_acceleration_g is None
        else float(vibration_acceleration_g)
    )
    if (
        not math.isfinite(vibration_frequency_val)
        or vibration_frequency_val < 1.0
        or vibration_frequency_val > 200.0
    ):
        raise ValueError("vibration_frequency_hz must be between 1 and 200 Hz.")
    if (
        not math.isfinite(vibration_acceleration_val)
        or vibration_acceleration_val < 0.0
        or vibration_acceleration_val > 5.0
    ):
        raise ValueError("vibration_acceleration_g must be between 0 and 5 g.")
    random_strength_value = (
        1.0
        if randomize_tap_strengths is None
        else float(randomize_tap_strengths)
    )
    if not math.isfinite(random_strength_value):
        raise ValueError("randomize_tap_strengths must be 0, 1, or None.")
    random_strengths_val = random_strength_value >= 0.5
    rep_mode = _normalize_representation(0 if representation is None else representation)
    res = max(10, min(160, int(round(float(160 if resolution is None else resolution)))))
    grain_mm = 0.35 if grain_size_mm is None else max(0.05, min(15.0, float(grain_size_mm)))
    tol = 0.001 if tolerance is None else max(1e-6, float(tolerance))
    wall_fade_val = (
        0.75 if wall_fade is None else max(0.0, min(2.0, float(wall_fade)))
    )

    boundary, base_z, wall_height = _extract_boundary(container, tol)
    z_grid, inside, tap_points, meta = _compute_heightfield(
        boundary_curve=boundary,
        base_z=base_z,
        wall_height=wall_height,
        time_val=t_val,
        frequency=freq_val,
        amplitude=amp_val,
        tap_count=taps_val,
        tap_size=tsize_val,
        wave_angle_deg=angle_val,
        max_slope_deg=slope_val,
        seed=seed_val,
        resolution=res,
        base_height_input=base_height,
        tolerance=tol,
        wall_fade_wavelengths=wall_fade_val,
        randomize_tap_strengths=random_strengths_val,
        vibration_frequency_hz=vibration_frequency_val,
        vibration_acceleration_g=vibration_acceleration_val,
    )

    top_mesh = _build_top_surface_mesh(boundary, z_grid, inside, meta, res, tol)
    contours = _extract_contours(top_mesh, base_z, tol)

    if rep_mode == "mesh":
        geometry = _build_solid_sand_mesh(top_mesh, base_z)
        rep_info = "Mesh (constant-slope heightfield): {} verts, {} faces".format(
            geometry.Vertices.Count, geometry.Faces.Count
        )
    elif rep_mode == "voxel":
        geometry, n_vox, v_size = _build_voxel_mesh(z_grid, inside, meta)
        rep_info = "Voxel mesh: {} cubes (size {:.3f}), {} verts, {} faces".format(
            n_vox, v_size, geometry.Vertices.Count, geometry.Faces.Count
        )
    else:
        geometry, n_grains, d_used, scale_f = _build_particle_mesh(
            boundary_curve=boundary,
            z_grid=z_grid,
            meta=meta,
            grain_size_mm=grain_mm,
            seed=seed_val,
            tolerance=tol,
        )
        unit_scale = _mm_to_model_units()
        d_used_mm = d_used / unit_scale
        scale_note = " (auto-scaled {:.1f}x)".format(scale_f) if scale_f > 1.01 else ""
        rep_info = (
            "Particle HCP: {} grains; requested {:.2f} mm, rendered {:.2f} mm{}; "
            "{} verts, {} faces"
        ).format(
            n_grains,
            grain_mm,
            d_used_mm,
            scale_note,
            geometry.Vertices.Count,
            geometry.Faces.Count,
        )

    if t_val is None:
        phase_str = "Manual"
    else:
        phase_str = "{} preset ({})".format(_time_profile(t_val)["name"], t_val)
    phase_str = "{} | random tap strengths={} | seed={}".format(
        phase_str, int(random_strengths_val), seed_val
    )

    unit_scale = _mm_to_model_units()
    doc = Rhino.RhinoDoc.ActiveDoc
    model_unit_name = str(doc.ModelUnitSystem) if doc is not None else "mm assumed"
    span_mm = meta["span"] / unit_scale
    width_mm = meta["width"] / unit_scale
    depth_mm = meta["depth"] / unit_scale
    status = (
        "{} | size {:.1f} x {:.1f} cm ({:.0f} x {:.0f} mm), span {:.1f} cm "
        "({:.0f} mm; {}) | vibration={:.1f} Hz, Gamma={:.2f}, "
        "displacement={:.3f} mm | f={:.1f} (~{:.0f} ridges), amp={:.2f} "
        "(relief {:.1f} mm), taps={} (r={:.2f} span, strength x{:.2f}..x{:.2f}), "
        "angle={:.0f} deg, "
        "repose={:.1f} deg, wall fade={:.2f} lambda, grid max={:.1f} deg, "
        "relaxation {} in {} passes | {}"
    ).format(
        phase_str,
        width_mm / 10.0,
        depth_mm / 10.0,
        width_mm,
        depth_mm,
        span_mm / 10.0,
        span_mm,
        model_unit_name,
        meta["vibration_frequency_hz"],
        meta["vibration_acceleration_g"],
        meta["vibration_amplitude_mm"],
        meta["eff_freq"],
        meta["ripple_count"],
        meta["eff_amplitude"],
        meta["relief_height"] / unit_scale,
        meta["eff_tap_count"],
        meta["eff_tap_radius"] / meta["span"],
        meta["tap_strength_scale_min"],
        meta["tap_strength_scale_max"],
        meta["eff_wave_angle_deg"],
        meta["effective_slope"],
        meta["wall_fade_wavelengths"],
        meta["max_grid_slope"],
        "converged" if meta["relaxation_converged"] else "iteration cap reached",
        meta["relaxation_steps"],
        rep_info,
    )

    return geometry, contours, tap_points, boundary, status
