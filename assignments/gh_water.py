import importlib
importlib.invalidate_caches()
import Rhino.Geometry as rg
import cdf.zones as zn
import cdf.water_sand as ws
importlib.reload(zn)
importlib.reload(ws)

# Inputs : phase (1 morning / 2 noon / 3 evening), frequency (10), amplitude (0.25),
#          tap_count (3), wave_angle (45), seed (7), resolution (100)
# Outputs: water (sand ripples of the water zone), contours, status, water2
# Dominik's rules (ws.simulate_water_ripples) inside OUR water zone: the area below
# the second uneven border of the A4 sheet.
phase = 2 if phase is None else phase
frequency = 10.0 if frequency is None else frequency
amplitude = 0.25 if amplitude is None else amplitude
tap_count = 3 if tap_count is None else tap_count
wave_angle = 45.0 if wave_angle is None else wave_angle
seed = 7 if seed is None else seed
resolution = 100 if resolution is None else resolution

try:
    # container = closed curve of the water zone (bottom-right of the sheet)
    pts = [rg.Point3d(x, y, 0.0) for (x, y) in zn._border_points(*zn.BORDER_2, 2)]
    pts += [rg.Point3d(210.0, 0.0, 0.0), rg.Point3d(pts[0].X, pts[0].Y, 0.0)]
    container = rg.PolylineCurve(pts)

    geometry, contours, taps, boundary, info = ws.simulate_water_ripples(
        container,
        time=phase,
        frequency=frequency,
        amplitude=amplitude,
        tap_count=tap_count,
        wave_angle=wave_angle,
        max_slope=33.0,
        seed=seed,
        representation=0,
        resolution=resolution,
        base_height=3.0,
    )
    water = [geometry]
    status = info[:160]
except Exception as e:
    water, contours = [], []
    status = "ERROR: " + str(e)

water2 = water
