import Rhino.Geometry as rg

# Inputs : wall_height (28), wall_thick (4), base_thick (3)
# Outputs: box (base slab + 4 walls around the A4 sheet), status, box2 (copy of box)
# The box frames the whole model: inner space = the 210 x 297 mm sheet.
H = 28.0 if wall_height is None else float(wall_height)
W = 4.0 if wall_thick is None else float(wall_thick)
B = 3.0 if base_thick is None else float(base_thick)
SX, SY = 210.0, 297.0

def block(x0, y0, z0, x1, y1, z1):
    P = rg.Point3d
    corners = [P(x0, y0, z0), P(x1, y0, z0), P(x1, y1, z0), P(x0, y1, z0),
               P(x0, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x0, y1, z1)]
    return rg.Brep.CreateFromBox(corners)

try:
    box = [
        block(-W, -W, -B, SX + W, SY + W, 0.0),          # base slab under the sheet
        block(-W, -W, 0.0, SX + W, 0.0, H),              # front wall
        block(-W, SY, 0.0, SX + W, SY + W, H),           # back wall
        block(-W, 0.0, 0.0, 0.0, SY, H),                 # left wall
        block(SX, 0.0, 0.0, SX + W, SY, H),              # right wall
    ]
    status = "box OK | {} parts, valid {} | outer {:.0f} x {:.0f} mm, walls {} mm high".format(len(box), [b is not None for b in box], SX + 2 * W, SY + 2 * W, H)
except Exception as e:
    box = []
    status = "ERROR: " + str(e)

box2 = box
