# Clay relief - handover (Group 5, Assignment 4 "Serpentine Impressions")

## Files
| File | Where it goes | What it is |
|---|---|---|
| `clay_relief.py` | `src/cdf/` | The whole model (numpy only). Version line: `clay_relief.VERSION` |
| `gh_clay.py` | Grasshopper Python 3 component | Builds the clay mesh, the tool display, the wooden frame |
| `gh_clay_tools.py` | second Grasshopper Python 3 component | Tool solids (Breps) + clay block for the course carving components |
| `assignment-04.gh` | `assignments/` | Slider `t`, `plasticity`, `seed`, Boolean `show_tool` + the two components |

Setup: component inputs `t`, `plasticity`, `seed`, `show_tool`; outputs `clay`, `status`, `clay2`, `cols`, `tool`, `frame`.
The scripts find `src` next to the `.gh` file. First line of `status` must show the same version as the file.
Keep the component's own preview ON, click an empty spot on the canvas (selected = green). Rhino view: Shaded.

## Idea
The snake game only creates the toolpaths. The artwork is the clay response.
Story (9 steps): start hole (angled impact) -> food 1 (small ball) -> stroke 1 -> food 2 (medium) -> stroke 2 ->
food 3 (big) -> stroke 3 -> end hole (angled impact) -> stroke 4. After each food the snake is wider and deeper.
Representation chain: curves/points -> tool solids -> VOLUMETRIC clay grid (0.25 mm voxels) -> mesh.

## Where the physics lives (`clay_relief.py`)
* `DEFAULTS` - plasticity (0 dry .. 1 soft, 0.5 = medium), groove width/depth and growth, tilt, wave, `sigma0`.
* `LAYOUT` - the 5 impacts: position, ball diameter, force.
* `impact_params()` - depth = force / (2 pi R sigma), sigma = sigma0 * (1.3 - plasticity). Angled holes: tilt 65 deg,
  ball slides toward the tail (ramp). Straight impacts: ball pressed vertically.
* `_apply_clay_response()` - rim (volume share pushed up next to the cut), slump (blur, more when soft),
  tearing at the edges (noise, more when dry). `push=` removes the bulge at the entry end of angled impacts.
* `leg_samples()` - width/depth of each stroke (grows per food), tool lifts at both ends.
* `_tool_floor()` / `_ball_sweep_floor()` - the voxel Boolean difference.
* `PROFILE_N` - U-profile of the loop tool (high = flat floor, steep walls).

## Ideas for the physics
1. Conserve volume exactly (rim = removed volume x share).
2. Calibrate depth / rim / slump against the class photos (soft vs dry clay).
3. Show a clear difference between wet and dry clay (tearing, crack lines).
4. Stroke depth could depend on the snake weight, not only on a fixed step.

## Known limits
* The surface is a height map: no undercuts/roofs (the angled hole is a ramp, not a tunnel).
* Slider recomputes in ~1 s (set `RES = 0.5` in `gh_clay.py` for faster previews).
