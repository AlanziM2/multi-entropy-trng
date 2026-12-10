# Camera rig v2 (redesign)

A stand that holds the Raspberry Pi 5 and the Camera Module 3 on one sliding
carriage, and locates the lava lamp (iTotal XL2940) at a fixed distance.

**Status: exported and checked on screen, not yet test-printed.**

- All 15 pieces and the fit test export from `source/` with OpenSCAD 2021.01
  without errors; the files are in `stl/`.
- Every STL is a closed solid. The only overhangs are short bridges (30 mm or
  less) over the bar slots, the key sockets and the case's port openings.
- `source/overlap_check.scad` finds no collisions between neighbouring pieces,
  including the camera cradle tilted 20 degrees either way.
- Checked on 17 Nov 2026 against the official Raspberry Pi 5 and Camera Module 3
  drawings: board sizes, hole patterns, port positions and the camera's
  connector side all match the case and the cradle.
- Every screw length below was checked against the thickness it passes through.
- `rig_v2.png` and `rig_v2_view.html` show the design before the 17 Nov fixes
  (taller Pi standoffs, port slot open at the top, chamfers). The pieces look
  the same apart from the slot; the STL files are the current ones.
- Nothing has been printed. Clearances are the first stand's untested values, so
  the fit test still comes first.

## What to do next

1. Send `stl/fit_test.stl` to the printer first and check the fits below.
2. If a fit is wrong, change the setting in `source/params.scad`, then run
   `bash source/export.sh` (OpenSCAD must be on the PATH, or set `OPENSCAD`).
3. Print the 15 pieces in the colours below. Do not print `assembly.scad` or
   `overlap_check.scad`; they are for checking only.

To rebuild the picture after a change, export the four colour groups from
`source/assembly.scad` (`-D show="black"` and so on) into one folder and run
`python viewer/build.py <that folder> viewer/template.html rig_v2_view.html`.

## Pieces and colours

Each file name starts with the letter the piece has in `rig_v2.png`. The same
name is used in `source/` (`.scad`) and `stl/` (`.stl`).

| Letter | File | Piece | Colour | Print orientation |
|---|---|---|---|---|
| A | `A_base` | Base | Black | Flat bottom down |
| B | `B_deck` | Deck plate over the weights | Grey | Flat |
| C | `C_column_lower`, `C_column_upper` | Column halves | White | Lying on the back, scale marks up |
| C | `C_column_key` | Key that joins the halves | White | Flat |
| D | `D_column_cap` | Column cap | Orange | Upside down, flat top on the bed |
| E | `E_carriage` | Carriage | Black | Column hole upright |
| F | `F_case` | Pi 5 case body | Grey | Floor down |
| G | `G_lid` | Case lid with vents and camera ears | White | Inside face down, ears up |
| H | `H_cradle` | Camera cradle and lens hood | Orange | Back down, open front up |
| I | `I_knob_height`, `I_knob_tilt` | Thumb knobs | Orange | Flat |
| J | `J_bar_base`, `J_bar_lamp` | Spacer bars | White | As exported |
| K | `K_lamp_ring` | Lamp ring | Black | As exported |

`fit_test`, `assembly`, `overlap_check`, `params` and `common` have no letter
because they are not pieces in the picture.

15 pieces: black 3, white 6, grey 2, orange 4. The largest pieces are the base
(`150 x 170 mm`) and the oversized lamp ring (`162 mm` diameter), so every part
fits on a 180 x 180 mm or larger bed. PETG if possible (the lamp is warm),
otherwise PLA. 0.2 mm layers, 3 walls, 20% infill. The design intends no
supports; check this in the slicer.

## Fit test

1. The short column piece slides through the first ring (the carriage's hole)
   with a little friction. Too tight or loose: change `sleeve_clear` by 0.1.
2. The key piece pushes firmly into the column socket. Change `key_clear`.
3. An M2.5 screw bites into the standoff. Change `pi_pilot`.
4. An M3 screw bites into the small hole, and an M3 nut drops into the slot.
   Change `m3_pilot`, `m3_nut_af`, `m3_nut_t`.
5. The short column piece pushes into the second ring (the base socket and
   column cap) firmly but by hand. Change `col_clear`.

The test pieces have the same chamfers as the real parts, so the result carries
over. Edges that touch the bed and must fit are chamfered 0.5 mm, which cancels
the "elephant's foot" of the first layers.

## Sizes that were assumed, not measured

- **Lamp ring oversized for safety (`K_lamp_ring.stl`):** Updated on 29 Nov 2026 to
  **132 mm inside rim diameter** (`lamp_base_d = 128`, `lamp_clear = 2`, outer
  disc `162 mm`) so it comfortably fits unmeasured lava lamp bases up to ~130 mm
  without needing a reprint. Three **0.6 mm deep engraved centering grooves**
  (at 100 mm, 110 mm, and 120 mm) are recessed into the floor of the ring so
  smaller lamp bases still center reproducibly for every Chapter 5 run.
- Pi 5 and Camera Module 3 hole spacings: published values, carried over from
  the first stand (`pi_hole_dx`, `pi_hole_dy`, `cam_hole_dx`, `cam_hole_dz`).
- Camera lens: the standard lens is assumed. The spacer bars put the lens
  about 259 to 309 mm from the lamp centre, in 10 mm steps.

## Hardware

- 4 x M2.5 x 6 screws: Pi to case
- 4 x M2 x 10 screws with nuts: camera to cradle
- 4 x M3 x 10 pan-head screws: case floor to carriage (they sit under the Pi)
- 4 x M3 x 8 screws: lid to case
- 2 x M3 x 8 pan-head or socket-head screws: column halves to the key
- 1 x M3 x 16 screw: collar set screw into the column
- 1 x M3 x 10 screw: bar A to the base
- 1 x M3 x 6 screw: bar B to the lamp ring (a 10 mm screw would stick out under the ring)
- 2 x M3 x 8 countersunk screws with nuts: bar to bar
- 1 x M3 x 16 hex bolt, fully threaded (in the tilt knob), 1 x M3 x 12 screw, 2 x M3 nuts: tilt axis
- 1 x M4 x 16 hex bolt, fully threaded (in the height knob), 1 x M4 nut: height lock
- 1 x camera cable for Raspberry Pi 5 (22-pin to 15-pin), 200 mm or longer
- Coins, washers or bolts as weight under the deck plate

## Assembly

1. Push the key into the lower column half, push the upper half on, and drive one
   M3 screw into the key from the back of each half.
2. Push the column into the base collar, scale facing the front, and fit the set
   screw from the back of the collar. Fill the pocket with weights; fit the deck plate.
3. Drop the M4 nut into the pocket inside the carriage, start the knob bolt from
   outside, and slide the carriage onto the column.
4. Screw the case floor to the front of the carriage (four M3 from inside the
   case), open end up. Screw the Pi onto the standoffs, USB and Ethernet ports up.
5. Screw the camera into the cradle, ribbon connector at the bottom. Feed the
   ribbon through the slot in the lid and plug it into the Pi. Screw the lid on.
6. Slide an M3 nut into each side slot at the back of the cradle. Hold the cradle
   between the ears and fit the knob bolt on one side and the plain screw on the other.
7. Push bar A under the base and bar B under the lamp ring; fit their screws.
   Overlap the thin ends, bar B on top, and join them with two countersunk screws
   from below. Stand the lamp in the ring.
8. Set the height so the camera faces the middle of the glass, tilt, and tighten
   both knobs. Write down the scale reading and the bar holes used.
