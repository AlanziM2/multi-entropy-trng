// Camera rig v2 - all sizes in millimetres.
// Change a value here and export again (see README.md).
// Values marked "v1" are carried over unchanged from the first stand's params.scad.
$fn = 64;

// --- Printing -------------------------------------------------------------------
foot_chamfer = 0.5;     // 45-degree chamfer on edges that touch the bed and must fit: cancels 'elephant's foot'
lead_chamfer = 0.8;     // lead-in chamfer at both ends of the carriage's column hole

// --- Screws ------------------------------------------------------------------
m3_clear = 3.3;         // M3 clearance hole (v1)
m3_pilot = 2.5;         // M3 screw cuts its own thread (v1)
m3_head_d = 6.5;        // counterbore for an M3 pan head
joint_head_depth = 3.2; // counterbore depth for the column joint screws: a pan (2.4) or socket (3.0) head sits below the surface
m3_nut_af = 5.9;        // M3 nut across flats, plus clearance
m3_nut_t = 2.8;         // M3 nut thickness, plus clearance
m4_clear = 4.4;         // M4 clearance hole (v1)
m4_nut_af = 7.4;        // M4 nut across flats, plus clearance (v1)
m4_nut_t = 3.5;         // (v1)

// --- Lamp: iTotal XL2940 (oversized safely to fit unmeasured bases up to ~130 mm) ---
lamp_base_d = 128;      // oversized safely (132 mm inside rim; engraved 100/110/120 mm centering rings)
lamp_clear = 2;         // gap per side between lamp_base_d and the rim

// --- Column (two halves joined by a key) -----------------------------------------
col_w = 30;             // width, left to right
col_d = 18;             // depth, front to back
col_seg = 155;          // length of each half (two halves = 310 mm)
col_clear = 0.2;        // gap per side in the base socket (v1 base_socket_clear)
sleeve_clear = 0.4;     // gap per side between column and carriage (v1)
key_w = 12;             // joining key
key_t = 8;
key_len = 59;
key_clear = 0.2;        // gap per side between key and its sockets (v1 joint_clear)
key_socket = 30;        // socket depth in each column half
joint_screw = 15;       // joint screw distance from the joint face
scale_from = 60;        // height scale: first and last mark, in mm above the table
scale_to = 300;

// --- Base --------------------------------------------------------------------
base_w = 150;
base_l = 170;
base_t = 14;
base_r = 26;            // corner radius
base_back = 45;         // column centre to the back edge
base_floor = 4;         // plastic left under the column and under the weights
collar_w = 52;          // collar around the column socket
collar_d = 40;
collar_h = 30;          // collar height above the base top
collar_screw_h = 25;    // set screw height above the bottom of the column
deck_w = 124;           // deck plate recess (the plate is 0.4 smaller)
deck_l = 72;
deck_t = 2;
deck_clear = 0.4;       // gap per side between the deck plate and its recess
pocket_w = 120;         // weight pocket under the deck plate
pocket_l = 68;
pocket_from_col = 64;   // pocket centre, measured forward from the column centre

// --- Carriage ------------------------------------------------------------------
car_w = 50;
car_d = 40;
car_h = 50;
car_r = 7;
car_screw_dx = 32;      // case mounting screws: spacing left-right
car_screw_dz = 26;      // and up-down

// --- Raspberry Pi 5 (v1) -----------------------------------------------------------
pi_l = 85;
pi_w = 56;
pi_hole_dx = 58;        // mounting hole spacing along the board
pi_hole_dy = 49;        // mounting hole spacing across the board
pi_hole_inset = 3.5;
pi_pilot = 2.2;         // pilot hole for M2.5 screws
standoff_d = 6;
standoff_h = 7;         // 2 mm taller than v1: clears the case screw heads under the board and the Active Cooler's push pins

// --- Pi case (cavity and port slot as in v1) ------------------------------------------
wall = 2.5;
floor_t = 2.5;
case_gap = 3.5;         // space between board edge and wall
case_inner_h = 30;      // room for board, cooler and fan
case_r = 3;             // outside corner radius at the closed end
port_slot_from = 2;     // USB-C / micro-HDMI slot start, from the board's SD-card end
port_slot_len = 50;
sd_slot_w = 16;         // opening for the microSD card in the closed end
lug_d = 9;              // lid screw lugs
lug_off = 2.5;          // lug centre distance outside the wall
lug_side_y = 84;        // position of the two side lugs along the case
lug_back_x = 12;        // position of the two end lugs, from each side wall
lug_pilot_depth = 10;

// --- Lid, camera ears ---------------------------------------------------------------
lid_t = 2.5;
cam_y = 58;             // camera centre, measured along the case from its closed end
slot_w = 24;            // camera ribbon slot (v1)
slot_h = 4;
slot_y = 36;            // ribbon slot centre, just below the cradle
vent_d = 6;             // hexagon vent, corner to corner
vent_dx = 7.2;
vent_dy = 7;
ear_t = 5;
ear_len = 14;
pivot_h = 16;           // tilt axis height above the lid
hinge_clear = 0.3;      // gap per side between cradle and ear (v1)

// --- Camera cradle (Camera Module 3) ----------------------------------------------------
cr_w = 44;
cr_h = 34;
cr_d = 21;              // total depth; the front 18 mm is the lens hood
cr_back = 3;
cr_r = 4;
cav_w = 28;             // pocket for the 25 x 24 mm camera board
cav_h = 28;
pivot_z = 8;            // tilt axis distance from the cradle's back face
cam_hole_dx = 21;       // (v1)
cam_hole_dz = 12.5;     // (v1)
cam_hole_d = 2.4;       // M2 clearance (v1)
cam_standoff_h = 3;     // (v1)
cam_top_margin = 2;     // gap above the camera board inside the pocket
cam_hole_from_top = 2;  // upper holes are this far below the board's top edge
ribbon_notch_w = 18;

// --- Knobs -------------------------------------------------------------------------
knob_d = 24;
knob_h = 8;

// --- Spacer bars and lamp ring --------------------------------------------------------
bar_w = 28;
bar_t = 5;
bar_len = 140;          // each of the two bars
bar_lap = 90;           // half-thickness part where the two bars overlap
bar_tongue_a = 20;      // bar A: length inside the base
bar_tongue_b = 30;      // bar B: length inside the lamp ring
bar_clear = 0.4;        // gap per side between a bar and its slot in the base or ring
ring_d = 162;           // sized for 132 mm rim_in + 6 mm rim_w + M3 screw margin (fits 180+ mm beds)
ring_t = 8;
rim_w = 6;
rim_h = 6;
ring_screw_r = 76.5;    // bar screw, centred in the 9 mm ledge outside the rim (keeps bar_b_pilot = 25.5)
