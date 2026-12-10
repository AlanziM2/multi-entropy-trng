// The whole rig put together, in colour. FOR VIEWING ONLY - do not print this file.
// Open it in OpenSCAD and press F5. Change the three values below to move things.
// Rig frame: origin on the table under the column centre, +y towards the lamp, z up.
include <common.scad>
use <A_base.scad>
use <B_deck.scad>
use <D_column_cap.scad>
use <E_carriage.scad>
use <F_case.scad>
use <G_lid.scad>
use <H_cradle.scad>
use <K_lamp_ring.scad>

car_z = 185;            // carriage height above the table
tilt = 3;               // camera tilt in degrees
bar_overlap = 60;       // how far the two bars overlap: 40 to 90, in steps of 10
show = "all";           // "all", or one colour: "black", "white", "grey", "orange"

BLACK = [0.15, 0.16, 0.17];
WHITE = [0.95, 0.95, 0.92];
GREY = [0.54, 0.56, 0.60];
ORANGE = [0.95, 0.42, 0.10];

ring_y = base_front + (2 * bar_len - bar_tongue_a - bar_tongue_b - bar_overlap) + ring_d / 2;

// column print frame (lying down) -> standing in the rig, lower end at height z0
module col_place(w, t, z0) {
    multmatrix([[0, 1, 0, -w / 2], [0, 0, 1, -t / 2], [1, 0, 0, z0], [0, 0, 0, 1]]) children();
}
// case frame -> upright on the front of the carriage, open end up, lid towards the lamp
module case_place() {
    translate([in_w / 2, car_d / 2, car_z + car_h / 2 - in_l / 2]) rotate([0, 0, 180]) rotate([90, 0, 0]) children();
}

// ---- every piece in its place ----
module p_base() { base(); }
module p_deck() { translate([0, pocket_from_col, base_t - deck_t]) deck(); }
module p_col_lower() { col_place(col_w, col_d, base_floor) column_half(true); }
module p_col_upper() { col_place(col_w, col_d, base_floor + col_seg) column_half(false); }
module p_key() { col_place(key_w, key_t, base_floor + col_seg - key_len / 2) column_key(); }
module p_cap() { translate([0, 0, base_floor + 2 * col_seg + 3]) rotate([180, 0, 0]) column_cap(); }
module p_carriage() { translate([0, 0, car_z]) carriage(); }
module p_knob_height() { translate([car_w / 2 + 1.3, 0, car_z + car_h / 2]) rotate([0, 90, 0]) knob(4, 7, 2.8); }
module p_case() { case_place() pi_case(); }
module p_lid() { case_place() translate([0, 0, case_top]) lid(); }
module p_cradle(a = tilt) {
    case_place() translate([in_w / 2, cam_y, case_top + lid_t + pivot_h])
        rotate([a, 0, 0]) translate([0, 0, -pivot_z]) cradle();
}
module p_knob_tilt() {
    case_place() translate([in_w / 2 - ear_dx - ear_t / 2 - 0.5, cam_y, case_top + lid_t + pivot_h])
        rotate([0, -90, 0]) knob(3, 5.5, 2);
}
module p_bar_a() { translate([0, base_front - bar_tongue_a, 0]) rotate([0, 0, 90]) bar(bar_tongue_a / 2, true); }
module p_bar_b() {
    translate([0, ring_y - ring_d / 2 + bar_tongue_b, bar_t]) rotate([0, 0, -90]) rotate([180, 0, 0]) bar(bar_b_pilot, false);
}
module p_ring() { translate([0, ring_y, 0]) lamp_ring(); }

module black_parts() { p_base(); p_carriage(); p_ring(); }
module white_parts() { p_col_lower(); p_col_upper(); p_key(); p_lid(); p_bar_a(); p_bar_b(); }
module grey_parts() { p_deck(); p_case(); }
module orange_parts() { p_cap(); p_knob_height(); p_cradle(); p_knob_tilt(); }

if (show == "all" || show == "black") color(BLACK) black_parts();
if (show == "all" || show == "white") color(WHITE) white_parts();
if (show == "all" || show == "grey") color(GREY) grey_parts();
if (show == "all" || show == "orange") color(ORANGE) orange_parts();

// the lamp (not printed): iTotal XL2940, 36 cm tall, base about 11 cm
if (show == "all") %translate([0, ring_y, ring_t]) {
    cylinder(d1 = lamp_base_d, d2 = 60, h = 105);
    translate([0, 0, 105]) cylinder(d1 = 82, d2 = 48, h = 215);
    translate([0, 0, 320]) cylinder(d1 = 49, d2 = 36, h = 40);
}
