// Base (black). Prints as exported: flat bottom on the bed, no supports.
// Frame: origin on the table under the column centre, +y towards the lamp.
include <common.scad>

module base() {
    sx = col_w + 2 * col_clear;
    sy = col_d + 2 * col_clear;
    difference() {
        union() {
            // plate with a small chamfer round the top edge
            translate([0, base_cy, 0]) hull() {
                linear_extrude(base_t - 1.5) rr2d(base_w, base_l, base_r);
                translate([0, 0, base_t - 1.5]) linear_extrude(1.5) rr2d(base_w - 3, base_l - 3, base_r - 1.5);
            }
            // collar around the column
            linear_extrude(base_t + collar_h) rr2d(collar_w, collar_d, 9);
        }
        // column socket
        translate([-sx / 2, -sy / 2, base_floor]) cube([sx, sy, base_t + collar_h]);
        // M3 set screw through the back of the collar into the column
        translate([0, -collar_d / 2 - 1, base_floor + collar_screw_h]) rotate([-90, 0, 0])
            cylinder(d = m3_clear, h = collar_d / 2);
        // recess for the deck plate, and the weight pocket under it
        translate([0, pocket_from_col, base_t - deck_t]) linear_extrude(deck_t + 1) rr2d(deck_w + 2 * deck_clear, deck_l + 2 * deck_clear, 5 + deck_clear);
        translate([-pocket_w / 2, pocket_from_col - pocket_l / 2, base_floor]) cube([pocket_w, pocket_l, base_t]);
        // slot underneath for spacer bar A, and its screw from the top
        translate([-(bar_w / 2 + bar_clear), base_front - bar_tongue_a, -0.01]) cube([bar_w + 2 * bar_clear, bar_tongue_a + 1, bar_t + 0.2]);
        translate([0, base_front - bar_tongue_a / 2, 0]) {
            cylinder(d = m3_clear, h = base_t + 1);
            translate([0, 0, base_t - 3]) cylinder(d = m3_head_d, h = 4);
        }
    }
}

base();
