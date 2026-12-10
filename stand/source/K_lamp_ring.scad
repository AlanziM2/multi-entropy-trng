// Lamp ring (black): the lamp base sits inside the rim. Prints as exported.
// Frame: origin at the lamp centre on the table; the bar slot points towards -y (the camera).
// Oversized to 132 mm inside diameter to fit unmeasured lava lamp bases up to ~130 mm,
// with 0.6 mm deep engraved centering grooves at 100, 110 and 120 mm for smaller bases.
include <common.scad>

module lamp_ring() {
    difference() {
        union() {
            cylinder(d = ring_d, h = ring_t, $fn = 120);
            translate([0, 0, ring_t - 0.01]) difference() {
                cylinder(d = rim_in + 2 * rim_w, h = rim_h, $fn = 120);
                translate([0, 0, -1]) cylinder(d = rim_in, h = rim_h + 2, $fn = 120);
            }
        }
        // slot underneath for spacer bar B, and its screw just outside the rim
        translate([-(bar_w / 2 + bar_clear), -ring_d / 2 - 1, -0.01]) cube([bar_w + 2 * bar_clear, bar_tongue_b + 1, bar_t + 0.2]);
        translate([0, -ring_screw_r, 0]) cylinder(d = m3_clear, h = ring_t + 1);
        // gap in the rim at the back in case the power cord leaves the lamp base low down
        translate([-7, rim_in / 2 - 1, ring_t]) cube([14, rim_w + 2, rim_h + 1]);
        // subtle centering grooves on the top floor so smaller bases (100/110/120 mm) align reproducibly
        for (gd = [100, 110, 120])
            if (gd < rim_in - 4)
                translate([0, 0, ring_t - 0.6]) difference() {
                    cylinder(d = gd + 0.8, h = 0.7, $fn = 120);
                    translate([0, 0, -0.1]) cylinder(d = gd - 0.8, h = 0.9, $fn = 120);
                }
    }
}

lamp_ring();
