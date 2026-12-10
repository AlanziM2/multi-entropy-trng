// Case lid with vents and the two camera ears (white).
// Prints as exported: inside face on the bed, ears standing up, no supports.
// Same x / y frame as F_case.scad; z = 0 is the inside face.
include <common.scad>

module ear() {
    difference() {
        hull() {
            translate([-ear_t / 2, -ear_len / 2, -0.01]) cube([ear_t, ear_len, 0.1]);
            translate([-ear_t / 2, 0, pivot_h]) rotate([0, 90, 0]) cylinder(d = ear_len - 2, h = ear_t);
        }
        translate([-ear_t / 2 - 1, 0, pivot_h]) rotate([0, 90, 0]) cylinder(d = m3_clear, h = ear_t + 2);
    }
}

module lid() {
    linear_extrude(lid_t) difference() {
        case_plan();
        // screw holes over the four lugs
        for (l = lugs) translate([l[0], l[1]]) circle(d = m3_clear);
        // camera ribbon slot
        translate([in_w / 2 - slot_w / 2, slot_y - slot_h / 2]) square([slot_w, slot_h]);
        // hexagon vents, left out around the ribbon slot
        for (j = [0 : 10]) for (i = [0 : 4]) {
            x = in_w / 2 + (i - 2) * vent_dx + ((j % 2) - 0.5) * vent_dx / 2;
            y = 10 + j * vent_dy;
            if (abs(y - slot_y) > 6) translate([x, y]) circle(d = vent_d, $fn = 6);
        }
    }
    for (s = [-1, 1]) translate([in_w / 2 + s * ear_dx, cam_y, lid_t]) ear();
}

lid();
