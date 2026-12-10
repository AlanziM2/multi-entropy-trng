// Carriage (black): slides on the column and carries the Pi case on its front face.
// Prints as exported, column hole upright. Frame: origin at the column centre, z = 0 bottom,
// +y = front (towards the lamp), +x = the side with the height knob.
include <common.scad>

module carriage() {
    hx = col_w + 2 * sleeve_clear;
    hy = col_d + 2 * sleeve_clear;
    difference() {
        linear_extrude(car_h) rr2d(car_w, car_d, car_r);
        // column hole
        translate([-hx / 2, -hy / 2, -1]) cube([hx, hy, car_h + 2]);
        // lead-in chamfers at both ends (the bottom one also cancels elephant's foot)
        for (z = [0, car_h]) translate([0, 0, z]) mirror([0, 0, z > 0 ? 1 : 0]) hull() {
            translate([0, 0, -0.01]) linear_extrude(0.01) square([hx + 2 * lead_chamfer, hy + 2 * lead_chamfer], center = true);
            translate([0, 0, lead_chamfer]) linear_extrude(0.01) square([hx, hy], center = true);
        }
        // height lock: M4 bolt from the +x side, nut in a hex pocket facing the column
        translate([hx / 2, 0, car_h / 2]) rotate([0, 90, 0]) {
            translate([0, 0, -1]) cylinder(d = m4_clear, h = car_w / 2);
            translate([0, 0, -1]) rotate([0, 0, 30]) cylinder(d = m4_nut_af / cos(30), h = m4_nut_t + 1, $fn = 6);
        }
        // four M3 pilot holes in the front face for the Pi case
        for (sx = [-1, 1]) for (sz = [-1, 1])
            translate([sx * car_screw_dx / 2, car_d / 2 - 8, car_h / 2 + sz * car_screw_dz / 2])
                rotate([-90, 0, 0]) cylinder(d = m3_pilot, h = 9);
    }
}

carriage();
