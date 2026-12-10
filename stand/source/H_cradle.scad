// Camera cradle with built-in lens hood (orange). Holds the Camera Module 3 and tilts
// between the two ears on the lid. Prints as exported: back on the bed, open front up.
// Frame: x = width (centred), y = up in use (centred), z = 0 back .. cr_d front.
include <common.scad>

cam_top_hole_y = cav_h / 2 - cam_top_margin - cam_hole_from_top;   // upper camera holes

module cam_holes() {
    for (sx = [-1, 1]) for (y = [cam_top_hole_y, cam_top_hole_y - cam_hole_dz])
        translate([sx * cam_hole_dx / 2, y, 0]) children();
}

module cradle() {
    difference() {
        linear_extrude(cr_d) rr2d(cr_w, cr_h, cr_r);
        // pocket for the camera; its walls form the lens hood
        translate([-cav_w / 2, -cav_h / 2, cr_back]) cube([cav_w, cav_h, cr_d]);
        // notch in the bottom wall for the ribbon cable
        translate([-ribbon_notch_w / 2, -cr_h / 2 - 1, cr_back]) cube([ribbon_notch_w, (cr_h - cav_h) / 2 + 2, cr_d]);
        // tilt axis: M3 bolt from each ear into a nut held in the side wall
        translate([-cr_w / 2 - 1, 0, pivot_z]) rotate([0, 90, 0]) cylinder(d = m3_clear, h = cr_w + 2);
        for (sx = [-1, 1])
            translate([sx * (cav_w / 2 + cr_w / 2) / 2 - m3_nut_t / 2, -m3_nut_af / 2, -0.01])
                cube([m3_nut_t, m3_nut_af, pivot_z + m3_nut_af / 2 + 0.4]);
        // M2 camera screws
        cam_holes() translate([0, 0, -1]) cylinder(d = cam_hole_d, h = cr_back + cam_standoff_h + 2);
    }
    // standoffs keep the camera's back components off the cradle
    difference() {
        cam_holes() translate([0, 0, cr_back - 0.01]) cylinder(d = cam_hole_d + 2.6, h = cam_standoff_h + 0.01);
        cam_holes() translate([0, 0, -1]) cylinder(d = cam_hole_d, h = cr_back + cam_standoff_h + 2);
    }
}

cradle();
