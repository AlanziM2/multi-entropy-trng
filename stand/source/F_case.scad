// Raspberry Pi 5 case body (grey). Prints as exported: floor on the bed, no supports.
// The cavity, standoffs and port slot are the ones from the first stand's case.
// In use the case stands upright on the front of the carriage: floor against the
// carriage, open (USB / Ethernet) end up, lid facing the lamp.
// Frame: cavity x = 0 (GPIO side) .. in_w (USB-C / micro-HDMI side),
//        y = 0 (closed, SD-card end) .. in_l (open end), z = 0 under the floor.
include <common.scad>

slot_z = floor_t + standoff_h - 1;      // bottom of the port slot

module pi_holes() {
    for (x = [case_gap + pi_hole_inset, case_gap + pi_hole_inset + pi_hole_dy])
        for (y = [case_gap + pi_hole_inset, case_gap + pi_hole_inset + pi_hole_dx])
            translate([x, y, 0]) children();
}

module pi_case() {
    difference() {
        linear_extrude(case_top) case_plan();
        // cavity, running out through the open end
        translate([0, 0, floor_t]) cube([in_w, in_l + 1, case_top]);
        // port slot (USB-C and both micro-HDMI), open to the top so it needs no bridge; the lid closes it
        translate([in_w - 0.01, case_gap + port_slot_from, slot_z]) cube([wall + 1, port_slot_len, case_top]);
        // microSD card opening in the closed end
        translate([in_w / 2 - sd_slot_w / 2, -wall - 1, floor_t + 0.5]) cube([sd_slot_w, wall + 2, standoff_h + 1.5]);
        // four M3 screws through the floor into the carriage
        for (sx = [-1, 1]) for (sy = [-1, 1])
            translate([in_w / 2 + sx * car_screw_dx / 2, in_l / 2 + sy * car_screw_dz / 2, -1])
                cylinder(d = m3_clear, h = floor_t + 2);
        // pilot holes for the lid screws
        for (l = lugs) translate([l[0], l[1], case_top - lug_pilot_depth]) cylinder(d = m3_pilot, h = lug_pilot_depth + 1);
        // pilot holes for the Pi's M2.5 screws
        pi_holes() translate([0, 0, -1]) cylinder(d = pi_pilot, h = floor_t + standoff_h + 2);
    }
    // standoffs under the Pi
    difference() {
        pi_holes() translate([0, 0, floor_t - 0.01]) cylinder(d = standoff_d, h = standoff_h + 0.01);
        pi_holes() translate([0, 0, -1]) cylinder(d = pi_pilot, h = floor_t + standoff_h + 2);
    }
}

pi_case();
