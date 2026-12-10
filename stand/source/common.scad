// Shared sizes and shapes (not a printed part).
include <params.scad>

// --- derived sizes ---------------------------------------------------------------
in_w = pi_w + 2 * case_gap;             // case cavity width (63)
in_l = pi_l + 2 * case_gap;             // case cavity length (92)
case_top = floor_t + case_inner_h;      // height of the case walls (32.5)
base_cy = base_l / 2 - base_back;       // base plate centre, forward of the column
base_front = base_l - base_back;        // base front edge, forward of the column
ear_gap = cr_w + 2 * hinge_clear;       // space between the two camera ears
ear_dx = ear_gap / 2 + ear_t / 2;       // ear centre distance from the case centre line
rim_in = lamp_base_d + 2 * lamp_clear;  // inside diameter of the lamp rim
bar_b_pilot = bar_tongue_b - (ring_d / 2 - ring_screw_r);

// lid screw lugs: [x, y, side]  side 0 = closed end, 1 = left wall, 2 = right wall
lugs = [[lug_back_x, -wall - lug_off, 0], [in_w - lug_back_x, -wall - lug_off, 0],
        [-wall - lug_off, lug_side_y, 1], [in_w + wall + lug_off, lug_side_y, 2]];

// --- 2D helpers -------------------------------------------------------------------
module rr2d(w, d, r) {                  // rounded rectangle, centred
    hull() for (sx = [-1, 1]) for (sy = [-1, 1])
        translate([sx * (w / 2 - r), sy * (d / 2 - r)]) circle(r = r);
}

module lug2d(l) {
    translate([l[0], l[1]]) {
        circle(d = lug_d);
        if (l[2] == 0) translate([-lug_d / 2, 0]) square([lug_d, lug_off + 0.1]);
        if (l[2] == 1) translate([0, -lug_d / 2]) square([lug_off + 0.1, lug_d]);
        if (l[2] == 2) translate([-lug_off - 0.1, -lug_d / 2]) square([lug_off + 0.1, lug_d]);
    }
}

// Outline shared by the case and its lid. Case frame: cavity x = 0 (GPIO side) .. in_w
// (USB-C / micro-HDMI side), y = 0 (closed, SD-card end) .. in_l (open USB / Ethernet end).
module case_plan() {
    hull() {
        translate([-wall + case_r, -wall + case_r]) circle(r = case_r);
        translate([in_w + wall - case_r, -wall + case_r]) circle(r = case_r);
        translate([-wall, in_l - 1]) square([in_w + 2 * wall, 1]);
    }
    for (l = lugs) lug2d(l);
}

// --- column half -------------------------------------------------------------------
// Print frame: lying on its BACK face. x = along the column (0 = lower end),
// y = width, z = depth; the front face with the height scale is on top.
module column_half(lower) {
    ks_w = key_w + 2 * key_clear;
    ks_t = key_t + 2 * key_clear;
    jx = lower ? col_seg - joint_screw : joint_screw;      // joint screw position
    h0 = lower ? base_floor : base_floor + col_seg;        // table height of this half's lower end
    difference() {
        cube([col_seg, col_w, col_d]);
        // socket for the joining key
        translate([lower ? col_seg - key_socket : -1, (col_w - ks_w) / 2, (col_d - ks_t) / 2])
            cube([key_socket + 1, ks_w, ks_t]);
        // joint screw from the back, head sunk below the surface so the carriage can pass
        translate([jx, col_w / 2, -1]) cylinder(d = m3_clear, h = (col_d - ks_t) / 2 + 1.5);
        translate([jx, col_w / 2, -0.01]) cylinder(d = m3_head_d, h = joint_head_depth);
        // chamfer the two long edges on the bed so the column is not wider at its back
        for (y = [0, col_w]) translate([col_seg / 2, y, 0]) rotate([0, 90, 0]) rotate([0, 0, 45])
            cube([foot_chamfer * sqrt(2), foot_chamfer * sqrt(2), col_seg + 2], center = true);
        // pilot for the set screw in the base collar
        if (lower) translate([collar_screw_h, col_w / 2, -1]) cylinder(d = m3_pilot, h = 9);
        // height scale: a mark every 10 mm, longer every 50 mm
        for (h = [scale_from : 10 : scale_to]) {
            x = h - h0;
            mark = (h % 50 == 0) ? 9 : 5;
            if (x > 2 && x < col_seg - 2)
                translate([x - 0.4, col_w - mark, col_d - 0.6]) cube([0.8, mark + 0.01, 0.7]);
        }
    }
}

// Joining key: pushes into both column halves; one M3 screw from each half bites into it.
module column_key() {
    difference() {
        cube([key_len, key_w, key_t]);
        for (y = [0, key_w]) translate([key_len / 2, y, 0]) rotate([45, 0, 0])
            cube([key_len + 2, foot_chamfer * sqrt(2), foot_chamfer * sqrt(2)], center = true);
        for (x = [0, key_len]) translate([x, key_w / 2, 0]) rotate([0, 45, 0])
            cube([foot_chamfer * sqrt(2), key_w + 2, foot_chamfer * sqrt(2)], center = true);
        for (s = [-1, 1]) translate([key_len / 2 + s * joint_screw, key_w / 2, -1])
            cylinder(d = m3_pilot, h = key_t + 2);
    }
}

// --- thumb knob ---------------------------------------------------------------------
// The hex bolt head drops into the pocket on top; the flat underside faces the part.
module knob(bolt_d, hex_af, hex_k) {
    difference() {
        cylinder(d = knob_d, h = knob_h);
        for (i = [0 : 7]) rotate([0, 0, i * 45]) translate([knob_d / 2 + 1.5, 0, -1])
            cylinder(d = 6, h = knob_h + 2);
        translate([0, 0, -1]) cylinder(d = bolt_d + 0.4, h = knob_h + 2);
        translate([0, 0, knob_h - hex_k - 0.5]) cylinder(d = (hex_af + 0.3) / cos(30), h = hex_k + 1, $fn = 6);
    }
}

// --- spacer bar ---------------------------------------------------------------------
// x = along the bar, starting at the end that goes into the base (A) or the lamp ring (B).
// The far part is half thickness with a row of holes, so the two bars overlap and the
// distance can be set in 10 mm steps. csk = countersink the holes on the bed side.
module bar(pilot_x, csk) {
    full = bar_len - bar_lap;
    difference() {
        union() {
            translate([0, -bar_w / 2, 0]) cube([full, bar_w, bar_t]);
            translate([full - 0.01, -bar_w / 2, 0]) cube([bar_lap + 0.01, bar_w, bar_t / 2]);
        }
        translate([pilot_x, 0, -1]) cylinder(d = m3_pilot, h = bar_t + 2);
        for (x = [full + 10 : 10 : bar_len - 10]) {
            translate([x, 0, -1]) cylinder(d = m3_clear, h = bar_t + 2);
            if (csk) translate([x, 0, -0.01]) cylinder(d1 = 6.6, d2 = m3_clear, h = 1.7);
        }
    }
}
