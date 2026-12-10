// Fit test (any colour): print this first, it is small. It checks the fits that
// matter before the large pieces are printed. See README.md for what to check.
// Every test piece has the same clearances and chamfers as the real parts.
include <common.scad>
hx = col_w + 2 * sleeve_clear;
hy = col_d + 2 * sleeve_clear;
sx = col_w + 2 * col_clear;
sy = col_d + 2 * col_clear;
ks_w = key_w + 2 * key_clear;
ks_t = key_t + 2 * key_clear;
c = foot_chamfer * sqrt(2);

// 1. ring with the carriage's column hole (sleeve_clear), lead-in chamfers as on the carriage
difference() {
    linear_extrude(10) rr2d(hx + 10, hy + 10, 4);
    translate([-hx / 2, -hy / 2, -1]) cube([hx, hy, 12]);
    for (z = [0, 10]) translate([0, 0, z]) mirror([0, 0, z > 0 ? 1 : 0]) hull() {
        translate([0, 0, -0.01]) linear_extrude(0.01) square([hx + 2 * lead_chamfer, hy + 2 * lead_chamfer], center = true);
        translate([0, 0, lead_chamfer]) linear_extrude(0.01) square([hx, hy], center = true);
    }
}
// 2. short piece of column with the key socket, lying on its back like the real column
translate([30, -col_w / 2, 0]) difference() {
    cube([35, col_w, col_d]);
    translate([15, (col_w - ks_w) / 2, (col_d - ks_t) / 2]) cube([21, ks_w, ks_t]);
    for (y = [0, col_w]) translate([17.5, y, 0]) rotate([0, 90, 0]) rotate([0, 0, 45]) cube([c, c, 37], center = true);
}
// 3. short piece of key, chamfered underneath like the real key
translate([30, col_w / 2 + 6, 0]) difference() {
    cube([25, key_w, key_t]);
    for (y = [0, key_w]) translate([12.5, y, 0]) rotate([45, 0, 0]) cube([27, c, c], center = true);
    for (x = [0, 25]) translate([x, key_w / 2, 0]) rotate([0, 45, 0]) cube([c, key_w + 2, c], center = true);
}
// 4. block with one Pi standoff (M2.5), one M3 pilot hole and one M3 nut slot
translate([-52, -12, 0]) difference() {
    union() {
        cube([24, 24, 4]);
        translate([6, 6, 0]) cylinder(d = standoff_d, h = 4 + standoff_h);
    }
    translate([6, 6, -1]) cylinder(d = pi_pilot, h = 4 + standoff_h + 2);
    translate([18, 6, -1]) cylinder(d = m3_pilot, h = 6);
    translate([12 - m3_nut_af / 2, 16, -1]) cube([m3_nut_af, m3_nut_t, 6]);
}
// 5. ring with the socket size of the base and the column cap (col_clear)
translate([0, -36, 0]) difference() {
    linear_extrude(10) rr2d(sx + 8, sy + 8, 4);
    translate([-sx / 2, -sy / 2, -1]) cube([sx, sy, 12]);
}
