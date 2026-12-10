// Column cap (orange). Prints upside down: flat top on the bed, skirt up.
include <common.scad>

module column_cap() {
    sx = col_w + 2 * col_clear;
    sy = col_d + 2 * col_clear;
    difference() {
        linear_extrude(9) rr2d(col_w + 5, col_d + 5, 5);
        translate([-sx / 2, -sy / 2, 3]) cube([sx, sy, 7]);
    }
}

column_cap();
