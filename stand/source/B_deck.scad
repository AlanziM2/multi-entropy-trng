// Deck plate (grey): drops into the recess in the base and hides the weights. Prints flat.
include <common.scad>

module deck() {
    difference() {
        linear_extrude(deck_t) rr2d(deck_w, deck_l, 5);
        // finger hole for lifting the plate out
        translate([deck_w / 2 - 12, 0, -1]) cylinder(d = 14, h = deck_t + 2);
    }
}

deck();
