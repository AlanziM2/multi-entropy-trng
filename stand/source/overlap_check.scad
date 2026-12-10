// Overlap check between neighbouring pieces. NOT a printed part.
// Each pair should have NO shared volume. Run, for pair = 0 .. 15:
//   openscad -D pair=3 -o out.stl source/overlap_check.scad
// "Current top level object is empty" means the pair does not overlap (good).
// An STL with triangles means the two pieces collide.
use <assembly.scad>

pair = 0;

module first() {
    if (pair == 0 || pair == 1 || pair == 2) p_base();
    if (pair == 3 || pair == 5) p_col_lower();
    if (pair == 4 || pair == 6) p_col_upper();
    if (pair == 7 || pair == 8) p_carriage();
    if (pair == 9 || pair == 15) p_case();
    if (pair == 10 || pair == 11 || pair == 12) p_lid();
    if (pair == 13) p_bar_a();
    if (pair == 14) p_bar_b();
}

module second() {
    if (pair == 0) p_col_lower();
    if (pair == 1) p_deck();
    if (pair == 2) p_bar_a();
    if (pair == 3 || pair == 4) p_key();
    if (pair == 5) p_col_upper();
    if (pair == 6) p_cap();
    if (pair == 7 || pair == 15) p_col_upper();
    if (pair == 8) p_case();
    if (pair == 9) p_lid();
    if (pair == 10) p_cradle(0);
    if (pair == 11) p_cradle(20);
    if (pair == 12) p_cradle(-20);
    if (pair == 13) p_bar_b();
    if (pair == 14) p_ring();
}

intersection() {
    first();
    second();
}
