#ifdef KE_TILED
layout(location = 12) in float aCameraRow;
flat out vec4 shadowBounds;

void projectShadowTile(int row) {
    vec2 grid = vec2(shadowInfo.w, 2.0);
    vec2 cell = vec2(row % int(grid.x), 1 - row / int(grid.x));
    gl_Position.xy = (gl_Position.xy + (2.0 * cell + 1.0 - grid) * gl_Position.w) / grid;
    shadowBounds = vec4(cell, cell + 1.0) * cascadeMapSizes.x;
}
#endif
