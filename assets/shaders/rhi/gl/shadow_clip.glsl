#ifdef KE_TILED
flat in vec4 shadowBounds;

void clipShadowTile() {
    if (any(lessThan(gl_FragCoord.xy, shadowBounds.xy)) ||
        any(greaterThanEqual(gl_FragCoord.xy, shadowBounds.zw)))
        discard;
}
#endif
