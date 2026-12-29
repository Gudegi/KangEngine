#ifdef KE_TILED
flat in vec4 vBounds;
flat in float vTile;

// Discard primitives extending into adjacent camera rectangles.
void clipTile() {
    vec2 local = gl_FragCoord.xy - vBounds.xy;
    if (any(lessThan(local, vec2(0))) || any(greaterThanEqual(local, vBounds.zw)))
        discard;
}
#endif
