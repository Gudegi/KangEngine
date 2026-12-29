#import "camera_clip.glsl"
layout(location = 0) out vec4 outColor;

void writeForwardColor(vec4 color) {
#ifdef KE_TILED
    clipTile();
#endif
#ifdef KE_OPAQUE_COVERAGE
    color.a = 1.0;
#endif
    outColor = color;
}
