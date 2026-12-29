#import "camera_clip.glsl"
layout(location = 0) out vec4 outColor;

vec4 shadeForward();

void main() {
#ifdef KE_TILED
    // Large primitives can span adjacent camera tiles. Reject them before shading.
    clipTile();
#endif
    vec4 color = shadeForward();
#ifdef KE_OPAQUE_COVERAGE
    color.a = 1.0;
#endif
    outColor = color;
}
