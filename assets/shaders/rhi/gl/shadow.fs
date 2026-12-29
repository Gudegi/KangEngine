#version 410 core
#import "shadow_clip.glsl"
in vec2 vTexCoord;
in float vAlpha;

uniform sampler2D ke_g3_b0;
layout(std140) uniform ke_g3_b2 {
    vec4 alphaParams;
};

void main() {
#ifdef KE_TILED
    clipShadowTile();
#endif
    // Match the color-pass cutout so transparent atlas regions do not cast a
    // solid rectangular shadow.
    vec4 texel = texture(ke_g3_b0, vTexCoord);
    float alpha = (alphaParams.y != 0.0 ? texel.r : texel.a) * vAlpha;
    if (alpha < alphaParams.x) {
        discard;
    }
}
