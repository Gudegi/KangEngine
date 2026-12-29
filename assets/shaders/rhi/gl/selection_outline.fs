#version 410 core
in vec2 TexCoord;
out vec4 FragColor;

uniform sampler2D ke_g3_b0;
uniform sampler2D ke_g3_b1;
layout(std140) uniform ke_g3_b3 {
    vec4 uTexelSizeAndRadius;
    vec4 uOutlineColor;
    vec4 uOutlineUvBounds;
};

void main() {
    vec4 sceneColor = texture(ke_g3_b0, TexCoord);
    if (any(lessThan(TexCoord, uOutlineUvBounds.xy)) ||
        any(greaterThan(TexCoord, uOutlineUvBounds.zw))) {
        FragColor = sceneColor;
        return;
    }

    float center = textureLod(ke_g3_b1, TexCoord, 0.0).r;
    float neighbor = 0.0;

    int radius = int(uTexelSizeAndRadius.z);
    // One linear sample averages a 2x2 block of the binary mask. Overlap
    // the final row and column to stay inside the odd-sized kernel.
    for (int y = -radius; y <= radius; y += 2) {
        for (int x = -radius; x <= radius; x += 2) {
            ivec2 corner = min(ivec2(x, y), ivec2(radius - 1));
            vec2 sampleUv = TexCoord + (vec2(corner) + 0.5) * uTexelSizeAndRadius.xy;
            neighbor = max(neighbor, textureLod(ke_g3_b1, sampleUv, 0.0).r);
        }
    }

    // A single selected texel contributes 1/4, allowing for sampling error.
    float outline = step(0.125, neighbor) * (1.0 - step(0.5, center));
    vec3 color =
        mix(sceneColor.rgb, uOutlineColor.rgb, outline * uOutlineColor.a);
    FragColor = vec4(color, sceneColor.a);
}
