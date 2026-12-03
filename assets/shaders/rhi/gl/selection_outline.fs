#version 410 core
in vec2 TexCoord;
out vec4 FragColor;

uniform sampler2D ke_g3_b0;
uniform sampler2D ke_g3_b1;
layout(std140) uniform ke_g3_b3 {
    vec4 uTexelSizeAndRadius;
    vec4 uOutlineColor;
};

void main() {
    vec4 sceneColor = texture(ke_g3_b0, TexCoord);
    float center = texture(ke_g3_b1, TexCoord).r;
    float neighbor = 0.0;

    int radius = int(clamp(ceil(uTexelSizeAndRadius.z), 1.0, 8.0));
    // TODO : Too heavy, use separable pass(ping-phong FBO)
    for (int y = -radius; y <= radius; ++y) {
        for (int x = -radius; x <= radius; ++x) {
            vec2 offset = vec2(float(x), float(y)) * uTexelSizeAndRadius.xy;
            vec2 sampleUv = clamp(TexCoord + offset, vec2(0.0), vec2(1.0));
            neighbor = max(neighbor, texture(ke_g3_b1, sampleUv).r);
        }
    }

    float outline = step(0.5, neighbor) * (1.0 - step(0.5, center));
    vec3 color =
        mix(sceneColor.rgb, uOutlineColor.rgb, outline * uOutlineColor.a);
    FragColor = vec4(color, sceneColor.a);
}
