#version 410 core
in vec2 TexCoord;
out vec4 FragColor;

uniform sampler2D ke_g3_b0;
layout(std140) uniform ke_g3_b2 { vec4 uBlurParams; };

void main() {
    vec2 texelSize = 1.0 / vec2(textureSize(ke_g3_b0, 0));
    float rows = uBlurParams.y;
    float low = floor(TexCoord.y * rows) / rows + 0.5 * texelSize.y;
    float high = low + 1.0 / rows - texelSize.y;
    vec3 result = texture(ke_g3_b0, TexCoord).rgb * 0.227027;
    bool horizontal = uBlurParams.x > 0.5;

    float weights[4] = float[4](0.1945946, 0.1216216, 0.054054, 0.016216);
    for (int i = 0; i < 4; ++i) {
        float offset = float(i + 1);
        vec2 delta = horizontal ? vec2(texelSize.x * offset, 0.0)
                                : vec2(0.0, texelSize.y * offset);
        result += texture(ke_g3_b0, vec2(TexCoord.x + delta.x, clamp(TexCoord.y + delta.y, low, high))).rgb * weights[i];
        result += texture(ke_g3_b0, vec2(TexCoord.x - delta.x, clamp(TexCoord.y - delta.y, low, high))).rgb * weights[i];
    }

    FragColor = vec4(result, 1.0);
}
