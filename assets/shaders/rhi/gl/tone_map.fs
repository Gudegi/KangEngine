#version 410 core
in vec2 TexCoord;
out vec4 FragColor;

uniform sampler2D ke_g3_b0;
layout(std140) uniform ke_g3_b2 { vec4 uToneMapParams; float straightAlpha; };

// https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/
vec3 acesNarkowicz(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// Stephen Hill / MJP BakingLab ACES fit.
// https://github.com/TheRealMJP/BakingLab/blob/master/BakingLab/ACES.hlsl
vec3 rrtAndOdtFit(vec3 v) {
    vec3 a = v * (v + 0.0245786) - 0.000090537;
    vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return a / b;
}

vec3 acesFitted(vec3 color) {
    const mat3 acesInputMat = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834,
                                   0.13383, 0.04823, 0.01566, 0.83777);
    const mat3 acesOutputMat =
        mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367,
             -0.00605, 1.07602);

    color = acesInputMat * color;
    color = rrtAndOdtFit(color);
    color = acesOutputMat * color;
    return clamp(color, 0.0, 1.0);
}

void main() {
    vec4 color = texture(ke_g3_b0, TexCoord);
    float gamma = uToneMapParams.x;
    int toneMapMode = int(uToneMapParams.y);
    float exposure = uToneMapParams.z;

    // Undo MSAA coverage and blending in linear space before PNG encoding.
    if (straightAlpha > 0.5)
        color.rgb = color.a > 0.0 ? color.rgb / color.a : vec3(0.0);
    vec3 mapped = color.rgb * uToneMapParams.w;
    if (toneMapMode == 1) {
        mapped = mapped * exposure;
        mapped = mapped / (mapped + vec3(1.0));
    } else if (toneMapMode == 2) {
        mapped = vec3(1.0) - exp(-mapped * exposure);
    } else if (toneMapMode == 3) {
        mapped = acesNarkowicz(mapped * exposure);
    } else if (toneMapMode == 4) {
        mapped = acesFitted(mapped * exposure);
    }

    vec3 corrected = pow(max(mapped, vec3(0.0)), vec3(1.0 / gamma));
    FragColor = vec4(corrected, color.a);
}
