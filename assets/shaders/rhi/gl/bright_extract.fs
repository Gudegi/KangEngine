#version 410 core
in vec2 TexCoord;
out vec4 FragColor;

uniform sampler2D ke_g3_b0;
layout(std140) uniform ke_g3_b2 { vec4 uBrightExtractParams; };

void main() {
    vec4 color = texture(ke_g3_b0, TexCoord);
    float brightness = max(max(color.r, color.g), color.b);
    vec3 bright = brightness > uBrightExtractParams.x ? color.rgb : vec3(0.0);
    FragColor = vec4(bright, color.a);
}
