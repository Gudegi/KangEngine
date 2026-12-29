#version 410 core
in vec2 TexCoord;
out vec4 FragColor;

uniform sampler2D ke_g3_b0;
uniform sampler2D ke_g3_b1;
layout(std140) uniform ke_g3_b3 { vec4 uBloomCompositeParams; };

void main() {
    vec4 scene = texture(ke_g3_b0, TexCoord);
    float rows = uBloomCompositeParams.y;
    float mid = (floor(TexCoord.y * rows) + 0.5) / rows;
    float halfSpan = 0.5 / rows - 0.5 / float(textureSize(ke_g3_b1, 0).y);
    vec2 uv = vec2(TexCoord.x, clamp(TexCoord.y, mid - halfSpan, mid + halfSpan));
    vec3 bloom = texture(ke_g3_b1, uv).rgb * uBloomCompositeParams.x;
    FragColor = vec4(scene.rgb + bloom, scene.a);
}
