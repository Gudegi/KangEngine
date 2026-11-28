#version 410 core
in vec2 TexCoord;
out vec4 FragColor;

uniform sampler2D ke_g3_b0;
uniform sampler2D ke_g3_b1;
layout(std140) uniform ke_g3_b3 { vec4 uBloomCompositeParams; };

void main() {
    vec4 scene = texture(ke_g3_b0, TexCoord);
    vec3 bloom = texture(ke_g3_b1, TexCoord).rgb * uBloomCompositeParams.x;
    FragColor = vec4(scene.rgb + bloom, scene.a);
}
