#version 410 core
in vec2 TexCoord;
out vec4 FragColor;
uniform sampler2D ke_g3_b0;
void main() { FragColor = texture(ke_g3_b0, TexCoord); }
