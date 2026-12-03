#version 410 core
layout(location = 0) in vec2 position;
layout(location = 1) in vec2 uv;
layout(location = 2) in vec4 color;
layout(std140) uniform ke_g0_b0 { vec4 transform; };
out vec2 texCoord;
out vec4 vertexColor;
void main() {
    gl_Position = vec4(position * transform.xy + transform.zw, 0.0, 1.0);
    texCoord = uv;
    vertexColor = color;
}
