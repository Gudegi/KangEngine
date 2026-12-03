#version 410 core
layout(location = 0) out vec4 outColor;
in vec4 vColor;
in vec2 vLocal;

void main() {
    if (dot(vLocal, vLocal) > 1.0)
        discard;
    outColor = vColor;
}
