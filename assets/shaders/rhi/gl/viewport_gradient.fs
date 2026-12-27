#version 410 core
in vec2 TexCoord;
layout(location=0) out vec4 color;

void main() {
    // Fade to the clear color at the frame edges, beneath geometry and overlays.
    vec2 p = TexCoord * 2.0 - 1.0;
    // Keep the brightest part above the preview floor, behind the upper body.
    vec2 offset = vec2(p.x, (p.y - 0.22) * 1.3);
    float light = max(0.0, 1.0 - dot(offset, offset));
    color = vec4(0.039, 0.047, 0.061, light * light * (0.64 + 0.40 * p.y));
}
