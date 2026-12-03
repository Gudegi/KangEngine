#version 410 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;
#ifdef KE_POINTS
layout(location = 2) in float aSize;
#else
layout(location = 2) in vec3 aEnd;
layout(location = 3) in float aWidth;
#endif

layout(std140) uniform ke_g0_b0 {
    mat4 view;
    mat4 projection;
};

layout(std140) uniform ke_g1_b0 { vec4 viewport; };

out vec4 vColor;
out vec2 vLocal;

void main() {
    const vec2 corners[6] = vec2[6](vec2(-1, -1), vec2(1, -1), vec2(-1, 1),
                                    vec2(-1, 1), vec2(1, -1), vec2(1, 1));
    vLocal = corners[gl_VertexID];
    vColor = aColor;
    vec4 a = projection * view * vec4(aPos, 1.0);
#ifdef KE_POINTS
    a.xy += vLocal * max(aSize, 1.0) / viewport.xy * a.w;
    gl_Position = a;
#else
    vec4 b = projection * view * vec4(aEnd, 1.0);
    // GL's near plane is z = -w; clip before dividing by w.
    float nearA = a.z + a.w;
    float nearB = b.z + b.w;
    if (nearA < 0.0 && nearB < 0.0) {
        gl_Position = vec4(2, 2, 2, 1);
        return;
    }
    if (nearA < 0.0)
        a = mix(a, b, nearA / (nearA - nearB));
    if (nearB < 0.0)
        b = mix(b, a, nearB / (nearB - nearA));
    vec2 delta = (b.xy / b.w - a.xy / a.w) * viewport.xy;
    vec2 perpendicular = vec2(-delta.y, delta.x) / max(length(delta), 0.000001);
    vec4 p = vLocal.x > 0.0 ? b : a;
    p.xy += perpendicular * vLocal.y * max(aWidth, 1.0) / viewport.xy * p.w;
    gl_Position = p;
#endif
}
