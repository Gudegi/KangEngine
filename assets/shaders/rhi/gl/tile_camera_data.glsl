struct TileCamera {
    mat4 viewProjection;
    mat4 view;
    mat4 projection;
    vec4 tile;
    vec4 bounds;
};
layout(std140) uniform ke_g0_b0 {
    TileCamera cameras[64];
};
