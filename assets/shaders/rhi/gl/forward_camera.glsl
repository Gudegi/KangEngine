#ifdef KE_TILED
#import "camera_tiles.glsl"
#else
layout(std140) uniform ke_g0_b0 {
    mat4 view;
    mat4 projection;
};
#endif
