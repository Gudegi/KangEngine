#version 410 core
layout(location = 0) in vec3 aPos;

#define KE_SKYBOX
#import "forward_camera.glsl"
layout(std140) uniform ke_g1_b0 {
    vec4 skyboxParams;
};

out vec3 TexDir;

void main() {
    TexDir = skyboxParams.x > 0.5 ? vec3(aPos.x, aPos.z, -aPos.y) : aPos;
#ifdef KE_TILED
    mat4 view = cameras[gl_InstanceID].view;
    mat4 projection = cameras[gl_InstanceID].projection;
#endif
    vec4 pos = projection * mat4(mat3(view)) * vec4(aPos, 1.0);
    gl_Position = pos.xyww;
#ifdef KE_TILED
    projectTile();
#endif
}
