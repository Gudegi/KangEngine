#version 410 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 3) in vec4 aInstanceTransform0;
layout(location = 4) in vec4 aInstanceTransform1;
layout(location = 5) in vec4 aInstanceTransform2;
layout(location = 6) in vec4 aInstanceTransform3;
layout(location = 7) in vec4 aInstanceColor;
#ifdef KE_HAS_VERTEX_COLORS
layout(location = 11) in vec3 aVertexColor;
#endif

#import "forward_camera.glsl"

out vec3 Normal;
out vec3 FragPos;
out vec3 WorldPos;
out vec3 WorldNormal;
out vec4 vColor;

void main() {
    mat4 model = mat4(aInstanceTransform0, aInstanceTransform1,
                      aInstanceTransform2, aInstanceTransform3);
    vec4 worldPos = model * vec4(aPos, 1.0);
#ifdef KE_TILED
    mat4 view = cameras[int(aCameraRow)].view;
    mat4 projection = cameras[int(aCameraRow)].projection;
#endif
    gl_Position = projection * view * worldPos;
#ifdef KE_TILED
    projectTile();
#endif
    FragPos = vec3(view * worldPos);
    Normal = mat3(view * model) * aNormal;
    WorldPos = worldPos.xyz;
    WorldNormal = normalize(mat3(model) * aNormal);
    vColor = aInstanceColor;
#ifdef KE_HAS_VERTEX_COLORS
    vColor.rgb *= aVertexColor;
#endif
}
