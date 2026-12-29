#version 410 core
layout(location = 0) in vec3 aPos;
layout(location = 2) in vec2 aTexCoord;
layout(location = 3) in vec4 aInstanceTransform0;
layout(location = 4) in vec4 aInstanceTransform1;
layout(location = 5) in vec4 aInstanceTransform2;
layout(location = 6) in vec4 aInstanceTransform3;
layout(location = 7) in vec4 aInstanceColor;

layout(std140) uniform ke_g0_b0 {
    mat4 lightSpaceMatrices[4];
    vec4 cascadeSplits;
    vec4 cascadeOrthoHalfSizes;
    vec4 cascadeMapSizes;
    vec4 shadowParams;
    vec4 shadowInfo; // x: PCF samples, y: cascade count, z: use CSM
};

#import "shadow_tiles.glsl"
out vec2 vTexCoord;
out float vAlpha;

void main() {
    mat4 model = mat4(aInstanceTransform0, aInstanceTransform1,
                      aInstanceTransform2, aInstanceTransform3);

    // Shadow pass uploads the current cascade matrix into slot 0.
#ifdef KE_TILED
    int row = int(aCameraRow);
#else
    int row = 0;
#endif
    gl_Position = lightSpaceMatrices[row] * model * vec4(aPos, 1.0);
#ifdef KE_TILED
    projectShadowTile(row);
#endif
    vTexCoord = aTexCoord;
    vAlpha = aInstanceColor.a;
}
