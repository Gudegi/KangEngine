const int MAX_POINT_LIGHTS = 4;
const int MAX_SPOT_LIGHTS = 2;
const int MAX_RECT_LIGHTS = 16;

struct Lights {
    vec4 lightDir;
    vec4 lightColor;
    vec4 ambient;
    vec4 pointPositionRange[MAX_POINT_LIGHTS];
    vec4 pointColorIntensity[MAX_POINT_LIGHTS];
    vec4 spotPositionRange[MAX_SPOT_LIGHTS];
    vec4 spotDirectionInner[MAX_SPOT_LIGHTS];
    vec4 spotColorOuter[MAX_SPOT_LIGHTS];
    ivec4 lightCounts;
    vec4 rectCenter[MAX_RECT_LIGHTS];
    vec4 rectEdgeX[MAX_RECT_LIGHTS];
    vec4 rectEdgeY[MAX_RECT_LIGHTS];
    vec4 rectRadiance[MAX_RECT_LIGHTS];
};
layout(std140) uniform ke_g0_b1 {
    Lights lights;
};

// Single-view uniforms are already in view space.
#ifdef KE_TILED
#import "tile_camera_data.glsl"
vec3 lightInView(vec3 v, float w) {
    return (cameras[int(vTile)].view * vec4(v, w)).xyz;
}
#else
vec3 lightInView(vec3 v, float w) { return v; }
#endif

#ifdef KE_TILED
struct ShadowData {
    mat4 lightSpaceMatrices[4];
    vec4 cascadeSplits;
    vec4 cascadeOrthoHalfSizes;
    vec4 cascadeMapSizes;
    vec4 shadowParams;
    vec4 shadowInfo; // PCF samples, cascade count, CSM flag, atlas columns
};
layout(std140) uniform ke_g0_b2 {
    ShadowData viewShadows[4];
};
#define lightSpaceMatrices viewShadows[min(int(vTile), 3)].lightSpaceMatrices
#define cascadeSplits viewShadows[min(int(vTile), 3)].cascadeSplits
#define cascadeOrthoHalfSizes viewShadows[min(int(vTile), 3)].cascadeOrthoHalfSizes
#define cascadeMapSizes viewShadows[min(int(vTile), 3)].cascadeMapSizes
#define shadowParams viewShadows[min(int(vTile), 3)].shadowParams
#define shadowInfo viewShadows[min(int(vTile), 3)].shadowInfo
#else
layout(std140) uniform ke_g0_b2 {
    mat4 lightSpaceMatrices[4];
    vec4 cascadeSplits;
    vec4 cascadeOrthoHalfSizes;
    vec4 cascadeMapSizes;
    vec4 shadowParams;
    vec4 shadowInfo;
};
#endif
