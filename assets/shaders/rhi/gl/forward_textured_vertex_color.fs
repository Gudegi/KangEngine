#version 410 core
// TexturedVertexColorMaterial path.
// This shader combines the base-color texture with per-instance vColor and
// optional normal mapping.
#import "forward_output.glsl"
in vec3 Normal;
in vec3 FragPos;
in vec3 WorldPos;
in vec3 WorldNormal;
in vec3 Tangent;
in float TangentHandedness;
in vec2 TexCoord;
in vec4 vColor;

#import "forward_lights.glsl"
uniform sampler2D ke_g1_b0;
uniform sampler2D ke_g1_b1;
uniform sampler2D ke_g1_b2;
uniform sampler2D ke_g1_b3;
layout(std140) uniform ke_g1_b5 {
    vec4 rhiShadowSamplingParams;
};

uniform sampler2D ke_g3_b0;
uniform sampler2D ke_g3_b1;
layout(std140) uniform ke_g3_b3 {
    vec4 texturedParams; // x: normal map, y: alpha mode, z: cutoff
};

#define shadowMap0 ke_g1_b0
#define shadowMap1 ke_g1_b1
#define shadowMap2 ke_g1_b2
#define shadowMap3 ke_g1_b3
#define debugCsmCascadeTint int(rhiShadowSamplingParams.x + 0.5)
#import "shadow_common.glsl"

void main() {
    vec4 texColor = texture(ke_g3_b0, TexCoord) * vColor;
    if (int(texturedParams.y + 0.5) == 1 && texColor.a < texturedParams.z)
        discard;

    vec3 N = normalize(Normal);
    vec3 T = normalize(Tangent - dot(Tangent, N) * N);
    vec3 B = normalize(cross(N, T) * TangentHandedness);
    if (texturedParams.x > 0.5) {
        vec3 sampledNormal = texture(ke_g3_b1, TexCoord).xyz * 2.0 - 1.0;
        N = normalize(mat3(T, B, N) * sampledNormal);
    }
    if (!gl_FrontFacing)
        N = -N;

    vec3 L = normalize(lightInView(lights.lightDir.xyz, 0.0));
    float diff = max(dot(N, L), 0.0);
    vec3 diffuse = diff * lights.lightColor.rgb * texColor.rgb;
    vec3 V = normalize(-FragPos);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 32.0) * 0.3;
    float shadow = ShadowCalculation();
    vec3 lit = lights.ambient.rgb * texColor.rgb +
               (1.0 - shadow) * (diffuse + spec * lights.lightColor.rgb);
    writeForwardColor(vec4(lit * ShadowCascadeTint(), texColor.a));
}
