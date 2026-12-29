#version 410 core
#import "forward_output.glsl"
in vec3 Normal;
in vec3 FragPos;
in vec3 WorldPos;
in vec3 WorldNormal;
in vec4 vColor;

#import "forward_lights.glsl"
uniform sampler2D ke_g1_b0;
uniform sampler2D ke_g1_b1;
uniform sampler2D ke_g1_b2;
uniform sampler2D ke_g1_b3;
layout(std140) uniform ke_g1_b5 {
    vec4 rhiShadowSamplingParams;
};

#define shadowMap0 ke_g1_b0
#define shadowMap1 ke_g1_b1
#define shadowMap2 ke_g1_b2
#define shadowMap3 ke_g1_b3
#define debugCsmCascadeTint int(rhiShadowSamplingParams.x + 0.5)
#import "shadow_common.glsl"

void main() {
    vec3 N = normalize(Normal);
    if (!gl_FrontFacing)
        N = -N;
    vec3 L = normalize(lightInView(lights.lightDir.xyz, 0.0));
    float diff = max(dot(N, L), 0.0);
    vec3 diffuse = diff * lights.lightColor.rgb * vColor.rgb;
    vec3 V = normalize(-FragPos);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 32.0) * 0.3;
    float shadow = ShadowCalculation();
    vec3 lit = lights.ambient.rgb * vColor.rgb +
               (1.0 - shadow) * (diffuse + spec * lights.lightColor.rgb);
    writeForwardColor(vec4(lit * ShadowCascadeTint(), vColor.a));
}
