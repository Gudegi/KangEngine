#version 410 core
#import "camera_clip.glsl"
#ifdef KE_SURFACE
#ifdef KE_DEPTH
layout(location = 0) out vec4 outDepth;
#endif
#ifdef KE_NORMALS
#ifdef KE_DEPTH
layout(location = 1)
#else
layout(location = 0)
#endif
out vec4 outNormal;
#endif
#ifdef KE_SEGMENTATION
flat in vec4 vLabel;
#ifdef KE_THREE_OUTPUTS
layout(location = 2)
#elif defined(KE_TWO_OUTPUTS)
layout(location = 1)
#else
layout(location = 0)
#endif
out vec4 outLabel;
#endif
#else
layout(location = 0) out vec4 outId;
#endif

in vec2 vTexCoord;
flat in uint vId;
flat in float vOpacity;
#ifdef KE_WORLD_POSITION
in vec3 vWorldPosition;
#endif
#ifdef KE_INSPECTION
in float vDepth;
flat in uint vInstanceId;
#endif

layout(std140) uniform ke_g1_b0 {
    uvec4 ids;
    // x: cutoff (-1 disables), y: red channel, z: material opacity.
    vec4 alphaParams;
};
#ifdef KE_TEXTURED
uniform sampler2D ke_g3_b0;
#endif

vec4 packedBytes(uint bits) {
    return vec4(uvec4(bits, bits >> 8u, bits >> 16u, bits >> 24u) & 255u) / 255.0;
}

void main() {
#ifdef KE_WORLD_POSITION
    vec3 face = cross(dFdx(vWorldPosition), dFdy(vWorldPosition));
#endif
#ifdef KE_TILED
    clipTile();
#endif
    float alpha = vOpacity * alphaParams.z;
#ifdef KE_TEXTURED
    vec4 texel = texture(ke_g3_b0, vTexCoord);
    alpha *= alphaParams.y > 0.5 ? texel.r : texel.a;
#endif
    if (vOpacity <= 0.0 || alpha <= 0.0 || alpha < alphaParams.x)
        discard;

#ifdef KE_SURFACE
#ifdef KE_DEPTH
    // Perspective clip W is positive optical-axis depth in scene units.
    outDepth = packedBytes(floatBitsToUint(1.0 / gl_FragCoord.w));
#endif
#ifdef KE_NORMALS
    // Octahedral projection. Reserve the all-zero clear value for background.
    vec2 xy = face.xy / dot(abs(face), vec3(1.0));
    if (face.z < 0.0)
        xy = (1.0 - abs(xy.yx)) * mix(vec2(-1.0), vec2(1.0), greaterThanEqual(xy, vec2(0.0)));
    uvec2 code = uvec2(round(clamp(xy, -1.0, 1.0) * 32767.0 + 32768.0));
    outNormal = packedBytes(code.x | (code.y << 16u));
#endif
#ifdef KE_SEGMENTATION
    outLabel = vLabel;
#endif
#elif defined(KE_INSPECTION)
    // Inspection colors bypass tone mapping; normals are world-space face normals.
    if (ids.y == 1u) {
        outId = vec4(vec3(clamp(vDepth, 0.0, 1.0)), 1.0);
    } else if (ids.y == 2u) {
        vec3 normal = normalize(face);
        outId = vec4(normal * 0.5 + 0.5, 1.0);
    } else {
        uint id = (ids.z + 1u) * 1664525u + vInstanceId * 1013904223u;
        id ^= id >> 16u;
        outId = vec4(vec3(uvec3(id, id >> 8u, id >> 16u) & 255u) / 255.0, 1.0);
    }
#else
    // Pack the 32-bit ID into four RGBA8 channels.
    outId = packedBytes(vId);
#endif
}
