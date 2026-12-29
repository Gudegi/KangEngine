#define KE_HAS_UV
#define KE_MATERIAL
#import "common/forward_interface.wgsl"
#import "common/shadow_data.wgsl"
#import "common/shadow_sampling.wgsl"
#import "common/forward_vertex.wgsl"

@group(3) @binding(1) var tex1: texture_2d<f32>;
@group(3) @binding(2) var tex2: texture_2d<f32>;
@group(3) @binding(3) var tex3: texture_2d<f32>;
@group(3) @binding(4) var tex4: texture_2d<f32>;
@group(3) @binding(5) var tex5: texture_2d<f32>;
@group(3) @binding(6) var tex6: texture_2d<f32>;
@group(3) @binding(7) var tex7: texture_2d<f32>;
@group(3) @binding(8) var tex8: texture_2d<f32>;
@group(3) @binding(9) var tex9: texture_2d<f32>;
@group(3) @binding(10) var materialSampler: sampler;
#import "common/pbr_lighting.wgsl"

struct Material {
    base: vec4f,
    factors: vec4f,
    emissiveAlpha: vec4f,
    flags0: vec4f,
    flags1: vec4f,
    flags2: vec4f
};

@group(3) @binding(0) var<uniform> material: Material;

@fragment fn fs(
    input: Vertex,
    @builtin(front_facing) front: bool
) -> @location(0) vec4f {
    selectView(input);
    var base = material.base * input.color;
    if (material.flags0.x > .5) {
        base *= textureSample(tex1, materialSampler, input.uv);
    }
    if (material.flags2.x > .5) {
        base.a = material.base.a * input.color.a *
                 textureSample(tex9, materialSampler, input.uv).r;
    }
    if (i32(material.emissiveAlpha.w + .5) == 1 &&
        base.a < material.factors.w) {
        discard;
    }
    var metallic = clamp(material.factors.x, 0.0, 1.0);
    var roughness = clamp(material.factors.y, .04, 1.0);
    var ao = 1.0;
    if (material.flags1.z > .5) {
        let orm = textureSample(tex7, materialSampler, input.uv).rgb;
        ao = orm.r;
        roughness = clamp(roughness * orm.g, .04, 1.0);
        metallic *= orm.b;
    }
    if (material.flags0.z > .5) {
        let mr = textureSample(tex3, materialSampler, input.uv);
        roughness = clamp(roughness * mr.g, .04, 1.0);
        metallic *= mr.b;
    }
    if (material.flags0.w > .5) {
        metallic *= textureSample(tex4, materialSampler, input.uv).r;
    }
    if (material.flags1.x > .5) {
        roughness =
            clamp(roughness * textureSample(tex5, materialSampler, input.uv).r,
                  .04, 1.0);
    }
    if (material.flags1.y > .5) {
        ao *= textureSample(tex6, materialSampler, input.uv).r;
    }
    var emissive = material.emissiveAlpha.rgb * material.factors.z;
    if (material.flags1.w > .5) {
        emissive *= textureSample(tex8, materialSampler, input.uv).rgb;
    }
    let n = normalAt(input, front,
                     textureSample(tex2, materialSampler, input.uv).xyz,
                     material.flags0.y > .5);
    let albedo = max(base.rgb, vec3f(0));
    let direct = directLighting(input, n, albedo, metallic, roughness,
                                shadowAmount(input, front));
    return forwardColor(vec4f((lights.ambient.rgb * albedo * ao + direct + emissive) *
                     shadowTint(input),
                 base.a));
}
