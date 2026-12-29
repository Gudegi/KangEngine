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
@group(3) @binding(5) var materialSampler: sampler;

struct Material {
    ambientShininess: vec4f,
    diffuseCutoff: vec4f,
    specularMode: vec4f,
    flags: vec4f
};

@group(3) @binding(0) var<uniform> material: Material;

@fragment fn fs(
    input: Vertex,
    @builtin(front_facing) front: bool
) -> @location(0) vec4f {
    selectView(input);
    var texel = vec4f(1);
    if (material.flags.x > .5) {
        texel = textureSample(tex1, materialSampler, input.uv);
    }
    var alpha = texel.a * input.color.a;
    if (material.flags.z > .5) {
        alpha =
            textureSample(tex3, materialSampler, input.uv).r * input.color.a;
    }
    if (i32(material.specularMode.w + .5) == 1 &&
        alpha < material.diffuseCutoff.w) {
        discard;
    }
    let n = normalAt(input, front,
                     textureSample(tex4, materialSampler, input.uv).xyz,
                     material.flags.w > .5);
    let l = normalize(lightInView(lights.direction.xyz, 0.0));
    let h = normalize(l + normalize(-input.viewPosition));
    var specular = material.specularMode.rgb;
    if (material.flags.y > .5) {
        specular *= textureSample(tex2, materialSampler, input.uv).rgb;
    }
    let lit =
        lights.ambient.rgb * material.ambientShininess.rgb * texel.rgb *
            input.color.rgb +
        (1.0 - shadowAmount(input, front)) * lights.color.rgb *
            (max(dot(n, l), 0.0) * material.diffuseCutoff.rgb * texel.rgb *
                 input.color.rgb +
             pow(max(dot(n, h), 0.0), max(material.ambientShininess.w, 1.0)) *
                 specular);
    return forwardColor(vec4f(lit * shadowTint(input), alpha));
}
