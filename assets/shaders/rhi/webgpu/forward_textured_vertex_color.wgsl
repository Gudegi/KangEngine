#define KE_HAS_UV
#define KE_MATERIAL
#import "common/forward_interface.wgsl"
#import "common/shadow_data.wgsl"
#import "common/shadow_sampling.wgsl"
#import "common/forward_vertex.wgsl"

@group(3) @binding(0) var tex1: texture_2d<f32>;
@group(3) @binding(1) var tex2: texture_2d<f32>;
@group(3) @binding(2) var materialSampler: sampler;
@group(3) @binding(3) var<uniform> params: vec4f;

@fragment fn fs(
    input: Vertex,
    @builtin(front_facing) front: bool
) -> @location(0) vec4f {
    selectView(input);
    let color = input.color * textureSample(tex1, materialSampler, input.uv);
    if (i32(params.y + .5) == 1 && color.a < params.z) {
        discard;
    }
    let n = normalAt(input, front,
                     textureSample(tex2, materialSampler, input.uv).xyz,
                     params.x > .5);
    return forwardColor(vec4f(colorLight(n, input.viewPosition, color.rgb,
                            shadowAmount(input, front)) *
                     shadowTint(input),
                 color.a));
}
