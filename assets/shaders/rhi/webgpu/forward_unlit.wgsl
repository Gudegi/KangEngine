#define KE_HAS_UV
#define KE_MATERIAL
#import "common/forward_interface.wgsl"
#import "common/shadow_data.wgsl"
#import "common/shadow_sampling.wgsl"
#import "common/forward_vertex.wgsl"

@group(3) @binding(1) var tex1: texture_2d<f32>;
@group(3) @binding(2) var tex2: texture_2d<f32>;
@group(3) @binding(3) var materialSampler: sampler;

struct Material {
    base: vec4f,
    alpha: vec4f
};

@group(3) @binding(0) var<uniform> material: Material;

@fragment fn fs(input: Vertex) -> @location(0) vec4f {
    selectView(input);
    var color = material.base * input.color *
                textureSample(tex1, materialSampler, input.uv);
    if (material.alpha.z > .5) {
        color.a = material.base.a * input.color.a *
                  textureSample(tex2, materialSampler, input.uv).r;
    }
    if (i32(material.alpha.x + .5) == 1 && color.a < material.alpha.y) {
        discard;
    }
    return forwardColor(color);
}
