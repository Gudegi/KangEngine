#import "common/fullscreen.wgsl"

@group(3) @binding(0) var source: texture_2d<f32>;
@group(3) @binding(1) var bloom: texture_2d<f32>;
@group(3) @binding(2) var sourceSampler: sampler;
@group(3) @binding(3) var<uniform> params: vec4f;

@fragment fn fs(input: Vertex) -> @location(0) vec4f {
    let color = textureSample(source, sourceSampler, input.uv);
    return vec4f(color.rgb + textureSample(bloom, sourceSampler, input.uv).rgb *
                                 params.x,
                 color.a);
}
