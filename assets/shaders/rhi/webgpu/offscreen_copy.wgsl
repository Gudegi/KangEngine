#import "common/fullscreen.wgsl"

@group(3) @binding(0) var source: texture_2d<f32>;
@group(3) @binding(1) var sourceSampler: sampler;

@fragment fn fs(input: Vertex) -> @location(0) vec4f { return textureSample(source, sourceSampler, input.uv); }
