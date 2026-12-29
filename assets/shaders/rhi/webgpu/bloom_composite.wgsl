#import "common/fullscreen.wgsl"

@group(3) @binding(0) var source: texture_2d<f32>;
@group(3) @binding(1) var bloom: texture_2d<f32>;
@group(3) @binding(2) var sourceSampler: sampler;
@group(3) @binding(3) var<uniform> params: vec4f;

@fragment fn fs(input: Vertex) -> @location(0) vec4f {
    let color = textureSample(source, sourceSampler, input.uv);
    let mid = (floor(input.uv.y * params.y) + .5) / params.y;
    let halfSpan = .5 / params.y - .5 / f32(textureDimensions(bloom).y);
    let uv = vec2f(input.uv.x, clamp(input.uv.y, mid - halfSpan, mid + halfSpan));
    return vec4f(color.rgb + textureSample(bloom, sourceSampler, uv).rgb *
                                 params.x,
                 color.a);
}
