#import "common/fullscreen.wgsl"
#import "common/post_single_input.wgsl"
@fragment fn fs(input: Vertex) -> @location(0) vec4f {
    let texel = 1.0 / vec2f(textureDimensions(source));
    let low = floor(input.uv.y * params.y) / params.y + .5 * texel.y;
    let high = low + 1.0 / params.y - texel.y;
    var color = textureSample(source, sourceSampler, input.uv).rgb * .227027;
    let weights = array<f32, 4>(.1945946, .1216216, .054054, .016216);
    for (var i = 0u; i < 4u; i++) {
        let offset = f32(i + 1u);
        let delta = select(vec2f(0, texel.y * offset),
                           vec2f(texel.x * offset, 0), params.x > .5);
        color += textureSample(source, sourceSampler, vec2f(input.uv.x + delta.x, clamp(input.uv.y + delta.y, low, high))).rgb *
                 weights[i];
        color += textureSample(source, sourceSampler, vec2f(input.uv.x - delta.x, clamp(input.uv.y - delta.y, low, high))).rgb *
                 weights[i];
    }
    return vec4f(color, 1.0);
}
