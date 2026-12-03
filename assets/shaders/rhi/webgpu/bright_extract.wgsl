#import "common/fullscreen.wgsl"
#import "common/post_single_input.wgsl"
@fragment fn fs(input: Vertex) -> @location(0) vec4f {
    let color = textureSample(source, sourceSampler, input.uv);
    let brightness = max(max(color.r, color.g), color.b);
    return vec4f(select(vec3f(0), color.rgb, brightness > params.x), color.a);
}
