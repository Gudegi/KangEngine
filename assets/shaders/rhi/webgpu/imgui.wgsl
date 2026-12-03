@group(0) @binding(0) var<uniform> transform: vec4f;
#ifdef KE_DEPTH
@group(1) @binding(0) var image: texture_depth_2d;
#else
@group(1) @binding(0) var image: texture_2d<f32>;
#endif

@group(1) @binding(1) var imageSampler: sampler;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec4f,
};

@vertex fn vs(
    @location(0) position: vec2f,
    @location(1) uv: vec2f,
    @location(2) color: vec4f
) -> Vertex {
    return Vertex(vec4f(position * transform.xy + transform.zw, 0, 1), uv,
                  color);
}

@fragment fn fs(input: Vertex) -> @location(0) vec4f {
#ifdef KE_DEPTH
    let size = textureDimensions(image);
    let depth = textureLoad(
        image, clamp(vec2i(input.uv * vec2f(size)), vec2i(0), vec2i(size) - 1),
        0);
    return input.color * vec4f(vec3f(depth), 1);
#else
    return input.color * textureSample(image, imageSampler, input.uv);
#endif
}
