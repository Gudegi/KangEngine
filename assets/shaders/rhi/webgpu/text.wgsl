struct Camera {
    view: mat4x4f,
    projection: mat4x4f
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var<uniform> params: vec4f;
@group(3) @binding(0) var atlas: texture_2d<f32>;
@group(3) @binding(1) var atlasSampler: sampler;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec4f
};

@vertex fn vs(
    @location(0) position: vec2f,
    @location(1) uv: vec2f,
    @location(2) origin: vec3f,
    @location(3) offset: vec2f,
    @location(4) size: vec2f,
    @location(5) uvRect: vec4f,
    @location(6) color: vec4f
) -> Vertex {
    var output: Vertex;
    if (params.z > .5) {
        let pixel = origin.xy + offset + position * size;
        output.position = vec4f(pixel.x * 2.0 / params.x - 1.0,
                                1.0 - pixel.y * 2.0 / params.y, 0, 1);
        output.uv =
            vec2f(mix(uvRect.x, uvRect.z, uv.x), mix(uvRect.w, uvRect.y, uv.y));
    } else {
        let clipOrigin = camera.projection * camera.view * vec4f(origin, 1);
        let clipOffset =
            (offset + position * size) * 2.0 / params.xy * clipOrigin.w;
        output.position = clipOrigin + vec4f(clipOffset, 0, 0);
        output.position.z = (output.position.z + output.position.w) * .5;
        output.uv = mix(uvRect.xy, uvRect.zw, uv);
    }
    output.color = color;
    return output;
}

@fragment fn fs(input: Vertex) -> @location(0) vec4f {
    let coverage = textureSample(atlas, atlasSampler, input.uv).r;
    if (coverage <= .001) {
        discard;
    }
    return vec4f(input.color.rgb, input.color.a * coverage);
}
