#import "common/fullscreen.wgsl"

@group(3) @binding(0) var scene: texture_2d<f32>;
@group(3) @binding(1) var mask: texture_2d<f32>;
@group(3) @binding(2) var sourceSampler: sampler;

struct Params {
    texelRadius: vec4f,
    color: vec4f,
    outlineUvBounds: vec4f
};

@group(3) @binding(3) var<uniform> params: Params;

@fragment fn fs(input: Vertex) -> @location(0) vec4f {
    let color = textureSample(scene, sourceSampler, input.uv);
    // Projected bounds start at the bottom left. WebGPU UVs start at the top.
    let uvFromBottom = vec2f(input.uv.x, 1.0 - input.uv.y);
    if (any(uvFromBottom < params.outlineUvBounds.xy) ||
        any(uvFromBottom > params.outlineUvBounds.zw)) {
        return color;
    }

    let center = textureSampleLevel(mask, sourceSampler, input.uv, 0).r;
    let radius = i32(params.texelRadius.z);
    var neighbor = 0.0;
    // One linear sample averages a 2x2 block of the binary mask. Overlap
    // the final row and column to stay inside the odd-sized kernel.
    for (var y = -radius; y <= radius; y += 2) {
        for (var x = -radius; x <= radius; x += 2) {
            let corner = min(vec2i(x, y), vec2i(radius - 1));
            let uv = input.uv + (vec2f(corner) + 0.5) * params.texelRadius.xy;
            neighbor =
                max(neighbor, textureSampleLevel(mask, sourceSampler, uv, 0).r);
        }
    }
    // A single selected texel contributes 1/4, allowing for sampling error.
    let outline = step(.125, neighbor) * (1.0 - step(.5, center));
    return vec4f(mix(color.rgb, params.color.rgb, outline * params.color.a),
                 color.a);
}
