#import "common/fullscreen.wgsl"

@group(3) @binding(0) var scene: texture_2d<f32>;
@group(3) @binding(1) var mask: texture_2d<f32>;
@group(3) @binding(2) var sourceSampler: sampler;

struct Params {
    texelRadius: vec4f,
    color: vec4f
};

@group(3) @binding(3) var<uniform> params: Params;

@fragment fn fs(input: Vertex) -> @location(0) vec4f {
    let color = textureSample(scene, sourceSampler, input.uv);
    let center = textureSample(mask, sourceSampler, input.uv).r;
    let radius = i32(clamp(ceil(params.texelRadius.z), 1.0, 8.0));
    var neighbor = 0.0;
    for (var y = -radius; y <= radius; y++) {
        for (var x = -radius; x <= radius; x++) {
            let uv =
                clamp(input.uv + vec2f(f32(x), f32(y)) * params.texelRadius.xy,
                      vec2f(0), vec2f(1));
            neighbor =
                max(neighbor, textureSampleLevel(mask, sourceSampler, uv, 0).r);
        }
    }
    let outline = step(.5, neighbor) * (1.0 - step(.5, center));
    return vec4f(mix(color.rgb, params.color.rgb, outline * params.color.a),
                 color.a);
}
