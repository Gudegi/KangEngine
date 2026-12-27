#import "common/fullscreen.wgsl"

@fragment fn fs(input: Vertex) -> @location(0) vec4f {
    // WebGPU fullscreen UVs start at the top edge.
    let p = input.uv * 2.0 - vec2f(1.0);
    let offset = vec2f(p.x, (p.y + 0.22) * 1.3);
    let light = max(0.0, 1.0 - dot(offset, offset));
    return vec4f(0.039, 0.047, 0.061, light * light * (0.64 - 0.40 * p.y));
}
