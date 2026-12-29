#define KE_HAS_UV
#import "common/forward_interface.wgsl"
#import "common/shadow_data.wgsl"
#import "common/shadow_sampling.wgsl"
#import "common/forward_vertex.wgsl"
#import "common/pbr_lighting.wgsl"

struct Ground {
    checker1: vec4f,
    checker2: vec4f,
    grid: vec4f,
    factors: vec4f,
    gridFactors: vec4f
};

@group(3) @binding(0) var<uniform> ground: Ground;

fn checkerAA(uv: vec2f) -> f32 {
    let fw = max(fwidth(uv), vec2f(.000001));
    let grid = abs(fract(uv - .5) - .5) / fw;
    let line = clamp(grid, vec2f(0), vec2f(1));
    let sum = floor(uv.x) + floor(uv.y);
    let raw = sum - floor(sum / 2.0) * 2.0;
    return mix(.5, raw, min(line.x, line.y));
}

fn gridAA(uv: vec2f, lineWidth: f32) -> f32 {
    let grid = abs(fract(uv - .5) - .5);
    let width = max(fwidth(uv), vec2f(.000001));
    // Reversed GLSL smoothstep edges are expressed with increasing edges.
    let line = vec2f(1) - smoothstep(vec2f(lineWidth) - width,
                                     vec2f(lineWidth) + width, grid);
    return clamp(line.x + line.y, 0.0, 1.0);
}

@fragment fn fs(
    input: Vertex,
    @builtin(front_facing) front: bool
) -> @location(0) vec4f {
    selectView(input);
    let uv = input.uv * max(ground.factors.w, .0001);
    var base =
        mix(ground.checker1, ground.checker2, checkerAA(uv)) * input.color;
    let mask = select(0.0, gridAA(uv, clamp(ground.gridFactors.x, .0001, .49)),
                      ground.factors.x > .5);
    let n = normalAt(input, front, vec3f(0), false);
    let shadowValue = shadowAmount(input, front);
    base = mix(base, ground.grid * input.color, mask);
    let albedo = max(base.rgb, vec3f(0));
    let direct =
        directLighting(input, n, albedo, clamp(ground.factors.y, 0.0, 1.0),
                       clamp(ground.factors.z, .04, 1.0), shadowValue);
    let emission = ground.grid.rgb * ground.gridFactors.y * mask;
    return forwardColor(vec4f((lights.ambient.rgb * albedo + direct + emission) *
                     shadowTint(input),
                 base.a));
}
