#define KE_HAS_UV
#import "common/forward_interface.wgsl"
#import "common/shadow_data.wgsl"
#import "common/shadow_sampling.wgsl"
#import "common/forward_vertex.wgsl"

// Port of forward_debug_checker.fs; pattern reference:
// https://github.com/orangeduck/GenoViewPython/blob/main/resources/basic.fs
fn gridPattern(uv: vec2f, lineWidth: f32) -> f32 {
    let dx = dpdx(uv);
    let dy = dpdy(uv);
    let deriv = vec2f(length(vec2f(dx.x, dy.x)), length(vec2f(dx.y, dy.y)));
    let width = clamp(vec2f(lineWidth), deriv, vec2f(.5));
    let aa = deriv * 1.5;
    let gridUV = vec2f(1) - abs(fract(uv) * 2.0 - 1.0);
    var line = vec2f(1) - smoothstep(width - aa, width + aa, gridUV);
    line *= clamp(vec2f(lineWidth) / width, vec2f(0), vec2f(1));
    return max(line.x, line.y);
}

fn checkerPattern(uv: vec2f) -> f32 {
    let dx = dpdx(uv);
    let dy = dpdy(uv);
    let w = vec2f(length(vec2f(dx.x, dy.x)), length(vec2f(dx.y, dy.y)));
    let integral = 2.0 *
                   (abs(fract((uv - .5 * w) * .5) - .5) -
                    abs(fract((uv + .5 * w) * .5) - .5)) /
                   w;
    return .5 - .5 * integral.x * integral.y;
}

@fragment fn fs(
    input: Vertex,
    @builtin(front_facing) front: bool
) -> @location(0) vec4f {
    selectView(input);
    let fine = gridPattern(input.uv * 200.0, .025);
    let coarse = gridPattern(input.uv * 20.0, .02);
    let check = checkerPattern(input.uv * 20.0);
    var pattern = mix(.82, 1.08, check);
    pattern = mix(pattern, .74, fine);
    pattern = clamp(mix(pattern, 1.12, coarse), .72, 1.15);
    let albedo = clamp(input.color.rgb * pattern, vec3f(0), vec3f(1));
    let n = normalAt(input, front, vec3f(0), false);
    let l = normalize(lightInView(lights.direction.xyz, 0.0));
    let h = normalize(l + normalize(-input.viewPosition));
    let spec = pow(max(dot(n, h), 0.0), 32.0) * .18;
    let direct = (albedo * max(dot(n, l), 0.0) + spec) * lights.color.rgb;
    let lit = lights.ambient.rgb * albedo +
              (1.0 - shadowAmount(input, front) * .6) * direct;
    return forwardColor(vec4f(lit * shadowTint(input), input.color.a));
}
