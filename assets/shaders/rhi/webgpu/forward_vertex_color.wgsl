#import "common/forward_interface.wgsl"
#import "common/shadow_data.wgsl"
#import "common/shadow_sampling.wgsl"
#import "common/forward_vertex.wgsl"
@fragment fn fs(
    input: Vertex,
    @builtin(front_facing) front: bool
) -> @location(0) vec4f {
    selectView(input);
    let n = normalAt(input, front, vec3f(0), false);
    return forwardColor(vec4f(colorLight(n, input.viewPosition, input.color.rgb,
                            shadowAmount(input, front)) *
                     shadowTint(input),
                 input.color.a));
}
