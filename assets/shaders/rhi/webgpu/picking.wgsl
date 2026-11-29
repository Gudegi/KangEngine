diagnostic(off, derivative_uniformity);
struct Camera {
    viewProjection: mat4x4f,
    view: mat4x4f,
    depthRange: vec4f
};

@group(0) @binding(0) var<uniform> camera: Camera;

struct Params {
    ids: vec4u,
    alpha: vec4f
};

@group(1) @binding(0) var<uniform> params: Params;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) id: u32,
    @location(2) @interpolate(flat) opacity: f32,
    @location(3) worldPosition: vec3f,
    @location(4) depth: f32,
    @location(5) @interpolate(flat) instance: u32,
};

#ifdef KE_SKINNED
#import "common/skinning.wgsl"
#endif
#ifdef KE_TEXTURED
@group(3) @binding(0) var alphaTexture: texture_2d<f32>;
@group(3) @binding(1) var alphaSampler: sampler;
#endif

struct Input {
    @location(0) position: vec3f,
    @location(3) m0: vec4f,
    @location(4) m1: vec4f,
    @location(5) m2: vec4f,
    @location(6) m3: vec4f,
    @location(7) opacity: f32,
#ifdef KE_SKINNED
    @location(8) bones: vec4i,
    @location(9) weights: vec4f,
#endif
#ifdef KE_TEXTURED
    @location(2) uv: vec2f,
#endif
};

@vertex fn vs(input: Input, @builtin(instance_index) instance: u32) -> Vertex {
    var position = vec4f(input.position, 1);
#ifdef KE_SKINNED
    position = skinMatrix(input.bones, input.weights) * position;
#endif
    let world = mat4x4f(input.m0, input.m1, input.m2, input.m3) * position;
    var output: Vertex;
    output.position = camera.viewProjection * world;
    output.position.z = (output.position.z + output.position.w) * .5;
    output.id = params.ids.x + instance;
    output.opacity = input.opacity;
    output.worldPosition = world.xyz;
    output.depth = -(camera.view * world).z / camera.depthRange.x;
    output.instance = instance + 1u;
#ifdef KE_TEXTURED
    output.uv = input.uv;
#endif
    return output;
}

@fragment fn fs(input: Vertex) -> @location(0) vec4f {
    var alpha = input.opacity * params.alpha.z;
#ifdef KE_TEXTURED
    let texel = textureSample(alphaTexture, alphaSampler, input.uv);
    alpha *= select(texel.a, texel.r, params.alpha.y > .5);
#endif
    if (input.opacity <= 0.0 || alpha <= 0.0 || alpha < params.alpha.x) {
        discard;
    }
#ifdef KE_INSPECTION
    if (params.ids.y == 1u) {
        return vec4f(vec3f(clamp(input.depth, 0.0, 1.0)), 1);
    }
    if (params.ids.y == 2u) {
        // Preserve the GL world-face normal despite WebGPU's downward y axis.
        let normal = normalize(
            cross(dpdy(input.worldPosition), dpdx(input.worldPosition)));
        return vec4f(normal * .5 + .5, 1);
    }
    var id = (params.ids.z + 1u) * 1664525u + input.instance * 1013904223u;
    id ^= id >> 16u;
    return vec4f(vec3f(vec3u(id, id >> 8u, id >> 16u) & vec3u(255u)) / 255.0,
                 1);
#else
    return vec4f(vec4u(input.id, input.id >> 8u, input.id >> 16u,
                       input.id >> 24u) &
                 vec4u(255u)) /
           255.0;
#endif
}
