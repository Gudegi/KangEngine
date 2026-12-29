diagnostic(off, derivative_uniformity);
#ifdef KE_TILED
#import "common/camera_tiles.wgsl"
#else
struct Camera {
    viewProjection: mat4x4f,
    view: mat4x4f,
    depthRange: vec4f
};

@group(0) @binding(0) var<uniform> camera: Camera;
#endif

struct Params {
    ids: vec4u,
    alpha: vec4f
};

@group(1) @binding(0) var<uniform> params: Params;

struct Vertex {
    @builtin(position) position: vec4f,
#ifdef KE_TILED
    @location(7) @interpolate(flat) bounds: vec4f,
#endif
#ifdef KE_TEXTURED
    @location(0) uv: vec2f,
#endif
#ifndef KE_SURFACE
    @location(1) @interpolate(flat) id: u32,
#endif
    @location(2) @interpolate(flat) opacity: f32,
#ifdef KE_WORLD_POSITION
    @location(3) worldPosition: vec3f,
#endif
#ifdef KE_INSPECTION
    @location(4) depth: f32,
    @location(5) @interpolate(flat) instance: u32,
#endif
#ifdef KE_SEGMENTATION
    @location(6) @interpolate(flat) label: vec4f,
#endif
};

#ifdef KE_SKINNED
#import "common/skinning.wgsl"
#endif
#ifdef KE_TEXTURED
@group(3) @binding(0) var alphaTexture: texture_2d<f32>;
@group(3) @binding(1) var alphaSampler: sampler;
#endif

struct Input {
#ifdef KE_TILED
    @location(12) row: f32,
#endif
    @location(0) position: vec3f,
#ifdef KE_SEGMENTATION
    @location(1) label: vec4f,
#endif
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
#ifdef KE_TILED
    let camera = cameras[u32(input.row)];
    output.bounds = camera.bounds;
    output.position = projectTile(camera.viewProjection * world, camera.tile);
#else
    output.position = camera.viewProjection * world;
#endif
    output.position.z = (output.position.z + output.position.w) * .5;
#ifndef KE_SURFACE
    output.id = params.ids.x + instance;
#endif
    output.opacity = input.opacity;
#ifdef KE_WORLD_POSITION
    output.worldPosition = world.xyz;
#endif
#ifdef KE_INSPECTION
    output.depth = -(camera.view * world).z / camera.depthRange.x;
    output.instance = instance + 1u;
#endif
#ifdef KE_SEGMENTATION
    output.label = input.label;
#endif
#ifdef KE_TEXTURED
    output.uv = input.uv;
#endif
    return output;
}

fn packedBytes(bits: u32) -> vec4f {
    return vec4f(vec4u(bits, bits >> 8u, bits >> 16u, bits >> 24u) & vec4u(255u)) / 255.0;
}

#ifdef KE_SURFACE
struct Surface {
#ifdef KE_DEPTH
    @location(0) depth: vec4f,
#endif
#ifdef KE_NORMALS
#ifdef KE_DEPTH
    @location(1)
#else
    @location(0)
#endif
    normal: vec4f,
#endif
#ifdef KE_SEGMENTATION
#ifdef KE_THREE_OUTPUTS
    @location(2)
#else
#ifdef KE_TWO_OUTPUTS
    @location(1)
#else
    @location(0)
#endif
#endif
    label: vec4f,
#endif
};
@fragment fn fs(input: Vertex) -> Surface {
#else
@fragment fn fs(input: Vertex) -> @location(0) vec4f {
#endif
#ifdef KE_WORLD_POSITION
    // WebGPU's downward y axis reverses the derivative cross product.
    let face = cross(dpdy(input.worldPosition), dpdx(input.worldPosition));
#endif
#ifdef KE_TILED
    clipTile(input.position.xy, input.bounds);
#endif
    var alpha = input.opacity * params.alpha.z;
#ifdef KE_TEXTURED
    let texel = textureSample(alphaTexture, alphaSampler, input.uv);
    alpha *= select(texel.a, texel.r, params.alpha.y > .5);
#endif
    if (input.opacity <= 0.0 || alpha <= 0.0 || alpha < params.alpha.x) {
        discard;
    }
#ifdef KE_SURFACE
    var output: Surface;
#ifdef KE_DEPTH
    output.depth = packedBytes(bitcast<u32>(1.0 / input.position.w));
#endif
#ifdef KE_NORMALS
    var xy = face.xy / dot(abs(face), vec3f(1.0));
    if (face.z < 0.0) {
        xy = (1.0 - abs(xy.yx)) * select(vec2f(-1.0), vec2f(1.0), xy >= vec2f(0.0));
    }
    let code = vec2u(round(clamp(xy, vec2f(-1.0), vec2f(1.0)) * 32767.0 + 32768.0));
    output.normal = packedBytes(code.x | (code.y << 16u));
#endif
#ifdef KE_SEGMENTATION
    output.label = input.label;
#endif
    return output;
#else
#ifdef KE_INSPECTION
    if (params.ids.y == 1u) {
        return vec4f(vec3f(clamp(input.depth, 0.0, 1.0)), 1);
    }
    if (params.ids.y == 2u) {
        let normal = normalize(face);
        return vec4f(normal * .5 + .5, 1);
    }
    var id = (params.ids.z + 1u) * 1664525u + input.instance * 1013904223u;
    id ^= id >> 16u;
    return vec4f(vec3f(vec3u(id, id >> 8u, id >> 16u) & vec3u(255u)) / 255.0,
                 1);
#else
    return packedBytes(input.id);
#endif
#endif
}
