#ifdef KE_TILED
#import "common/camera_tiles.wgsl"
#else
struct Camera {
    view: mat4x4f,
    projection: mat4x4f
};

@group(0) @binding(0) var<uniform> camera: Camera;
#endif
@group(1) @binding(0) var<uniform> params: vec4f;
@group(3) @binding(0) var sky: texture_cube<f32>;
@group(3) @binding(1) var skySampler: sampler;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) direction: vec3f,
#ifdef KE_TILED
    @location(1) @interpolate(flat) bounds: vec4f,
#endif
};

@vertex fn vs(@location(0) position: vec3f, @builtin(instance_index) row: u32) -> Vertex {
#ifdef KE_TILED
    let camera = cameras[row];
#endif
    let direction = select(position, vec3f(position.x, position.z, -position.y),
                           params.x > .5);
    let rotation =
        mat3x3f(camera.view[0].xyz, camera.view[1].xyz, camera.view[2].xyz);
    let p = camera.projection * vec4f(rotation * position, 1);
#ifdef KE_TILED
    return Vertex(projectTile(p.xyww, camera.tile), direction, camera.bounds);
#else
    return Vertex(p.xyww, direction);
#endif
}

@fragment fn fs(input: Vertex) -> @location(0) vec4f {
    let color = textureSample(sky, skySampler, input.direction);
#ifdef KE_TILED
    clipTile(input.position.xy, input.bounds);
#endif
    return color;
}
