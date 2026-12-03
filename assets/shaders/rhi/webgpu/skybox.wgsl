struct Camera {
    view: mat4x4f,
    projection: mat4x4f
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var<uniform> params: vec4f;
@group(3) @binding(0) var sky: texture_cube<f32>;
@group(3) @binding(1) var skySampler: sampler;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) direction: vec3f
};

@vertex fn vs(@location(0) position: vec3f) -> Vertex {
    let direction = select(position, vec3f(position.x, position.z, -position.y),
                           params.x > .5);
    let rotation =
        mat3x3f(camera.view[0].xyz, camera.view[1].xyz, camera.view[2].xyz);
    let p = camera.projection * vec4f(rotation * position, 1);
    return Vertex(vec4f(p.xy, p.w, p.w), direction);
}

@fragment fn fs(input: Vertex) -> @location(0) vec4f { return textureSample(sky, skySampler, input.direction); }
