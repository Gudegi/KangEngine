struct Camera {
    view: mat4x4f,
    projection: mat4x4f
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var<uniform> viewport: vec4f;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) color: vec4f,
    @location(1) local: vec2f
};

fn project(position: vec3f) -> vec4f {
    var p = camera.projection * camera.view * vec4f(position, 1);
    p.z = (p.z + p.w) * .5;
    return p;
}

fn corner(vertexIdx: u32) -> vec2f {
    let corners = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(-1, 1),
                                  vec2f(-1, 1), vec2f(1, -1), vec2f(1, 1));
    return corners[vertexIdx];
}

#ifdef KE_POINTS
@vertex fn vs(
    @builtin(vertex_index) vertexIdx: u32,
    @location(0) position: vec3f,
    @location(1) color: vec4f,
    @location(2) size: f32
) -> Vertex {
    var p = project(position);
    let local = corner(vertexIdx);
    p = vec4f(p.xy + local * max(size, 1.0) / viewport.xy * p.w, p.zw);
    return Vertex(p, color, local);
}

@fragment fn fs(input: Vertex) -> @location(0) vec4f {
    if (dot(input.local, input.local) > 1.0) {
        discard;
    }
    return input.color;
}

#else
@vertex fn vs(
    @builtin(vertex_index) vertexIdx: u32,
    @location(0) start: vec3f,
    @location(1) color: vec4f,
    @location(2) end: vec3f,
    @location(3) width: f32
) -> Vertex {
    var a = project(start);
    var b = project(end);
    // Clip before dividing by w; near-plane crossings must not explode in size.
    if (a.z < 0.0 && b.z < 0.0) {
        return Vertex(vec4f(2, 2, 2, 1), color, vec2f(0));
    }
    if (a.z < 0.0) {
        a = mix(a, b, a.z / (a.z - b.z));
    }
    if (b.z < 0.0) {
        b = mix(b, a, b.z / (b.z - a.z));
    }
    let delta = (b.xy / b.w - a.xy / a.w) * viewport.xy;
    let perpendicular = vec2f(-delta.y, delta.x) / max(length(delta), .000001);
    let local = corner(vertexIdx);
    var p = select(a, b, local.x > 0.0);
    p = vec4f(p.xy +
                  perpendicular * local.y * max(width, 1.0) / viewport.xy * p.w,
              p.zw);
    return Vertex(p, color, local);
}

@fragment fn fs(input: Vertex) -> @location(0) vec4f { return input.color; }

#endif
