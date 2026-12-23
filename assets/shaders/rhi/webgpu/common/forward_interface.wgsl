diagnostic(off, derivative_uniformity);

fn forwardColor(color: vec4f) -> vec4f {
#ifdef KE_OPAQUE_COVERAGE
    return vec4f(color.rgb, 1.0);
#else
    return color;
#endif
}

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) normal: vec3f,
    @location(1) viewPosition: vec3f,
    @location(2) uv: vec2f,
    @location(3) color: vec4f,
    @location(4) tangent: vec4f,
    @location(5) worldPosition: vec3f,
    @location(6) worldNormal: vec3f,
};

struct Camera {
    view: mat4x4f,
    projection: mat4x4f
};

@group(0) @binding(0) var<uniform> camera: Camera;

struct Lights {
    direction: vec4f,
    color: vec4f,
    ambient: vec4f,
    pointPositionRange: array<vec4f, 4>,
    pointColor: array<vec4f, 4>,
    spotPositionRange: array<vec4f, 2>,
    spotDirectionInner: array<vec4f, 2>,
    spotColorOuter: array<vec4f, 2>,
    counts: vec4i,
    rectCenter: array<vec4f, 16>,
    rectEdgeX: array<vec4f, 16>,
    rectEdgeY: array<vec4f, 16>,
    rectRadiance: array<vec4f, 16>,
};

@group(0) @binding(1) var<uniform> lights: Lights;

fn normalAt(input: Vertex, front: bool, texel: vec3f, mapped: bool) -> vec3f {
    var n = normalize(input.normal);
    if (mapped) {
        let t = normalize(input.tangent.xyz - dot(input.tangent.xyz, n) * n);
        let b = normalize(cross(n, t) * input.tangent.w);
        n = normalize(mat3x3f(t, b, n) * (texel * 2.0 - 1.0));
    }
    return select(-n, n, front);
}

fn colorLight(
    n: vec3f,
    position: vec3f,
    base: vec3f,
    shadowValue: f32
) -> vec3f {
    let l = normalize(lights.direction.xyz);
    let h = normalize(l + normalize(-position));
    return lights.ambient.rgb * base +
           (1.0 - shadowValue) * lights.color.rgb *
               (base * max(dot(n, l), 0.0) +
                .3 * pow(max(dot(n, h), 0.0), 32.0));
}
