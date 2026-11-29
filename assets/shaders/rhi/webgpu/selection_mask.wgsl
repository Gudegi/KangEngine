struct Camera {
    view: mat4x4f,
    projection: mat4x4f
};

@group(0) @binding(0) var<uniform> camera: Camera;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f
};

#ifdef KE_SKINNED
#import "common/skinning.wgsl"
#endif
#ifdef KE_ALPHA_MASK
@group(3) @binding(0) var alphaTexture: texture_2d<f32>;
@group(3) @binding(1) var alphaSampler: sampler;
@group(3) @binding(2) var<uniform> alphaParams: vec4f;
#endif

struct Input {
    @location(0) position: vec3f,
    @location(3) m0: vec4f,
    @location(4) m1: vec4f,
    @location(5) m2: vec4f,
    @location(6) m3: vec4f,
#ifdef KE_SKINNED
    @location(8) bones: vec4i,
    @location(9) weights: vec4f,
#endif
#ifdef KE_ALPHA_MASK
    @location(2) uv: vec2f,
#endif
};

@vertex fn vs(input: Input) -> Vertex {
    var position = vec4f(input.position, 1);
#ifdef KE_SKINNED
    position = skinMatrix(input.bones, input.weights) * position;
#endif
    var output: Vertex;
    output.position = camera.projection * camera.view *
                      mat4x4f(input.m0, input.m1, input.m2, input.m3) *
                      position;
    output.position.z = (output.position.z + output.position.w) * .5;
#ifdef KE_ALPHA_MASK
    output.uv = input.uv;
#endif
    return output;
}

@fragment fn fs(input: Vertex) -> @location(0) vec4f {
#ifdef KE_ALPHA_MASK
    let texel = textureSample(alphaTexture, alphaSampler, input.uv);
    if (select(texel.a, texel.r, alphaParams.y != 0.0) < alphaParams.x) {
        discard;
    }
#endif
    return vec4f(1);
}
