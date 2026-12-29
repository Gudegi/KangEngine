#ifdef KE_SKINNED
#import "skinning.wgsl"
#endif

struct Input {
#ifdef KE_TILED
    @location(12) row: f32,
#endif
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(3) m0: vec4f,
    @location(4) m1: vec4f,
    @location(5) m2: vec4f,
    @location(6) m3: vec4f,
    @location(7) color: vec4f,
#ifdef KE_HAS_UV
    @location(2) uv: vec2f,
#endif
#ifdef KE_MATERIAL
    @location(10) tangent: vec4f,
#endif
#ifdef KE_HAS_VERTEX_COLORS
    @location(11) vertexColor: vec3f,
#endif
#ifdef KE_SKINNED
    @location(8) bones: vec4i,
    @location(9) weights: vec4f,
#endif
};

@vertex fn vs(input: Input) -> Vertex {
#ifdef KE_SKINNED
    let deformation = skinMatrix(input.bones, input.weights);
#else
    let deformation = mat4x4f(vec4f(1, 0, 0, 0), vec4f(0, 1, 0, 0),
                              vec4f(0, 0, 1, 0), vec4f(0, 0, 0, 1));
#endif
    let model = mat4x4f(input.m0, input.m1, input.m2, input.m3);
    let posedModel = model * deformation;
#ifdef KE_TILED
    let camera = cameras[u32(input.row)];
#endif
    let mv = camera.view * posedModel;
    let p = mv * vec4f(input.position, 1.0);
    var output: Vertex;
    output.position = camera.projection * p;
#ifdef KE_TILED
    output.bounds = camera.bounds;
    output.slot = input.row;
    output.position = projectTile(output.position, camera.tile);
#endif
    // Engine cameras retain OpenGL clip depth; WebGPU clips to [0,w].
    output.position.z = (output.position.z + output.position.w) * .5;
    output.viewPosition = p.xyz;
    output.normal = (mv * vec4f(input.normal, 0.0)).xyz;
    output.worldPosition = (posedModel * vec4f(input.position, 1.0)).xyz;
    output.worldNormal = normalize((posedModel * vec4f(input.normal, 0.0)).xyz);
    output.color = input.color;
#ifdef KE_HAS_UV
    output.uv = input.uv;
#endif
#ifdef KE_MATERIAL
    output.tangent =
        vec4f((mv * vec4f(input.tangent.xyz, 0.0)).xyz, input.tangent.w);
#endif
#ifdef KE_HAS_VERTEX_COLORS
    output.color = vec4f(output.color.rgb * input.vertexColor, output.color.a);
#endif
    return output;
}
