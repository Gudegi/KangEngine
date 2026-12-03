struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f
};

@vertex fn vs(@builtin(vertex_index) vertexIdx: u32) -> Vertex {
    let p = vec2f(select(-1.0, 3.0, vertexIdx == 1u),
                  select(-1.0, 3.0, vertexIdx == 2u));
    return Vertex(vec4f(p, 0.0, 1.0), vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5));
}
