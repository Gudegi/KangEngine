struct TileCamera {
    viewProjection: mat4x4f,
    view: mat4x4f,
    projection: mat4x4f,
    tile: vec4f,
    bounds: vec4f
};

@group(0) @binding(0) var<uniform> cameras: array<TileCamera, 64>;

fn projectTile(p: vec4f, tile: vec4f) -> vec4f {
    return vec4f(p.xy * tile.xy + p.w * tile.zw, p.zw);
}

// Discard primitives extending into adjacent camera rectangles.
fn clipTile(pixel: vec2f, bounds: vec4f) {
    let local = pixel - bounds.xy;
    if (any(local < vec2f(0)) || any(local >= bounds.zw)) {
        discard;
    }
}
