struct Skin {
    matrices: array<mat4x4f, 128>
};

@group(2) @binding(0) var<uniform> skin: Skin;

fn skinMatrix(boneIds: vec4i, weights: vec4f) -> mat4x4f {
    var transform = mat4x4f();
    var sum = 0.0;
    for (var i = 0; i < 4; i++) {
        if (boneIds[i] >= 0) {
            transform += skin.matrices[boneIds[i]] * weights[i];
            sum += weights[i];
        }
    }
    if (sum <= 0.0) {
        return mat4x4f(vec4f(1, 0, 0, 0), vec4f(0, 1, 0, 0), vec4f(0, 0, 1, 0),
                       vec4f(0, 0, 0, 1));
    }
    return transform;
}
