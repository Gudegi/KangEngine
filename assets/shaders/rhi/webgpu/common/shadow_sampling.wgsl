// Match shadow_common.glsl cascade selection, bias, and PCF.
#ifdef KE_TILED
@group(0) @binding(2) var<uniform> viewShadows: array<ShadowData, 4>;
#else
@group(0) @binding(2) var<uniform> viewShadows: array<ShadowData, 1>;
#endif
@group(1) @binding(0) var shadow0: texture_depth_2d;
@group(1) @binding(1) var shadow1: texture_depth_2d;
@group(1) @binding(2) var shadow2: texture_depth_2d;
@group(1) @binding(3) var shadow3: texture_depth_2d;
@group(1) @binding(4) var shadowSampler: sampler;
@group(1) @binding(5) var<uniform> shadowSampling: vec4f;

fn shadowCascade(input: Vertex) -> i32 {
    let count = clamp(i32(viewShadows[lightRow].info.y + .5), 1, 4);
    if (viewShadows[lightRow].info.z <= .5 || count <= 1) {
        return 0;
    }
    let depth = max(0.0, -input.viewPosition.z);
    var cascade = 0;
    for (var i = 0; i < count - 1; i++) {
        if (depth > viewShadows[lightRow].splits[i]) {
            cascade = i + 1;
        }
    }
    return cascade;
}

fn shadowDepth(cascade: i32, uv: vec2f) -> f32 {
    // Light matrices use OpenGL NDC; attachment texels have a top-left origin.
    let coord = vec2f(uv.x, 1.0 - uv.y);
    let size = i32(viewShadows[lightRow].mapSizes[cascade]);
    var texel =
        clamp(vec2i(floor(coord * f32(size))), vec2i(0), vec2i(size - 1));
#ifdef KE_TILED
    let columns = i32(viewShadows[lightRow].info.w);
    let row = i32(lightRow);
    let cell = vec2i(row % columns, row / columns);
    texel += cell * size;
#endif
    // PCF does its own comparisons and nearest sampling; no filtering sampler.
    switch cascade {
        case 0: {
            return textureLoad(shadow0, texel, 0);
        }
        case 1: {
            return textureLoad(shadow1, texel, 0);
        }
        case 2: {
            return textureLoad(shadow2, texel, 0);
        }
        default: {
            return textureLoad(shadow3, texel, 0);
        }
    }
}

fn shadowTint(input: Vertex) -> vec3f {
    if (shadowSampling.x < .5 || viewShadows[lightRow].info.z <= .5) {
        return vec3f(1);
    }
    switch shadowCascade(input) {
        case 0: {
            return vec3f(1, .25, .25);
        }
        case 1: {
            return vec3f(.25, 1, .25);
        }
        case 2: {
            return vec3f(.25, .45, 1);
        }
        default: {
            return vec3f(1, .35, 1);
        }
    }
}

fn shadowAmount(input: Vertex, front: bool) -> f32 {
    let cascade = shadowCascade(input);
    let halfSize = viewShadows[lightRow].halfSizes[cascade];
    if (halfSize <= 0.0) {
        return 0.0;
    }
    let mapSize = viewShadows[lightRow].mapSizes[cascade];
    let n = select(-normalize(input.worldNormal), normalize(input.worldNormal),
                   front);
    let worldTexel = halfSize * 2.0 / mapSize;
    let lightPosition = viewShadows[lightRow].matrices[cascade] *
                        vec4f(input.worldPosition + n * 2.0 * worldTexel, 1);
    let coord = lightPosition.xyz / lightPosition.w * .5 + .5;
    if (coord.z > 1.0 || any(coord.xy < vec2f(0)) || any(coord.xy > vec2f(1))) {
        return 0.0;
    }
    let fade =
        smoothstep(0.0, .15, coord.x) * smoothstep(0.0, .15, 1.0 - coord.x) *
        smoothstep(0.0, .15, coord.y) * smoothstep(0.0, .15, 1.0 - coord.y);
    let nl = max(dot(n, normalize(viewShadows[lightRow].params.xyz)), 0.0);
    let depth = coord.z - mix(.0003, .00002, nl);
    let disk = array<vec2f, 16>(
        vec2f(-.94201624, -.39906216), vec2f(.94558609, -.76890725),
        vec2f(-.09418410, -.92938870), vec2f(.34495938, .29387760),
        vec2f(-.91588581, .45771432), vec2f(-.81544232, -.87912464),
        vec2f(-.38277543, .27676845), vec2f(.97484398, .75648379),
        vec2f(.44323325, -.97511554), vec2f(.53742981, -.47373420),
        vec2f(-.26496911, -.41893023), vec2f(.79197514, .19090188),
        vec2f(-.24188840, .99706507), vec2f(-.81409955, .91437590),
        vec2f(.19984126, .78641367), vec2f(.14383161, -.14100790));
    var pixel = input.position.xy;
#ifdef KE_TILED
    pixel -= input.bounds.xy;
#endif
    let angle = fract(sin(dot(pixel, vec2f(12.9898, 78.233))) *
                      43758.5453) *
                6.283185307;
    let s = sin(angle);
    let c = cos(angle);
    let rotation = mat2x2f(vec2f(c, -s), vec2f(s, c));
    let count = clamp(i32(viewShadows[lightRow].info.x + .5), 1, 16);
    var value = 0.0;
    for (var i = 0; i < count; i++) {
        let uv = coord.xy + rotation * disk[i] * viewShadows[lightRow].params.w / mapSize;
        value += select(0.0, 1.0, shadowDepth(cascade, uv) < depth);
    }
    return value / f32(count) * fade;
}
