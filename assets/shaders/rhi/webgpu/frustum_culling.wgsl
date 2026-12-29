struct Draw {
    center: vec4f,
    extent: vec4f,
    params: vec4u, // count, index count, layout (single/tile/linear), padding
    offsets: vec4u, // source instance, first row, first output, padding
}

@group(0) @binding(0) var<storage, read> planes: array<vec4f>;
@group(0) @binding(1) var<storage, read> poses: array<mat4x4f>;
@group(0) @binding(2) var<storage, read> colors: array<vec4u>;
@group(0) @binding(3) var<storage, read> rows: array<vec4u>;
@group(0) @binding(4) var<storage, read> draws: array<Draw>;
@group(0) @binding(5) var<storage, read_write> transforms: array<mat4x4f>;
@group(0) @binding(6) var<storage, read_write> attributes: array<u32>;
@group(0) @binding(7) var<storage, read_write> args: array<u32>;
var<workgroup> masks: array<atomic<u32>, 2>;
var<workgroup> settings: vec4u;

fn intersects(pose: mat4x4f, camera: u32, center: vec4f, extent: vec3f) -> bool {
    let c = (pose * center).xyz;
    let e = abs(pose[0].xyz) * extent.x + abs(pose[1].xyz) * extent.y +
            abs(pose[2].xyz) * extent.z;
    for (var i = 0u; i < 6u; i++) {
        let p = planes[camera * 6u + i];
        if (dot(p.xyz, c) + p.w + dot(abs(p.xyz), e) < -1e-5) {
            return false;
        }
    }
    return true;
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3u) {
    let draw = draws[group.x];
    let offsets = draw.offsets;
    let word = lane >> 5u;
    let bit = 1u << (lane & 31u);
    var total = 0u;
    if (lane == 0u) {
        settings = draw.params;
    }
    let params = workgroupUniformLoad(&settings);
    // Stable prefix across chunks preserves camera and instance order.
    for (var first = 0u; first < params.x; first += 64u) {
        if (lane < 2u) {
            atomicStore(&masks[lane], 0u);
        }
        workgroupBarrier();
        var keep = false;
        var row: vec4u;
        var pose: mat4x4f;
        if (first + lane < params.x) {
            if (params.z == 2u) {
                row = vec4u(first + lane, 0u, 0u, 0u);
            } else {
                row = rows[offsets.y + first + lane];
            }
            row.x += offsets.x;
            pose = poses[row.x];
            keep = intersects(pose, row.y, draw.center, draw.extent.xyz);
            if (keep) {
                atomicOr(&masks[word], bit);
            }
        }
        workgroupBarrier();
        let low = atomicLoad(&masks[0]);
        let high = atomicLoad(&masks[1]);
        workgroupBarrier();
        if (keep) {
            let before = select(0u, countOneBits(low), word != 0u);
            let dst = total + before + countOneBits(select(low, high, word != 0u) & (bit - 1u));
            transforms[offsets.z + dst] = pose;
            let base = offsets.z * 6u + dst * select(4u, 6u, params.z == 1u);
            let color = colors[row.x];
            for (var i = 0u; i < 4u; i++) {
                attributes[base + i] = color[i];
            }
            if (params.z == 1u) {
                attributes[base + 4u] = bitcast<u32>(f32(row.y));
                attributes[base + 5u] = row.z;
            } else if (params.z == 0u) {
                attributes[offsets.z * 6u + params.x * 4u + dst] = row.z;
            }
        }
        total += countOneBits(low) + countOneBits(high);
    }
    if (lane == 0u) {
        let base = group.x * 5u;
        args[base] = params.y;
        args[base + 1u] = total;
        args[base + 2u] = 0u;
        args[base + 3u] = 0u;
        args[base + 4u] = 0u;
    }
}
