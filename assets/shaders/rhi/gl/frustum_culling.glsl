#version 430 core

layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer Frusta { vec4 planes[]; };
layout(std430, binding = 1) readonly buffer Poses { mat4 poses[]; };
layout(std430, binding = 2) readonly buffer Colors { uvec4 colors[]; };
layout(std430, binding = 3) readonly buffer Candidates { uvec4 rows[]; };
struct Draw {
    vec4 center;
    vec4 extent;
    uvec4 params;  // count, index count, layout (single/tile/linear), padding
    uvec4 offsets; // source instance, first row, first output, padding
};
layout(std430, binding = 4) readonly buffer Draws { Draw draws[]; };
layout(std430, binding = 5) writeonly buffer VisiblePoses { mat4 transforms[]; };
layout(std430, binding = 6) writeonly buffer Attributes { uint attributes[]; };
layout(std430, binding = 7) writeonly buffer Arguments { uint args[]; };
shared uint masks[2];

bool intersects(mat4 pose, uint camera, vec4 center, vec3 extent) {
    vec3 c = (pose * center).xyz;
    vec3 e = abs(pose[0].xyz) * extent.x + abs(pose[1].xyz) * extent.y +
             abs(pose[2].xyz) * extent.z;
    for (uint i = 0u; i < 6u; ++i) {
        vec4 p = planes[camera * 6u + i];
        if (dot(p.xyz, c) + p.w + dot(abs(p.xyz), e) < -1e-5)
            return false;
    }
    return true;
}

void main() {
    uint drawIdx = gl_WorkGroupID.x;
    Draw draw = draws[drawIdx];
    uvec4 params = draw.params;
    uvec4 offsets = draw.offsets;
    uint lane = gl_LocalInvocationIndex;
    uint word = lane >> 5u;
    uint bit = 1u << (lane & 31u);
    uint total = 0u;
    // One group owns a draw. A stable prefix keeps equal-depth label ties
    // deterministic, even for repeated cameras and disjoint environment rows.
    for (uint first = 0u; first < params.x; first += 64u) {
        if (lane < 2u)
            masks[lane] = 0u;
        barrier();
        bool keep = false;
        uvec4 row;
        mat4 pose;
        if (first + lane < params.x) {
            if (params.z == 2u) {
                row = uvec4(first + lane, 0u, 0u, 0u);
            } else {
                row = rows[offsets.y + first + lane];
            }
            row.x += offsets.x;
            pose = poses[row.x];
            keep = intersects(pose, row.y, draw.center, draw.extent.xyz);
            if (keep)
                atomicOr(masks[word], bit);
        }
        barrier();
        uint low = masks[0], high = masks[1];
        barrier();
        if (keep) {
            uint before = word == 0u ? 0u : uint(bitCount(low));
            uint dst = total + before + uint(bitCount((word == 0u ? low : high) & (bit - 1u)));
            transforms[offsets.z + dst] = pose;
            uint base = offsets.z * 6u + dst * (params.z == 1u ? 6u : 4u);
            uvec4 color = colors[row.x];
            for (uint i = 0u; i < 4u; ++i)
                attributes[base + i] = color[i];
            if (params.z == 1u) {
                attributes[base + 4u] = floatBitsToUint(float(row.y));
                attributes[base + 5u] = row.z;
            } else if (params.z == 0u) {
                attributes[offsets.z * 6u + params.x * 4u + dst] = row.z;
            }
        }
        total += uint(bitCount(low) + bitCount(high));
    }
    if (lane == 0u) {
        uint base = drawIdx * 5u;
        args[base] = params.y;
        args[base + 1u] = total;
        args[base + 2u] = 0u;
        args[base + 3u] = 0u;
        args[base + 4u] = 0u;
    }
}
