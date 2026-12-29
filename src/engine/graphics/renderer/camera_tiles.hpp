#pragma once

#include "engine/graphics/backend/base/graphics_device.hpp"
#include "engine/graphics/renderer/render_backend/render_backend.hpp"
#include <algorithm>
#include <cstring>
#include <vector>
#include <glm/glm.hpp>

namespace KE {

// Keep this layout in sync with camera_tiles.glsl and camera_tiles.wgsl.
struct TileCamera {
    static constexpr int Capacity = 64;
    glm::mat4 viewProjection, view, projection;
    // Clip-space scale and offset, then native framebuffer XY and pixel extent.
    glm::vec4 tile, bounds;
};
static_assert(sizeof(TileCamera) * TileCamera::Capacity <= 16384);

// Row-major atlas. Bloom uses vertical strips because its taps clamp by row.
struct CameraTiles {
    CameraTiles(const RenderViewBatch& batch, size_t limit, bool grid,
                std::vector<uint8_t>& scratch)
        : width(batch.width), height(batch.height), views(batch.count), scratch(scratch) {
        const int maxRows = std::max(1, 1024 / height);
        const int maxColumns = grid ? std::max(1, 1024 / width) : 1;
        const int pixelBudget = std::max(1, 1024 * 1024 / width / height);
        const int target = std::min(pixelBudget, int(std::min(limit, views)));
        // Keep narrow batches contiguous. For larger batches minimize wasted
        // slots first and viewport displacement second.
        int bestSpan = 0;
        for (int x = 1; x <= std::min(maxColumns, target); ++x) {
            const int y = std::min(target / x, maxRows);
            const int span = std::max(x * width, y * height);
            if (x * y > capacity || (x * y == capacity && span < bestSpan)) {
                columns = x;
                rows = y;
                capacity = x * y;
                bestSpan = span;
            }
            if (target <= 8 && target <= maxRows)
                break;
        }
        count = (views - 1) / capacity + 1;
        if (columns == 1 && views > size_t(rows))
            capacity = rows = int((views - 1) / count + 1);
        lastHeight = columns == 1 ? int(views % capacity) * height : 0;
    }

    int activeViews(size_t group) const {
        return int(std::min(size_t(capacity), views - group * capacity));
    }

    int viewportY(Backend::BackendType backend, int slot) const {
        const int row = slot / columns;
        return (backend == Backend::BackendType::OpenGL ? rows - row - 1 : row) * height;
    }

    // The native readback API already packs strips. Only CPU grids need
    // intermediate storage. CUDA scatters directly in the unpack kernel.
    template <class Read>
    void read(uint8_t* dst, size_t bytes, size_t group, Read readChunk) const {
        if (columns == 1) {
            readChunk(dst, views * bytes, group, count, lastHeight);
            return;
        }
        const size_t size = capacity * bytes;
        if (scratch.size() < size)
            scratch.resize(size);
        readChunk(scratch.data(), size, 0, 1, 0);
        const size_t line = bytes / height;
        dst += group * capacity * bytes;
        for (int i = 0; i < activeViews(group); ++i) {
            auto* src = scratch.data() + (i / columns) * columns * bytes + i % columns * line;
            for (int y = 0; y < height; ++y)
                std::memcpy(dst + i * bytes + y * line, src + y * columns * line, line);
        }
    }

    const int width, height;
    const size_t views;
    int columns = 1, rows = 1, capacity = 0, lastHeight = 0;
    size_t count;
    std::vector<uint8_t>& scratch;
};

} // namespace KE
