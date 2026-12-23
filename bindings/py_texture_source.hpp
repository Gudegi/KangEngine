#pragma once

// Borrow pixels for immediate upload. Authored scene sources keep an immutable copy.

#include "engine/graphics/backend/base/graphics_device.hpp"
#include "engine/scene/scene_resource_manager.hpp"
#include <pybind11/numpy.h>
#include <limits>

inline KE::Backend::TextureDesc textureViewFromArray(const pybind11::array& pixels) {
    if (!pixels.dtype().is(pybind11::dtype::of<uint8_t>()) ||
        !(pixels.flags() & pybind11::array::c_style) || pixels.ndim() != 3 ||
        pixels.shape(0) <= 0 || pixels.shape(1) <= 0 ||
        pixels.shape(0) > std::numeric_limits<int>::max() ||
        pixels.shape(1) > std::numeric_limits<int>::max() ||
        (pixels.shape(2) != 3 && pixels.shape(2) != 4))
        throw pybind11::value_error(
            "pixels must be contiguous uint8 [height, width, 3 or 4]");
    return {static_cast<int>(pixels.shape(1)), static_cast<int>(pixels.shape(0)),
            static_cast<int>(pixels.shape(2)), pixels.data(), "image"};
}

inline KE::Scene::TextureSourceResource
textureSourceFromArray(const pybind11::array& pixels, bool srgb, bool flip,
                       const KE::Backend::SamplerDesc& sampler = {}) {
    const auto view = textureViewFromArray(pixels);
    KE::Scene::TextureSourceResource source;
    source.srgb = srgb;
    source.flip = flip;
    source.sampler = sampler;
    source.width = view.width;
    source.height = view.height;
    source.channels = view.channels;
    const auto* data = static_cast<const uint8_t*>(view.data);
    source.pixels.assign(data, data + pixels.size());
    return source;
}
