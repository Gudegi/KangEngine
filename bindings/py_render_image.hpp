#pragma once

// Transfers owned captures to NumPy without another pixel copy.

#include "engine/graphics/renderer/render_backend/render_image.hpp"
#include <pybind11/numpy.h>
#include <optional>
#include <memory>

inline pybind11::array_t<uint8_t> imageArray(KE::RenderImage image) {
    namespace py = pybind11;
    const auto channels = image.channels;
    if (!image.hasPackedPixels())
        throw std::runtime_error("Invalid image readback size");
    auto pixels = std::make_unique<std::vector<uint8_t>>(std::move(image.pixels));
    py::capsule owner(pixels.get(), [](void* data) {
        delete static_cast<std::vector<uint8_t>*>(data);
    });
    const auto* data = pixels.release()->data();
    return py::array_t<uint8_t>({image.height, image.width, channels}, data, owner);
}

inline pybind11::object
captureArray(std::optional<KE::RenderImageCapture> capture) {
    namespace py = pybind11;
    if (!capture)
        return py::none();
    return py::make_tuple(capture->requestId, imageArray(std::move(capture->image)));
}
