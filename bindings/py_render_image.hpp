#pragma once

// Transfers owned RGB captures to NumPy without another pixel copy.

#include "engine/graphics/renderer/render_backend/render_image.hpp"
#include <pybind11/numpy.h>
#include <optional>
#include <memory>

inline pybind11::object
captureArray(std::optional<KE::RenderImageCapture> capture) {
    namespace py = pybind11;
    if (!capture)
        return py::none();
    auto& image = capture->image;
    if (image.pixels.size() != size_t(image.width) * image.height * 3)
        throw std::runtime_error("Invalid asynchronous RGB readback size");
    auto pixels = std::make_unique<std::vector<uint8_t>>(std::move(image.pixels));
    py::capsule owner(pixels.get(), [](void* data) {
        delete static_cast<std::vector<uint8_t>*>(data);
    });
    const auto* data = pixels.release()->data();
    py::array_t<uint8_t> array(
        {image.height, image.width, 3},
        {py::ssize_t(image.width) * 3, py::ssize_t(3), py::ssize_t(1)}, data, owner);
    return py::make_tuple(capture->requestId, std::move(array));
}
