#include "engine/scene/debug_draw.hpp"
#include "engine/core/app/app.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/component/scene_render_system.hpp"
#include "engine/scene/native/prim.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <glm/geometric.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <memory>
#include <stdexcept>
#include <utility>

namespace KE {
namespace Scene {
namespace {

glm::vec4 pickColor(const std::vector<glm::vec4>& colors, size_t i) {
    if (colors.empty())
        return glm::vec4(1.0f);
    if (colors.size() == 1)
        return colors.front();
    return colors[std::min(i, colors.size() - 1)];
}

glm::vec3 vec3At(const float* data, size_t i) {
    const float* p = data + i * 3;
    return glm::vec3(p[0], p[1], p[2]);
}

glm::vec4 vec4At(const float* data, size_t i) {
    const float* p = data + i * 4;
    return glm::vec4(p[0], p[1], p[2], p[3]);
}

glm::vec4 pickColor(const float* colors, size_t colorCount, size_t i) {
    if (!colors || colorCount == 0)
        return glm::vec4(1.0f);
    if (colorCount == 1)
        return vec4At(colors, 0);
    return vec4At(colors, std::min(i, colorCount - 1));
}

void validateLineInputs(const char* functionName,
                        const std::vector<glm::vec3>& starts,
                        const std::vector<glm::vec3>& ends,
                        const std::vector<glm::vec4>& colors) {
    if (starts.size() != ends.size()) {
        throw std::invalid_argument(std::string(functionName) +
                                    " requires starts and ends to have the "
                                    "same length.");
    }
    if (!colors.empty() && colors.size() != 1 &&
        colors.size() != starts.size()) {
        throw std::invalid_argument(std::string(functionName) +
                                    " colors must be empty, length 1, or "
                                    "match the number of elements.");
    }
}

void validateRawLineInputs(const char* functionName, const float* starts,
                           const float* ends, const float* colors, size_t count,
                           size_t colorCount) {
    if (count > 0 && (!starts || !ends)) {
        throw std::invalid_argument(std::string(functionName) +
                                    " requires non-null starts and ends when "
                                    "count is non-zero.");
    }
    if (colorCount > 0 && !colors) {
        throw std::invalid_argument(std::string(functionName) +
                                    " requires non-null colors when "
                                    "colorCount is non-zero.");
    }
    if (colorCount != 0 && colorCount != 1 && colorCount != count) {
        throw std::invalid_argument(std::string(functionName) +
                                    " colorCount must be 0, 1, or match "
                                    "count.");
    }
}

glm::quat rotationFromYTo(const glm::vec3& dir) {
    Eigen::Quaternionf q = Eigen::Quaternionf::FromTwoVectors(
        Eigen::Vector3f::UnitY(), Eigen::Vector3f(dir.x, dir.y, dir.z));
    return glm::normalize(glm::quat(q.w(), q.x(), q.y(), q.z()));
}

using TransformFn = bool (*)(const glm::vec3&, const glm::vec3&, glm::mat4&);

template <typename StartAt, typename EndAt, typename ColorAt>
std::pair<std::vector<glm::mat4>, std::vector<glm::vec4>>
buildTransforms(size_t count, StartAt startAt, EndAt endAt, ColorAt colorAt,
                TransformFn makeFn) {
    std::vector<glm::mat4> transforms;
    std::vector<glm::vec4> instanceColors;
    transforms.reserve(count);
    instanceColors.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        glm::mat4 t(1.0f);
        if (!makeFn(startAt(i), endAt(i), t))
            continue;
        transforms.push_back(t);
        instanceColors.push_back(colorAt(i));
    }
    return {std::move(transforms), std::move(instanceColors)};
}

std::pair<std::vector<glm::mat4>, std::vector<glm::vec4>>
buildTransforms(const std::vector<glm::vec3>& starts,
                const std::vector<glm::vec3>& ends,
                const std::vector<glm::vec4>& colors, TransformFn makeFn,
                float worldScale = 1.0f) {
    auto instances = buildTransforms(
        starts.size(), [&](size_t i) { return starts[i]; },
        [&](size_t i) { return ends[i]; },
        [&](size_t i) { return pickColor(colors, i); }, makeFn);
    if (worldScale != 1.0f) {
        const auto scale = glm::scale(glm::mat4(1.f), glm::vec3(worldScale));
        for (auto& transform : instances.first)
            transform = scale * transform;
    }
    return instances;
}

std::pair<std::vector<glm::mat4>, std::vector<glm::vec4>>
buildTransforms(const float* starts, const float* ends, const float* colors,
                size_t count, size_t colorCount, TransformFn makeFn) {
    return buildTransforms(
        count, [&](size_t i) { return vec3At(starts, i); },
        [&](size_t i) { return vec3At(ends, i); },
        [&](size_t i) { return pickColor(colors, colorCount, i); }, makeFn);
}

} // namespace

bool DebugDraw::makeArrowTransform(const glm::vec3& start, const glm::vec3& end,
                                   glm::mat4& transform) {
    glm::vec3 diff = end - start;
    float len = glm::length(diff);
    if (len < 1e-6f)
        return false;

    glm::vec3 dir = diff / len;
    transform = glm::translate(glm::mat4(1.0f), start) *
                glm::mat4_cast(rotationFromYTo(dir)) *
                glm::scale(glm::mat4(1.0f), glm::vec3(1.0f, len, 1.0f));
    return true;
}

bool DebugDraw::makeLineTransform(const glm::vec3& start, const glm::vec3& end,
                                  glm::mat4& transform) {
    glm::vec3 diff = end - start;
    float len = glm::length(diff);
    if (len < 1e-6f)
        return false;

    glm::vec3 dir = diff / len;
    glm::vec3 center = (start + end) * 0.5f;

    transform = glm::translate(glm::mat4(1.0f), center) *
                glm::mat4_cast(rotationFromYTo(dir)) *
                glm::scale(glm::mat4(1.0f), glm::vec3(1.0f, len, 1.0f));
    return true;
}

std::vector<Prim*> DebugDraw::logLines(SceneBackend* scene,
                                       const std::string& basePath,
                                       const std::vector<glm::vec3>& starts,
                                       const std::vector<glm::vec3>& ends,
                                       const std::vector<glm::vec4>& colors,
                                       float radius, int segments) {
    std::vector<Prim*> result;
    if (!scene)
        return result;

    validateLineInputs("DebugDraw::logLines", starts, ends, colors);

    const size_t lineCount = starts.size();
    result.reserve(lineCount);

    const float safeRadius = std::max(radius, 1e-5f);
    auto meshData = std::make_shared<MeshData>(
        Prim::createCapsuleData(safeRadius, 1.0f, UpAxis::Y, segments));

    for (size_t i = 0; i < lineCount; ++i) {
        glm::vec3 diff = ends[i] - starts[i];
        float len = glm::length(diff);
        if (len < 1e-6f)
            continue;

        glm::vec3 dir = diff / len;
        glm::vec3 center = (starts[i] + ends[i]) * 0.5f;

        auto* prim = scene->definePrim(basePath + "/" + std::to_string(i),
                                       PrimType::Mesh);
        prim->setMeshData(meshData);
        prim->setLocalTranslation(center);
        prim->setLocalRotation(rotationFromYTo(dir));
        prim->setLocalScale(glm::vec3(1.0f, len, 1.0f));
        prim->setDisplayColorAlpha(pickColor(colors, i));
        result.push_back(prim);
    }

    return result;
}

std::vector<Prim*> DebugDraw::logArrows(SceneBackend* scene,
                                        const std::string& basePath,
                                        const std::vector<glm::vec3>& starts,
                                        const std::vector<glm::vec3>& ends,
                                        const std::vector<glm::vec4>& colors,
                                        float radius, int segments) {
    std::vector<Prim*> result;
    if (!scene)
        return result;

    validateLineInputs("DebugDraw::logArrows", starts, ends, colors);

    const size_t arrowCount = starts.size();
    result.reserve(arrowCount);

    const float safeRadius = std::max(radius, 1e-5f);
    auto meshData = std::make_shared<MeshData>(Prim::createArrowData(
        safeRadius, 0.78f, UpAxis::Y, safeRadius * 2.4f, 0.22f, segments));

    for (size_t i = 0; i < arrowCount; ++i) {
        glm::vec3 diff = ends[i] - starts[i];
        float len = glm::length(diff);
        if (len < 1e-6f)
            continue;

        auto* prim = scene->definePrim(basePath + "/" + std::to_string(i),
                                       PrimType::Mesh);
        prim->setMeshData(meshData);
        prim->setLocalTranslation(starts[i]);
        prim->setLocalRotation(rotationFromYTo(diff / len));
        prim->setLocalScale(glm::vec3(1.0f, len, 1.0f));
        prim->setDisplayColorAlpha(pickColor(colors, i));
        result.push_back(prim);
    }

    return result;
}

std::vector<Prim*>
DebugDraw::logCoordinateAxes(SceneBackend* scene, const std::string& basePath,
                             glm::vec3 origin, glm::quat orientation,
                             float length, float radius, int segments) {
    const float safeLength = std::max(length, 1e-4f);
    const glm::mat3 basis = glm::mat3_cast(glm::normalize(orientation));

    std::vector<glm::vec3> starts = {origin, origin, origin};
    std::vector<glm::vec3> ends = {
        origin + basis * glm::vec3(safeLength, 0.0f, 0.0f),
        origin + basis * glm::vec3(0.0f, safeLength, 0.0f),
        origin + basis * glm::vec3(0.0f, 0.0f, safeLength),
    };
    std::vector<glm::vec4> colors = {
        glm::vec4(1.0f, 0.0f, 0.0f, 1.0f),
        glm::vec4(0.0f, 1.0f, 0.0f, 1.0f),
        glm::vec4(0.0f, 0.0f, 1.0f, 1.0f),
    };

    return logLines(scene, basePath, starts, ends, colors, radius, segments);
}

RenderableHandle DebugDraw::logLines(App* app, Material* material,
                                     const std::string& path,
                                     const std::vector<glm::vec3>& starts,
                                     const std::vector<glm::vec3>& ends,
                                     const std::vector<glm::vec4>& colors,
                                     float radius, int segments, float worldScale) {
    auto component = logLineComponent(app, material, path, starts, ends, colors,
                                      radius, segments, worldScale);
    return component ? app->getSceneRenderSystem().handle(*component)
                     : InvalidHandle;
}

std::shared_ptr<RenderComponent> DebugDraw::logLineComponent(
    App* app, Material* material, const std::string& path,
    const std::vector<glm::vec3>& starts, const std::vector<glm::vec3>& ends,
    const std::vector<glm::vec4>& colors, float radius, int segments, float worldScale) {
    if (!app || !material || !app->getScene())
        return nullptr;

    validateLineInputs("DebugDraw::logLines", starts, ends, colors);

    auto [transforms, instanceColors] =
        buildTransforms(starts, ends, colors, makeLineTransform, worldScale);
    if (transforms.empty())
        return nullptr;

    const float safeRadius = std::max(radius, 1e-5f);
    auto* prim = app->getScene()->definePrim(path, PrimType::Mesh);
    prim->setMeshData(std::make_shared<MeshData>(
        Prim::createCapsuleData(safeRadius, 1.0f, UpAxis::Y, segments)));

    auto component = app->getSceneRenderSystem().addRenderable(
        *prim, material, TransformSource::ExternalBuffer);
    if (!component)
        return nullptr;

    app->getSceneRenderSystem().updateInstances(*component, transforms,
                                                &instanceColors);
    component->setCastsShadow(false);
    return component;
}

RenderableHandle DebugDraw::logLines(App* app, Material* material,
                                     const std::string& path,
                                     const float* starts, const float* ends,
                                     const float* colors, size_t count,
                                     size_t colorCount, float radius,
                                     int segments) {
    if (!app || !material || !app->getScene())
        return InvalidHandle;

    validateRawLineInputs("DebugDraw::logLines", starts, ends, colors, count,
                          colorCount);

    auto [transforms, instanceColors] = buildTransforms(
        starts, ends, colors, count, colorCount, makeLineTransform);
    if (transforms.empty())
        return InvalidHandle;

    const float safeRadius = std::max(radius, 1e-5f);
    auto* prim = app->getScene()->definePrim(path, PrimType::Mesh);
    prim->setMeshData(std::make_shared<MeshData>(
        Prim::createCapsuleData(safeRadius, 1.0f, UpAxis::Y, segments)));

    RenderableHandle handle =
        app->addRenderable(material, prim, TransformSource::ExternalBuffer);
    if (handle == InvalidHandle)
        return InvalidHandle;

    app->updateRenderableTransforms(handle, transforms, &instanceColors);
    app->setRenderableCastsShadow(handle, false);
    return handle;
}

void DebugDraw::updateLines(App* app, RenderableHandle handle,
                            const std::vector<glm::vec3>& starts,
                            const std::vector<glm::vec3>& ends,
                            const std::vector<glm::vec4>& colors, float worldScale) {
    if (!app || handle == InvalidHandle)
        return;
    validateLineInputs("DebugDraw::updateLines", starts, ends, colors);
    auto [transforms, instanceColors] =
        buildTransforms(starts, ends, colors, makeLineTransform, worldScale);
    app->updateRenderableTransforms(handle, transforms, &instanceColors);
}

void DebugDraw::updateLines(App* app, RenderComponent& component,
                            const std::vector<glm::vec3>& starts,
                            const std::vector<glm::vec3>& ends,
                            const std::vector<glm::vec4>& colors) {
    if (!app)
        return;
    validateLineInputs("DebugDraw::updateLines", starts, ends, colors);
    auto [transforms, instanceColors] =
        buildTransforms(starts, ends, colors, makeLineTransform);
    app->getSceneRenderSystem().updateInstances(component, transforms,
                                                &instanceColors);
}

void DebugDraw::updateLines(App* app, RenderableHandle handle,
                            const float* starts, const float* ends,
                            const float* colors, size_t count,
                            size_t colorCount) {
    if (!app || handle == InvalidHandle)
        return;
    validateRawLineInputs("DebugDraw::updateLines", starts, ends, colors, count,
                          colorCount);
    auto [transforms, instanceColors] = buildTransforms(
        starts, ends, colors, count, colorCount, makeLineTransform);
    app->updateRenderableTransforms(handle, transforms, &instanceColors);
}

RenderableHandle DebugDraw::logArrows(App* app, Material* material,
                                      const std::string& path,
                                      const std::vector<glm::vec3>& starts,
                                      const std::vector<glm::vec3>& ends,
                                      const std::vector<glm::vec4>& colors,
                                      float radius, int segments) {
    auto component = logArrowComponent(app, material, path, starts, ends, colors,
                                       radius, segments);
    return component ? app->getSceneRenderSystem().handle(*component)
                     : InvalidHandle;
}

std::shared_ptr<RenderComponent> DebugDraw::logArrowComponent(
    App* app, Material* material, const std::string& path,
    const std::vector<glm::vec3>& starts, const std::vector<glm::vec3>& ends,
    const std::vector<glm::vec4>& colors, float radius, int segments) {
    if (!app || !material || !app->getScene())
        return nullptr;

    validateLineInputs("DebugDraw::logArrows", starts, ends, colors);

    auto [transforms, instanceColors] =
        buildTransforms(starts, ends, colors, makeArrowTransform);
    if (transforms.empty())
        return nullptr;

    const float safeRadius = std::max(radius, 1e-5f);
    auto* prim = app->getScene()->definePrim(path, PrimType::Mesh);
    prim->setMeshData(std::make_shared<MeshData>(Prim::createArrowData(
        safeRadius, 0.78f, UpAxis::Y, safeRadius * 2.4f, 0.22f, segments)));

    auto component = app->getSceneRenderSystem().addRenderable(
        *prim, material, TransformSource::ExternalBuffer);
    if (!component)
        return nullptr;

    app->getSceneRenderSystem().updateInstances(*component, transforms,
                                                &instanceColors);
    component->setCastsShadow(false);
    return component;
}

RenderableHandle DebugDraw::logArrows(App* app, Material* material,
                                      const std::string& path,
                                      const float* starts, const float* ends,
                                      const float* colors, size_t count,
                                      size_t colorCount, float radius,
                                      int segments) {
    if (!app || !material || !app->getScene())
        return InvalidHandle;

    validateRawLineInputs("DebugDraw::logArrows", starts, ends, colors, count,
                          colorCount);

    auto [transforms, instanceColors] = buildTransforms(
        starts, ends, colors, count, colorCount, makeArrowTransform);
    if (transforms.empty())
        return InvalidHandle;

    const float safeRadius = std::max(radius, 1e-5f);
    auto* prim = app->getScene()->definePrim(path, PrimType::Mesh);
    prim->setMeshData(std::make_shared<MeshData>(Prim::createArrowData(
        safeRadius, 0.78f, UpAxis::Y, safeRadius * 2.4f, 0.22f, segments)));

    RenderableHandle handle =
        app->addRenderable(material, prim, TransformSource::ExternalBuffer);
    if (handle == InvalidHandle)
        return InvalidHandle;

    app->updateRenderableTransforms(handle, transforms, &instanceColors);
    app->setRenderableCastsShadow(handle, false);
    return handle;
}

void DebugDraw::updateArrows(App* app, RenderableHandle handle,
                             const std::vector<glm::vec3>& starts,
                             const std::vector<glm::vec3>& ends,
                             const std::vector<glm::vec4>& colors) {
    if (!app || handle == InvalidHandle)
        return;
    validateLineInputs("DebugDraw::updateArrows", starts, ends, colors);
    auto [transforms, instanceColors] =
        buildTransforms(starts, ends, colors, makeArrowTransform);
    app->updateRenderableTransforms(handle, transforms, &instanceColors);
}

void DebugDraw::updateArrows(App* app, RenderComponent& component,
                             const std::vector<glm::vec3>& starts,
                             const std::vector<glm::vec3>& ends,
                             const std::vector<glm::vec4>& colors) {
    if (!app)
        return;
    validateLineInputs("DebugDraw::updateArrows", starts, ends, colors);
    auto [transforms, instanceColors] =
        buildTransforms(starts, ends, colors, makeArrowTransform);
    app->getSceneRenderSystem().updateInstances(component, transforms,
                                                &instanceColors);
}

void DebugDraw::updateArrows(App* app, RenderableHandle handle,
                             const float* starts, const float* ends,
                             const float* colors, size_t count,
                             size_t colorCount) {
    if (!app || handle == InvalidHandle)
        return;
    validateRawLineInputs("DebugDraw::updateArrows", starts, ends, colors,
                          count, colorCount);
    auto [transforms, instanceColors] = buildTransforms(
        starts, ends, colors, count, colorCount, makeArrowTransform);
    app->updateRenderableTransforms(handle, transforms, &instanceColors);
}

RenderableHandle DebugDraw::logCoordinateAxes(App* app, Material* material,
                                              const std::string& path,
                                              glm::vec3 origin,
                                              glm::quat orientation,
                                              float length, float radius,
                                              int segments) {
    const float safeLength = std::max(length, 1e-4f);
    const glm::mat3 basis = glm::mat3_cast(glm::normalize(orientation));

    std::vector<glm::vec3> starts = {origin, origin, origin};
    std::vector<glm::vec3> ends = {
        origin + basis * glm::vec3(safeLength, 0.0f, 0.0f),
        origin + basis * glm::vec3(0.0f, safeLength, 0.0f),
        origin + basis * glm::vec3(0.0f, 0.0f, safeLength),
    };
    std::vector<glm::vec4> colors = {
        glm::vec4(1.0f, 0.0f, 0.0f, 1.0f),
        glm::vec4(0.0f, 1.0f, 0.0f, 1.0f),
        glm::vec4(0.0f, 0.0f, 1.0f, 1.0f),
    };

    return logLines(app, material, path, starts, ends, colors, radius, segments);
}

namespace DebugGeometry {
namespace {

glm::vec3 safeNormalized(const glm::vec3& value, const glm::vec3& fallback) {
    if (glm::dot(value, value) < 1.0e-8f)
        return glm::normalize(fallback);
    return glm::normalize(value);
}

void basisFromDirection(const glm::vec3& direction, glm::vec3& right,
                        glm::vec3& up) {
    const glm::vec3 forward =
        safeNormalized(direction, glm::vec3(0.0f, 0.0f, -1.0f));
    const glm::vec3 helper = std::abs(forward.y) < 0.92f
                                 ? glm::vec3(0.0f, 1.0f, 0.0f)
                                 : glm::vec3(1.0f, 0.0f, 0.0f);
    right = safeNormalized(glm::cross(helper, forward),
                           glm::vec3(1.0f, 0.0f, 0.0f));
    up =
        safeNormalized(glm::cross(forward, right), glm::vec3(0.0f, 1.0f, 0.0f));
}

void basisFromForwardUp(const glm::vec3& forwardInput, const glm::vec3& upInput,
                        glm::vec3& forward, glm::vec3& right, glm::vec3& up) {
    forward = safeNormalized(forwardInput, glm::vec3(0.0f, 0.0f, -1.0f));
    const glm::vec3 safeUp =
        safeNormalized(upInput, glm::vec3(0.0f, 1.0f, 0.0f));
    right = safeNormalized(glm::cross(forward, safeUp),
                           glm::vec3(1.0f, 0.0f, 0.0f));
    up =
        safeNormalized(glm::cross(right, forward), glm::vec3(0.0f, 1.0f, 0.0f));
}

void appendFrustumEdges(std::vector<glm::vec3>& starts,
                        std::vector<glm::vec3>& ends,
                        const glm::vec3 corners[8]) {
    constexpr int edges[][2] = {
        {0, 1}, {1, 3}, {3, 2}, {2, 0}, {4, 5}, {5, 7},
        {7, 6}, {6, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7},
    };
    for (const auto& edge : edges)
        appendLine(starts, ends, corners[edge[0]], corners[edge[1]]);
}

void appendCircle(std::vector<glm::vec3>& starts, std::vector<glm::vec3>& ends,
                  const glm::vec3& center, const glm::vec3& axisA,
                  const glm::vec3& axisB, float radius, int segments) {
    const float safeRadius = std::max(0.0f, radius);
    if (safeRadius <= 1.0e-5f || segments < 3)
        return;
    for (int i = 0; i < segments; ++i) {
        const float a0 = glm::two_pi<float>() * static_cast<float>(i) /
                         static_cast<float>(segments);
        const float a1 = glm::two_pi<float>() * static_cast<float>(i + 1) /
                         static_cast<float>(segments);
        const glm::vec3 p0 =
            center + (std::cos(a0) * axisA + std::sin(a0) * axisB) * safeRadius;
        const glm::vec3 p1 =
            center + (std::cos(a1) * axisA + std::sin(a1) * axisB) * safeRadius;
        appendLine(starts, ends, p0, p1);
    }
}

} // namespace

void appendLine(std::vector<glm::vec3>& starts, std::vector<glm::vec3>& ends,
                const glm::vec3& start, const glm::vec3& end) {
    starts.push_back(start);
    ends.push_back(end);
}

void appendDirectionArrowWire(std::vector<glm::vec3>& starts,
                              std::vector<glm::vec3>& ends,
                              const glm::vec3& origin,
                              const glm::vec3& direction, float length) {
    const float safeLength = std::max(0.0f, length);
    if (safeLength <= 1.0e-5f)
        return;

    const glm::vec3 forward =
        safeNormalized(direction, glm::vec3(0.0f, 0.0f, -1.0f));
    const glm::vec3 tip = origin + forward * safeLength;
    appendLine(starts, ends, origin, tip);

    glm::vec3 right, up;
    basisFromDirection(forward, right, up);
    const float headLength = safeLength * 0.18f;
    const float headRadius = safeLength * 0.08f;
    appendLine(starts, ends, tip,
               tip - forward * headLength + right * headRadius);
    appendLine(starts, ends, tip,
               tip - forward * headLength - right * headRadius);
    appendLine(starts, ends, tip, tip - forward * headLength + up * headRadius);
    appendLine(starts, ends, tip, tip - forward * headLength - up * headRadius);
}

void appendSphereWire(std::vector<glm::vec3>& starts,
                      std::vector<glm::vec3>& ends, const glm::vec3& center,
                      float radius, int segments) {
    appendCircle(starts, ends, center, glm::vec3(1.0f, 0.0f, 0.0f),
                 glm::vec3(0.0f, 1.0f, 0.0f), radius, segments);
    appendCircle(starts, ends, center, glm::vec3(1.0f, 0.0f, 0.0f),
                 glm::vec3(0.0f, 0.0f, 1.0f), radius, segments);
    appendCircle(starts, ends, center, glm::vec3(0.0f, 1.0f, 0.0f),
                 glm::vec3(0.0f, 0.0f, 1.0f), radius, segments);
}

void appendConeWire(std::vector<glm::vec3>& starts,
                    std::vector<glm::vec3>& ends, const glm::vec3& apex,
                    const glm::vec3& direction, float range,
                    float outerConeAngle, int segments) {
    const float safeRange = std::max(0.0f, range);
    if (safeRange <= 1.0e-5f)
        return;

    const glm::vec3 forward =
        safeNormalized(direction, glm::vec3(0.0f, 0.0f, -1.0f));
    glm::vec3 right, up;
    basisFromDirection(forward, right, up);
    // Range is radial distance from the source, not distance along the cone axis.
    const float angle = glm::clamp(outerConeAngle, 0.0f, glm::pi<float>());
    const glm::vec3 center = apex + forward * (std::cos(angle) * safeRange);
    const float coneRadius = std::sin(angle) * safeRange;
    appendCircle(starts, ends, center, right, up, coneRadius, segments);

    for (int i = 0; i < 4; ++i) {
        const float a = glm::half_pi<float>() * static_cast<float>(i);
        const glm::vec3 rim =
            center + (std::cos(a) * right + std::sin(a) * up) * coneRadius;
        appendLine(starts, ends, apex, rim);
        const glm::vec3 radial = std::cos(a) * right + std::sin(a) * up;
        const int arcSegments = std::max(2, segments / 4);
        glm::vec3 previous = apex + forward * safeRange;
        for (int j = 1; j <= arcSegments; ++j) {
            const float theta = angle * static_cast<float>(j) / arcSegments;
            const glm::vec3 point = apex + safeRange *
                (std::cos(theta) * forward + std::sin(theta) * radial);
            appendLine(starts, ends, previous, point);
            previous = point;
        }
    }
    appendLine(starts, ends, apex, apex + forward * safeRange);
}

void appendRectLightWire(std::vector<glm::vec3>& starts,
                         std::vector<glm::vec3>& ends,
                         const glm::mat4& world, float width, float height) {
    const glm::vec3 origin(world[3]);
    const glm::vec3 halfX = glm::vec3(world[0]) * width * 0.5f;
    const glm::vec3 halfY = glm::vec3(world[1]) * height * 0.5f;
    const glm::vec3 corners[] = {
        origin - halfX - halfY, origin + halfX - halfY,
        origin + halfX + halfY, origin - halfX + halfY,
    };
    for (int i = 0; i < 4; ++i)
        appendLine(starts, ends, corners[i], corners[(i + 1) % 4]);

    // Match the emitting normal under shear and mirrored parent transforms.
    const float handedness = glm::determinant(glm::mat3(world)) < 0 ? -1.0f : 1.0f;
    const glm::vec3 normal = glm::cross(halfY, halfX) * handedness;
    if (glm::dot(normal, normal) > 1e-12f)
        appendDirectionArrowWire(starts, ends, origin, normal, 1.0f);
}

void appendDomeLightWire(std::vector<glm::vec3>& starts,
                         std::vector<glm::vec3>& ends,
                         const glm::vec3& origin) {
    appendSphereWire(starts, ends, origin, 0.65f, 32);
    // Incoming rays distinguish the infinite environment from a point range.
    for (const glm::vec3 axis : {glm::vec3(1, 0, 0), glm::vec3(0, 1, 0),
                                 glm::vec3(0, 0, 1)}) {
        for (float sign : {-1.0f, 1.0f}) {
            const glm::vec3 outward = axis * sign;
            appendDirectionArrowWire(starts, ends, origin + outward * 1.2f,
                                      -outward, 0.45f);
        }
    }
}

void appendCameraGlyphWire(std::vector<glm::vec3>& starts,
                           std::vector<glm::vec3>& ends,
                           const glm::vec3& position,
                           const glm::vec3& forwardInput,
                           const glm::vec3& upInput, float size) {
    const float safeSize = std::max(0.001f, size);

    glm::vec3 forward, right, up;
    basisFromForwardUp(forwardInput, upInput, forward, right, up);

    const float halfWidth = safeSize * 0.36f;
    const float halfHeight = safeSize * 0.24f;
    const glm::vec3 center = position - forward * safeSize * 0.12f;
    const glm::vec3 corners[4] = {
        center - right * halfWidth - up * halfHeight,
        center - right * halfWidth + up * halfHeight,
        center + right * halfWidth + up * halfHeight,
        center + right * halfWidth - up * halfHeight,
    };

    appendLine(starts, ends, corners[0], corners[1]);
    appendLine(starts, ends, corners[1], corners[2]);
    appendLine(starts, ends, corners[2], corners[3]);
    appendLine(starts, ends, corners[3], corners[0]);
    appendLine(starts, ends, position, position + forward * safeSize * 0.72f);
    appendLine(starts, ends, corners[1], corners[1] + up * safeSize * 0.28f);
    appendLine(starts, ends, corners[2], corners[2] + up * safeSize * 0.28f);
    appendLine(starts, ends, corners[1] + up * safeSize * 0.28f,
               corners[2] + up * safeSize * 0.28f);
}

void appendPerspectiveFrustumWire(std::vector<glm::vec3>& starts,
                                  std::vector<glm::vec3>& ends,
                                  const glm::vec3& position,
                                  const glm::vec3& forwardInput,
                                  const glm::vec3& upInput,
                                  float verticalFovRadians, float aspect,
                                  float nearPlane, float farPlane) {
    const float safeNear = std::max(0.001f, nearPlane);
    const float safeFar = std::max(safeNear + 0.001f, farPlane);
    const float safeAspect = std::max(0.001f, aspect);
    const float halfFov = glm::clamp(verticalFovRadians, glm::radians(1.0f),
                                     glm::radians(179.0f)) *
                          0.5f;

    glm::vec3 forward, right, up;
    basisFromForwardUp(forwardInput, upInput, forward, right, up);

    const float nearHalfHeight = std::tan(halfFov) * safeNear;
    const float nearHalfWidth = nearHalfHeight * safeAspect;
    const float farHalfHeight = std::tan(halfFov) * safeFar;
    const float farHalfWidth = farHalfHeight * safeAspect;
    const glm::vec3 nearCenter = position + forward * safeNear;
    const glm::vec3 farCenter = position + forward * safeFar;

    const glm::vec3 corners[8] = {
        nearCenter - right * nearHalfWidth - up * nearHalfHeight,
        nearCenter - right * nearHalfWidth + up * nearHalfHeight,
        nearCenter + right * nearHalfWidth - up * nearHalfHeight,
        nearCenter + right * nearHalfWidth + up * nearHalfHeight,
        farCenter - right * farHalfWidth - up * farHalfHeight,
        farCenter - right * farHalfWidth + up * farHalfHeight,
        farCenter + right * farHalfWidth - up * farHalfHeight,
        farCenter + right * farHalfWidth + up * farHalfHeight,
    };
    appendFrustumEdges(starts, ends, corners);
}

void appendOrthographicFrustumWire(std::vector<glm::vec3>& starts,
                                   std::vector<glm::vec3>& ends,
                                   const glm::vec3& position,
                                   const glm::vec3& forwardInput,
                                   const glm::vec3& upInput, float verticalSize,
                                   float aspect, float nearPlane,
                                   float farPlane) {
    const float safeNear = std::max(0.001f, nearPlane);
    const float safeFar = std::max(safeNear + 0.001f, farPlane);
    const float halfHeight = std::max(0.001f, verticalSize) * 0.5f;
    const float halfWidth = halfHeight * std::max(0.001f, aspect);

    glm::vec3 forward, right, up;
    basisFromForwardUp(forwardInput, upInput, forward, right, up);

    const glm::vec3 nearCenter = position + forward * safeNear;
    const glm::vec3 farCenter = position + forward * safeFar;
    const glm::vec3 corners[8] = {
        nearCenter - right * halfWidth - up * halfHeight,
        nearCenter - right * halfWidth + up * halfHeight,
        nearCenter + right * halfWidth - up * halfHeight,
        nearCenter + right * halfWidth + up * halfHeight,
        farCenter - right * halfWidth - up * halfHeight,
        farCenter - right * halfWidth + up * halfHeight,
        farCenter + right * halfWidth - up * halfHeight,
        farCenter + right * halfWidth + up * halfHeight,
    };
    appendFrustumEdges(starts, ends, corners);
}

} // namespace DebugGeometry

} // namespace Scene
} // namespace KE
