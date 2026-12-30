// Checks Native frames, previews, resizing, and teardown without App or UI.
#include "engine/core/window/window.hpp"
#include "engine/graphics/backend/opengl/opengl_device.hpp"
#include "engine/graphics/renderer/renderer.hpp"
#include "engine/graphics/renderer/render_backend/native/native_render_system.hpp"
#include "engine/graphics/renderer/rasterizer.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/selection_component.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/component/scene_render_system.hpp"
#include "engine/scene/native/native_scene.hpp"
#include "engine/scene/scene_resource_manager.hpp"
#include "engine/scene/render/render_scene_data.hpp"
#include "utils/asset_path.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace KE;

namespace {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void checkLegacyBinding(Backend::GraphicsDevice& device) {
    Scene::NativeScene scene;
    auto* prim = scene.definePrim("/cube", Scene::PrimType::Mesh);
    prim->setMeshData(
        std::make_shared<Scene::MeshData>(Scene::Prim::createCubeData(1)));
    prim->setDisplayColorAlpha({0, 1, 0, 1});
    ColorMaterial material(ColorStyle::Unlit);
    Rasterizer rasterizer(&device);
    Renderer renderer;
    renderer.bind(&device, &rasterizer, nullptr, nullptr);
    renderer.setViewportSize(96, 64);
    const auto staticHandle = renderer.addRenderable(&material, prim);
    Scene::SceneRenderSystem registry;
    registry.bind(&renderer);
    auto* policyPrim = scene.definePrim("/policy", Scene::PrimType::Mesh);
    policyPrim->setMeshData(prim->resolveMeshData());
    policyPrim->setVisible(false);
    policyPrim->addRenderComponent()->setDoubleSided(true);
    auto policyComponent = registry.addRenderable(*policyPrim, &material);
    require(registry.handle(*policyComponent) != staticHandle,
            "legacy registration ignored authored render policies");
    registry.setDoubleSided(*policyComponent, false);
    require(registry.handle(*policyComponent) == staticHandle,
            "legacy policy restore did not reuse the original batch");
    registry.setAlphaMode(*policyComponent, AlphaMode::Mask, 0.3f);
    require(registry.handle(*policyComponent) != staticHandle,
            "legacy alpha policy changed the shared batch");
    Scene::SkinnedMeshData skin;
    skin.mesh = *prim->resolveMeshData();
    skin.boneIndices.assign(skin.mesh.vertices.size(), glm::ivec4(0));
    skin.boneWeights.assign(skin.mesh.vertices.size(), glm::vec4(1, 0, 0, 0));
    RenderableHandle previous = staticHandle;
    for (const char* path : {"/skin", "/clone"}) {
        auto* skinned = scene.definePrim(path, Scene::PrimType::Mesh);
        skinned->setMeshData(prim->resolveMeshData());
        skinned->setVisible(false);
        const auto handle = renderer.addSkinnedRenderable(&material, skinned, skin);
        require(handle != InvalidHandle && handle != staticHandle && handle != previous,
                "legacy skin registration shared static or skinned state");
        previous = handle;
    }
    Scene::DirectionalLight light;
    light.intensity = 4;
    scene.definePrim("/light", Scene::PrimType::Light)->setDirectionalLight(light);
    renderer.syncSceneLights(&scene);
    require(rasterizer.getLight().intensity == 4,
            "legacy binding lost scene lighting");
    Camera camera;
    camera.init({0, 0, 4}, {0, 0, 0}, UpAxis::Y);
    camera.updateProjMatrix(96, 64);
    auto target = device.createFramebuffer({96, 64, false, false, 0});
    int hooks = 0;
    renderer.addRenderHook(RenderHookPhase::AfterOpaque,
                           [&](const RenderHookContext&) { ++hooks; });
    renderer.renderSceneToFramebuffer(camera, target.get(), 96, 64);
    const auto pixels = target->readColorPixels(true);
    const size_t center = (32 * 96 + 48) * 3;
    require(pixels[center + 1] > pixels[center] + 100 && hooks == 1,
            "legacy binding lost offscreen output or render hooks");
    registry.unregister(*policyComponent);
    renderer.release();
    require(rasterizer.raycast({{0, 0, 4}, {0, 0, -1}}).hit,
            "facade release destroyed a borrowed Rasterizer");
}

void checkSkinnedBatchRemoval(Backend::GraphicsDevice& device) {
    for (bool direct : {false, true}) {
        Renderer renderer;
        renderer.initialize(device, 32, 32);
        Scene::NativeScene scene;
        ColorMaterial material(ColorStyle::Unlit);
        auto mesh = std::make_shared<Scene::MeshData>(Scene::Prim::createCubeData(1));
        Scene::SkinnedMeshData skin;
        skin.mesh = *mesh;
        skin.boneIndices.assign(mesh->vertices.size(), glm::ivec4(0));
        skin.boneWeights.assign(mesh->vertices.size(), glm::vec4(1, 0, 0, 0));
        auto* anchor = scene.definePrim("/anchor", Scene::PrimType::Mesh);
        auto* repeated = scene.definePrim("/repeated", Scene::PrimType::Mesh);
        anchor->setMeshData(mesh);
        repeated->setMeshData(mesh);
        auto add = [&](Scene::Prim* prim) {
            return direct ? renderer.rasterizer()->addSkinnedRenderable(
                                &material, prim, skin, TransformSource::SceneGraph)
                          : renderer.addSkinnedRenderable(
                                &material, prim, skin, TransformSource::SceneGraph);
        };
        const auto anchorHandle = add(anchor);
        RenderableHandle reused = InvalidHandle;
        for (int i = 0; i < 300; ++i) {
            const auto handle = add(repeated);
            require(handle != anchorHandle, "skinned registration reused a live handle");
            if (i == 0)
                reused = handle;
            require(handle == reused, "deleted handle slots accumulated");
            renderer.syncFrame(&scene, glm::mat4(1), glm::mat4(1));
            if (direct) {
                if (i % 2)
                    renderer.rasterizer()->removePrim(repeated);
                else
                    renderer.rasterizer()->removePrim(handle, repeated);
            } else if (i % 2) {
                renderer.removePrim(repeated);
            } else {
                renderer.removePrim(handle, repeated);
            }
            glm::mat4 transform;
            require(!renderer.rasterizer()->getRenderableInstanceTransform(handle, 0, transform),
                    "deleted skin batch retained its instancer");
            require(renderer.rasterizer()->getRenderableInstanceTransform(anchorHandle, 0, transform),
                    "deleting a skin batch removed a live peer");
        }
        renderer.release();
    }
}

void checkMaterialSources(Backend::GraphicsDevice& device) {
    for (auto model : {MaterialShadingModel::Color, MaterialShadingModel::Phong,
                       MaterialShadingModel::PBR}) {
        Scene::RenderMaterialSource material;
        material.values.shadingModel = model;
        material.values.unlit = true;
        material.values.baseColor = {0, 1, 0, 1};
        Scene::RenderMeshData mesh{
            std::make_shared<Scene::MeshData>(Scene::Prim::createCubeData(1)),
            1};
        Scene::RenderInstanceData instances;
        instances.transforms = {glm::mat4(1)};
        instances.colors = {model == MaterialShadingModel::Color
                                ? glm::vec4(0, 1, 0, 1)
                                : glm::vec4(1)};
        instances.ids = {1};
        instances.pickable = {0};
        Renderer renderer;
        auto backend = std::make_unique<NativeRenderSystem>(device, renderer);
        auto* native = backend.get();
        renderer.initialize(std::move(backend), 128, 96);
        renderer.rasterizer()->setShadowDistance(0);
        const auto handle =
            native->registerSceneBatch(mesh, material, instances);
        require(handle != InvalidHandle,
                "source-only material failed registration");
        Camera camera;
        camera.init({0, 0, 4}, {0, 0, 0}, UpAxis::Y);
        camera.updateProjMatrix(128, 96);
        auto draw = [&] {
            renderer.syncFrame(nullptr, camera.getViewMatrix(),
                               camera.getProjMatrix());
            renderer.prepareFrame(camera, UpAxis::Y);
            renderer.beginFrame();
            renderer.renderScene(camera.getViewMatrix(), camera.getProjMatrix(),
                                 false);
            renderer.endFrame({}, false);
            return renderer.readImage();
        };
        const auto green = draw();
        if (model == MaterialShadingModel::PBR) {
            // An intervening preview must not resize the export or lose its pixels.
            RenderImage image;
            auto capture = [&] {
                return renderer.renderCameraPreview(camera, UpAxis::Y, 256, 192,
                                                    false, true, &image)->resourceId();
            };
            const auto id = capture();
            draw();
            renderer.renderCameraPreview(camera.getViewMatrix(),
                                         camera.getProjMatrix(), 64, 48);
            const auto preview = renderer.readCameraPreview();
            require(capture() == id && image.channels == 4 && image.hasPackedPixels(),
                    "consecutive exports did not reuse the RGBA target");
            require(renderer.readCameraPreview().pixels == preview.pixels,
                    "camera export overwrote the preview");
        }
        const size_t center = (48 * 128 + 64) * 3;
        require(green.pixels[center + 1] > green.pixels[center + 2] + 100,
                "CPU material values did not reach Native output");
        material.values.baseColor = {0, 0, 1, 1};
        if (model == MaterialShadingModel::Color)
            instances.colors.front() = material.values.baseColor;
        const auto blue = draw();
        require(blue.pixels[center + 2] > blue.pixels[center + 1] + 100,
                "borrowed material updates were not applied");
        if (model != MaterialShadingModel::Color) {
            material.values.baseColor = {1, 0, 0, 1};
            renderer.renderCameraPreview(camera.getViewMatrix(),
                                         camera.getProjMatrix(), 128, 96);
            const auto preview = renderer.readCameraPreview();
            require(preview.pixels[center] > preview.pixels[center + 2] + 100,
                    "camera preview ignored source material updates");
        }
        {
            material.values.baseColor = glm::vec4(1);
            instances.colors.front() = glm::vec4(1);
            const auto plain = draw();
            auto texture = std::make_shared<Scene::TextureSourceResource>();
            texture->path = getAssetPath("textures/awesomeface.png");
            texture->srgb = true;
            const std::string slot = model == MaterialShadingModel::Phong
                                         ? "diffuse_map"
                                         : "base_color_texture";
            material.textures[slot] = {2, texture};
            const auto textured = draw();
            require(textured.pixels != plain.pixels,
                    "source file texture was not realized");
            device.profileContext()->beginFrame(1, 1,
                                                Backend::BackendType::OpenGL);
            draw();
            require(device.profileContext()
                            ->endFrame()
                            ->counters.textureUploadBytes == 0,
                    "unchanged source texture was reuploaded");
            material.textures.clear();
            require(draw().pixels == plain.pixels,
                    "removed source texture remained bound");
        }
        renderer.release();
    }
}

void checkDynamicBatches(Backend::GraphicsDevice& device) {
    for (bool skinned : {false, true}) {
        for (auto source :
             {TransformSource::SceneGraph, TransformSource::ExternalBuffer}) {
            Scene::NativeScene scene;
            ColorMaterial material(ColorStyle::Unlit);
            auto mesh = std::make_shared<Scene::MeshData>(
                Scene::Prim::createCubeData(1));
            const auto sourceVertices = mesh->vertices;
            auto* prim = scene.definePrim("/dynamic", Scene::PrimType::Mesh);
            prim->setMeshData(mesh);
            Scene::SkinnedMeshData skin;
            skin.mesh = *mesh;
            skin.boneIndices.assign(mesh->vertices.size(), glm::ivec4(0));
            skin.boneWeights.assign(mesh->vertices.size(),
                                    glm::vec4(1, 0, 0, 0));
            Renderer renderer;
            renderer.initialize(device, 128, 96);
            renderer.rasterizer()->setShadowDistance(0);
            const auto handle =
                skinned ? renderer.addSkinnedRenderable(&material, prim, skin,
                                                        source)
                        : renderer.addRenderable(&material, prim, source);
            std::vector<glm::mat4> transforms(1, glm::mat4(1));
            if (source == TransformSource::ExternalBuffer)
                renderer.updateRenderableTransforms(handle, transforms);
            if (skinned)
                renderer.updateRenderableSkinningMatrices(handle, transforms);
            Camera camera;
            camera.init({0, 0, 4}, {0, 0, 0}, UpAxis::Y);
            camera.updateProjMatrix(128, 96);
            auto pick = [&] {
                renderer.syncFrame(&scene, camera.getViewMatrix(),
                                   camera.getProjMatrix());
                return renderer.rasterizer()->pickScreen(
                    {0, 0}, camera.getViewMatrix(), camera.getProjMatrix(), 128,
                    96);
            };
            auto hit = pick();
            require(
                hit.hit && hit.handle == handle &&
                    hit.transformSource == source &&
                    hit.prim == (source == TransformSource::SceneGraph
                                     ? prim
                                     : nullptr),
                "dynamic batch lost picking identity or transform ownership");
            prim->setVisible(false);
            require(!pick().hit, "hidden owner left its dynamic batch visible");
            prim->setVisible(true);
            prim->setActive(false);
            require(!pick().hit && prim->isVisible(),
                    "active changed visibility or left a drawable batch");
            prim->setActive(true);
            require(pick().hit, "reactivated dynamic batch stayed hidden");
            prim->getSelectionComponent()->setPickable(false);
            require(!pick().hit, "dynamic owner pickability was ignored");
            prim->getSelectionComponent()->setPickable(true);
            if (source == TransformSource::ExternalBuffer) {
                prim->setLocalTranslation({10, 0, 0});
                require(pick().hit, "owner transform overwrote external poses");
            }
            if (skinned) {
                transforms[0][3].x = 10;
                renderer.updateRenderableSkinningMatrices(handle, transforms);
            } else {
                auto positions = sourceVertices;
                for (auto& point : positions)
                    point.x += 10;
                renderer.updateRenderableGeometry(handle, positions, {});
            }
            require(!pick().hit && mesh->vertices == sourceVertices,
                    "deformation failed or changed the source mesh");
            renderer.removePrim(handle, prim);
            scene.removePrim("/dynamic");
            require(!pick().hit, "deleted dynamic owner remained queryable");
            renderer.release();
        }
    }
}

void checkSceneBatchReuse(Backend::GraphicsDevice& device) {
    ColorMaterial material(ColorStyle::Unlit);
    const auto mesh = Scene::Prim::createCubeData(1);
    Scene::RenderInstanceData instances;
    instances.transforms.assign(2, glm::mat4(1));
    instances.transforms[1][3].x = 100;
    instances.colors.assign(2, glm::vec4(1));
    instances.ids = {1, 2};
    instances.pickable = {1, 1};
    instances.version = 1;
    MeshInstancer batch;
    batch.init(&device, mesh, TransformSource::SceneGraph, &material);
    batch.setSceneData(instances);
    auto update = [&] {
        auto profile = device.profileContext();
        profile->beginFrame(1, 1, Backend::BackendType::OpenGL);
        batch.update();
        return profile->endFrame()->counters.bufferUploadBytes;
    };
    require(update() > 0 && update() == 0,
            "unchanged scene batch uploaded instance data again");

    Camera camera;
    camera.init({0, 0, 4}, {0, 0, 0}, UpAxis::Y);
    camera.updateProjMatrix(128, 96);
    const auto frustum = Geometry::Frustum::fromViewProjection(
        camera.getProjMatrix() * camera.getViewMatrix());
    batch.applyFrustumCulling(&frustum);
    require(batch.visibleCount() == 1, "test camera did not cull one instance");
    batch.restoreCulledInstances();
    require(batch.visibleCount() == 2 && update() == 0,
            "next camera lost a culled instance or synchronized it twice");
    batch.applyFrustumCulling(&frustum);
    require(update() > 0 && batch.visibleCount() == 2,
            "cached batch did not restore culled instances before shadows");
    camera.init({200, 0, 4}, {200, 0, 0}, UpAxis::Y);
    const auto emptyFrustum = Geometry::Frustum::fromViewProjection(
        camera.getProjMatrix() * camera.getViewMatrix());
    batch.applyFrustumCulling(&emptyFrustum);
    require(batch.visibleCount() == 0 && update() > 0 &&
                batch.visibleCount() == 2,
            "fully culled scene batch did not recover");

    instances.transforms[1][3].x = 0.5f;
    ++instances.version;
    update();
    auto profile = device.profileContext();
    profile->beginFrame(1, 1, Backend::BackendType::OpenGL);
    batch.applyFrustumCulling(&frustum);
    require(profile->endFrame()->counters.bufferUploadBytes == 0 &&
                batch.visibleCount() == 2,
            "an all-visible camera uploaded unchanged instance data");

    instances.colors[1].a = 0.5f;
    ++instances.version;
    require(update() > 0 && batch.hasTransparent() && update() == 0,
            "color-only update lost transparency or prevented reuse");
    batch.setColors({glm::vec4(1)});
    require(update() > 0 && batch.hasTransparent(),
            "temporary color override did not return to scene-owned colors");

    auto positions = mesh.vertices;
    for (auto& position : positions)
        position.y += 5;
    batch.updateGeometry(positions, {});
    update();
    require(batch.worldBounds().front().min.y > 4,
            "unchanged transforms hid a geometry bounds update");

    instances.transforms.clear();
    instances.colors.clear();
    ++instances.version;
    update();
    require(batch.visibleCount() == 0 && batch.worldBounds().empty(),
            "empty scene batch retained visible instances or bounds");

    // Existing callers that do not publish revisions must remain live.
    instances.version = 0;
    instances.transforms = {glm::mat4(1)};
    instances.colors = {glm::vec4(1)};
    require(update() > 0 && update() > 0,
            "unversioned scene inputs were cached");
}

void checkExternalGeometryBounds(Backend::GraphicsDevice& device) {
    Scene::NativeScene scene;
    auto* owner = scene.definePrim("/external", Scene::PrimType::Mesh);
    ColorMaterial material(ColorStyle::Unlit);
    const auto mesh = Scene::Prim::createCubeData(1);
    MeshInstancer batch;
    batch.init(&device, mesh, TransformSource::ExternalBuffer, &material);
    batch.addPrim(owner);

    auto update = [&] {
        auto profile = device.profileContext();
        profile->beginFrame(1, 1, Backend::BackendType::OpenGL);
        batch.update();
        return profile->endFrame();
    };
    auto boundsUpdates = [](const Backend::FrameProfile& frame) {
        return std::count_if(frame.samples.begin(), frame.samples.end(),
                             [](const auto& sample) {
                                 return sample.path == "upload/world_bounds";
                             });
    };

    // Direct uploads must survive frame sync unless a camera compacted the rows.
    glm::mat4 outside(1);
    outside[3].x = 100;
    const std::vector<glm::vec4> colors(2, glm::vec4(1));
    batch.updateFromTransforms({glm::mat4(1), outside}, &colors);
    const auto synced = update();
    require(synced->counters.bufferUploadBytes == 0 &&
                boundsUpdates(*synced) == 0,
            "frame sync repeated a direct instance update");

    const auto frustum = Geometry::Frustum::fromViewProjection(glm::mat4(1));
    batch.applyFrustumCulling(&frustum);
    require(batch.visibleCount() == 1, "camera did not cull the outside instance");
    const auto restored = update();
    require(restored->counters.bufferUploadBytes > 0 && batch.visibleCount() == 2,
            "direct instances stayed culled before shadows");

    owner->setVisible(false);
    update();
    require(batch.visibleCount() == 0 && batch.worldBounds().empty(),
            "hidden direct instances retained bounds or visibility");
    owner->setVisible(true);
    update();
    require(batch.visibleCount() == 2 && batch.worldBounds().size() == 2,
            "shown direct instances did not recover");

    std::vector<glm::mat4> transforms(1, glm::mat4(1));
    Sim::GpuArrayView view;
    view.data = transforms.data();
    view.version = 1;
    auto source = makeExternalMat4BufferDesc(view, 1);
    batch.setExternalBuffer(source);
    batch.update();
    const auto initialBounds = batch.worldBounds().front();
    auto positions = mesh.vertices;
    for (auto& position : positions)
        position.y += 5;
    batch.updateGeometry(positions, {});
    // Unpublished producer edits must not be copied during a bounds refresh.
    transforms.front()[3].x = 100;
    const auto refreshed = update();
    const auto& bounds = batch.worldBounds().front();
    require(bounds.min.y == initialBounds.min.y + 5 &&
                bounds.max.y == initialBounds.max.y + 5 &&
                bounds.min.x == initialBounds.min.x,
            "geometry-only update used stale bounds or unpublished poses");
    require(refreshed->counters.bufferUploadBytes == 0 &&
                refreshed->counters.bufferAllocations == 0 &&
                boundsUpdates(*refreshed) == 1,
            "geometry bounds refresh uploaded data or repeated bounds work");
    const auto idle = update();
    require(idle->counters.bufferUploadBytes == 0 && boundsUpdates(*idle) == 0,
            "unchanged external geometry repeated bounds work or uploads");

    ++source.view.version;
    batch.setExternalBuffer(source);
    const auto moved = update();
    require(batch.worldBounds().front().min.x == initialBounds.min.x + 100 &&
                moved->counters.bufferUploadBytes > 0 &&
                boundsUpdates(*moved) == 1,
            "new transform version did not update buffers and bounds");
}

void checkSceneData(Backend::GraphicsDevice& device) {
    Renderer renderer;
    renderer.initialize(device, 128, 96);
    renderer.rasterizer()->setShadowDistance(0);
    renderer.settings().background.backgroundColor = {0, 0, 0, 1};
    Camera camera;
    camera.init({0, 0, 4}, {0, 0, 0}, UpAxis::Y);
    camera.updateProjMatrix(128, 96);
    Scene::RenderSceneFrame scene;
    Scene::RenderObjectSource cube;
    cube.id = 1;
    cube.mesh = {
        std::make_shared<Scene::MeshData>(Scene::Prim::createCubeData(1)), 1};
    cube.materialResource = 2;
    cube.material.shadingModel = MaterialShadingModel::PBR;
    cube.material.baseColor = {0.1f, 0.8f, 0.2f, 1};
    scene.objects.push_back(cube);
    Scene::DirectionalLight light;
    light.direction = {0, 0, -1};
    light.intensity = 3;
    light.ambient = glm::vec3(0);
    scene.lighting.authored = true;
    scene.lighting.lights.push_back({"/light", light, glm::mat4(1.0f)});

    auto submit = [&] {
        auto profile = device.profileContext();
        profile->beginFrame(1, 1, Backend::BackendType::OpenGL);
        renderer.syncScene(scene);
        return profile->endFrame()->counters;
    };
    auto draw = [&] {
        const auto view = camera.getViewMatrix();
        const auto projection = camera.getProjMatrix();
        renderer.syncFrame(nullptr, view, projection);
        renderer.prepareFrame(camera, UpAxis::Y);
        renderer.beginFrame();
        renderer.renderScene(view, projection, false);
        renderer.endFrame({}, false);
        return renderer.readImage();
    };

    require(submit().bufferAllocations > 0,
            "new scene did not upload geometry");
    const auto initial = draw();
    const size_t center = (48 * 128 + 64) * 3;
    require(initial.pixels[center + 1] > initial.pixels[center] + 30,
            "source scene was not rendered");
    const auto unchanged = submit();
    require(unchanged.bufferAllocations == 0 &&
                unchanged.bufferUploadBytes == 0 &&
                unchanged.textureUploadBytes == 0,
            "unchanged registration recreated or reuploaded resources");
    require(draw().pixels == initial.pixels, "unchanged scene changed output");

    Scene::RenderSceneFrame idle;
    idle.incremental = true;
    idle.lightingChanged = false;
    renderer.syncScene(idle);
    require(draw().pixels == initial.pixels,
            "empty incremental update removed accepted scene state");
    auto duplicate = scene;
    duplicate.objects.push_back(cube);
    bool duplicateRejected = false;
    try {
        renderer.syncScene(duplicate);
    } catch (const std::invalid_argument&) {
        duplicateRejected = true;
    }
    require(duplicateRejected && draw().pixels == initial.pixels,
            "duplicate instance ID was accepted or changed the scene");

    auto second = cube;
    second.id = 2;
    second.world[3].x = 1.1f;
    scene.objects.push_back(second);
    require(submit().bufferAllocations == 0,
            "shared mesh/material created another GPU batch");
    require(draw().pixels != initial.pixels, "second instance was not drawn");

    const auto shared = draw();
    auto geometry = std::make_shared<Scene::RenderGeometryData>();
    geometry->positions = cube.mesh.mesh->vertices;
    geometry->normals = cube.mesh.mesh->normals;
    for (auto& position : geometry->positions)
        position.y *= 0.2f;
    scene.objects.front().geometry = geometry;
    submit();
    const auto deformed = draw();
    require(deformed.pixels != shared.pixels,
            "scene deformation was not applied");
    const auto retained = submit();
    require(retained.bufferUploadBytes == 0 && retained.bufferAllocations == 0,
            "unchanged deformation was uploaded again");
    require(cube.mesh.mesh->vertices != geometry->positions,
            "scene deformation changed the source mesh");
    scene.objects.front().geometry.reset();
    submit();
    require(draw().pixels == shared.pixels,
            "clearing deformation did not restore source geometry");

    scene.objects.pop_back();
    submit();
    require(draw().pixels == initial.pixels,
            "removed instance remained in its batch");

    scene.objects.front().world[3].x = 0.7f;
    require(submit().bufferAllocations == 0, "pose update rebuilt geometry");
    require(draw().pixels != initial.pixels, "world pose was not applied");
    scene.objects.front().visible = false;
    submit();
    const auto hidden = draw();
    scene.objects.clear();
    submit();
    require(draw().pixels == hidden.pixels, "deleted geometry stayed visible");
    scene.objects.push_back(cube);
    require(submit().bufferAllocations > 0,
            "deleted batch retained GPU buffers");
    require(draw().pixels == initial.pixels,
            "recreated scene lost its resources");

    scene.objects.front().material.unlit = true;
    bool rejected = false;
    try {
        renderer.syncScene(scene);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && draw().pixels == initial.pixels,
            "unsupported data changed the accepted scene");
    renderer.release();
}
} // namespace

int main() {
    Window window;
    window.init(128, 96, true);
    Backend::OpenGLDevice device;
    device.initialize();
    device.setValidationEnabled(true);
    Scene::NativeScene scene;
    Scene::SceneResourceManager resources(&scene);
    ColorMaterial material(ColorStyle::Unlit);
    auto mesh =
        std::make_shared<Scene::MeshData>(Scene::Prim::createCubeData(1));
    auto* prim = scene.definePrim("/cube", Scene::PrimType::Mesh);
    prim->setMeshData(mesh);
    prim->setDisplayColorAlpha({0.1f, 0.8f, 0.2f, 1});
    prim->setLocalTranslation({0, 0.3f, 0});
    prim->getMeshComponent()->setResourceHandle(
        resources.registerMesh("cube", mesh));
    resources.registerMaterial("cube", &material);
    Camera camera;
    camera.init({0, 0, 4}, {0, 0, 0}, UpAxis::Y);
    Renderer renderer;
    renderer.settings().background.backgroundColor = {0, 0, 0, 1};

    for (int iteration = 0; iteration < 2; ++iteration) {
        {
            renderer.initialize(device, 128, 96);
            require(!renderer.presentedTexture(),
                    "output exists before a frame");
            require(renderer.sampleCount() == 4, "scene MSAA changed");
            renderer.rasterizer()->setShadowDistance(0);
            const auto handle = renderer.addRenderable(&material, prim);
            int hookCalls = 0;
            int width = 128;
            int height = 96;
            renderer.addRenderHook(
                RenderHookPhase::AfterTransparent,
                [&](const RenderHookContext& context) {
                    require(context.width == width && context.height == height,
                            "render hook used stale dimensions");
                    ++hookCalls;
                });

            for (const auto size : {glm::ivec2(128, 96), glm::ivec2(80, 64)}) {
                width = size.x;
                height = size.y;
                renderer.resizeFrame(width, height);
                require(!renderer.presentedTexture(),
                        "resize exposed an unfinished frame");
                camera.updateProjMatrix(width, height);
                const auto view = camera.getViewMatrix();
                const auto projection = camera.getProjMatrix();
                renderer.syncFrame(&scene, view, projection);
                const auto request = renderer.requestPick({0, 0});
                const auto response = renderer.pollPick();
                require(response && response->requestId == request &&
                            response->hit.hit &&
                            renderer.resolvePick(response->hit).prim == prim,
                        "Native screen picking bypassed the common result");
                const auto hit =
                    renderer.rasterizer()->raycast({{0, 0.3f, 4}, {0, 0, -1}});
                require(
                    hit.hit && hit.prim == prim &&
                        hit.transformSource == TransformSource::SceneGraph,
                    "common batch lost its raycast Prim or transform owner");
                renderer.prepareFrame(camera, UpAxis::Y);
                renderer.beginFrame();
                renderer.renderScene(view, projection, false);
                renderer.endFrame({}, false);
                auto* output = renderer.presentedTexture();
                const auto image = renderer.readImage(true);
                const auto& pixels = image.pixels;
                require(image.width == width && image.height == height,
                        "readback dimensions do not match its pixels");
                require(pixels.size() ==
                            static_cast<size_t>(width * height * 3),
                        "frame dimensions did not follow resize");
                const size_t center = (height / 2 * width + width / 2) * 3;
                require(pixels[center + 1] > pixels[center] + 30,
                        "scene draw did not reach the resolved output");
                const auto bottomUp = renderer.readImage(false);
                require(bottomUp.pixels != pixels,
                        "fixture must distinguish image row directions");
                const size_t rowSize = static_cast<size_t>(width) * 3;
                for (int row = 0; row < height; ++row)
                    require(std::equal(pixels.begin() + row * rowSize,
                                       pixels.begin() + (row + 1) * rowSize,
                                       bottomUp.pixels.begin() +
                                           (height - 1 - row) * rowSize),
                            "readback row direction changed");
                const auto reduced = renderer.readImageResized(20, 12, true);
                require(reduced.width == 20 && reduced.height == 12 &&
                            reduced.pixels.size() == 20 * 12 * 3,
                        "resized readback lost dimensions or RGB layout");

                width = 40;
                height = 32;
                auto* preview = renderer.renderCameraPreview(view, projection,
                                                             width, height);
                require(preview->getWidth() == width &&
                            preview->getHeight() == height,
                        "preview dimensions are wrong");
                require(renderer.readCameraPreview(true).pixels.size() ==
                            static_cast<size_t>(width * height * 3),
                        "preview readback dimensions are wrong");
                require(renderer.presentedTexture() == output &&
                            renderer.readImage(true).pixels == pixels,
                        "preview overwrote the main frame");
            }
            require(hookCalls == 4,
                    "main and preview hooks changed order/count");
            auto saved = renderer.readImage(true);
            const auto savedPixels = saved.pixels;
            renderer.removePrim(handle, prim);
            renderer.syncFrame(&scene, camera.getViewMatrix(),
                               camera.getProjMatrix());
            require(
                !renderer.rasterizer()->raycast({{0, 0.3f, 4}, {0, 0, -1}}).hit,
                "removed common batch instance remained queryable");
            renderer.release();
            require(saved.pixels == savedPixels && saved.width == 80 &&
                        saved.height == 64,
                    "readback did not survive renderer release");
            require(!renderer.presentedTexture(),
                    "released frame remained visible");
            bool rejected = false;
            try {
                renderer.readImage(true);
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            require(rejected, "readback accepted a released renderer");
        }
        require(!renderer.device() && !renderer.rasterizer() &&
                    !renderer.postProcessor() && !renderer.selectionOutline(),
                "facade retained destroyed Native resources");
    }
    checkSceneData(device);
    checkSceneBatchReuse(device);
    checkExternalGeometryBounds(device);
    checkDynamicBatches(device);
    checkMaterialSources(device);
    checkSkinnedBatchRemoval(device);
    checkLegacyBinding(device);
    std::cout << "PASS: Native scene data, frames without App, resize, hooks, "
                 "preview, "
                 "teardown\n";
}
