// Stage authored scene resources and batches before retiring the live graph.
#include "app.hpp"

#include "engine/graphics/renderer/render_backend/native/native_render_system.hpp"
#include "engine/graphics/renderer/render_backend/native/native_render_extension.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/io/scene_archive.hpp"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>

namespace KE {
namespace {
namespace fs = std::filesystem;

fs::path sceneFile(const std::string& path) {
    const fs::path file(path);
    if (file.extension() != ".kscene")
        throw std::invalid_argument("Expected a .kscene file");
    return fs::absolute(file).lexically_normal();
}

void replaceFile(const fs::path& file, const std::string& text) {
    // Keep the temporary file on the same volume for atomic replacement.
    auto temp = file;
    temp += ".tmp";
    auto* out = std::fopen(temp.string().c_str(), "wbx");
    if (!out)
        throw std::runtime_error("Cannot create " + temp.string());

    const auto written = std::fwrite(text.data(), 1, text.size(), out);
    const auto closed = std::fclose(out);
    std::error_code error;
    if (written == text.size() && !closed) {
        fs::rename(temp, file, error);
        if (!error)
            return;
    }
    fs::remove(temp, error);
    throw std::runtime_error("Could not save " + file.string());
}
} // namespace

void App::saveScene(const std::string& path) {
    requireOwnerThread();
    if (!_initialized || _scene->getBackendType() != Scene::BackendType::Native)
        throw std::runtime_error("Saving requires an initialized Native scene");

    _sceneRenderSystem.validateStaticRegistrations();

    const auto file = sceneFile(path);
    Scene::SceneEditorState state;
    auto& editor = _sceneDocument ? _sceneDocument->editor : state;
    const float scale = _camera.getFarPlane() / 100.f;
    editor.viewport = Scene::SceneViewport{
        _camera.getCameraPos(), _camera.getTargetPos(), scale,
        _camera.getFoV(),       _camera.getNearPlane(), _camera.getFarPlane()};
    const auto text = Scene::SceneArchive::write(
        _sceneResourceManager, _upAxis,
        _sceneDocument ? _sceneDocument->metersPerUnit : 1., file.parent_path(),
        editor);
    replaceFile(file, text);
    _scenePath = file.string();
}

void App::releaseSceneDocumentTextures() {
    // Python may still hold CPU materials from a retired scene.
    if (_sceneDocument)
        for (const auto& material : _sceneDocument->materials)
            static_cast<PBRMaterial&>(*material).baseColorTexture = nullptr;

    // Recheck borrowed textures at the next scene change or App shutdown.
    auto unused = std::remove_if(
        _sceneDocumentTextures.begin(), _sceneDocumentTextures.end(),
        [this](const auto& texture) {
            return _closed || !isTextureBorrowed(texture.get());
        });
    _sceneDocumentTextures.erase(unused, _sceneDocumentTextures.end());
}

void App::loadScene(const std::string& path) {
    requireOwnerThread();
    if (!_initialized || !getRasterizer() ||
        _scene->getBackendType() != Scene::BackendType::Native)
        throw std::runtime_error(
            "Opening requires an initialized Native scene and renderer");
    if (_inFrame)
        throw std::runtime_error("Open scenes between frames");

    const auto file = sceneFile(path);
    std::ifstream input(file, std::ios::binary);
    if (!input)
        throw std::runtime_error("Cannot open " + file.string());

    std::ostringstream data;
    data << input.rdbuf();
    std::shared_ptr<Scene::SceneDocument> next =
        Scene::SceneArchive::read(data.str(), file.parent_path());
    const auto frame =
        Scene::RenderSceneDataCollector{}.collect(next->scene, next->resources);
    NativeRenderSystem::validateLights(frame.lighting);

    // Native batches read live material pointers. Upload each source only once.
    _window.makeContextCurrent();
    std::vector<std::unique_ptr<Backend::Texture>> textures;
    for (const auto& owner : next->materials) {
        auto& material = static_cast<PBRMaterial&>(*owner);
        const auto it = material.textureResources.find("base_color_texture");
        if (it == material.textureResources.end())
            continue;
        const auto handle = it->second;
        if (!next->resources.texture(handle)) {
            auto source = next->resources.textureSource(handle);
            auto texture = _renderer.native().createTexture(*source);
            if (!texture)
                throw std::runtime_error("Cannot upload texture " +
                                         source->path);
            next->resources.bindTexture(handle, texture.get());
            textures.push_back(std::move(texture));
        }

        // Resolve the current GPU binding through the catalog when saving.
        material.baseColorTexture = next->resources.texture(handle);
        material.textureResources.erase(it);
    }
    _sceneDocumentTextures.reserve(_sceneDocumentTextures.size() +
                                   textures.size());

    const auto previous = _sceneRenderSystem.registeredComponents();

    // Keep the manager's address stable for the renderer and Python facade.
    std::swap(_sceneResourceManager, next->resources);
    try {
        registerBuiltinRenderResources();
        for (const auto& object : frame.objects) {
            auto* prim = next->scene.getPrimAtPath(object.path);
            if (!_sceneRenderSystem.addRenderable(*prim, prim->getMaterial()))
                throw std::runtime_error("Cannot register " + object.path);
        }
    } catch (...) {
        for (const auto& object : frame.objects) {
            auto* prim = next->scene.getPrimAtPath(object.path);
            _sceneRenderSystem.unregister(*prim->getRenderComponent());
        }
        _renderer.releaseUnusedSceneBatches();
        std::swap(_sceneResourceManager, next->resources);
        throw;
    }

    clearSelection();
    clearActiveSceneCamera();
    _interaction.endForceDrag();
    _mousePickRequested = _pickIsClick = _pickForceDrag = false;
    for (const auto& component : previous)
        _sceneRenderSystem.unregister(*component);
    _renderer.releaseUnusedSceneBatches();
    releaseSceneDocumentTextures();

    auto oldScene = std::move(_scene);
    auto oldDocument = std::move(_sceneDocument);
    next->resources = Scene::SceneResourceManager{};
    _scene = std::shared_ptr<Scene::SceneBackend>(next, &next->scene);
    _sceneDocument = std::move(next);
    std::move(textures.begin(), textures.end(),
              std::back_inserter(_sceneDocumentTextures));
    _scenePath = file.string();
    _upAxis = _sceneDocument->upAxis;

    const auto view = _sceneDocument->editor.viewport.value_or(
        Scene::SceneViewport{{3.5f, 2.5f, 5.f}, {0, 0, 0}, 1});
    _camera.init(view.position, view.target, _upAxis);
    _camera.setFoV(view.verticalFovDegrees);
    _camera.setNearPlane(view.nearPlane);
    _camera.setFarPlane(view.farPlane);
    _camera.updateProjMatrix(_width, _height);
    _sceneCamera = _camera;
    onSceneReplaced(oldScene, oldDocument.get());
}

} // namespace KE
