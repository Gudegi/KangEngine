#pragma once

#include "scene_editor.hpp"

#include "engine/graphics/renderer/renderer.hpp"
#include "engine/scene/render/render_scene_data.hpp"
#include "engine/scene/scene_resource_manager.hpp"
#include <map>
#include <optional>

namespace KE::Web {

// File and network packets share resource ownership and the renderer input.
class SceneInput {
  public:
    void apply(Renderer& renderer, RenderBackend& backend, const uint8_t* data,
               size_t size);
    uint64_t sequence() const { return _sequence; }
    size_t objectCount() const { return _objects.size(); }
    size_t batchCount() const { return _batches.size(); }
    void clear(RenderBackend* backend);
    void loadDemo(Renderer& renderer, RenderBackend& backend);
    SceneEditor* editor() const { return _editor.get(); }
    uint64_t revision() const { return _revision; }
    void loadEditor(Renderer& renderer, RenderBackend& backend,
                    std::unique_ptr<SceneEditor> editor,
                    const Scene::RenderSceneFrame& frame);
    void loadLocal(Renderer& renderer, RenderBackend& backend,
                   const Scene::RenderSceneFrame& scene);
    void loadNativeBatches(Renderer& renderer, RenderBackend& backend,
                           Scene::RenderSceneFrame scene);
    void updateNativeBatches(RenderBackend& backend,
                             const Scene::RenderSceneFrame& scene);
    void loadCharacter(Renderer& renderer, RenderBackend& backend,
                       Scene::RenderSceneFrame frame,
                       std::map<std::string, Scene::SkinnedMeshData> skins);
    void updatePose(RenderBackend& backend,
                    const std::vector<glm::mat4>& globals);
    void updateSimulation(Scene::RenderSceneFrame frame);
    struct Selection {
        std::string path;
        uint64_t batch = 0, owner = 0;
        int instance = 0;
    };
    struct PickContext {
        uint64_t epoch = 0;
        uint64_t structureVersion = 0;
        std::map<RenderableHandle, uint64_t> batches;
    };
    PickContext capturePick() const;
    bool isCurrentPick(const PickContext& context) const;
    const std::string& selectedPath() const { return _selection.path; }
    const Selection& selected() const { return _selection; }
    Selection resolvePick(const RenderPickHit& hit,
                          const PickContext& context) const;
    RayPickResult selection(RenderBackend& backend) const;
    void select(Selection value);
    struct LocalRow {
        const std::string& path;
        glm::mat4 world;
        uint64_t batch, owner;
        bool visible, skinned;
    };
    // Paths are borrowed for the duration of the callback.
    template <typename Visit>
    void visitLocalRows(size_t limit, Visit visit) const {
        size_t count = 0;
        for (const auto& [id, source] : _objects) {
            if (count++ == limit)
                return;
            visit(LocalRow{source.path, localWorld(source), 0, id,
                           localVisibility(source), false});
        }
        for (const auto& [id, batch] : _batches) {
            if (count++ == limit)
                return;
            const auto world = batch->skin && !batch->transforms.empty()
                                   ? batch->transforms.front()
                                   : glm::mat4(1);
            visit(LocalRow{batch->object.path, world, id,
                           batch->owners.empty() ? 0 : batch->owners.front(),
                           localVisibility(batch->object), bool(batch->skin)});
        }
    }
    struct MeshInfo {
        Scene::RenderMaterialData material;
        size_t vertices, triangles, bones;
        bool doubleSided, castsShadow;
    };
    std::optional<MeshInfo> selectedMesh() const;
    void editVisibility(const std::string& path, bool visible);
    void editRenderState(const std::string& path, bool doubleSided,
                         bool castsShadow);
    void editTransform(const std::string& path, const glm::mat4& world);
    void editMaterial(const std::string& path,
                      const Scene::RenderMaterialData& material);
    Scene::RenderLightData localLights() const;
    void editLight(size_t index, glm::vec3 color, float intensity);
    void resetEdits();
    void refreshLocal(Renderer& renderer);

  private:
    std::unique_ptr<SceneEditor> _editor;
    uint64_t _sequence = 0;
    // Animation invalidates panel caches without replacing the scene's pick
    // IDs.
    uint64_t _revision = 0;
    uint64_t _sceneEpoch = 0;
    Selection _selection;
    bool _localDirty = false;
    std::map<std::string, bool> _visibilityEdits;
    struct RenderEdit {
        bool doubleSided, castsShadow;
    };
    std::map<std::string, RenderEdit> _renderEdits;
    std::map<std::string, glm::mat4> _transformEdits;
    std::map<uint64_t, Scene::RenderMaterialData> _materialEdits;
    std::map<size_t, std::pair<glm::vec3, float>> _lightEdits;
    uint64_t materialIdentity(Scene::ResourceHandle handle) const;
    bool localVisibility(const Scene::RenderObjectSource& source) const;
    const glm::mat4& localWorld(const Scene::RenderObjectSource& source) const;
    RenderEdit localRenderState(const Scene::RenderObjectSource& source) const;
    const Scene::RenderMaterialData&
    localMaterial(const Scene::RenderObjectSource& source) const;
    std::map<uint64_t, std::shared_ptr<const Scene::MeshData>> _meshes;
    std::map<uint64_t, std::shared_ptr<const Scene::TextureSourceResource>>
        _textures;
    // Wire identities remain uint64; the renderer uses scene-local uint32
    // handles.
    std::map<uint64_t, Scene::ResourceHandle> _handles;
    Scene::ResourceHandle _nextHandle = 1;
    std::map<Scene::RenderInstanceId, Scene::RenderObjectSource> _objects;
    Scene::RenderLightData _lighting;
    struct Skin {
        uint64_t meshId = 0;
        uint32_t boneCount = 0;
        Scene::SkinnedMeshData source;
    };
    struct Batch {
        Scene::RenderObjectSource object;
        uint64_t skinId = 0;
        std::shared_ptr<const Skin> skin;
        std::vector<glm::mat4> transforms, joints;
        std::vector<glm::vec4> colors;
        std::vector<uint64_t> owners;
    };
    struct LiveBatch {
        RenderableHandle handle = InvalidHandle;
        Scene::RenderMaterialSource material;
        Scene::RenderInstanceData instances;
        std::shared_ptr<const Batch> applied;

        void updateInstances(const Batch& batch, bool visible);
    };
    std::map<uint64_t, std::shared_ptr<const Skin>> _skins;
    std::map<uint64_t, std::shared_ptr<const Batch>> _batches;
    // Native batches borrow material and instance structs at stable addresses.
    std::map<uint64_t, std::unique_ptr<LiveBatch>> _liveBatches;
    void syncBatch(RenderBackend& backend, uint64_t id,
                   const std::shared_ptr<const Batch>& batch);
    std::vector<glm::mat4> _palette;
};

} // namespace KE::Web
