#include "scene_import.hpp"

#include "asset/scene_import_plan.hpp"
#include "asset/mesh_loader.hpp"
#include "asset/submit_load.hpp"
#include "bridge/skin_visual_bridge.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/render/material_texture_slots.hpp"
#include "engine/core/app/app.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/transform_component.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <functional>
#include <unordered_set>

namespace KE::Asset {
namespace {
using Transform = std::shared_ptr<Scene::TransformComponent>;

Transform requireParent(App& app, const std::string& path) {
    auto* scene = app.getScene();
    if (!scene || scene->getBackendType() != Scene::BackendType::Native)
        throw std::runtime_error("SceneImport requires a native scene");
    if (path.size() < 2 || path.front() != '/' || path.back() == '/' ||
        path.find("//") != std::string::npos ||
        path.find("/.") != std::string::npos)
        throw std::invalid_argument(
            "Expected an absolute, non-reserved scene path");
    if (scene->getPrimAtPath(path))
        throw std::invalid_argument("Scene path is occupied: " + path);
    const auto slash = path.rfind('/');
    auto* parent = scene->getPrimAtPath(slash ? path.substr(0, slash) : "/");
    if (!parent || !parent->getTransformComponent())
        throw std::invalid_argument("Missing scene parent for " + path);
    return parent->getTransformComponent();
}
} // namespace

struct SceneImport::State {
    App& app;
    std::string path;
    TextureBatch batch;
    std::weak_ptr<Scene::SceneBackend> scene;
    Transform parent, root;
    std::function<void(bool)> submit;
    std::optional<ObjSource> obj;
    std::shared_ptr<ObjImportView> objView;
    std::unique_ptr<BackgroundTask<detail::ImportPlan>> input;
    detail::ImportPlan plan;
    std::unique_ptr<Bridge::SkinVisualBridge> character;
    std::vector<Material*> materials;
    std::vector<Scene::ResourceHandle> resources;
    std::vector<Transform> children;
    std::optional<uint64_t> lastFrame;
    uint64_t version = 0;
    TaskProgress progress{"queued"};
    TaskStatus status = TaskStatus::Running;

    State(App& owner, BackgroundTasks& tasks, std::string destination,
          TaskPriority priority)
        : app(owner), path(std::move(destination)),
          batch(app, tasks, TextureBatch::DefaultBytesPerFrame, priority),
          scene(app._scene), parent(requireParent(app, path)) {}

    void checkDestination() const {
        if (!app.isInitialized() || scene.lock() != app._scene)
            throw std::runtime_error("Scene changed during import");
        if (!root) {
            if (requireParent(app, path) != parent)
                throw std::runtime_error("Scene parent changed during import");
            return;
        }
        auto* prim = app.getScene()->getPrimAtPath(path);
        if (!prim || prim->getTransformComponent() != root ||
            prim->structureVersion() != version)
            throw std::runtime_error("Import subtree changed: " + path);
    }

    void trackResource(Scene::ResourceHandle handle) {
        resources.push_back(handle);
        if (auto* mirror = app.getSceneResourceManager().resourcePrim(handle))
            mirror->setStaged(true);
    }

    void finishResources(bool publish) {
        auto& registry = app.getSceneResourceManager();
        for (auto handle : resources) {
            if (auto* item = registry.entry(handle)) {
                item->imported = publish;
                if (item->prim)
                    item->prim->setStaged(false);
            }
        }
        registry.invalidateUsageCache();
    }

    void rollback() {
        submit = {};
        input.reset();
        batch.cancel();
        character.reset();
        plan = {};
        if (!root || !app.isInitialized() || scene.lock() != app._scene)
            return;

        // Preserve foreign edits and replacement prims at the same path.
        app._window.makeContextCurrent();
        if (auto* prim = root->owner())
            prim->setStaged(false);
        finishResources(false);
        for (const auto& id : children) {
            auto* child = id->owner();
            if (child && child->getParent() == root->owner() &&
                !child->hasChildren()) {
                child->removeRenderComponent();
                app.removePrim(child);
            }
        }
        if (auto* prim = root->owner(); prim && !prim->hasChildren())
            app.removePrim(prim);

        // Empty static batches still borrow the mesh and material. Retire
        // them while both the scene catalog and the App owners are alive.
        app.getRenderer().releaseUnusedSceneBatches();
        auto& registry = app.getSceneResourceManager();
        registry.discardImport(resources);
        const std::unordered_set<Material*> created(materials.begin(),
                                                    materials.end());
        const auto retired = [&](const auto& mat) {
            return created.count(mat.get()) &&
                   registry.materialHandle(mat.get()) ==
                       Scene::InvalidResourceHandle;
        };
        auto& owned = app._materials;
        owned.erase(std::remove_if(owned.begin(), owned.end(), retired),
                    owned.end());
    }

    Material* material(size_t index, TextureCache* cache) {
        auto& stored = materials[index];
        if (stored)
            return stored;
        const auto& desc = plan.materials[index];
        using Model = detail::ImportMaterial::Model;
        std::unique_ptr<Material> mat;
        if (desc.model == Model::VertexColors) {
            mat = std::make_unique<ColorMaterial>();
        } else if (desc.model == Model::PBR) {
            auto pbr = std::make_unique<PBRMaterial>();
            pbr->metallic = desc.metallic;
            pbr->roughness = desc.roughness;
            pbr->emissiveColor = {desc.emission[0], desc.emission[1],
                                  desc.emission[2]};
            pbr->emissiveStrength = 1.f;
            mat = std::move(pbr);
        } else {
            auto phong = std::make_unique<PhongMaterial>();
            if (plan.obj) {
                const auto id = plan.obj->subsets[index].materialIndex;
                if (id >= 0) {
                    const auto& m = plan.obj->materials.at(id);
                    const auto rgb = [](const auto& c) {
                        return glm::vec3(c[0], c[1], c[2]);
                    };
                    phong->ambient = rgb(m.ambientColor);
                    phong->diffuse = rgb(m.diffuseColor);
                    phong->specular = rgb(m.specularColor);
                    phong->shininess = m.shininess;
                } else {
                    phong->specular = glm::vec3(0.05f);
                    phong->shininess = 16.f;
                }
            } else {
                phong->ambient = glm::vec3(1.f);
                phong->specular = glm::vec3(0.05f);
            }
            mat = std::move(phong);
        }
        Scene::visitMaterialTextures(*mat, [&](const char* slot, const char*,
                                               Backend::Texture*& image) {
            auto it = desc.maps.find(slot);
            if (it == desc.maps.end())
                return;
            const auto& [file, flip, srgb] = it->second;
            image = cache ? cache->find(it->second)
                          : app.loadTexture(file, flip, srgb);
            if (!image)
                throw std::runtime_error("Missing uploaded texture: " + file);
            mat->textureResources[slot] =
                app.getSceneResourceManager().textureHandle(image);
        });
        stored = app.rememberMaterial(std::move(mat));
        trackResource(app.getSceneResourceManager().materialHandle(stored));
        return stored;
    }

    void addPart(TextureCache* cache) {
        const auto i = children.size();
        auto& part = plan.parts[i];
        App::MeshPrimDesc desc;
        desc.path =
            path + "/" + (obj ? part.name : "mesh_" + std::to_string(i));
        desc.material = material(part.material, cache);
        desc.color = part.color;
        desc.scale = glm::vec3(plan.scale);
        desc.doubleSided = part.doubleSided;
        desc.castsShadow = false;

        // Track identity before registration so a failed GPU allocation can
        // roll back the mesh resource already created by SceneRenderSystem.
        auto* prim =
            app.getScene()->definePrim(desc.path, Scene::PrimType::Mesh);
        children.push_back(prim->getTransformComponent());
        try {
            if (auto* skin = std::get_if<FBXSkinnedMeshInfo>(&part.geometry)) {
                character->attach(*skin, *desc.material, desc.path, desc.color);
            } else if (obj) {
                auto mesh = std::make_shared<Scene::MeshData>(
                    std::move(std::get<Scene::MeshData>(part.geometry)));
                prim->setMeshData(mesh);
                const auto& name = plan.obj->subsets[i].name;
                const auto uri = obj->objPath + "#" +
                                 (name.empty() ? std::to_string(i) : name);
                prim->getMeshComponent()->setResourceHandle(
                    app.getSceneResourceManager().registerMesh(part.name, mesh,
                                                               uri));
                prim->setDisplayColorAlpha(desc.color);
                if (app.addRenderable(desc.material, prim,
                                      obj->transformSource) == InvalidHandle)
                    throw std::runtime_error("Failed to register " + desc.path);
                prim->getRenderComponent()->setDoubleSided(obj->doubleSided);
                objView->views.push_back(prim);
            } else {
                desc.meshData =
                    std::move(std::get<Scene::MeshData>(part.geometry));
                auto result = app.addMeshPrim(std::move(desc));
                if (!result.prim || result.handle == InvalidHandle)
                    throw std::runtime_error("Failed to register mesh in " +
                                             path);
            }
            const auto& settings = plan.materials[part.material];
            if (settings.cutoff > 0)
                prim->getRenderComponent()->setAlphaMode(AlphaMode::Mask,
                                                         settings.cutoff);
            else if (settings.blend)
                prim->getRenderComponent()->setAlphaMode(AlphaMode::Blend);
        } catch (...) {
            if (auto mesh = prim->getMeshComponent())
                resources.push_back(mesh->resourceHandle());
            throw;
        }
        trackResource(prim->getMeshComponent()->resourceHandle());
        progress.completed = children.size();
    }

    void step(TextureCache* cache, FrameBudget& budget,
              bool immediate = false) {
        checkDestination();
        if (submit)
            std::exchange(submit, {})(immediate);
        if (input) {
            if (!input->done())
                return;
            auto data = input->result();
            input.reset();
            if (!data) {
                status = TaskStatus::Cancelled;
                progress = {"cancelled"};
                return;
            }
            plan = std::move(*data);
            for (const auto& desc : plan.materials) {
                for (const auto& [slot, key] : desc.maps) {
                    if (cache && cache->find(key))
                        continue;
                    const auto& [file, flip, srgb] = key;
                    batch.add(file, flip, srgb);
                }
            }
        }

        if (!root) {
            TextureBatch::Textures ready;
            const bool complete = cache ? batch.advanceTo(ready, &budget.bytes)
                                        : batch.advance(&budget.bytes);
            progress = batch.progress();
            if (!complete)
                return;
            if (cache && !ready.empty())
                cache->publish(std::move(ready));
            checkDestination();
            materials.resize(plan.materials.size());
            children.reserve(plan.parts.size());
            resources.reserve(plan.parts.size() + materials.size());
            auto* prim =
                app.getScene()->definePrim(path, Scene::PrimType::Xform);
            root = prim->getTransformComponent();
            prim->setActive(false);
            if (plan.obj) {
                objView = std::make_shared<ObjImportView>();
                objView->root = prim;
                objView->info = plan.obj;
                objView->views.reserve(plan.parts.size());
            }
            if (plan.motion) {
                character = std::make_unique<Bridge::SkinVisualBridge>();
                character->beginImport(app, path, std::move(*plan.motion));
            }
            version = prim->structureVersion();
            progress = {"registering", 0, plan.parts.size()};
            if (!immediate)
                return;
        }

        // A single mesh is indivisible. Leave time for input and drawing.
        app._window.makeContextCurrent();
        using Clock = std::chrono::steady_clock;
        while ((immediate || (budget.meshes &&
                              budget.registration > Clock::duration::zero())) &&
               children.size() < plan.parts.size()) {
            const auto start = Clock::now();
            addPart(cache);
            if (!immediate) {
                --budget.meshes;
                budget.registration -= Clock::now() - start;
            }
        }
        version = root->owner()->structureVersion();
        if (children.size() == plan.parts.size()) {
            if (character) {
                character->applyTime(0.f);
                // Author the rest hierarchy only at publication. No frame
                // can interleave foreign edits with this final step.
                const auto skeleton = path + "/skeleton_tree";
                try {
                    Scene::defineSkeletonTree(
                        app.getScene(), skeleton,
                        character->motion().skeletonTree());
                    root->owner()->setActive(true);
                } catch (...) {
                    app.removePrim(skeleton);
                    throw;
                }
            } else {
                root->owner()->setActive(true);
            }
            finishResources(true);
            status = TaskStatus::Succeeded;
            progress.stage = "ready";
            plan = {};
        }
    }
};

SceneImport::SceneImport(App& app, BackgroundTasks& tasks, std::string path,
                         Source source, std::optional<float> scale,
                         TaskOptions options)
    : SceneImport(Deferred{}, app, tasks, std::move(path), std::move(source),
                  scale, std::move(options)) {
    std::exchange(_state->submit, {})(false);
}

SceneImport::SceneImport(Deferred, App& app, BackgroundTasks& tasks,
                         std::string path, Source source,
                         std::optional<float> scale, TaskOptions options)
    : _state(std::make_unique<State>(app, tasks, std::move(path),
                                     options.priority)) {
    if (scale && (!std::isfinite(*scale) || *scale <= 0))
        throw std::invalid_argument("Import scale must be positive and finite");
    if (auto* file = std::get_if<std::string>(&source)) {
        *file = std::filesystem::absolute(*file).string();
    } else if (auto* obj = std::get_if<ObjSource>(&source)) {
        _state->obj = *obj;
        obj->objPath = std::filesystem::absolute(obj->objPath).string();
    } else {
        auto& actor = std::get<FBXCharacterSource>(source);
        if (!app.getRenderer().capabilities().skinning)
            throw std::runtime_error("Renderer does not support skinning");
        if (actor.fps != -1.f &&
            (!std::isfinite(actor.fps) || actor.fps <= 0.f))
            throw std::invalid_argument(
                "Expected positive fps or -1 for the source rate");
        actor.fbxPath = std::filesystem::absolute(actor.fbxPath).string();
        if (!actor.bindFbxPath.empty())
            actor.bindFbxPath =
                std::filesystem::absolute(actor.bindFbxPath).string();
    }
    // Snapshot the destination, file names and up axis before queueing.
    _state->submit =
        [this, &tasks, options = std::move(options),
         read = [file = std::move(source), scale,
                 axis = app._upAxis](const detail::LoadControl& control) {
             return detail::readScene(file, scale, axis, control);
         }](bool immediate) mutable {
            if (immediate) {
                _state->plan = read({});
                return;
            }
            _state->input =
                detail::submitLoad(tasks, std::move(options), std::move(read));
        };
}

void SceneImport::completeNow(TextureCache* cache) {
    // Inline reads use the same publication and rollback path, without
    // waiting on a worker or running nested frames.
    FrameBudget budget;
    _state->step(cache, budget, true);
}

std::shared_ptr<ObjImportView> SceneImport::objResult() const {
    if (_state->status != TaskStatus::Succeeded || !_state->objView)
        throw std::runtime_error("No completed OBJ import available");
    return _state->objView;
}

SceneImport::~SceneImport() {
    if (_state->status == TaskStatus::Running)
        cancel();
}

bool SceneImport::advance(TextureCache* cache) {
    FrameBudget budget;
    return advance(cache, budget);
}

bool SceneImport::advance(TextureCache* cache, FrameBudget& budget) {
    auto& s = *_state;
    s.app.requireOwnerThread();
    if (s.status != TaskStatus::Running)
        return true;
    if (s.lastFrame == s.app.getFrameIndex() && s.app.isInitialized())
        return false;
    s.lastFrame = s.app.getFrameIndex();
    try {
        // Only this owner-thread step can see the pending subtree. Restore
        // public visibility once all registrations and the first pose exist.
        if (s.root && s.root->owner())
            s.root->owner()->setStaged(false);
        s.step(cache, budget);
        if (s.root && s.status == TaskStatus::Running)
            s.root->owner()->setStaged(true);
    } catch (...) {
        s.status = TaskStatus::Failed;
        s.progress.stage = "failed";
        s.rollback();
        throw;
    }
    return s.status != TaskStatus::Running;
}

void SceneImport::cancel() {
    auto& s = *_state;
    s.app.requireOwnerThread();
    if (s.status != TaskStatus::Running)
        return;
    s.status = TaskStatus::Cancelled;
    s.progress.stage = "cancelled";
    s.rollback();
}

std::unique_ptr<Bridge::SkinVisualBridge> SceneImport::takeCharacter() {
    _state->app.requireOwnerThread();
    if (_state->status != TaskStatus::Succeeded || !_state->character)
        throw std::runtime_error("No completed character available");
    return std::move(_state->character);
}

TaskStatus SceneImport::status() const {
    if (_state->submit)
        return TaskStatus::Queued;
    if (_state->input && _state->input->status() == TaskStatus::Queued)
        return TaskStatus::Queued;
    return _state->status;
}

TaskProgress SceneImport::progress() const {
    return _state->input ? _state->input->progress() : _state->progress;
}
} // namespace KE::Asset
