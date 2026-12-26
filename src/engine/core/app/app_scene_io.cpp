// Stage authored scene resources and batches before retiring the live graph.
#include "app.hpp"
#include "scene_upload.hpp"
#include "engine/core/ui/preferences.hpp"

#include "bridge/scene_motion_bridge.hpp"
#include "bridge/skeletal_visual_bridge.hpp"
#include "engine/graphics/renderer/render_backend/native/native_render_system.hpp"
#include "engine/graphics/renderer/render_backend/native/native_render_extension.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/component/rigid_body_component.hpp"
#include "engine/scene/component/scene_physics_system.hpp"
#include "engine/scene/component/selection_component.hpp"
#include "engine/scene/io/scene_archive.hpp"
#include "engine/scene/io/scene_validation.hpp"
#include "engine/scene/render/material_texture_slots.hpp"
#include "engine/scene/render/scene_render_bridge.hpp"
#include "engine/scene/usd/usd_scene_io.hpp"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>

namespace KE {
namespace {
namespace fs = std::filesystem;

std::string sceneExtension(const fs::path& file) {
    auto ext = file.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return ext;
}

fs::path sceneFile(const std::string& path) {
    const fs::path file(path);
    const auto ext = sceneExtension(file);
    if (ext == ".usd" || ext == ".usda" || ext == ".usdc") {
#ifndef KANGENGINE_USE_USD
        throw std::runtime_error("USD scene exchange requires USE_USD=ON");
#endif
    } else if (ext != ".kscene")
        throw std::invalid_argument(
            "Expected a .kscene, .usd, .usda or .usdc file");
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

void sampleScene(Scene::NativeScene& scene, Scene::SceneEditorState& editor,
                 Scene::SceneRenderSystem& system, int frame) {
    using Scene::SceneTimeline;
    const auto resolve = [&](const std::string& path) {
        auto* prim = scene.getPrimAtPath(path);
        if (!prim)
            throw std::invalid_argument(path + ": missing animation target");
        return prim;
    };
    // Scene readers already applied the initial frame to transform tracks.
    if (editor.timeline && editor.timeline->frame != frame) {
        for (const auto& [path, keys] : editor.timeline->tracks)
            SceneTimeline::apply(*resolve(path), *keys, frame);
    }

    // Evaluate a skeleton once, even when several mesh parts share it.
    for (auto& [path, skeleton] : editor.skeletons) {
        const auto world = resolve(path)->computeWorldMatrix();
        for (size_t i = 0; i < skeleton.joints.size(); ++i) {
            const auto& joint = skeleton.joints[i];
            const auto local =
                joint.keys.empty()
                    ? joint.rest
                    : SceneTimeline::sample(joint.keys, frame).matrix();
            skeleton.pose[i] =
                (joint.parent < 0 ? world : skeleton.pose[joint.parent]) *
                local;
        }
        for (size_t i = 0; i < skeleton.pose.size(); ++i)
            skeleton.pose[i] *= skeleton.inverseBind[i];
    }

    for (auto& [path, skin] : editor.skins) {
        auto* mesh = resolve(path);
        const auto component = mesh->getRenderComponent();
        if (!component)
            throw std::invalid_argument(path + ": missing skin target");
        const auto world = mesh->computeWorldMatrix();
        if (glm::determinant(world) == 0)
            throw std::invalid_argument(path + ": singular skin transform");

        // The renderer applies the mesh world transform after skinning.
        const auto inverse = glm::inverse(world);
        const auto& pose = editor.skeletons.at(skin.skeleton).pose;
        const auto& nodes = skin.source->boneNodeIndices;
        bool changed = skin.palette.empty();
        if (changed)
            skin.palette.resize(nodes.empty() ? pose.size() : nodes.size());
        for (size_t i = 0; i < skin.palette.size(); ++i) {
            const auto joint = nodes.empty() ? i : size_t(nodes[i]);
            const auto transform = inverse * pose[joint] * skin.geometryBind;
            changed = changed || skin.palette[i] != transform;
            skin.palette[i] = transform;
        }
        if (changed)
            system.updateSkinning(*component, skin.palette);
    }
    if (editor.timeline)
        editor.timeline->frame = frame;
}
} // namespace

int App::sceneFrame() const {
    return _sceneDocument && _sceneDocument->editor.timeline
               ? _sceneDocument->editor.timeline->frame
               : 0;
}

int App::sceneEndFrame() const {
    return _sceneDocument && _sceneDocument->editor.timeline
               ? _sceneDocument->editor.timeline->endFrame
               : 0;
}

void App::setSceneFrame(int frame) {
    requireOwnerThread();
    if (frame < 0 || frame > sceneEndFrame())
        throw std::out_of_range("Scene frame outside timeline");
    if (!_sceneDocument || frame == sceneFrame())
        return;
    // Sampling writes evaluated poses without modifying authored tracks.
    auto pending = std::exchange(_sceneEdits, {});
    try {
        sampleScene(_sceneDocument->scene, _sceneDocument->editor,
                    _sceneRenderSystem, frame);
    } catch (...) {
        _sceneEdits = std::move(pending);
        throw;
    }
    _sceneEdits = std::move(pending);
}

void App::bakeMotion(
    const std::string& path, const Animation::SkeletonMotion& motion,
    const std::vector<std::shared_ptr<Scene::RenderComponent>>& parts,
    const Bridge::SkeletalVisualConfig* config, double duration, bool loop) {
    requireOwnerThread();
    if (!_initialized || !_sceneDocument || !getRasterizer() || _inFrame)
        throw std::runtime_error("Bake motion between frames in a Native App");
    if (hasLinkedStage())
        throw std::runtime_error("Cannot bake motion into a linked USD scene");
    if (path.size() < 2 || path.front() != '/' || path.back() == '/' ||
        path.find("//") != std::string::npos || path == "/.Resources" ||
        path.rfind("/.Resources/", 0) == 0)
        throw std::invalid_argument("Expected an absolute rig path");
    const auto last = std::round(duration * Scene::SceneTimeline::fps);
    if (!std::isfinite(last) || duration < 0 ||
        last > Scene::SceneTimeline::lastFrame)
        throw std::invalid_argument("Motion exceeds the scene timeline");

    auto& scene = _sceneDocument->scene;
    auto& editor = _sceneDocument->editor;
    auto* root = scene.getPrimAtPath(path);
    const auto rig = path + "/Skeleton";
    if (config) {
        if (root || !parts.empty())
            throw std::invalid_argument(path + ": markers need a new rig path");
    } else if (!root || root->getType() != Scene::PrimType::Xform ||
               parts.empty() || scene.getPrimAtPath(rig)) {
        throw std::invalid_argument(path + ": expected an unbound rig root");
    }
    for (const auto& other : editor.skeletonRoots)
        if (other == path || other.rfind(path + "/", 0) == 0 ||
            path.rfind(other + "/", 0) == 0)
            throw std::invalid_argument(path + ": overlapping skeleton roots");

    Scene::SceneEditorState staged;
    staged.skeletonRoots.insert(path);
    const int endFrame = std::max(1, int(last));
    auto& skeleton = staged.skeletons[rig];
    skeleton = Bridge::bakeSkeleton(motion, endFrame, loop);
    std::vector<bool> bound(skeleton.joints.size());
    for (const auto& part : parts) {
        if (!part)
            throw std::invalid_argument(path + ": missing mesh component");
        const auto& registration =
            _sceneRenderSystem.requireRegistration(*part);
        auto* prim = registration.prim;
        const auto& mesh = prim->getPath();
        if (mesh.rfind(path + "/", 0) != 0 ||
            scene.getPrimAtPath(mesh) != prim ||
            prim->computeWorldMatrix() != root->computeWorldMatrix())
            throw std::invalid_argument(mesh + ": expected mesh in rig space");
        if (!registration.skinnedMesh || registration.geometry ||
            part->transformSource() != TransformSource::SceneGraph)
            throw std::invalid_argument(mesh + ": expected a fixed bind mesh");
        auto& skin = staged.skins[mesh];
        skin.skeleton = rig;
        skin.source = registration.skinnedMesh;
        Bridge::bindMotionSkin(skeleton, skin, bound);
    }

    // Validate and sample only the new rig before publishing its tracks.
    scene.definePrim(rig, Scene::PrimType::Xform);
    try {
        if (config) {
            scene.getPrimAtPath(path)->setVisible(config->visible);
            for (bool joints : {false, true}) {
                if (joints && !config->showJoints)
                    continue;
                auto data = Bridge::skeletonMarkers(skeleton, *config, joints);
                if (data.mesh.vertices.empty())
                    continue;
                const auto mesh = path + (joints ? "/joints" : "/bones");
                auto& skin = staged.skins[mesh];
                skin.skeleton = rig;
                skin.source =
                    std::make_shared<Scene::SkinnedMeshData>(std::move(data));
                auto* prim = scene.definePrim(mesh, Scene::PrimType::Mesh);
                prim->setMeshData(std::shared_ptr<Scene::MeshData>(
                    skin.source, &skin.source->mesh));
                auto material = std::make_unique<PBRMaterial>();
                material->baseColor =
                    joints ? config->jointColor : config->boneColor;
                prim->setMaterial(rememberMaterial(std::move(material)));
                auto component = prim->addRenderComponent();
                component->setCastsShadow(false);
                if (!_sceneRenderSystem.registerSkinnedRenderable(
                        component, prim->getMaterial(), skin.source))
                    throw std::runtime_error("Cannot register " + mesh);
            }
        }
        Scene::SceneValidation::prepareSkeletons(scene, staged);
        sampleScene(scene, staged, _sceneRenderSystem, sceneFrame());
    } catch (...) {
        removePrim(config ? path : rig);
        throw;
    }

    editor.skeletonRoots.merge(staged.skeletonRoots);
    editor.skeletons.merge(staged.skeletons);
    editor.skins.merge(staged.skins);
    if (_editorAction)
        _sceneEdits.insert(path);
    _timelineFromKeys = false;
    if (!editor.timeline)
        editor.timeline.emplace().endFrame = endFrame;
    else
        editor.timeline->endFrame =
            std::max(editor.timeline->endFrame, endFrame);
}

std::shared_ptr<App::EditorSubtree> App::editorSubtree(const std::string& path) {
    auto& prim = editablePrim(path);
    if (!_sceneDocument || hasLinkedStage() || prim.containsStagedImport())
        throw std::invalid_argument("Cannot edit this subtree");
    auto tree = std::make_shared<EditorSubtree>();
    tree->document = _sceneDocument;
    tree->identity = prim.getTransformComponent();
    tree->path = path;
    tree->parent = prim.getParent()->getPath();
    return tree;
}

void App::setSubtreePresent(EditorSubtree& tree, bool present) {
    requireOwnerThread();
    if (tree.document != _sceneDocument || physicsPreviewActive())
        throw std::invalid_argument("Scene changed or physics is running");
    auto& editor = _sceneDocument->editor;
    auto* parent = _scene->getPrimAtPath(tree.parent);
    if (!parent)
        throw std::invalid_argument("Missing parent " + tree.parent);
    const auto within = [&](const std::string& path) {
        return path == tree.path || path.rfind(tree.path + "/", 0) == 0;
    };

    // Keep the exact prim identities and authored data while the branch is
    // absent. Only runtime render registrations must be rebuilt on restore.
    auto& saved = tree.metadata;
    if (!present) {
        auto& root = editablePrim(tree.path);
        if (tree.root || root.getTransformComponent() != tree.identity.lock() ||
            root.getParent() != parent || root.containsStagedImport())
            throw std::invalid_argument("Object changed at " + tree.path);
        for (const auto& [path, skin] : editor.skins)
            if (within(skin.skeleton) && !within(path))
                throw std::invalid_argument("Skeleton still bound to " + path);
        tree.renders.clear();
        tree.selected.clear();
        tree.camera.clear();
        const auto visit = [&](auto&& self, Scene::Prim& prim) -> void {
            const auto& path = prim.getPath();
            if (isPreviewPrim(&prim) || path == "/lights/default_directional")
                throw std::invalid_argument("Cannot delete " + path);
            if (auto body = prim.getRigidBodyComponent(); body && body->isRegistered())
                throw std::invalid_argument("Stop physics before deleting " + path);
            if (auto render = prim.getRenderComponent()) {
                if (render->transformSource() == TransformSource::ExternalBuffer)
                    throw std::invalid_argument("Cannot delete external geometry " + path);
                if (_sceneRenderSystem.isRegistered(*render))
                    tree.renders.push_back(render);
            }
            if (isPrimSelected(&prim))
                tree.selected = path;
            prim.forEachChild([&](auto& child) { self(self, child); });
        };
        visit(visit, root);
        if (!tree.selected.empty())
            clearSelection();
        if (within(_activeSceneCameraPath))
            tree.camera = std::exchange(_activeSceneCameraPath, {});
        for (const auto& render : tree.renders)
            _sceneRenderSystem.unregister(*render);
        tree.root = parent->takeChild(root, tree.index);
        const auto extract = [&](auto& source, auto& dest) {
            for (auto it = source.begin(); it != source.end();) {
                if (within(it->first))
                    dest.insert(source.extract(it++));
                else
                    ++it;
            }
        };
        extract(editor.skeletons, saved.skeletons);
        extract(editor.skins, saved.skins);
        for (auto it = editor.skeletonRoots.begin(); it != editor.skeletonRoots.end();) {
            if (within(*it))
                saved.skeletonRoots.insert(editor.skeletonRoots.extract(it++));
            else
                ++it;
        }
        if (editor.timeline)
            extract(editor.timeline->tracks, saved.timeline.emplace().tracks);
    } else {
        if (!tree.root)
            throw std::invalid_argument("Object is already attached");
        auto* root = tree.root.get();
        // Sample while detached so restoring a branch does not report external edits.
        if (saved.timeline) {
            for (const auto& [path, keys] : saved.timeline->tracks) {
                auto* prim = root->getPrimAtPath(path.substr(tree.path.size()));
                if (!prim)
                    throw std::invalid_argument(path + ": missing animation target");
                Scene::SceneTimeline::apply(*prim, *keys, sceneFrame());
            }
        }
        parent->restoreChild(tree.root, tree.index);
        try {
            for (const auto& render : tree.renders) {
                auto* prim = render->owner();
                auto skin = saved.skins.find(prim->getPath());
                if (skin == saved.skins.end()) {
                    if (!_sceneRenderSystem.registerRenderable(render, prim->getMaterial()))
                        throw std::runtime_error("Cannot restore " + prim->getPath());
                } else {
                    if (!_sceneRenderSystem.registerSkinnedRenderable(
                            render, prim->getMaterial(), skin->second.source))
                        throw std::runtime_error("Cannot restore skin " + prim->getPath());
                    if (!skin->second.palette.empty())
                        _sceneRenderSystem.updateSkinning(*render, skin->second.palette);
                }
            }
        } catch (...) {
            for (const auto& render : tree.renders)
                _sceneRenderSystem.unregister(*render);
            tree.root = parent->takeChild(*root, tree.index);
            throw;
        }
        editor.skeletonRoots.merge(saved.skeletonRoots);
        editor.skeletons.merge(saved.skeletons);
        editor.skins.merge(saved.skins);
        if (saved.timeline && !saved.timeline->tracks.empty()) {
            if (!editor.timeline) {
                editor.timeline.emplace();
                _timelineFromKeys = true;
            }
            editor.timeline->tracks.merge(saved.timeline->tracks);
        }
        if (!tree.camera.empty())
            setActiveSceneCamera(_scene->getPrimAtPath(tree.camera));
        if (!tree.selected.empty())
            selectPrim(_scene->getPrimAtPath(tree.selected));
    }
    _sceneResourceManager.invalidateUsageCache();
}

size_t App::reparentScenePrim(const std::string& path, const std::string& parent,
                              std::optional<size_t> index) {
    requireOwnerThread();
    if (!_sceneDocument || hasLinkedStage())
        throw std::invalid_argument("This scene has a fixed hierarchy.");
    auto& prim = editablePrim(path);
    auto& target = parent == "/" ? *_scene->getRootPrim() : editablePrim(parent);
    if (prim.getPath() != path || target.getPath() != parent)
        throw std::invalid_argument("Expected absolute scene paths.");
    auto& editor = _sceneDocument->editor;
    const auto within = [&](const std::string& key) {
        return key == path || key.rfind(path + "/", 0) == 0;
    };
    if (within(parent))
        throw std::invalid_argument("Cannot move an object into its own subtree.");
    if (target.getChild(prim.getName()))
        throw std::invalid_argument(parent + " already contains " + prim.getName());
    Scene::SceneValidation::checkName(target, prim.getName());
    const auto destination = (parent == "/" ? "" : parent) + "/" + prim.getName();
    if (editor.isPreview(destination) || destination == "/lights/default_directional" ||
        parent == "/lights/default_directional")
        throw std::invalid_argument("Reserved scene path.");
    if (hasSceneTransformKeys(path))
        throw std::invalid_argument("Move the parent of the animated object instead.");
    for (auto* p = prim.getParent(); p; p = p->getParent())
        if (editor.skeletonRoots.count(p->getPath()) || p->hasArticulationComponent())
            throw std::invalid_argument("Move the entire rig instead.");

    // Include inactive children. A group cannot bypass its members' ownership.
    bool rigid = false;
    const auto check = [&](auto& self, Scene::Prim& node) -> void {
        const auto selection = node.getSelectionComponent();
        const auto render = node.getRenderComponent();
        const auto body = node.getRigidBodyComponent();
        rigid |= bool(body);
        TransformSource source = TransformSource::SceneGraph;
        if (node.getPath() == "/lights/default_directional" || isPreviewPrim(&node) ||
            (body && body->isRegistered()) || (selection && selection->batchInstanceCount()) ||
            (render && render->transformSource() == TransformSource::ExternalBuffer) ||
            (getPrimTransformSource(&node, source) && source == TransformSource::ExternalBuffer))
            throw std::invalid_argument("Cannot move managed object " + node.getPath());
        node.forEachChild([&](auto& child) { self(self, child); });
    };
    check(check, prim);
    for (auto* p = &target; p; p = p->getParent())
        if (p->hasArticulationComponent() || editor.skeletonRoots.count(p->getPath()))
            throw std::invalid_argument("Cannot change the hierarchy inside a rig.");
    if (rigid) {
        if (target.hasRigidBodyComponent())
            throw std::invalid_argument("Cannot nest rigid bodies.");
        target.computeRigidPose();
    }

    // Preserve sibling order on Undo. A singular source parent would block Undo.
    auto* previous = prim.getParent();
    const float det = glm::determinant(previous->computeWorldMatrix());
    if (!std::isfinite(det) || std::abs(det) < 1e-8f)
        throw std::invalid_argument("The current parent transform is singular.");
    const auto& siblings = previous->_children;
    const auto it = std::find_if(siblings.begin(), siblings.end(),
                                 [&](const auto& item) { return item.get() == &prim; });
    const size_t oldIndex = it - siblings.begin();
    if (!prim.reparent(target, index))
        throw std::invalid_argument("Cannot move to " + parent + ". Check its transform and child names.");

    // Render registrations retain Prim pointers. Animation and cameras use paths.
    const auto remap = [&](std::string& key) {
        if (within(key))
            key.replace(0, path.size(), destination);
    };
    const auto moveKeys = [&](auto& entries) {
        for (auto it = entries.begin(); it != entries.end();) {
            if (!within(it->first)) {
                ++it;
                continue;
            }
            auto item = entries.extract(it++);
            remap(item.key());
            entries.insert(std::move(item));
        }
    };
    if (editor.timeline)
        moveKeys(editor.timeline->tracks);
    moveKeys(editor.skeletons);
    moveKeys(editor.skins);
    for (auto& [key, skin] : editor.skins)
        remap(skin.skeleton);
    for (auto it = editor.skeletonRoots.begin(); it != editor.skeletonRoots.end();) {
        if (!within(*it)) {
            ++it;
            continue;
        }
        auto item = editor.skeletonRoots.extract(it++);
        remap(item.value());
        editor.skeletonRoots.insert(std::move(item));
    }
    remap(_activeSceneCameraPath);
    _sceneResourceManager.invalidateUsageCache();
    return oldIndex;
}

void App::trackMaterial(const Scene::Prim& prim) {
    const auto* material = prim.getMaterial();
    if (!material)
        return;
    const auto handle = _sceneResourceManager.materialHandle(material);
    if (handle == Scene::InvalidResourceHandle)
        return;
    auto [it, added] = _editorMaterials.try_emplace(handle);
    if (!added)
        return;
    auto& tracked = it->second;
    tracked.values = Scene::SceneRenderBridge::materialData(*material);
    Scene::visitMaterialTextures(*material, [&](auto, auto, auto texture) {
        tracked.textures.push_back(_sceneResourceManager.textureHandle(texture));
    });
}

std::unordered_set<std::string> App::takeSceneEdits() {
    requireOwnerThread();
    // Check shared scalar values and texture identities, never mesh or image bytes.
    const auto fields = [](const Scene::RenderMaterialData& v) {
        return std::tie(v.shadingModel, v.colorStyle, v.unlit, v.hasNativeTextures,
                        v.baseColor, v.ambient, v.specular, v.shininess, v.metallic,
                        v.roughness, v.emissiveColor, v.emissiveStrength);
    };
    for (const auto& path : _sceneEdits)
        if (const auto* prim = _scene->getPrimAtPath(path))
            trackMaterial(*prim);
    for (auto& entry : _editorMaterials) {
        const auto handle = entry.first;
        auto& tracked = entry.second;
        const auto* material = _sceneResourceManager.material(handle);
        if (!material)
            continue;
        auto values = Scene::SceneRenderBridge::materialData(*material);
        bool changed = fields(values) != fields(tracked.values);
        size_t slot = 0;
        Scene::visitMaterialTextures(*material, [&](auto, auto, auto texture) {
            const auto resource = _sceneResourceManager.textureHandle(texture);
            if (slot < tracked.textures.size())
                changed |= std::exchange(tracked.textures[slot], resource) != resource;
            ++slot;
        });
        if (!changed)
            continue;
        tracked.values = values;
        for (const auto& path : _sceneResourceManager.usagePaths(handle)) {
            if (!_sceneDocument->editor.isPreview(path)) {
                _sceneEdits.insert(path);
                break;
            }
        }
    }
    return std::exchange(_sceneEdits, {});
}

void App::trackSceneEdits() {
    requireOwnerThread();
    _sceneEdits.clear();
    _editorMaterials.clear();
    if (!_sceneDocument)
        return;
    _editObserver = [this](const Scene::Prim& prim) {
        const auto& path = prim.getPath();
        if (_physicsPreview.ownsPoses() || isPreviewPrim(&prim) ||
            path == "/.Resources" || path.rfind("/.Resources/", 0) == 0)
            return;
        _sceneEdits.insert(path);
    };
    auto* root = _sceneDocument->scene.getRootPrim();
    root->observeEdits(&_editObserver);
    const auto visit = [&](auto&& self, const Scene::Prim& prim) -> void {
        if (isPreviewPrim(&prim) || prim.getPath() == "/.Resources")
            return;
        trackMaterial(prim);
        prim.forEachChild([&](const auto& child) { self(self, child); });
    };
    visit(visit, *root);
}

Scene::SceneViewport App::prepareSceneSave() {
    requireOwnerThread();
    if (_physicsPreview.active())
        throw std::runtime_error("Stop scene physics before saving");
    if (!_initialized || !_sceneDocument)
        throw std::runtime_error("Saving requires an initialized Native scene");

    if (_editorAction && !_editorAction("saving", ""))
        throw std::runtime_error("Finish the current scene edit before saving");
    _sceneRenderSystem.validateSceneRegistrations(_sceneDocument->editor);
    const float scale = _camera.getFarPlane() / 100.f;
    return {_camera.getCameraPos(), _camera.getTargetPos(), scale,
            _camera.getFoV(), _camera.getNearPlane(), _camera.getFarPlane()};
}

std::string App::captureScene(const std::string& directory) {
    const auto view = prepareSceneSave();
    return Scene::SceneArchive::write(
        _sceneResourceManager, _upAxis, _sceneDocument->metersPerUnit,
        directory, _sceneDocument->editor, view);
}

void App::exportScene(const std::string& path) {
    const auto file = sceneFile(path);
#ifdef KANGENGINE_USE_USD
    if (hasLinkedStage())
        Scene::USDSceneIO::protectSource(linkedStage(), file);
    if (sceneExtension(file) != ".kscene") {
        const auto view = prepareSceneSave();
        Scene::USDSceneIO::write(file, _sceneResourceManager, _upAxis,
                                 _sceneDocument->metersPerUnit,
                                 _sceneDocument->editor, view);
    } else
#endif
    {
        replaceFile(file, captureScene(file.parent_path().string()));
    }
}

void App::saveScene(const std::string& path) {
    exportScene(path);
    // A snapshot export cannot mark the linked project as saved.
    if (hasLinkedStage())
        return;
    _scenePath = sceneFile(path).string();
    if (_editorAction)
        _editorAction("saved", "");
    if (_sceneAuthoring && _preferences)
        _preferences->rememberFile(_scenePath);
}

void App::releaseSceneDocumentTextures() {
    // Python may still hold CPU materials from a retired scene.
    if (_sceneDocument) {
        for (const auto& owner : _sceneDocument->materials) {
            Scene::visitMaterialTextures(
                *owner, [](auto, auto, auto& texture) { texture = nullptr; });
        }
    }

    // Recheck borrowed textures at the next scene change or App shutdown.
    auto unused = std::remove_if(
        _sceneDocumentTextures.begin(), _sceneDocumentTextures.end(),
        [this](const auto& texture) {
            return _closed || !isTextureBorrowed(texture.get());
        });
    _sceneDocumentTextures.erase(unused, _sceneDocumentTextures.end());
}

void App::requireSceneInstall() const {
    requireOwnerThread();
    if (!_initialized || !getRasterizer() ||
        _scene->getBackendType() != Scene::BackendType::Native)
        throw std::runtime_error(
            "Opening requires an initialized Native scene and renderer");
    if (_inFrame)
        throw std::runtime_error("Open scenes between frames");
}

App::PreparedScene App::prepareScene(const std::string& text,
                                     const std::string& directory) {
    return {Scene::SceneArchive::read(text, fs::path(directory))};
}

App::PreparedScene App::prepareUsdScene(
    const std::string& path, const std::optional<std::string>& edits,
    const std::optional<Scene::SceneViewport>& viewport) {
#ifdef KANGENGINE_USE_USD
    if (viewport)
        Scene::SceneValidation::checkViewport(*viewport);
    auto doc = Scene::USDSceneIO::readLinked(sceneFile(path), edits);
    if (viewport)
        doc->editor.viewport = viewport;
    return {std::move(doc)};
#else
    throw std::runtime_error("Linked USD projects require USE_USD=ON");
#endif
}

bool App::hasLinkedStage() const {
#ifdef KANGENGINE_USE_USD
    return _sceneDocument && _sceneDocument->usd;
#else
    return false;
#endif
}

const Scene::SceneTimeline* App::sceneTimeline() const {
    return _sceneDocument && _sceneDocument->editor.timeline
               ? &*_sceneDocument->editor.timeline : nullptr;
}

std::optional<Scene::TransformKey> App::editableLocalTRS(
    const Scene::Prim& prim, const glm::mat4& local, bool& sampled) const {
    // Preserve signed axes, including a zero scale or an in-progress drag.
    sampled = false;
    if (auto pose = Scene::TransformKey::authored(prim))
        return pose;
    const auto* timeline = sceneTimeline();
    if (!timeline)
        return std::nullopt;
    auto pose = timeline->currentSample(prim.getPath(), local);
    sampled = pose.has_value();
    return pose;
}

void App::restoreSceneTrack(Scene::Prim& prim, const Scene::SceneTimeline::SharedTrack& keys) {
    auto& timeline = _sceneDocument->editor.timeline;
    const auto& path = prim.getPath();
    if (!keys) {
        if (timeline) {
            timeline->tracks.erase(path);
            // Undoing the first key must also release its playback clock.
            // Imported timelines and baked motions have their own frame range.
            if (_timelineFromKeys && timeline->tracks.empty())
                timeline.reset();
        }
        return;
    }
    if (!timeline) {
        timeline.emplace();
        _timelineFromKeys = true;
    }
    timeline->tracks.insert_or_assign(path, keys);
    // A key edit can change the pose even when the playhead did not move.
    Scene::SceneTimeline::apply(prim, *keys, timeline->frame);
}

bool App::hasSceneTransformKeys(const std::string& path) const {
    const auto* timeline = sceneTimeline();
    return timeline && timeline->tracks.count(path);
}

bool App::canEditScenePrim(const std::string& path, bool transform) const {
    if (transform && !_sceneAutoKey && hasSceneTransformKeys(path))
        return false;
#ifdef KANGENGINE_USE_USD
    if (hasLinkedStage())
        return Scene::USDSceneIO::canEdit(*_sceneDocument->usd, path, transform);
#endif
    return true;
}

#ifdef KANGENGINE_USE_USD
Scene::USDSceneIO::LinkedStage& App::linkedStage() {
    requireOwnerThread();
    if (!hasLinkedStage())
        throw std::runtime_error("Expected a linked USD scene");
    return *_sceneDocument->usd;
}

std::tuple<std::string, std::string, Scene::SceneViewport> App::captureUsd() {
    const auto view = prepareSceneSave();
    Scene::SceneValidation::checkViewport(view);
    const auto& link = linkedStage();
    const auto source = Scene::USDSceneIO::source(link);
    if (!fs::is_regular_file(source))
        throw std::invalid_argument("Missing USD source " + source);
    return {source, Scene::USDSceneIO::capture(link), view};
}

void App::exportUsdLayer(const std::string& path) {
    const auto file = fs::absolute(path).lexically_normal();
    if (sceneExtension(file) != ".usda")
        throw std::invalid_argument("Export USD Layer requires a .usda file");
    prepareSceneSave();
    replaceFile(file, Scene::USDSceneIO::exportLayer(linkedStage(), file));
}
#endif

std::optional<TaskProgress> App::advanceScene(PreparedScene& candidate,
                                              BackgroundTasks& tasks) {
    requireSceneInstall();
    if (!candidate.document)
        throw std::runtime_error("Prepared scene already consumed");
    _window.makeContextCurrent();
    if (!candidate.upload)
        candidate.upload =
            std::make_shared<SceneUpload>(*this, tasks, *candidate.document);
    auto& upload = *candidate.upload;
    if (&upload.app != this || &upload.tasks != &tasks)
        throw std::logic_error("Scene upload belongs to another session");
    const auto progress = upload.advance(*candidate.document);
    if (upload.ready())
        return std::nullopt;
    return progress;
}

void App::installScene(PreparedScene& candidate) {
    requireSceneInstall();
    if (!candidate.document)
        throw std::runtime_error("Prepared scene already consumed");
    if (candidate.upload &&
        (&candidate.upload->app != this || !candidate.upload->ready()))
        throw std::runtime_error("Scene upload is not ready for this App");

    // Failed uploads or registrations can leave partial GPU bindings.
    replaceScene(std::move(candidate.document), {}, std::move(candidate.upload));
}

void App::loadScene(const std::string& path) {
    requireSceneInstall();
    const auto file = sceneFile(path);
    std::shared_ptr<Scene::SceneDocument> next;
#ifdef KANGENGINE_USE_USD
    if (sceneExtension(file) != ".kscene") {
        next = Scene::USDSceneIO::read(file);
    } else
#endif
    {
        std::ifstream input(file, std::ios::binary);
        if (!input)
            throw std::runtime_error("Cannot open " + file.string());
        std::ostringstream data;
        data << input.rdbuf();
        next = Scene::SceneArchive::read(data.str(), file.parent_path());
    }

    // Save As protects the original USD layer stack after importing a snapshot.
    replaceScene(std::move(next),
                 sceneExtension(file) == ".kscene" ? file.string() : "");
    if (_sceneAuthoring && _preferences)
        _preferences->rememberFile(file.string());
}

void App::replaceScene(
    std::shared_ptr<Scene::SceneDocument> next, std::string scenePath,
    std::shared_ptr<SceneUpload> upload) {
    Scene::RenderSceneFrame frame;
    std::vector<std::unique_ptr<Backend::Texture>> textures;
    if (upload) {
        frame = std::move(upload->frame);
        textures = std::move(upload->textures);
    } else {
        frame = Scene::RenderSceneDataCollector{}.collect(next->scene, next->resources);
        NativeRenderSystem::validateLights(frame.lighting);
    }

    // Native batches read live material pointers. Upload each source only once.
    _window.makeContextCurrent();
    const auto resolveTexture = [&](Scene::ResourceHandle handle) {
        if (auto* bound = next->resources.texture(handle))
            return bound;
        auto source = next->resources.textureSource(handle);
        auto texture = _renderer.native().createTexture(*source);
        if (!texture)
            throw std::runtime_error("Cannot upload texture " + source->path);
        next->resources.bindTexture(handle, texture.get());
        textures.push_back(std::move(texture));
        return textures.back().get();
    };
    for (const auto& owner : next->materials) {
        auto& slots = owner->textureResources;
        if (slots.empty())
            continue;
        Scene::visitMaterialTextures(
            *owner, [&](auto slot, auto, auto& texture) {
                if (const auto it = slots.find(slot); it != slots.end())
                    texture = resolveTexture(it->second);
            });

        // Resolve the current GPU binding through the catalog when saving.
        slots.clear();
    }
    _sceneDocumentTextures.reserve(_sceneDocumentTextures.size() +
                                   textures.size());

    const auto previous = _sceneRenderSystem.registeredComponents();

    // Keep the manager's address stable for the renderer and Python facade.
    std::swap(_sceneResourceManager, next->resources);
    try {
        registerBuiltinRenderResources();
        Rasterizer::ScopedUploads staged(*getRasterizer(),
                                         upload ? &upload->meshes : nullptr);
        for (const auto& object : frame.objects) {
            auto* prim = next->scene.getPrimAtPath(object.path);
            const auto skin = next->editor.skins.find(object.path);
            if (skin != next->editor.skins.end()) {
                if (!_sceneRenderSystem.registerSkinnedRenderable(
                        prim->getRenderComponent(), prim->getMaterial(),
                        skin->second.source))
                    throw std::runtime_error("Cannot register skin " +
                                             object.path);
            } else if (!_sceneRenderSystem.addRenderable(*prim,
                                                         prim->getMaterial()))
                throw std::runtime_error("Cannot register " + object.path);
        }
        if (!next->editor.skeletons.empty())
            sampleScene(next->scene, next->editor, _sceneRenderSystem,
                        next->editor.timeline ? next->editor.timeline->frame
                                              : 0);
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
    _physicsPreview.stop();
    Scene::ScenePhysicsSystem::detachSubtree(*_scene->getRootPrim());
    _renderer.releaseUnusedSceneBatches();
    releaseSceneDocumentTextures();

    auto oldScene = std::move(_scene);
    auto oldDocument = std::move(_sceneDocument);
    if (_editObserver && oldDocument)
        oldDocument->scene.getRootPrim()->observeEdits(nullptr);
#ifdef KANGENGINE_USE_USD
    // Retired native prim handles can outlive the editor's USD session.
    if (oldDocument)
        oldDocument->usd.reset();
#endif
    next->resources = Scene::SceneResourceManager{};
    _scene = std::shared_ptr<Scene::SceneBackend>(next, &next->scene);
    _sceneDocument = std::move(next);
    _sceneAutoKey = false;
    _timelineFromKeys = false;
    std::move(textures.begin(), textures.end(),
              std::back_inserter(_sceneDocumentTextures));
    _scenePath = std::move(scenePath);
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
