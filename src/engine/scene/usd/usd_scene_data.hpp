#pragma once

// File-local USD identities and conversions shared by the scene codecs.
#ifdef KANGENGINE_USE_USD
#include "usd_scene_io.hpp"
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/attribute.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/quatf.h>
#include <map>
#include <tuple>
#include <stdexcept>

PXR_NAMESPACE_OPEN_SCOPE
class UsdSkelCache;
PXR_NAMESPACE_CLOSE_SCOPE

namespace KE::Scene::USDSceneIO {

// Generated native subset children have no independent USD edit target.
struct LinkedStage {
    pxr::UsdStageRefPtr stage;
    std::map<std::string, pxr::SdfPath> paths;
    // Include dependencies discovered while inactive subtrees were expanded.
    std::set<std::filesystem::path> dependencies;
};

std::set<pxr::SdfPath> restoreLayer(LinkedStage& link, const std::string& text);

glm::mat4 matrix(const pxr::GfMatrix4d& m);
pxr::GfMatrix4d matrix(const glm::mat4& m);
void readTimeline(const pxr::UsdPrim& world, SceneDocument& doc);
void writeTimeline(const pxr::UsdPrim& world, const SceneTimeline& timeline);
void readTrack(const pxr::UsdPrim& source, Prim& target,
               SceneEditorState& editor);
void writeTrack(const pxr::UsdPrim& target, const SceneTimeline::Track& track,
                int frame);

inline glm::vec3 vector(const pxr::GfVec3f& v) { return {v[0], v[1], v[2]}; }
inline pxr::GfVec3f vector(glm::vec3 v) { return {v.x, v.y, v.z}; }

[[noreturn]] inline void reject(const pxr::UsdPrim& prim,
                                const std::string& reason) {
    throw std::invalid_argument(prim.GetPath().GetString() + ": " + reason);
}

template <class T> T value(const pxr::UsdAttribute& attr, T fallback) {
    if (!attr || !attr.HasValue())
        return fallback;
    if (!attr.Get(&fallback))
        throw std::invalid_argument(attr.GetPath().GetString() +
                                    ": invalid attribute");
    return fallback;
}

template <class T>
void custom(const pxr::UsdPrim& prim, const char* name,
            const pxr::SdfValueTypeName& type, const T& data) {
    if (!prim.CreateAttribute(pxr::TfToken(name), type, true).Set(data))
        reject(prim, std::string("cannot write ") + name);
}

struct MaterialBinding {
    Material* material = nullptr;
    AlphaMode mode = AlphaMode::Opaque;
    float cutoff = 0.5f;
};

struct Importer {
    SceneDocument& doc;
    std::map<std::string, ResourceHandle> meshes;
    std::map<pxr::SdfPath, MaterialBinding> materials;
    std::map<std::tuple<std::string, bool, bool>, ResourceHandle> textures;

    std::shared_ptr<pxr::UsdSkelCache> skelCache;
    std::set<pxr::SdfPath> inactiveRigPrims;
    std::map<std::string, std::string> skeletonPaths;
    std::set<pxr::SdfPath> animations, boundAnimations;

    void readSkeletonRoot(const pxr::UsdPrim& source, Prim& target);
    void readSkeleton(const pxr::UsdPrim& source, Prim& target);
    SceneSkin readSkin(const pxr::UsdPrim& source, size_t points);
    void resolveSkeletons();

    void readChildren(const pxr::UsdPrim& parent, Prim& target,
                      const pxr::UsdPrim& embedded = {});
    Prim* readMesh(const pxr::UsdPrim& source, Prim& parent,
                   const std::string& name,
                   const std::vector<pxr::UsdAttribute>& attributes);
    MaterialBinding readMaterial(const pxr::UsdPrim& source);
};

struct Exporter {
    const SceneResourceManager& resources;
    pxr::UsdStageRefPtr stage;
    std::filesystem::path directory;
    const SceneEditorState& editor;
    std::map<std::string, pxr::UsdPrim> rigPrims;
    std::map<ResourceHandle, pxr::SdfPath> meshes;
    // USD stores the mesh's alpha policy on the bound surface.
    std::map<std::tuple<ResourceHandle, AlphaMode, float>, pxr::SdfPath>
        materials;
    std::map<ResourceHandle, std::string> textures;
    std::map<std::string, std::string> lightTextures;
    std::vector<pxr::UsdPrim> inactive;

    void writeSkeletons();
    void writeChildren(const Prim& parent, const pxr::UsdPrim& target);
    pxr::UsdPrim writeMesh(const Prim& source, const pxr::SdfPath& path);
    pxr::UsdPrim writeLight(const Prim& source, const pxr::SdfPath& path);
    std::string stageTexture(const TextureSourceResource& source);
    void bindMaterial(const SceneResourceManager::Entry& entry,
                      const pxr::UsdPrim& target, AlphaMode mode, float cutoff);
};

void readCamera(const pxr::UsdPrim& source, Prim& target);
void readRigidBody(const pxr::UsdPrim& source, Prim& target);
void writeRigidBody(const Prim& source, const pxr::UsdPrim& target);
void readArticulation(const pxr::UsdPrim& source, Prim& target);
void writeArticulation(const ArticulationComponent& source,
                       const pxr::UsdPrim& target);
void readLight(const pxr::UsdPrim& source, Prim& target,
               glm::vec3 direction = {0, 0, -1});
pxr::UsdPrim writeCamera(const Prim& source, const pxr::UsdStageRefPtr& stage,
                         const pxr::SdfPath& path);

} // namespace KE::Scene::USDSceneIO
#endif
