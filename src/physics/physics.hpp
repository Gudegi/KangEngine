///
/// Author Kyungwon Kang, 2025/04
///

#ifndef _PHYSICS_HPP_
#define _PHYSICS_HPP_

#include "PxPhysicsAPI.h"
#include "physics_material.hpp"
#include <fmt/base.h>
#include "utils/types.hpp"
#include <cstdint>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace physx;

namespace KE {

class Articulation;
class D6Joint;
class JointBody;
namespace Asset {
struct ArticulationDesc;
struct RigidDesc;
} // namespace Asset
namespace Scene {
struct MeshData;
class Prim;
class ScenePhysicsSystem;
} // namespace Scene
namespace Physics {
struct CollisionMaterialOverride;
struct PhysicsMaterialDesc;

// Backend-neutral convex part payload. Decomposition tools such as CoACD can
// populate this without depending on PhysX. The current PhysX path cooks a hull
// from vertices; triangle indices are retained for validation, visualization,
// and a future preserve-polygons cooking mode.
struct ConvexMeshPart {
    std::vector<glm::vec3> vertices;
    std::vector<uint32_t> indices;
    glm::vec3 localPosition = glm::vec3(0.0f);
    glm::quat localRotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
};

struct ConvexCookingOptions {
    uint32_t vertexLimit = 255;
    bool gpuCompatible = false;
};

// Reconstruct a render mesh from the exact cooked PhysX convex geometry. The
// shape-local pose is baked into the returned actor/link-local vertices.
std::shared_ptr<Scene::MeshData>
buildConvexCollisionMesh(const physx::PxShape& shape);
} // namespace Physics

struct PhysicsGpuDynamicsConfig {
    uint64_t tempBufferCapacity = 64ull * 1024 * 1024;
    uint32_t maxRigidContactCount = 4u * 1024 * 1024;
    uint32_t maxRigidPatchCount = 512u * 1024;
    uint32_t heapCapacity = 256u * 1024 * 1024;
    uint32_t foundLostPairsCapacity = 4u * 1024 * 1024;
    uint32_t foundLostAggregatePairsCapacity = 32u * 1024 * 1024;
    uint32_t totalAggregatePairsCapacity = 2u * 1024 * 1024;
    uint32_t collisionStackSize = 256u * 1024 * 1024;
    uint32_t maxNumPartitions = 8;
};

struct PhysicsConfig {
    UpAxis upAxis = UpAxis::Y;
    float dt = 1.0f / 60.0f;
    float gravity[3] = {0.0f, -9.81f, 0.0f};
    float friction[3] = {1.0f, 1.0f, 0.0f};
    Physics::MaterialCombineMode frictionCombineMode = Physics::MaterialCombineMode::Min;
    Physics::MaterialCombineMode restitutionCombineMode = Physics::MaterialCombineMode::Average;
    PxSimulationFilterShader filterShader = PxDefaultSimulationFilterShader;
    bool enableContactReports = true;
    bool enableBodyAccelerations = false;
    uint32_t cpuDispatcherThreads = 4;
    // PxSolverType::Enum solverType = PxSolverType::ePGS;
    PxSolverType::Enum solverType = PxSolverType::eTGS;
    float bounceThresholdVelocity = 2.0f;
    float frictionOffsetThreshold = 0.04f;
    float frictionCorrelationDistance = 0.025f;
    bool enableStabilization = false;
    PhysicsGpuDynamicsConfig gpuDynamics;
    bool enableGPU = false;

    static PhysicsConfig yUp() { return {}; }

    static PhysicsConfig zUp() {
        PhysicsConfig c;
        c.upAxis = UpAxis::Z;
        c.gravity[1] = 0.f;
        c.gravity[2] = -9.81f;
        return c;
    }
};

// One entry per reported shape pair. Friction anchors need not coincide
// with normal contact points.
struct ContactPairImpulse {
    const PxActor* actor0;
    const PxActor* actor1;
    PxVec3 normal;
    PxVec3 friction;
};

struct ContactPoint {
    glm::vec3 position = glm::vec3(0.0f);
    glm::vec3 normal = glm::vec3(0.0f);
    glm::vec3 impulse = glm::vec3(0.0f);
    float separation = 0.0f;
    PxActor* actor0 = nullptr;
    PxActor* actor1 = nullptr;

    // Post-step velocity at the contact, actor 0 minus actor 1. Both actors
    // must still be alive when requesting inspection data.
    glm::vec3 relativeVelocity() const;
};

// Held by the viewport only while contact inspection is enabled. The first
// sleepingCount rows are retained samples, never returned by getContacts().
struct ContactDisplayData {
    std::vector<ContactPoint> points;
    size_t sleepingCount = 0;
    float dt = 0;
};

class PhysicsWorld {

  private:
    class ContactReportCallback;

    struct MaterialKey {
        int staticFriction = 0;
        int dynamicFriction = 0;
        int restitution = 0;
        Physics::MaterialCombineMode frictionCombineMode;
        Physics::MaterialCombineMode restitutionCombineMode;

        bool operator==(const MaterialKey& other) const {
            return staticFriction == other.staticFriction &&
                   dynamicFriction == other.dynamicFriction &&
                   restitution == other.restitution &&
                   frictionCombineMode == other.frictionCombineMode &&
                   restitutionCombineMode == other.restitutionCombineMode;
        }
    };

    struct MaterialKeyHash {
        std::size_t operator()(const MaterialKey& key) const {
            const std::size_t a = static_cast<std::size_t>(key.staticFriction);
            const std::size_t b = static_cast<std::size_t>(key.dynamicFriction);
            const std::size_t c = static_cast<std::size_t>(key.restitution);
            return static_cast<std::size_t>(key.frictionCombineMode) ^
                   (static_cast<std::size_t>(key.restitutionCombineMode) << 4) ^
                   a ^ (b + 0x9e3779b9u + (a << 6) + (a >> 2)) ^
                   (c + 0x9e3779b9u + (b << 6) + (b >> 2));
        }
    };

    PxDefaultAllocator _allocator;
    PxDefaultErrorCallback _errorCallback;
    PxFoundation* _foundation = nullptr;
    PxPhysics* _physics = nullptr;
    PxScene* _scene = nullptr;
    PxMaterial* _material = nullptr;
    PxDefaultCpuDispatcher* _dispatcher = nullptr;
    PxCudaContextManager* _cudaContextManager = nullptr;
    std::vector<physx::PxHeightField*> _heightFields;
    std::vector<physx::PxConvexMesh*> _convexMeshes;
    struct CachedConvexMesh {
        std::shared_ptr<const Scene::MeshData> source;
        Physics::ConvexCookingOptions options;
        physx::PxConvexMesh* mesh = nullptr;
    };
    std::vector<CachedConvexMesh> _convexMeshCache;
    struct CachedTriangleMesh {
        std::shared_ptr<const Scene::MeshData> source;
        bool gpuCompatible;
        uint32_t numPrimsPerLeaf;
        float weldTolerance;
        physx::PxTriangleMesh* mesh;
    };
    std::vector<CachedTriangleMesh> _triangleMeshCache;

    float _dt;
    float _contactDt = 0.0f;
    uint64_t _contactRevision = 0;
    UpAxis _upAxis;
    PxVec3 _gravity;
    PxVec3 _friction;
    std::vector<ContactPoint> _contacts;
    std::vector<ContactPairImpulse> _pairImpulses;
    std::weak_ptr<ContactDisplayData> _contactDisplay;
    std::unordered_set<const PxActor*> _groundActors;
    std::unordered_map<MaterialKey, PxMaterial*, MaterialKeyHash>
        _materialCache;
    std::unique_ptr<ContactReportCallback> _contactCallback;
    std::unordered_map<const D6Joint*, std::weak_ptr<D6Joint>> _d6Joints;
    mutable void (*_d6WrenchWarning)(const char*) = nullptr;
    std::shared_ptr<bool> _jointLifetime = std::make_shared<bool>(true);
    std::unique_ptr<Scene::ScenePhysicsSystem> _scenePhysics;
    friend class D6Joint;
    friend class JointBody;
    friend class Articulation;
    void trackD6Joint(const std::shared_ptr<D6Joint>& joint);
    void untrackD6Joint(const D6Joint* joint) noexcept;
    std::weak_ptr<bool> jointLifetime() const { return _jointLifetime; }

    physx::PxMaterial*
    materialForDesc(const Physics::PhysicsMaterialDesc& material);

    physx::PxTriangleMesh* getOrCreateTriangleMesh(
        std::shared_ptr<const Scene::MeshData> mesh, bool gpuCompatible = true,
        uint32_t numPrimsPerLeaf = 4, float weldTolerance = 0.0f);

  public:
    PhysicsWorld(PhysicsConfig config, void (*warn)(const char*) = nullptr);
    ~PhysicsWorld();
    void warnD6WrenchOnce() const;
    Scene::ScenePhysicsSystem& getScenePhysicsSystem();
    PxRigidActor* createRigidFromPrim(const Scene::Prim& prim);
    // Diagnostic count of registered D6 handles, not enabled constraints.
    // Includes handles with deleted endpoints until release/destruction.
    size_t numTrackedD6Joints() const { return _d6Joints.size(); }

    void setDt(float dt) { _dt = dt; }

    void addDefaultGround();
    void registerGroundActor(const PxActor* actor);
    void unregisterGroundActor(const PxActor* actor);
    void clearGroundActors() { _groundActors.clear(); }
    bool isGroundActor(const PxActor* actor) const;
    PxU32 numGroundActors() const {
        return static_cast<PxU32>(_groundActors.size());
    }
    PxU32 numCachedMaterials() const {
        return static_cast<PxU32>(_materialCache.size());
    }

    // PhysX shapes are intentionally created as exclusive per actor/link
    // objects. Per-instance PxShape state (local pose, filter data, contact
    // offsets, material slot) stays local, while heavier resources such as
    // PxMaterial and future cooked collision meshes are shared/cached by
    // PhysicsWorld.
    physx::PxShape*
    createExclusiveShape(physx::PxRigidActor& actor,
                         const physx::PxGeometry& geometry,
                         const Physics::PhysicsMaterialDesc& material);

    // Cook once per shared source mesh/options pair and reuse the heavy PhysX
    // convex resource across exclusive shape instances.
    physx::PxConvexMesh*
    getOrCreateConvexMesh(std::shared_ptr<const Scene::MeshData> mesh,
                          const Physics::ConvexCookingOptions& cooking = {});

    physx::PxRigidDynamic* createDynamicConvexCompound(
        const std::vector<Physics::ConvexMeshPart>& parts, const glm::vec3& pos,
        const glm::quat& rot, float density,
        const Physics::ConvexCookingOptions& cooking,
        const Physics::PhysicsMaterialDesc& material, PxU32 collisionGroup = 0,
        float contactOffset = 0.02f, float restOffset = 0.0f);

    physx::PxRigidStatic* createStaticConvexCompound(
        const std::vector<Physics::ConvexMeshPart>& parts, const glm::vec3& pos,
        const glm::quat& rot, const Physics::ConvexCookingOptions& cooking,
        const Physics::PhysicsMaterialDesc& material, PxU32 collisionGroup = 0,
        float contactOffset = 0.02f, float restOffset = 0.0f,
        bool registerAsGround = false);

    void addBox(float x, float y, float z);
    physx::PxRigidStatic*
    createStaticBox(const glm::vec3& halfExtents, const glm::vec3& pos,
                    const glm::quat& rot = glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
                    bool registerAsGround = true);
    physx::PxRigidStatic* createStaticHeightField(
        const float* heights, int rows, int cols, float horizontalScale,
        const Physics::PhysicsMaterialDesc& material, UpAxis upAxis = UpAxis::Y,
        bool center = true, bool registerAsGround = true);

    physx::PxRigidStatic* createStaticTriangleMesh(
        std::shared_ptr<const Scene::MeshData> mesh, const glm::vec3& position,
        const glm::quat& rotation, const Physics::PhysicsMaterialDesc& material,
        bool gpuCompatible = true, float contactOffset = 0.02f,
        float restOffset = 0.0f, bool registerAsGround = true,
        uint32_t numPrimsPerLeaf = 4, float weldTolerance = 0.0f);
    void removeStaticActor(physx::PxRigidStatic& actor);
    size_t numCachedTriangleMeshes() const { return _triangleMeshCache.size(); }

    physx::PxRigidDynamic*
    createDynamicBox(const glm::vec3& halfExtents, const glm::vec3& pos,
                     const glm::quat& rot = glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
                     float density = 1.0f);

    physx::PxRigidDynamic* createDynamicSphere(
        float radius, const glm::vec3& pos,
        const glm::quat& rot = glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
        float density = 1.0f);

    physx::PxRigidDynamic*
    createDynamicRigid(const Asset::RigidDesc& data,
                       const glm::vec3& pos,
                       const glm::quat& rot = glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
                       float density = 1.0f, PxU32 collisionGroup = 0,
                       float contactOffset = 0.02f, float restOffset = 0.0f,
                       const std::vector<Physics::CollisionMaterialOverride>&
                           materialOverrides = {}, bool kinematic = false);

    physx::PxRigidStatic*
    createStaticRigid(const Asset::RigidDesc& data, const glm::vec3& pos,
                      const glm::quat& rot = glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
                      PxU32 collisionGroup = 0, float contactOffset = 0.02f,
                      float restOffset = 0.0f,
                      const std::vector<Physics::CollisionMaterialOverride>&
                          materialOverrides = {});

    int setRigidCollisionMaterial(physx::PxRigidActor& rigid,
                                  const Physics::PhysicsMaterialDesc& material);

    int setRigidCollisionMaterialOverrides(
        physx::PxRigidActor& rigid, const Asset::RigidDesc& data,
        const std::vector<Physics::CollisionMaterialOverride>& overrides);

    void fecthData();

    void step();

    const std::vector<ContactPoint>& getContacts() const { return _contacts; }
    PxU32 numContacts() const { return static_cast<PxU32>(_contacts.size()); }
    void clearContacts();
    bool hasContactSamples() const {
        return !_contacts.empty() || !_contactDisplay.expired();
    }
    std::vector<PxRigidActor*> inspectionActors() const;
    std::shared_ptr<ContactDisplayData> inspectContacts();
    // Invalidate only pairs involving actors that moved or will be released.
    void discardContacts(const std::unordered_set<const PxActor*>& actors);
    uint64_t contactRevision() const { return _contactRevision; }
    float contactDt() const { return _contactDt; }
    bool contactReportsEnabled() const { return bool(_contactCallback); }
    const std::vector<ContactPairImpulse>& contactPairImpulses() const { return _pairImpulses; }
    std::vector<float> getContactForcesFlat(const Articulation& articulation,
                                            bool groundOnly = false) const;
    std::vector<float>
    getGroundContactForcesFlat(const Articulation& articulation) const {
        return getContactForcesFlat(articulation, true);
    }
    std::vector<float>
    getRigidContactForceFlat(const physx::PxRigidDynamic& rigid,
                             bool groundOnly = false) const;
    std::vector<float>
    getRigidGroundContactForceFlat(const physx::PxRigidDynamic& rigid) const {
        return getRigidContactForceFlat(rigid, true);
    }

    PxU32 numBodyActors() {
        return _scene->getNbActors(PxActorTypeFlag::eRIGID_DYNAMIC);
    }

    UpAxis getUpAxis() const { return _upAxis; }
    PxPhysics* getPhysics() { return _physics; }
    PxMaterial* getMaterial() { return _material; }
    PxMaterial*
    getMaterialForDesc(const Physics::PhysicsMaterialDesc& material) {
        return materialForDesc(material);
    }
    PxScene* getScene() { return _scene; }
    const PxScene* getScene() const { return _scene; }
    // Enable GPU environment filtering only with built-in filter shaders.
    // Custom shaders may allow collisions between different collision groups.
    bool canUseGpuEnvironmentFiltering() const;
    PxCudaContextManager* getCudaContextManager() {
        return _cudaContextManager;
    }
    const PxCudaContextManager* getCudaContextManager() const {
        return _cudaContextManager;
    }
    bool isGpuEnabled() const { return _cudaContextManager != nullptr; }
};

// PhysX > GLM conversion
inline glm::vec3 pxToGlm(const PxVec3& v) { return glm::vec3(v.x, v.y, v.z); }
inline glm::quat pxToGlm(const PxQuat& q) {
    return glm::quat(q.w, q.x, q.y, q.z);
}
inline glm::mat4 pxToMat4(const PxTransform& t) {
    glm::mat4 m = glm::mat4_cast(pxToGlm(t.q));
    m[3] = glm::vec4(pxToGlm(t.p), 1.f);
    return m;
}

inline glm::vec3 pxToVec3(const physx::PxVec3& v) {
    return glm::vec3(v.x, v.y, v.z);
}

inline physx::PxVec3 toPxVec3(const glm::vec3& v) {
    return physx::PxVec3(v.x, v.y, v.z);
}

inline PxTransform toPxTransform(const glm::mat4& pose) {
    const auto q = glm::normalize(glm::quat_cast(pose));
    return PxTransform(toPxVec3(glm::vec3(pose[3])),
                       PxQuat(q.x, q.y, q.z, q.w));
}

} // namespace KE

#endif
