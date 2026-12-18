#include "physics.hpp"
#include "engine/scene/component/scene_physics_system.hpp"
#include "material_utils.hpp"
#include "d6_joint.hpp"
#include "PxBroadPhase.h"
#include "PxSceneDesc.h"
#include "asset/articulation_desc.hpp"
#include "asset/rigid_desc.hpp"
#include "articulation.hpp"
#include "collision_material_overrides.hpp"
#include "physics/physx_compat.hpp"
#include <cooking/PxCooking.h>
#if PX_SUPPORT_GPU_PHYSX
#include "gpu/PxGpu.h"
#endif
#ifdef KANGENGINE_USE_CUDA
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#endif
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>
namespace KE {

namespace {

PxTransform rigidFromToPose(const Eigen::Vector3f& from,
                            const Eigen::Vector3f& to) {
    Eigen::Vector3f mid = (from + to) * 0.5f;
    Eigen::Vector3f dir = to - from;
    float len = dir.norm();
    if (len < 1e-6f)
        return PxTransform(PxVec3(mid.x(), mid.y(), mid.z()));
    Eigen::Quaternionf q =
        Eigen::Quaternionf::FromTwoVectors(Eigen::Vector3f::UnitX(), dir / len);
    return PxTransform(PxVec3(mid.x(), mid.y(), mid.z()),
                       PxQuat(q.x(), q.y(), q.z(), q.w()));
}

PxQuat rigidMjcfShapeRot(const Eigen::Quaternionf& mjcfQuat) {
    Eigen::Vector3f axis = mjcfQuat * Eigen::Vector3f::UnitZ();
    Eigen::Quaternionf q =
        Eigen::Quaternionf::FromTwoVectors(Eigen::Vector3f::UnitX(), axis);
    return PxQuat(q.x(), q.y(), q.z(), q.w());
}

void applyRigidContactOffsets(PxShape* shape, float contactOffset,
                              float restOffset) {
    if (!shape)
        return;
    shape->setRestOffset(restOffset);
    shape->setContactOffset(std::max(contactOffset, restOffset + 1e-4f));
}

void setRigidCollisionFilterData(PxRigidActor* actor, PxU32 collisionGroup) {
    if (!actor || collisionGroup == 0)
        return;

    PxFilterData filterData;
    filterData.word2 = collisionGroup;
    filterData.word3 = 1;

    const PxU32 numShapes = actor->getNbShapes();
    std::vector<PxShape*> shapes(numShapes);
    actor->getShapes(shapes.data(), numShapes);
    for (PxShape* shape : shapes) {
        if (!shape)
            continue;
        shape->setSimulationFilterData(filterData);
        shape->setQueryFilterData(filterData);
    }
}

PxTransform heightFieldPose(int rows, int cols, float horizontalScale,
                            UpAxis upAxis, bool center) {
    const float originX =
        center ? (static_cast<float>(cols - 1) * 0.5f * horizontalScale) : 0.f;
    const float originZ =
        center ? (static_cast<float>(rows - 1) * 0.5f * horizontalScale) : 0.f;

    if (upAxis == UpAxis::Z) {
        // PhysX heightfields are local Y-up. Rotate local Y to world Z, then
        // reverse the row/column mapping below so source rows still increase
        // along positive world Y like heightFieldToMesh(..., UpAxis::Z).
        return PxTransform(
            PxVec3(-originX,
                   (static_cast<float>(rows - 1) * horizontalScale) - originZ,
                   0.f),
            PxQuat(PxHalfPi, PxVec3(1.f, 0.f, 0.f)));
    }

    return PxTransform(PxVec3(-originX, 0.f, -originZ));
}

std::vector<PxHeightFieldSample> makeHeightFieldSamples(const float* heights,
                                                        int rows, int cols,
                                                        UpAxis upAxis,
                                                        float& outHeightScale) {
    float maxAbsHeight = 0.f;
    const size_t count = size_t(rows) * size_t(cols);
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(heights[i]))
            throw std::invalid_argument("heightfield heights must be finite");
        maxAbsHeight = std::max(maxAbsHeight, std::abs(heights[i]));
    }

    outHeightScale = maxAbsHeight > 1e-6f
                         ? maxAbsHeight / static_cast<float>(
                                              std::numeric_limits<PxI16>::max())
                         : 1.0f;
    outHeightScale = std::max(outHeightScale, PX_MIN_HEIGHTFIELD_Y_SCALE);

    // PhysX local X is sample row and local Z is sample column. KangEngine
    // height grids are source row-major where col is X and row is horizontal Z
    // (or Y in Z-up mode), so we transpose into PhysX's row/column convention.
    const int hfRows = cols;
    const int hfCols = rows;
    std::vector<PxHeightFieldSample> samples(static_cast<size_t>(hfRows) *
                                             static_cast<size_t>(hfCols));

    for (int srcRow = 0; srcRow < rows; ++srcRow) {
        for (int srcCol = 0; srcCol < cols; ++srcCol) {
            const int hfRow = srcCol;
            const int hfCol =
                (upAxis == UpAxis::Z) ? (rows - 1 - srcRow) : srcRow;
            auto& sample = samples[size_t(hfRow) * size_t(hfCols) + size_t(hfCol)];
            const float h = heights[size_t(srcRow) * size_t(cols) + size_t(srcCol)];
            const float scaled = h / outHeightScale;
            sample.height = static_cast<PxI16>(std::clamp(
                std::lround(scaled),
                static_cast<long>(std::numeric_limits<PxI16>::min()),
                static_cast<long>(std::numeric_limits<PxI16>::max())));
            sample.materialIndex0 = 0;
            sample.materialIndex1 = 0;
            sample.clearTessFlag();
        }
    }
    return samples;
}

#ifdef KANGENGINE_USE_CUDA
void checkCudaRuntime(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(result));
}

CUcontext getCurrentCudaDriverContext() {
    using CuCtxGetCurrentFn = CUresult (*)(CUcontext*);
    void* libcuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!libcuda)
        throw std::runtime_error("failed to dlopen libcuda.so.1");
    auto* cuCtxGetCurrent =
        reinterpret_cast<CuCtxGetCurrentFn>(dlsym(libcuda, "cuCtxGetCurrent"));
    if (!cuCtxGetCurrent)
        throw std::runtime_error("failed to find cuCtxGetCurrent");

    CUcontext context = nullptr;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context)
        throw std::runtime_error("failed to get current CUDA context");
    return context;
}
#endif

} // namespace

std::shared_ptr<Scene::MeshData>
Physics::buildConvexCollisionMesh(const PxShape& shape) {
    const PxGeometryHolder holder = shape.getGeometry();
    if (holder.getType() != PxGeometryType::eCONVEXMESH)
        return nullptr;

    const PxConvexMeshGeometry& geometry = holder.convexMesh();
    const PxConvexMesh* convex = geometry.convexMesh;
    if (!convex)
        return nullptr;

    auto mesh = std::make_shared<Scene::MeshData>();
    const PxVec3* vertices = convex->getVertices();
    const PxU8* indices = convex->getIndexBuffer();
    const PxTransform localPose = shape.getLocalPose();
    auto actorLocalVertex = [&](PxU8 index) {
        return localPose.transform(geometry.scale.transform(vertices[index]));
    };

    for (PxU32 polygonIndex = 0; polygonIndex < convex->getNbPolygons();
         ++polygonIndex) {
        PxHullPolygon polygon;
        if (!convex->getPolygonData(polygonIndex, polygon) ||
            polygon.mNbVerts < 3)
            continue;
        const PxU8* polygonIndices = indices + polygon.mIndexBase;
        const PxVec3 p0 = actorLocalVertex(polygonIndices[0]);
        for (PxU32 corner = 1; corner + 1 < polygon.mNbVerts; ++corner) {
            const PxVec3 p1 = actorLocalVertex(polygonIndices[corner]);
            const PxVec3 p2 = actorLocalVertex(polygonIndices[corner + 1]);
            PxVec3 normal = (p1 - p0).cross(p2 - p0);
            normal.normalizeSafe();
            const unsigned int base =
                static_cast<unsigned int>(mesh->vertices.size());
            for (const PxVec3& point : {p0, p1, p2}) {
                mesh->vertices.emplace_back(point.x, point.y, point.z);
                mesh->normals.emplace_back(normal.x, normal.y, normal.z);
                mesh->uvs.emplace_back(0.0f);
            }
            mesh->indices.push_back(base);
            mesh->indices.push_back(base + 1);
            mesh->indices.push_back(base + 2);
        }
    }
    return mesh;
}

static PxFilterFlags
kangFilterShader(PxFilterObjectAttributes attributes0, PxFilterData filterData0,
                 PxFilterObjectAttributes attributes1, PxFilterData filterData1,
                 PxPairFlags& pairFlags, const void* constantBlock,
                 PxU32 constantBlockSize) {
    PxFilterFlags flags = PxDefaultSimulationFilterShader(
        attributes0, filterData0, attributes1, filterData1, pairFlags,
        constantBlock, constantBlockSize);

    if (filterData0.word3 != 0 && filterData1.word3 != 0 &&
        filterData0.word2 != filterData1.word2) {
        return PxFilterFlag::eSUPPRESS;
    }

    return flags;
}

static PxFilterFlags
contactReportFilterShader(PxFilterObjectAttributes attributes0,
                          PxFilterData filterData0,
                          PxFilterObjectAttributes attributes1,
                          PxFilterData filterData1, PxPairFlags& pairFlags,
                          const void* constantBlock, PxU32 constantBlockSize) {
    PxFilterFlags flags =
        kangFilterShader(attributes0, filterData0, attributes1, filterData1,
                         pairFlags, constantBlock, constantBlockSize);
    if (flags & PxFilterFlag::eSUPPRESS)
        return flags;

    pairFlags |= PxPairFlag::eNOTIFY_TOUCH_FOUND |
                 PxPairFlag::eNOTIFY_TOUCH_PERSISTS |
                 PxPairFlag::eNOTIFY_CONTACT_POINTS;
    return flags;
}

glm::vec3 ContactPoint::relativeVelocity() const {
    const PxVec3 point(position.x, position.y, position.z);
    PxVec3 velocity(0.f);
    if (auto* body = actor0->is<PxRigidBody>())
        velocity += PxRigidBodyExt::getVelocityAtPos(*body, point);
    if (auto* body = actor1->is<PxRigidBody>())
        velocity -= PxRigidBodyExt::getVelocityAtPos(*body, point);
    return pxToGlm(velocity);
}

class PhysicsWorld::ContactReportCallback : public PxSimulationEventCallback {
  public:
    explicit ContactReportCallback(std::vector<ContactPoint>& contacts)
        : _contacts(contacts) {}

    void onConstraintBreak(PxConstraintInfo* constraints,
                           PxU32 count) override {
        PX_UNUSED(constraints);
        PX_UNUSED(count);
    }
    void onWake(PxActor** actors, PxU32 count) override {
        PX_UNUSED(actors);
        PX_UNUSED(count);
    }
    void onSleep(PxActor** actors, PxU32 count) override {
        PX_UNUSED(actors);
        PX_UNUSED(count);
    }
    void onTrigger(PxTriggerPair* pairs, PxU32 count) override {
        PX_UNUSED(pairs);
        PX_UNUSED(count);
    }
    void onAdvance(const PxRigidBody* const* bodyBuffer,
                   const PxTransform* poseBuffer, const PxU32 count) override {
        PX_UNUSED(bodyBuffer);
        PX_UNUSED(poseBuffer);
        PX_UNUSED(count);
    }

    void onContact(const PxContactPairHeader& pairHeader,
                   const PxContactPair* pairs, PxU32 nbPairs) override {
        std::vector<PxContactPairPoint> contactPoints;

        for (PxU32 i = 0; i < nbPairs; ++i) {
            const PxU32 contactCount = pairs[i].contactCount;
            if (contactCount == 0)
                continue;

            contactPoints.resize(contactCount);
            pairs[i].extractContacts(contactPoints.data(), contactCount);

            for (PxU32 j = 0; j < contactCount; ++j) {
                const PxContactPairPoint& p = contactPoints[j];
                ContactPoint contact;
                contact.position = pxToGlm(p.position);
                contact.normal = pxToGlm(p.normal);
                contact.impulse = pxToGlm(p.impulse);
                contact.separation = p.separation;
                contact.actor0 = pairHeader.actors[0];
                contact.actor1 = pairHeader.actors[1];
                _contacts.push_back(contact);
            }
        }
    }

  private:
    std::vector<ContactPoint>& _contacts;
};

PhysicsWorld::PhysicsWorld(PhysicsConfig config) {
    Physics::validateMaterial({
        config.friction[0], config.friction[1], config.friction[2],
        config.frictionCombineMode, config.restitutionCombineMode});
    _dt = config.dt;
    _upAxis = config.upAxis;
    _gravity = PxVec3(config.gravity[0], config.gravity[1], config.gravity[2]);
    _friction =
        PxVec3(config.friction[0], config.friction[1], config.friction[2]);

    _foundation =
        PxCreateFoundation(PX_PHYSICS_VERSION, _allocator, _errorCallback);
    // PhysX permits one foundation per process. A borrowed scene system
    // can keep the previous world and its allocator alive.
    if (!_foundation)
        throw std::runtime_error(
            "Could not create PhysX foundation. Release the previous "
            "PhysicsWorld and its scene physics system before creating "
            "another.");
    _physics = PxCreatePhysics(PX_PHYSICS_VERSION, *_foundation,
                               PxTolerancesScale(), true);
    if (!_physics) {
        _foundation->release();
        throw std::runtime_error("Could not initialize PhysX");
    }
    PxInitExtensions(*_physics, nullptr);

    PxSceneDesc sceneDesc(_physics->getTolerancesScale());
    sceneDesc.gravity = _gravity;
    _dispatcher = PxDefaultCpuDispatcherCreate(config.cpuDispatcherThreads);
    sceneDesc.cpuDispatcher = _dispatcher;
    sceneDesc.filterShader = config.filterShader;
    if (config.filterShader == PxDefaultSimulationFilterShader)
        sceneDesc.filterShader = kangFilterShader;
    if (config.enableContactReports) {
        _contactCallback = std::make_unique<ContactReportCallback>(_contacts);
        sceneDesc.simulationEventCallback = _contactCallback.get();
        if (config.filterShader == PxDefaultSimulationFilterShader)
            sceneDesc.filterShader = contactReportFilterShader;
    }
    sceneDesc.solverType = config.solverType;
    sceneDesc.bounceThresholdVelocity = config.bounceThresholdVelocity;
    sceneDesc.frictionOffsetThreshold = config.frictionOffsetThreshold;
    sceneDesc.frictionCorrelationDistance = config.frictionCorrelationDistance;
    if (config.enableStabilization) {
        sceneDesc.flags |= PxSceneFlag::eENABLE_STABILIZATION;
    }
#ifdef KANGENGINE_HAS_PHYSX_DIRECT_GPU_API
    if (config.enableBodyAccelerations) {
        sceneDesc.flags |= PxSceneFlag::eENABLE_BODY_ACCELERATIONS;
    }
#endif
    if (config.enableGPU) {
#if !PX_SUPPORT_GPU_PHYSX
        fmt::print(
            "PhysX GPU is not available on this platform; using CPU PhysX.\n");
#else
        PxCudaContextManagerDesc cudaContextManagerDesc;
#ifdef KANGENGINE_USE_CUDA
        checkCudaRuntime(cudaSetDevice(0), "cudaSetDevice");
        // Force the CUDA runtime context to exist, then give
        // that exact driver context to PhysX instead of letting PhysX make one.
        checkCudaRuntime(cudaFree(nullptr), "cudaFree(0)");
        CUcontext cudaContext = getCurrentCudaDriverContext();
        cudaContextManagerDesc.ctx = &cudaContext;
#endif
        _cudaContextManager = PxCreateCudaContextManager(
            *_foundation, cudaContextManagerDesc, PxGetProfilerCallback());
        if (_cudaContextManager && !_cudaContextManager->contextIsValid()) {
            _cudaContextManager->release();
            _cudaContextManager = nullptr;
        }
        if (_cudaContextManager) {
            sceneDesc.cudaContextManager = _cudaContextManager;
            sceneDesc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
            sceneDesc.flags |= PxSceneFlag::eENABLE_PCM;
            sceneDesc.gpuDynamicsConfig.tempBufferCapacity =
                config.gpuDynamics.tempBufferCapacity;
            sceneDesc.gpuDynamicsConfig.maxRigidContactCount =
                config.gpuDynamics.maxRigidContactCount;
            sceneDesc.gpuDynamicsConfig.maxRigidPatchCount =
                config.gpuDynamics.maxRigidPatchCount;
            sceneDesc.gpuDynamicsConfig.heapCapacity =
                config.gpuDynamics.heapCapacity;
            sceneDesc.gpuDynamicsConfig.foundLostPairsCapacity =
                config.gpuDynamics.foundLostPairsCapacity;
            sceneDesc.gpuDynamicsConfig.foundLostAggregatePairsCapacity =
                config.gpuDynamics.foundLostAggregatePairsCapacity;
            sceneDesc.gpuDynamicsConfig.totalAggregatePairsCapacity =
                config.gpuDynamics.totalAggregatePairsCapacity;
            sceneDesc.gpuDynamicsConfig.collisionStackSize =
                config.gpuDynamics.collisionStackSize;
            sceneDesc.gpuMaxNumPartitions = config.gpuDynamics.maxNumPartitions;
#ifdef KANGENGINE_HAS_PHYSX_DIRECT_GPU_API
            sceneDesc.flags |= PxSceneFlag::eENABLE_DIRECT_GPU_API;
#endif
            sceneDesc.broadPhaseType = PxBroadPhaseType::eGPU;
            fmt::print("PhysX GPU is enabled (broadphase: gpu, compute: {}).\n",
                       sceneDesc.gpuComputeVersion);
        } else {
            fmt::print(
                "Failed to initialize PhysX CUDA context; using CPU PhysX.\n");
        }
#endif
    }

    _scene = _physics->createScene(sceneDesc);

    _material = _physics->createMaterial(
        _friction[0], _friction[1],
        _friction[2]); // staticFriction, dynamicFriction, restitution
    _material->setFrictionCombineMode(Physics::toPhysX(config.frictionCombineMode));
    _material->setRestitutionCombineMode(Physics::toPhysX(config.restitutionCombineMode));
    fmt::print("PhysX is initialized.\n");
}

void PhysicsWorld::trackD6Joint(const std::shared_ptr<D6Joint>& joint) {
    _d6Joints.emplace(joint.get(), joint);
}

void PhysicsWorld::untrackD6Joint(const D6Joint* joint) noexcept {
    _d6Joints.erase(joint);
}

PhysicsWorld::~PhysicsWorld() {
    // No contact snapshot needs to survive teardown of the entire world.
    _contacts.clear();
    _scenePhysics.reset();
    // Remove each entry before release(), which also unregisters itself.
    while (!_d6Joints.empty()) {
        auto it = _d6Joints.begin();
        auto joint = it->second.lock();
        _d6Joints.erase(it);
        if (joint) joint->release();
    }
    *_jointLifetime = false;
    if (_scene)
        _scene->release();
    if (_dispatcher)
        _dispatcher->release();
#if PX_SUPPORT_GPU_PHYSX
    if (_cudaContextManager)
        _cudaContextManager->release();
#endif
    if (_material)
        _material->release();
    for (auto* heightField : _heightFields) {
        if (heightField)
            heightField->release();
    }
    _heightFields.clear();
    for (const auto& cached : _triangleMeshCache)
        cached.mesh->release();
    _triangleMeshCache.clear();
    for (auto* convexMesh : _convexMeshes) {
        if (convexMesh)
            convexMesh->release();
    }
    _convexMeshes.clear();
    _convexMeshCache.clear();
    for (auto& [key, material] : _materialCache) {
        PX_UNUSED(key);
        if (material)
            material->release();
    }
    _materialCache.clear();
    _contactCallback.reset();
    PxCloseExtensions();
    if (_physics)
        _physics->release();
    if (_foundation)
        _foundation->release();
};

PxMaterial*
PhysicsWorld::materialForDesc(const Physics::PhysicsMaterialDesc& material) {
    Physics::validateMaterial(material);
    if (!_physics)
        return _material;
    if (std::abs(material.staticFriction - _friction.x) <= 1e-6f &&
        std::abs(material.dynamicFriction - _friction.y) <= 1e-6f &&
        std::abs(material.restitution - _friction.z) <= 1e-6f &&
        Physics::toPhysX(material.frictionCombineMode) == _material->getFrictionCombineMode() &&
        Physics::toPhysX(material.restitutionCombineMode) == _material->getRestitutionCombineMode())
        return _material;

    auto quantize = [](float value) {
        return static_cast<int>(std::round(static_cast<double>(value) * 10000.0));
    };
    const MaterialKey key{quantize(material.staticFriction),
                          quantize(material.dynamicFriction),
                          quantize(material.restitution),
                          material.frictionCombineMode,
                          material.restitutionCombineMode};
    auto it = _materialCache.find(key);
    if (it != _materialCache.end())
        return it->second;

    PxMaterial* created = _physics->createMaterial(material.staticFriction,
                                                   material.dynamicFriction,
                                                   material.restitution);
    if (!created)
        throw std::runtime_error("PhysX material creation failed");
    created->setFrictionCombineMode(Physics::toPhysX(material.frictionCombineMode));
    created->setRestitutionCombineMode(Physics::toPhysX(material.restitutionCombineMode));
    _materialCache.emplace(key, created);
    return created;
}

PxShape* PhysicsWorld::createExclusiveShape(
    PxRigidActor& actor, const PxGeometry& geometry,
    const Physics::PhysicsMaterialDesc& material) {
    PxMaterial* shapeMat = materialForDesc(material);
    return PxRigidActorExt::createExclusiveShape(actor, geometry, *shapeMat);
}

namespace {

std::vector<PxConvexMesh*>
cookConvexParts(PxPhysics& physics,
                const std::vector<Physics::ConvexMeshPart>& parts,
                const Physics::ConvexCookingOptions& options) {
    if (parts.empty())
        throw std::invalid_argument(
            "create convex compound requires at least one part");
    if (options.vertexLimit < 8 || options.vertexLimit > 255)
        throw std::invalid_argument("convex vertex_limit must be in [8, 255]");
    if (options.gpuCompatible && options.vertexLimit > 64)
        throw std::invalid_argument(
            "GPU-compatible convex vertex_limit must be <= 64");

    PxCookingParams params(physics.getTolerancesScale());
    params.buildGPUData = options.gpuCompatible;

    std::vector<PxConvexMesh*> meshes;
    meshes.reserve(parts.size());
    try {
        for (std::size_t partIndex = 0; partIndex < parts.size(); ++partIndex) {
            const auto& part = parts[partIndex];
            if (part.vertices.size() < 4) {
                throw std::invalid_argument("convex part " +
                                            std::to_string(partIndex) +
                                            " requires at least four vertices");
            }
            if (!part.indices.empty()) {
                if (part.indices.size() % 3 != 0)
                    throw std::invalid_argument(
                        "convex part " + std::to_string(partIndex) +
                        " indices must contain triangles");
                for (uint32_t index : part.indices) {
                    if (index >= part.vertices.size())
                        throw std::invalid_argument(
                            "convex part " + std::to_string(partIndex) +
                            " contains an out-of-range index");
                }
            }

            std::vector<PxVec3> points;
            points.reserve(part.vertices.size());
            for (const glm::vec3& vertex : part.vertices) {
                if (!std::isfinite(vertex.x) || !std::isfinite(vertex.y) ||
                    !std::isfinite(vertex.z)) {
                    throw std::invalid_argument(
                        "convex part " + std::to_string(partIndex) +
                        " contains a non-finite vertex");
                }
                points.emplace_back(vertex.x, vertex.y, vertex.z);
            }

            PxConvexMeshDesc desc;
            desc.points.data = points.data();
            desc.points.count = static_cast<PxU32>(points.size());
            desc.points.stride = sizeof(PxVec3);
            desc.vertexLimit = static_cast<PxU16>(options.vertexLimit);
            desc.polygonLimit = options.gpuCompatible ? 64 : 255;
            desc.flags = PxConvexFlag::eCOMPUTE_CONVEX;

            PxConvexMesh* mesh = PxCreateConvexMesh(
                params, desc, physics.getPhysicsInsertionCallback());
            if (!mesh) {
                throw std::runtime_error("PhysX failed to cook convex part " +
                                         std::to_string(partIndex));
            }
            if (options.gpuCompatible && !mesh->isGpuCompatible()) {
                mesh->release();
                throw std::runtime_error("PhysX convex part is not GPU compatible: " +
                                         std::to_string(partIndex));
            }
            meshes.push_back(mesh);
        }
    } catch (...) {
        for (PxConvexMesh* mesh : meshes)
            mesh->release();
        throw;
    }
    return meshes;
}

bool attachConvexParts(PhysicsWorld& world, PxRigidActor& actor,
                       const std::vector<Physics::ConvexMeshPart>& parts,
                       const std::vector<PxConvexMesh*>& meshes,
                       const Physics::PhysicsMaterialDesc& material,
                       float contactOffset, float restOffset) {
    for (std::size_t i = 0; i < parts.size(); ++i) {
        PxShape* shape = world.createExclusiveShape(
            actor, PxConvexMeshGeometry(meshes[i]), material);
        if (!shape)
            return false;
        const auto& part = parts[i];
        shape->setLocalPose(
            PxTransform(PxVec3(part.localPosition.x, part.localPosition.y,
                               part.localPosition.z),
                        PxQuat(part.localRotation.x, part.localRotation.y,
                               part.localRotation.z, part.localRotation.w)));
        applyRigidContactOffsets(shape, contactOffset, restOffset);
    }
    return true;
}

void releaseConvexMeshes(std::vector<PxConvexMesh*>& meshes) {
    for (PxConvexMesh* mesh : meshes)
        mesh->release();
    meshes.clear();
}

} // namespace

PxConvexMesh* PhysicsWorld::getOrCreateConvexMesh(
    std::shared_ptr<const Scene::MeshData> mesh,
    const Physics::ConvexCookingOptions& cooking) {
    if (!mesh)
        throw std::invalid_argument("convex collision mesh is null");

    for (const CachedConvexMesh& cached : _convexMeshCache) {
        if (cached.source.get() == mesh.get() &&
            cached.options.vertexLimit == cooking.vertexLimit &&
            cached.options.gpuCompatible == cooking.gpuCompatible) {
            return cached.mesh;
        }
    }

    Physics::ConvexMeshPart part;
    part.vertices = mesh->vertices;
    part.indices.assign(mesh->indices.begin(), mesh->indices.end());
    auto cooked = cookConvexParts(*_physics, {part}, cooking);
    PxConvexMesh* result = cooked.front();
    _convexMeshes.push_back(result);
    _convexMeshCache.push_back({std::move(mesh), cooking, result});
    return result;
}

PxRigidDynamic* PhysicsWorld::createDynamicConvexCompound(
    const std::vector<Physics::ConvexMeshPart>& parts, const glm::vec3& pos,
    const glm::quat& rot, float density,
    const Physics::ConvexCookingOptions& cooking,
    const Physics::PhysicsMaterialDesc& material, PxU32 collisionGroup,
    float contactOffset, float restOffset) {
    std::vector<PxConvexMesh*> meshes =
        cookConvexParts(*_physics, parts, cooking);
    PxRigidDynamic* actor = _physics->createRigidDynamic(PxTransform(
        PxVec3(pos.x, pos.y, pos.z), PxQuat(rot.x, rot.y, rot.z, rot.w)));
    if (!actor || !attachConvexParts(*this, *actor, parts, meshes, material,
                                     contactOffset, restOffset)) {
        if (actor)
            actor->release();
        releaseConvexMeshes(meshes);
        return nullptr;
    }

    PxRigidBodyExt::updateMassAndInertia(*actor, density);
    setRigidCollisionFilterData(actor, collisionGroup);
    _scene->addActor(*actor);
    _convexMeshes.insert(_convexMeshes.end(), meshes.begin(), meshes.end());
    return actor;
}

PxRigidStatic* PhysicsWorld::createStaticConvexCompound(
    const std::vector<Physics::ConvexMeshPart>& parts, const glm::vec3& pos,
    const glm::quat& rot, const Physics::ConvexCookingOptions& cooking,
    const Physics::PhysicsMaterialDesc& material, PxU32 collisionGroup,
    float contactOffset, float restOffset, bool registerAsGround) {
    std::vector<PxConvexMesh*> meshes =
        cookConvexParts(*_physics, parts, cooking);
    PxRigidStatic* actor = _physics->createRigidStatic(PxTransform(
        PxVec3(pos.x, pos.y, pos.z), PxQuat(rot.x, rot.y, rot.z, rot.w)));
    if (!actor || !attachConvexParts(*this, *actor, parts, meshes, material,
                                     contactOffset, restOffset)) {
        if (actor)
            actor->release();
        releaseConvexMeshes(meshes);
        return nullptr;
    }

    setRigidCollisionFilterData(actor, collisionGroup);
    _scene->addActor(*actor);
    if (registerAsGround)
        registerGroundActor(actor);
    _convexMeshes.insert(_convexMeshes.end(), meshes.begin(), meshes.end());
    return actor;
}

bool PhysicsWorld::canUseGpuEnvironmentFiltering() const {
    const auto shader = _scene->getFilterShader();
    return _scene->getBroadPhaseType() == PxBroadPhaseType::eGPU &&
           (shader == kangFilterShader || shader == contactReportFilterShader);
}

std::vector<PxRigidActor*> PhysicsWorld::inspectionActors() const {
    const auto flags =
        PxActorTypeFlag::eRIGID_STATIC | PxActorTypeFlag::eRIGID_DYNAMIC;
    std::vector<PxActor*> actors(_scene->getNbActors(flags));
    _scene->getActors(flags, actors.data(), static_cast<PxU32>(actors.size()));
    std::vector<PxRigidActor*> result;
    for (auto* actor : actors)
        result.push_back(static_cast<PxRigidActor*>(actor));

    std::vector<PxArticulationReducedCoordinate*> articulations(
        _scene->getNbArticulations());
    _scene->getArticulations(articulations.data(),
                            static_cast<PxU32>(articulations.size()));
    for (auto* articulation : articulations) {
        std::vector<PxArticulationLink*> links(articulation->getNbLinks());
        articulation->getLinks(links.data(), static_cast<PxU32>(links.size()));
        result.insert(result.end(), links.begin(), links.end());
    }
    return result;
}

std::shared_ptr<ContactDisplayData> PhysicsWorld::inspectContacts() {
    if (isGpuEnabled())
        throw std::runtime_error("GPU contact inspection requires PhysicsGpuSystem");

    auto display = _contactDisplay.lock();
    if (!display) {
        display = std::make_shared<ContactDisplayData>();
        _contactDisplay = display;
    }
    auto& points = display->points;
    if (points.empty() && _contacts.empty()) {
        display->sleepingCount = 0;
        return display;
    }

    // Non-owning endpoints may have been released between rendered frames.
    const auto actors = inspectionActors();
    const std::unordered_set<const PxActor*> alive(actors.begin(), actors.end());
    const auto valid = [&](const ContactPoint& c) {
        return alive.count(c.actor0) && alive.count(c.actor1);
    };
    if (!points.empty()) {
        // A fresh report replaces the old manifold. A shared static floor must
        // not evict other sleeping bodies that rest on it.
        std::unordered_set<const PxActor*> reporting;
        for (const auto& c : _contacts) {
            reporting.insert(c.actor0);
            reporting.insert(c.actor1);
        }
        const auto resting = [&](const PxActor* actor) {
            if (actor->is<PxRigidStatic>())
                return true;
            if (reporting.count(actor))
                return false;
            if (auto* body = actor->is<PxRigidDynamic>())
                return body->isSleeping();
            auto* link = actor->is<PxArticulationLink>();
            return link && link->getArticulation().isSleeping();
        };
        points.erase(std::remove_if(points.begin(), points.end(),
                                    [&](const ContactPoint& c) {
                                        return !valid(c) || !resting(c.actor0) ||
                                               !resting(c.actor1);
                                    }),
                     points.end());
        // Preserve the measured force if the timestep has changed.
        if (display->dt != _contactDt && display->dt > 0)
            for (auto& c : points)
                c.impulse *= _contactDt / display->dt;
    }
    display->sleepingCount = points.size();
    display->dt = _contactDt;
    for (const auto& c : _contacts)
        if (valid(c))
            points.push_back(c);
    return display;
}

void PhysicsWorld::clearContacts() {
    _contacts.clear();
    ++_contactRevision;
    if (auto display = _contactDisplay.lock()) {
        display->points.clear();
        display->sleepingCount = 0;
    }
}

void PhysicsWorld::discardContacts(
    const std::unordered_set<const PxActor*>& actors) {
    if (actors.empty())
        return;
    // The reports borrow both actors. Compare addresses without reading them.
    const auto discard = [&](std::vector<ContactPoint>& points) {
        const auto end = std::remove_if(
            points.begin(), points.end(), [&](const ContactPoint& c) {
                return actors.count(c.actor0) || actors.count(c.actor1);
            });
        const bool changed = end != points.end();
        points.erase(end, points.end());
        return changed;
    };
    bool changed = discard(_contacts);
    if (auto display = _contactDisplay.lock()) {
        if (discard(display->points)) {
            // The next inspection rebuilds the sleeping prefix.
            display->sleepingCount = 0;
            changed = true;
        }
    }
    if (changed)
        ++_contactRevision;
}

void PhysicsWorld::step() {
    // Only explicit clears discard the viewport's last sleeping samples.
    _contacts.clear();
    ++_contactRevision;
    _contactDt = _dt;
    _scene->simulate(_dt); // _dt is already deltaTime (1/60)
    PxU32 error = 0;
    if (!_scene->fetchResults(true, &error) || error)
        throw std::runtime_error("PhysX fetchResults failed (error " +
                                 std::to_string(error) + ")");
}

void PhysicsWorld::fecthData() {
    // TODO: complete me
    PxU32 nbActors = _scene->getNbActors(PxActorTypeFlag::eRIGID_DYNAMIC);
}

void PhysicsWorld::addDefaultGround() {
    PxVec3 normal = (_upAxis == UpAxis::Z) ? PxVec3(0, 0, 1) : PxVec3(0, 1, 0);
    PxRigidStatic* groundPlane =
        PxCreatePlane(*_physics, PxPlane(normal, 0), *_material);
    _scene->addActor(*groundPlane);
    registerGroundActor(groundPlane);
}

void PhysicsWorld::registerGroundActor(const PxActor* actor) {
    if (actor)
        _groundActors.insert(actor);
}

void PhysicsWorld::unregisterGroundActor(const PxActor* actor) {
    if (actor)
        _groundActors.erase(actor);
}

bool PhysicsWorld::isGroundActor(const PxActor* actor) const {
    return actor && _groundActors.count(actor) != 0;
}

void PhysicsWorld::addBox(float x, float y, float z) {
    PxTransform boxPose(PxVec3(x, y, z));
    PxRigidDynamic* box = PxCreateDynamic(
        *_physics, boxPose, PxBoxGeometry(0.5f, 0.5f, 0.5f), *_material, 1.0f);
    _scene->addActor(*box);
}

PxRigidStatic* PhysicsWorld::createStaticBox(const glm::vec3& halfExtents,
                                             const glm::vec3& pos,
                                             const glm::quat& rot,
                                             bool registerAsGround) {
    PxTransform pose(PxVec3(pos.x, pos.y, pos.z),
                     PxQuat(rot.x, rot.y, rot.z, rot.w));
    PxRigidStatic* actor = _physics->createRigidStatic(pose);
    if (!actor)
        return nullptr;
    PxShape* shape = PxRigidActorExt::createExclusiveShape(
        *actor, PxBoxGeometry(halfExtents.x, halfExtents.y, halfExtents.z),
        *_material);
    applyRigidContactOffsets(shape, 0.02f, 0.0f);
    _scene->addActor(*actor);
    if (registerAsGround)
        registerGroundActor(actor);
    return actor;
}

PxRigidStatic* PhysicsWorld::createStaticHeightField(
    const float* heights, int rows, int cols, float horizontalScale,
    const Physics::PhysicsMaterialDesc& material, UpAxis upAxis, bool center,
    bool registerAsGround) {
    if (!heights || rows < 2 || cols < 2 || !std::isfinite(horizontalScale) ||
        horizontalScale < PX_MIN_HEIGHTFIELD_XZ_SCALE ||
        size_t(rows) * size_t(cols) > std::numeric_limits<PxU32>::max() / sizeof(PxHeightFieldSample))
        throw std::invalid_argument("invalid heightfield dimensions or horizontal_scale");

    float heightScale = 1.f;
    std::vector<PxHeightFieldSample> samples =
        makeHeightFieldSamples(heights, rows, cols, upAxis, heightScale);

    PxHeightFieldDesc desc;
    desc.nbRows = static_cast<PxU32>(cols);
    desc.nbColumns = static_cast<PxU32>(rows);
    desc.format = PxHeightFieldFormat::eS16_TM;
    desc.samples.data = samples.data();
    desc.samples.stride = sizeof(PxHeightFieldSample);
    if (!desc.isValid())
        return nullptr;

    PxHeightField* heightField =
        PxCreateHeightField(desc, _physics->getPhysicsInsertionCallback());
    if (!heightField)
        return nullptr;

    PxHeightFieldGeometry geometry(heightField, PxMeshGeometryFlags(),
                                   heightScale, horizontalScale,
                                   horizontalScale);
    if (!geometry.isValid()) {
        heightField->release();
        return nullptr;
    }

    PxRigidStatic* actor = _physics->createRigidStatic(
        heightFieldPose(rows, cols, horizontalScale, upAxis, center));
    if (!actor) {
        heightField->release();
        return nullptr;
    }

    PxShape* shape = createExclusiveShape(*actor, geometry, material);
    if (!shape) {
        actor->release();
        heightField->release();
        return nullptr;
    }
    applyRigidContactOffsets(shape, 0.02f, 0.0f);
    _scene->addActor(*actor);
    if (registerAsGround)
        registerGroundActor(actor);
    _heightFields.push_back(heightField);
    return actor;
}

PxTriangleMesh* PhysicsWorld::getOrCreateTriangleMesh(
    std::shared_ptr<const Scene::MeshData> mesh, bool gpuCompatible,
    uint32_t numPrimsPerLeaf, float weldTolerance) {
    if (numPrimsPerLeaf < 2 || numPrimsPerLeaf > 15 ||
        !std::isfinite(weldTolerance) || weldTolerance < 0.f)
        throw std::invalid_argument("triangle mesh cooking requires leaf size 2..15 and finite nonnegative weld tolerance");
    if (!mesh || mesh->vertices.size() < 3 || mesh->indices.empty() ||
        mesh->indices.size() % 3 || mesh->vertices.size() > std::numeric_limits<PxU32>::max() ||
        mesh->indices.size() / 3 > std::numeric_limits<PxU32>::max())
        throw std::invalid_argument("triangle collision mesh requires vertices and triangle indices");
    PxTriangleMesh* cooked = nullptr;
    for (const auto& cached : _triangleMeshCache) {
        if (cached.source.get() == mesh.get() && cached.gpuCompatible == gpuCompatible &&
            cached.numPrimsPerLeaf == numPrimsPerLeaf && cached.weldTolerance == weldTolerance) {
            cooked = cached.mesh;
            break;
        }
    }
    if (!cooked) {
        std::vector<PxVec3> vertices;
        vertices.reserve(mesh->vertices.size());
        for (const auto& vertex : mesh->vertices) {
            if (!std::isfinite(vertex.x) || !std::isfinite(vertex.y) || !std::isfinite(vertex.z))
                throw std::invalid_argument("triangle collision vertices must be finite");
            vertices.emplace_back(vertex.x, vertex.y, vertex.z);
        }
        for (auto index : mesh->indices)
            if (index >= vertices.size())
                throw std::invalid_argument("triangle collision index out of range");
        PxTriangleMeshDesc desc;
        desc.points.count = PxU32(vertices.size());
        desc.points.stride = sizeof(PxVec3);
        desc.points.data = vertices.data();
        desc.triangles.count = PxU32(mesh->indices.size() / 3);
        desc.triangles.stride = 3 * sizeof(unsigned int);
        desc.triangles.data = mesh->indices.data();
        PxCookingParams params(_physics->getTolerancesScale());
        params.buildGPUData = gpuCompatible;
        params.midphaseDesc.setToDefault(PxMeshMidPhase::eBVH34);
        params.midphaseDesc.mBVH34Desc.numPrimsPerLeaf = numPrimsPerLeaf;
        params.meshWeldTolerance = weldTolerance;
        if (weldTolerance > 0.f)
            params.meshPreprocessParams |= PxMeshPreprocessingFlag::eWELD_VERTICES;
        PxTriangleMeshCookingResult::Enum result;
        cooked = PxCreateTriangleMesh(params, desc, _physics->getPhysicsInsertionCallback(), &result);
        if (!cooked)
            throw std::runtime_error("PhysX triangle mesh cooking failed: " + std::to_string(int(result)));
        _triangleMeshCache.push_back({mesh, gpuCompatible, numPrimsPerLeaf, weldTolerance, cooked});
    }
    return cooked;
}

PxRigidStatic* PhysicsWorld::createStaticTriangleMesh(
    std::shared_ptr<const Scene::MeshData> mesh, const glm::vec3& position,
    const glm::quat& rotation, const Physics::PhysicsMaterialDesc& material,
    bool gpuCompatible, float contactOffset, float restOffset, bool registerAsGround,
    uint32_t numPrimsPerLeaf, float weldTolerance) {
    const PxTransform pose(PxVec3(position.x, position.y, position.z),
                           PxQuat(rotation.x, rotation.y, rotation.z, rotation.w));
    if (!pose.isValid() || !std::isfinite(contactOffset) ||
        !std::isfinite(restOffset) || contactOffset <= restOffset || contactOffset <= 0.f)
        throw std::invalid_argument("invalid triangle mesh pose or contact offsets");

    PxTriangleMesh* cooked = getOrCreateTriangleMesh(
        std::move(mesh), gpuCompatible, numPrimsPerLeaf, weldTolerance);
    PxRigidStatic* actor = _physics->createRigidStatic(pose);
    if (!actor)
        throw std::runtime_error("PhysX static actor creation failed");
    PxShape* shape = createExclusiveShape(*actor, PxTriangleMeshGeometry(cooked), material);
    if (!shape) {
        actor->release();
        throw std::runtime_error("PhysX triangle mesh shape creation failed");
    }
    applyRigidContactOffsets(shape, contactOffset, restOffset);
    _scene->addActor(*actor);
    if (registerAsGround)
        registerGroundActor(actor);
    return actor;
}

void PhysicsWorld::removeStaticActor(PxRigidStatic& actor) {
    if (actor.getScene() != _scene)
        throw std::invalid_argument("static actor belongs to a different world");
    unregisterGroundActor(&actor);
    actor.release();
}

PxRigidDynamic* PhysicsWorld::createDynamicBox(const glm::vec3& halfExtents,
                                               const glm::vec3& pos,
                                               const glm::quat& rot,
                                               float density) {
    PxTransform pose(PxVec3(pos.x, pos.y, pos.z),
                     PxQuat(rot.x, rot.y, rot.z, rot.w));
    PxRigidDynamic* actor = PxCreateDynamic(
        *_physics, pose,
        PxBoxGeometry(halfExtents.x, halfExtents.y, halfExtents.z), *_material,
        density);
    _scene->addActor(*actor);
    return actor;
}

PxRigidDynamic* PhysicsWorld::createDynamicSphere(float radius,
                                                  const glm::vec3& pos,
                                                  const glm::quat& rot,
                                                  float density) {
    PxTransform pose(PxVec3(pos.x, pos.y, pos.z),
                     PxQuat(rot.x, rot.y, rot.z, rot.w));
    PxRigidDynamic* actor = PxCreateDynamic(
        *_physics, pose, PxSphereGeometry(radius), *_material, density);
    _scene->addActor(*actor);
    return actor;
}

PxRigidDynamic* PhysicsWorld::createDynamicRigid(
    const Asset::RigidDesc& data, const glm::vec3& pos,
    const glm::quat& rot, float density, PxU32 collisionGroup,
    float contactOffset, float restOffset,
    const std::vector<Physics::CollisionMaterialOverride>& materialOverrides,
    bool kinematic) {
    PxTransform pose(PxVec3(pos.x, pos.y, pos.z),
                     PxQuat(rot.x, rot.y, rot.z, rot.w));

    const auto* geoms = data.collisionGeoms.empty() ? nullptr : &data.collisionGeoms;
    const std::vector<std::string> bodyNames{data.name};

    // Validate authored mass properties before allocating a PhysX actor.
    if (data.inertial && !Asset::validRigidInertia(*data.inertial))
        throw std::invalid_argument(
            "Invalid rigid mass, inertia, or center-of-mass frame");

    // Cook triangle geometry before allocating the actor, then enable its mode
    // before attaching shapes: PhysX rejects non-SDF triangles on dynamic bodies.
    bool hasTriangleMesh = false;
    if (geoms) {
        for (const auto& geom : *geoms) {
            if (geom.type != Asset::CollisionGeomDesc::Type::TriangleMesh)
                continue;
            if (!kinematic)
                throw std::invalid_argument(
                    "triangle mesh rigid bodies require kinematic=true");
            getOrCreateTriangleMesh(geom.meshData);
            hasTriangleMesh = true;
        }
    }

    PxRigidDynamic* actor = _physics->createRigidDynamic(pose);
    if (!actor)
        return nullptr;
    if (kinematic)
        actor->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true);

    if (!geoms) {
        Asset::CollisionGeomDesc fallbackGeom;
        fallbackGeom.name = "__fallback_sphere";
        const auto material = resolveCollisionMaterial(
            fallbackGeom, materialOverrides, bodyNames, 0, 0);
        PxShape* shape =
            createExclusiveShape(*actor, PxSphereGeometry(0.1f), material);
        applyRigidContactOffsets(shape, contactOffset, restOffset);
    } else {
        using Type = Asset::CollisionGeomDesc::Type;
        for (std::size_t i = 0; i < geoms->size(); ++i) {
            const auto& g = (*geoms)[i];
            const auto material = resolveCollisionMaterial(
                g, materialOverrides, bodyNames, 0,
                static_cast<int>(i));

            PxShape* shape = nullptr;
            PxTransform localPose(PxIdentity);
            switch (g.type) {
            case Type::Capsule:
            case Type::Cylinder: {
                float radius = g.size[0];
                if (g.hasFromTo) {
                    float halfH = (g.to - g.from).norm() * 0.5f;
                    shape = createExclusiveShape(
                        *actor, PxCapsuleGeometry(radius, halfH), material);
                    localPose = rigidFromToPose(g.from, g.to);
                } else {
                    shape = createExclusiveShape(
                        *actor, PxCapsuleGeometry(radius, g.size[1]), material);
                    localPose =
                        PxTransform(PxVec3(g.pos.x(), g.pos.y(), g.pos.z()),
                                    rigidMjcfShapeRot(g.quat));
                }
                break;
            }
            case Type::Sphere:
                shape = createExclusiveShape(
                    *actor, PxSphereGeometry(g.size[0]), material);
                localPose =
                    PxTransform(PxVec3(g.pos.x(), g.pos.y(), g.pos.z()));
                break;
            case Type::Box:
                shape = createExclusiveShape(
                    *actor, PxBoxGeometry(g.size[0], g.size[1], g.size[2]),
                    material);
                localPose = PxTransform(
                    PxVec3(g.pos.x(), g.pos.y(), g.pos.z()),
                    PxQuat(g.quat.x(), g.quat.y(), g.quat.z(), g.quat.w()));
                break;
            case Type::ConvexMesh: {
                Physics::ConvexCookingOptions cooking;
                if (isGpuEnabled()) {
                    cooking.gpuCompatible = true;
                    cooking.vertexLimit = 64;
                }
                PxConvexMesh* convex = getOrCreateConvexMesh(g.meshData, cooking);
                shape = createExclusiveShape(
                    *actor, PxConvexMeshGeometry(convex), material);
                localPose = PxTransform(
                    PxVec3(g.pos.x(), g.pos.y(), g.pos.z()),
                    PxQuat(g.quat.x(), g.quat.y(), g.quat.z(), g.quat.w()));
                break;
            }
            case Type::TriangleMesh: {
                PxTriangleMesh* mesh = getOrCreateTriangleMesh(g.meshData);
                shape = createExclusiveShape(
                    *actor, PxTriangleMeshGeometry(mesh), material);
                if (!shape) {
                    actor->release();
                    throw std::runtime_error(
                        "PhysX kinematic triangle mesh shape creation failed");
                }
                localPose = PxTransform(
                    PxVec3(g.pos.x(), g.pos.y(), g.pos.z()),
                    PxQuat(g.quat.x(), g.quat.y(), g.quat.z(), g.quat.w()));
                break;
            }
            }

            if (shape) {
                shape->setLocalPose(localPose);
                applyRigidContactOffsets(
                    shape, g.margin >= 0.f ? g.margin : contactOffset,
                    restOffset);
            }
        }
    }

    // Kinematic terrain keeps default mass/inertia; contact response treats it
    // as infinite mass and does not require density-based mesh integration.
    if (data.inertial) {
        const auto& inertia = *data.inertial;
        actor->setMass(inertia.mass);
        actor->setMassSpaceInertiaTensor(
            PxVec3(inertia.diagInertia.x(), inertia.diagInertia.y(), inertia.diagInertia.z()));
        actor->setCMassLocalPose(PxTransform(
            PxVec3(inertia.com.x(), inertia.com.y(), inertia.com.z()),
            PxQuat(inertia.quat.x(), inertia.quat.y(), inertia.quat.z(), inertia.quat.w())));
    } else if (!hasTriangleMesh)
        PxRigidBodyExt::updateMassAndInertia(*actor, density);
    setRigidCollisionFilterData(actor, collisionGroup);
    _scene->addActor(*actor);
    return actor;
}

PxRigidStatic* PhysicsWorld::createStaticRigid(
    const Asset::RigidDesc& data, const glm::vec3& pos,
    const glm::quat& rot, PxU32 collisionGroup, float contactOffset,
    float restOffset,
    const std::vector<Physics::CollisionMaterialOverride>& materialOverrides) {
    PxTransform pose(PxVec3(pos.x, pos.y, pos.z),
                     PxQuat(rot.x, rot.y, rot.z, rot.w));

    const auto* geoms = data.collisionGeoms.empty() ? nullptr : &data.collisionGeoms;
    const std::vector<std::string> bodyNames{data.name};

    if (geoms) {
        for (const auto& geom : *geoms) {
            if (geom.type == Asset::CollisionGeomDesc::Type::TriangleMesh)
                getOrCreateTriangleMesh(geom.meshData);
        }
    }

    PxRigidStatic* actor = _physics->createRigidStatic(pose);
    if (!actor)
        return nullptr;

    if (!geoms) {
        Asset::CollisionGeomDesc fallbackGeom;
        fallbackGeom.name = "__fallback_sphere";
        const auto material = resolveCollisionMaterial(
            fallbackGeom, materialOverrides, bodyNames, 0, 0);
        PxShape* shape =
            createExclusiveShape(*actor, PxSphereGeometry(0.1f), material);
        applyRigidContactOffsets(shape, contactOffset, restOffset);
    } else {
        using Type = Asset::CollisionGeomDesc::Type;
        for (std::size_t i = 0; i < geoms->size(); ++i) {
            const auto& g = (*geoms)[i];
            const auto material = resolveCollisionMaterial(
                g, materialOverrides, bodyNames, 0,
                static_cast<int>(i));

            PxShape* shape = nullptr;
            PxTransform localPose(PxIdentity);
            switch (g.type) {
            case Type::Capsule:
            case Type::Cylinder: {
                const float radius = g.size[0];
                if (g.hasFromTo) {
                    const float halfH = (g.to - g.from).norm() * 0.5f;
                    shape = createExclusiveShape(
                        *actor, PxCapsuleGeometry(radius, halfH), material);
                    localPose = rigidFromToPose(g.from, g.to);
                } else {
                    shape = createExclusiveShape(
                        *actor, PxCapsuleGeometry(radius, g.size[1]), material);
                    localPose =
                        PxTransform(PxVec3(g.pos.x(), g.pos.y(), g.pos.z()),
                                    rigidMjcfShapeRot(g.quat));
                }
                break;
            }
            case Type::Sphere:
                shape = createExclusiveShape(
                    *actor, PxSphereGeometry(g.size[0]), material);
                localPose =
                    PxTransform(PxVec3(g.pos.x(), g.pos.y(), g.pos.z()));
                break;
            case Type::Box:
                shape = createExclusiveShape(
                    *actor, PxBoxGeometry(g.size[0], g.size[1], g.size[2]),
                    material);
                localPose = PxTransform(
                    PxVec3(g.pos.x(), g.pos.y(), g.pos.z()),
                    PxQuat(g.quat.x(), g.quat.y(), g.quat.z(), g.quat.w()));
                break;
            case Type::ConvexMesh: {
                Physics::ConvexCookingOptions cooking;
                if (isGpuEnabled()) {
                    cooking.gpuCompatible = true;
                    cooking.vertexLimit = 64;
                }
                PxConvexMesh* convex = getOrCreateConvexMesh(g.meshData, cooking);
                shape = createExclusiveShape(
                    *actor, PxConvexMeshGeometry(convex), material);
                localPose = PxTransform(
                    PxVec3(g.pos.x(), g.pos.y(), g.pos.z()),
                    PxQuat(g.quat.x(), g.quat.y(), g.quat.z(), g.quat.w()));
                break;
            }
            case Type::TriangleMesh: {
                PxTriangleMesh* mesh = getOrCreateTriangleMesh(g.meshData);
                shape = createExclusiveShape(
                    *actor, PxTriangleMeshGeometry(mesh), material);
                if (!shape) {
                    actor->release();
                    throw std::runtime_error(
                        "PhysX static triangle mesh shape creation failed");
                }
                localPose = PxTransform(
                    PxVec3(g.pos.x(), g.pos.y(), g.pos.z()),
                    PxQuat(g.quat.x(), g.quat.y(), g.quat.z(), g.quat.w()));
                break;
            }
            }

            if (shape) {
                shape->setLocalPose(localPose);
                applyRigidContactOffsets(
                    shape, g.margin >= 0.f ? g.margin : contactOffset,
                    restOffset);
            }
        }
    }

    setRigidCollisionFilterData(actor, collisionGroup);
    _scene->addActor(*actor);
    return actor;
}

int PhysicsWorld::setRigidCollisionMaterial(
    PxRigidActor& rigid, const Physics::PhysicsMaterialDesc& material) {
    if (!_physics)
        return 0;

    const PxU32 shapeCount = rigid.getNbShapes();
    if (shapeCount == 0)
        return 0;

    int updated = 0;
    std::vector<PxShape*> shapes(shapeCount);
    rigid.getShapes(shapes.data(), shapeCount);
    for (auto* shape : shapes) {
        if (!shape)
            continue;
        PxMaterial* shapeMat = materialForDesc(material);
        shape->setMaterials(&shapeMat, 1);
        ++updated;
    }
    return updated;
}

int PhysicsWorld::setRigidCollisionMaterialOverrides(
    PxRigidActor& rigid, const Asset::RigidDesc& data,
    const std::vector<Physics::CollisionMaterialOverride>& overrides) {
    if (!_physics)
        return 0;

    const auto* geoms = data.collisionGeoms.empty() ? nullptr : &data.collisionGeoms;
    const std::vector<std::string> bodyNames{data.name};

    const PxU32 shapeCount = rigid.getNbShapes();
    if (shapeCount == 0)
        return 0;

    int updated = 0;
    std::vector<PxShape*> shapes(shapeCount);
    rigid.getShapes(shapes.data(), shapeCount);

    if (!geoms) {
        Asset::CollisionGeomDesc fallbackGeom;
        fallbackGeom.name = "__fallback_sphere";
        const auto* material = findCollisionMaterialOverride(
            fallbackGeom, overrides, bodyNames, 0, 0);
        if (!material)
            return 0;
        for (auto* shape : shapes) {
            if (!shape)
                continue;
            PxMaterial* shapeMat = materialForDesc(*material);
            shape->setMaterials(&shapeMat, 1);
            ++updated;
        }
        return updated;
    }

    const std::size_t count =
        std::min<std::size_t>(geoms->size(), shapes.size());
    for (std::size_t i = 0; i < count; ++i) {
        auto* shape = shapes[i];
        if (!shape)
            continue;
        const auto* material =
            findCollisionMaterialOverride((*geoms)[i], overrides, bodyNames,
                                     0, static_cast<int>(i));
        if (!material)
            continue;
        PxMaterial* shapeMat = materialForDesc(*material);
        shape->setMaterials(&shapeMat, 1);
        ++updated;
    }
    return updated;
}

std::vector<float>
PhysicsWorld::getContactForcesFlat(const Articulation& articulation,
                                   bool groundOnly) const {
    std::vector<float> out;
    const auto& links = articulation.links();
    out.assign(links.size() * 3, 0.0f);
    if (_contacts.empty() || _dt <= 0.0f)
        return out;

    std::unordered_map<const PxActor*, std::size_t> linkIndices;
    linkIndices.reserve(links.size());
    for (std::size_t i = 0; i < links.size(); ++i) {
        if (links[i])
            linkIndices.emplace(links[i], i);
    }

    auto addForce = [&out, &linkIndices](const PxActor* actor,
                                         const glm::vec3& force) {
        const auto it = linkIndices.find(actor);
        if (it == linkIndices.end())
            return;
        const std::size_t i = it->second;
        out[i * 3 + 0] += force.x;
        out[i * 3 + 1] += force.y;
        out[i * 3 + 2] += force.z;
    };

    for (const auto& contact : _contacts) {
        const bool actor0IsGround = isGroundActor(contact.actor0);
        const bool actor1IsGround = isGroundActor(contact.actor1);
        if (groundOnly && !actor0IsGround && !actor1IsGround)
            continue;

        const glm::vec3 force0 = contact.impulse / _dt;
        const glm::vec3 force1 = -force0;
        if (!groundOnly || actor1IsGround)
            addForce(contact.actor0, force0);
        if (!groundOnly || actor0IsGround)
            addForce(contact.actor1, force1);
    }
    return out;
}

std::vector<float>
PhysicsWorld::getRigidContactForceFlat(const PxRigidDynamic& rigid,
                                       bool groundOnly) const {
    std::vector<float> out(3, 0.0f);
    if (_contacts.empty() || _dt <= 0.0f)
        return out;

    const PxActor* rigidActor = &rigid;
    auto addForce = [&out](const glm::vec3& force) {
        out[0] += force.x;
        out[1] += force.y;
        out[2] += force.z;
    };

    for (const auto& contact : _contacts) {
        const bool actor0IsRigid = contact.actor0 == rigidActor;
        const bool actor1IsRigid = contact.actor1 == rigidActor;
        if (!actor0IsRigid && !actor1IsRigid)
            continue;

        const bool actor0IsGround = isGroundActor(contact.actor0);
        const bool actor1IsGround = isGroundActor(contact.actor1);
        if (groundOnly && !actor0IsGround && !actor1IsGround)
            continue;

        const glm::vec3 force0 = contact.impulse / _dt;
        const glm::vec3 force1 = -force0;
        if (actor0IsRigid && (!groundOnly || actor1IsGround))
            addForce(force0);
        if (actor1IsRigid && (!groundOnly || actor0IsGround))
            addForce(force1);
    }

    return out;
}

} // namespace KE
