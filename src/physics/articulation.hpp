#ifndef _ARTICULATION_HPP_
#define _ARTICULATION_HPP_

#include "asset/articulation_desc.hpp"
#include "physics.hpp"
#include "collision_shape.hpp"
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace KE {

struct ArticulationConfig {
    bool fixBase = true;
    bool disableSelfCollision = true;
    bool useAggregate = false;
    int solverPositionIterations = 16;
    int solverVelocityIterations = 1;

    float defaultRootMass = 8.f;
    float defaultLinkMass = 1.5f;

    // PhysX defaults for PxTolerancesScale(length=1, speed=10).
    float rootLinearDamping = 0.f;
    float rootAngularDamping = 0.05f;
    float linkLinearDamping = 0.f;
    float linkAngularDamping = 0.05f;
    float maxAngularVelocity = 100.f;
    float maxDepenetrationVelocity = 1e32f;
    float sleepThreshold = 0.005f;
    float stabilizationThreshold = 0.0005f;
    bool enableGyroscopicForces = false;
    bool enableCCD = false;
    PxU32 collisionGroup = 0;
    float contactOffset = 0.02f;
    float restOffset = 0.f;

    // If there is no specific collision, KangEngine cooks geoms as convex
    // hulls. If this cooking fails, uses this box shape.
    PxVec3 rootBoxHalf = {0.075f, 0.075f, 0.075f};
    PxVec3 linkBoxHalf = {0.05f, 0.05f, 0.05f};

    // Build-time material overrides. Later entries win, so callers can set a
    // body-wide override and then refine one named geom.
    std::vector<Physics::CollisionMaterialOverride> materialOverrides;

    static ArticulationConfig fixedBase() {
        return {}; // all defaults
    }

    static ArticulationConfig freeBase() {
        ArticulationConfig config;
        config.fixBase = false;
        config.disableSelfCollision = true;
        config.solverPositionIterations = 32;
        config.solverVelocityIterations = 1;
        config.rootLinearDamping = 0.02f;
        config.rootAngularDamping = 0.1f;
        config.linkLinearDamping = 0.1f;
        config.linkAngularDamping = 0.5f;
        config.maxAngularVelocity = 25.f;
        config.enableCCD = true;
        return config;
    }
};

class ArticulationTemplate {
  public:
    struct DofInfo {
        int linkIndex = -1;
        std::string name;
        PxArticulationAxis::Enum axis = PxArticulationAxis::eTWIST;
        float loLimit = 0.f;
        float hiLimit = 0.f;
        float kp = 0.f;
        float kd = 0.f;
        float armature = 0.f;
        float effortLimit = PX_MAX_F32;
        float velocityLimit = PX_MAX_F32;
    };

  private:
    std::shared_ptr<const Asset::ArticulationDesc> _sourceData;
    std::shared_ptr<const Animation::SkeletonTree> _tree;
    Asset::JointDescMap _joints;
    Asset::CollisionGeomDescMap _colGeoms;
    Asset::InertialDescMap _inertials;
    std::vector<PxTransform> _restTransforms;
    // Orientation of each inbound joint frame. Multi-axis MJCF joints need a
    // shared frame whose PhysX twist/swing axes match the authored axes.
    std::vector<PxQuat> _jointFrames;
    std::vector<std::string> _bodyNames;
    std::vector<DofInfo> _dofs;
    std::vector<Asset::FixedFrameDesc> _sourceFrames;
    std::vector<Asset::FixedFrameDesc> _fixedFrames;
    std::vector<int> _bodySourceIndices;

    friend class Articulation;

    // Input topology already contains only physical bodies.
    static std::shared_ptr<ArticulationTemplate>
    createPhysical(std::shared_ptr<const Animation::SkeletonTree> tree,
                   const Asset::CollisionGeomDescMap& colGeoms,
                   const Asset::JointDescMap& joints,
                   const Asset::InertialDescMap& inertials,
                   const ArticulationConfig& cfg);

  public:
    static std::shared_ptr<ArticulationTemplate>
    create(const Asset::ArticulationDesc& data,
           const ArticulationConfig& cfg = {});
    const Asset::ArticulationDesc& sourceData() const { return *_sourceData; }
    const auto& sourceFrames() const { return _sourceFrames; }
    const auto& fixedFrames() const { return _fixedFrames; }
    const auto& bodySourceIndices() const { return _bodySourceIndices; }

    int numLinks() const { return static_cast<int>(_bodyNames.size()); }
    int numDofs() const { return static_cast<int>(_dofs.size()); }
    const std::vector<std::string>& bodyNames() const { return _bodyNames; }
    const PxTransform& restTransform(int bodyIdx) const {
        return _restTransforms.at(bodyIdx);
    }
};

class Articulation {
  private:
    PxArticulationReducedCoordinate* _artic = nullptr;
    PxAggregate* _aggregate = nullptr;
    mutable PxArticulationCache* _jointForceCache = nullptr;
    mutable PxU32 _jointForceTimestamp = 0;
    std::vector<PxArticulationLink*> _links;
    std::shared_ptr<ArticulationTemplate> _template;
    std::vector<float> _KPs;
    std::vector<float> _KDs;
    std::vector<float> _effortLimits;
    std::vector<float> _appliedForces;
    PhysicsWorld* _world = nullptr;
    std::weak_ptr<bool> _worldLifetime;

    void refreshJointForceCache() const;
    void syncDriveParams();
    std::vector<int> getDofPhysxIndices() const;
    void validatePropertyLinks(const std::vector<int>& linkIndices) const;

  public:
    Articulation() = default;
    ~Articulation();

    Articulation(const Articulation&) = delete;
    Articulation& operator=(const Articulation&) = delete;
    Articulation(Articulation&&) noexcept;
    Articulation& operator=(Articulation&&) noexcept;

    static Articulation
    build(PhysicsWorld& physics,
          const Asset::ArticulationDesc& data,
          const ArticulationConfig& cfg = {});
    static Articulation
    build(PhysicsWorld& physics,
          std::shared_ptr<ArticulationTemplate> articulationTemplate,
          const ArticulationConfig& cfg = {});

    void release();
    std::shared_ptr<JointBody> jointBody(int index);
    void setDriveTargets(const std::vector<float>& targets, float kp, float kd);
    void setDriveTargets(const std::vector<float>& targets);
    void setDriveVelocityTargets(const std::vector<float>& targets);
    void resetRoot(const PxTransform& pose);
    void setRootVelocity(const PxVec3& linearVelocity,
                         const PxVec3& angularVelocity);
    void setRootState(const PxTransform& pose, const PxVec3& linearVelocity,
                      const PxVec3& angularVelocity);
    void setDofState(const std::vector<float>& positions,
                     const std::vector<float>& velocities);
    void setJointForces(const std::vector<float>& forces);
    void addLinkForce(int linkIndex, const PxVec3& force);
    void addLinkForceAtPosition(int linkIndex, const PxVec3& force,
                                const PxVec3& position);
    std::vector<std::vector<Physics::PhysicsMaterialDesc>> getCollisionMaterials() const;
    std::vector<Physics::CollisionShapeInfo> getCollisionShapes() const;
    int setCollisionMaterial(PhysicsWorld& physics,
                             const Physics::PhysicsMaterialDesc& material);
    int setCollisionMaterialOverrides(
        PhysicsWorld& physics,
        const std::vector<Physics::CollisionMaterialOverride>& overrides);
    void setArmatures(const std::vector<float>& values);
    void setKPs(const std::vector<float>& kps);
    const std::vector<float>& getKPs() const { return _KPs; }
    void setKDs(const std::vector<float>& kds);
    const std::vector<float>& getKDs() const { return _KDs; }
    void setEffortLimits(const std::vector<float>& effortLimits);
    void setVelocityLimits(const std::vector<float>& limits);
    const std::vector<float>& getEffortLimits() const { return _effortLimits; }

    PxArticulationLink* link(int i) const { return _links[i]; }
    int numLinks() const { return static_cast<int>(_links.size()); }
    PxArticulationReducedCoordinate* raw() { return _artic; }
    const Asset::JointDescMap& joints() const {
        static const Asset::JointDescMap empty;
        return _template ? _template->_joints : empty;
    }
    int numDofs() const { return _template ? _template->numDofs() : 0; }
    std::shared_ptr<ArticulationTemplate> articulationTemplate() const {
        return _template;
    }

    // Data accessors for PhysicsBridge
    const std::vector<PxArticulationLink*>& links() const { return _links; }
    const Asset::CollisionGeomDescMap& colGeoms() const {
        static const Asset::CollisionGeomDescMap empty;
        return _template ? _template->_colGeoms : empty;
    }
    const std::vector<std::string>& bodyNames() const {
        static const std::vector<std::string> empty;
        return _template ? _template->_bodyNames : empty;
    }
    const std::string& bodyName(int index) const {
        return _template->_bodyNames[index];
    }

    // State queries for Python/Model-State integration.
    // Flat arrays use xyz for vectors and xyzw for quaternions.
    std::vector<float> getRootPositionFlat() const;
    std::vector<float> getRootRotationFlat() const;
    std::vector<float> getRootLinearVelocityFlat() const;
    std::vector<float> getRootAngularVelocityFlat() const;
    std::vector<float> getLinkPositionsFlat() const;
    std::vector<float> getLinkRotationsFlat() const;
    std::vector<float> getLinkLinearVelocitiesFlat() const;
    std::vector<float> getLinkAngularVelocitiesFlat() const;
    std::vector<int> getLinkIndices() const;
    std::vector<float> getDofPositions() const;
    std::vector<float> getDofVelocities() const;
    std::vector<float> getDofForces() const;
    // Solver force/torque projected onto each logical DOF (CPU scenes).
    // Requires PhysX 5.2+; older versions throw at readback.
    std::vector<float> getDofProjectedJointForces() const;
    // Child joint-frame wrench [force xyz, torque xyz] per logical link (CPU).
    // Requires PhysX 5.2+; older versions throw at readback.
    std::vector<float> getLinkIncomingJointForces() const;
    void copyLinkIncomingJointForces(float* output, int firstLink, int count) const;
    // Logical DOF -> flattened PhysX link wrench [force xyz, torque xyz].
    std::vector<int> getDofJointForceIndices() const;
    std::vector<std::string> getDofNames() const;
    std::vector<int> getDofGpuIndices() const;
    std::vector<std::array<float, 2>> getDofLimits() const;
    std::vector<float> getDofEffortLimits() const;
    std::vector<float> getLinkMasses() const;
    std::vector<float> getLinkMassSpaceInertiasFlat() const;
    std::vector<float> getLinkLocalCOMPosesFlat() const;
    // Link-local COM poses use [position xyz, rotation xyzw]. Values are copied;
    // changes affect instances, never the shared template. Set between steps.
    void setLinkMasses(const std::vector<int>& linkIndices,
                       const std::vector<float>& masses);
    void setLinkMassSpaceInertias(const std::vector<int>& linkIndices,
                                  const std::vector<float>& inertias);
    void setLinkLocalCOMPoses(const std::vector<int>& linkIndices,
                              const std::vector<float>& poses);
    float calcMass() const;
};

} // namespace KE

#endif
