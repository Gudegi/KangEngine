#ifndef _SCENE_ARTICULATION_COMPONENT_HPP_
#define _SCENE_ARTICULATION_COMPONENT_HPP_

#include "asset/articulation_desc.hpp"
#include "engine/scene/component/physics_component_base.hpp"

#include <string>
#include <vector>

namespace KE {
namespace Scene {

// Preserve both anchors, including fixed joints, across scene edits.
// The execution descriptor collapses these frames into a zero-pose transform.
struct ArticulationJoint {
    std::string parent, child;
    Eigen::Vector3f pos0 = Eigen::Vector3f::Zero();
    Eigen::Vector3f pos1 = Eigen::Vector3f::Zero();
    Eigen::Quaternionf rot0 = Eigen::Quaternionf::Identity();
    Eigen::Quaternionf rot1 = Eigen::Quaternionf::Identity();
    // Canonical axis in joint space. JointDesc uses the child body frame.
    int axis = 0;
    Asset::JointDesc joint;
    // Signed coordinates in radians or meters and their time derivatives.
    float position = 0;
    float velocity = 0;

    void validateAndNormalize(const std::string& path);
    Eigen::Quaternionf relativeRotation() const {
        return rot0 * rot1.conjugate();
    }
    Eigen::Vector3f relativeTranslation() const {
        return pos0 - relativeRotation() * pos1;
    }
    Asset::JointDesc childJoint() const;
};

// An authored joint tree or imported visual metadata. Runtime objects and
// link prims remain outside this component.
class ArticulationComponent : public PhysicsComponentBase {
  public:
    static void create(Prim& root, const Asset::ArticulationDesc& data);
    static void setJointTree(Prim& root, std::vector<ArticulationJoint> joints);

    bool hasJointTree() const { return !_joints.empty(); }
    const std::vector<ArticulationJoint>& joints() const { return _joints; }
    void validate() const;
    using DofState = std::pair<std::vector<float>, std::vector<float>>;
    DofState initialDofState() const;
    void setInitialDofState(const std::vector<float>& positions,
                            const std::vector<float>& velocities);
    void setInitialJointState(size_t jointIdx, float position, float velocity);
    Asset::ArticulationDesc
    buildArticulationDesc(bool validateInitialPose = false) const;

    const std::string& assetPath() const { return _assetPath; }
    void setAssetPath(std::string assetPath);

    const std::string& rootPath() const;
    void setRootPath(std::string rootPath);

    const std::string& meshAssetBasePath() const { return _meshAssetBasePath; }
    void setMeshAssetBasePath(std::string meshAssetBasePath);

    int bodyCount() const {
        return hasJointTree() ? static_cast<int>(_joints.size() + 1)
                              : _bodyCount;
    }
    void setBodyCount(int bodyCount);

    int renderPrimCount() const { return _renderPrimCount; }
    void setRenderPrimCount(int renderPrimCount);

    bool splitVisualGeoms() const { return _splitVisualGeoms; }
    void setSplitVisualGeoms(bool splitVisualGeoms);

    void setArticulationMetadata(std::string rootPath, std::string assetPath,
                                 std::string meshAssetBasePath, int bodyCount,
                                 int renderPrimCount, bool splitVisualGeoms);

  private:
    friend class Prim;

    explicit ArticulationComponent(Prim* owner);
    void prepareJointEdit();
    void requireVisualMetadata() const;

    // Resolve sibling names on demand so removing a link leaves no dangling
    // pointers.
    std::vector<ArticulationJoint> _joints;
    std::string _assetPath;
    std::string _rootPath;
    std::string _meshAssetBasePath;
    int _bodyCount = 0;
    int _renderPrimCount = 0;
    bool _splitVisualGeoms = false;
};

} // namespace Scene
} // namespace KE

#endif
