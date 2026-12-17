#include "engine/scene/component/articulation_component.hpp"
#include "animation/skeleton_math.hpp"
#include "asset/rigid_desc.hpp"
#include "engine/scene/component/rigid_body_component.hpp"
#include "engine/scene/native/prim.hpp"

#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace KE {
namespace Scene {

ArticulationComponent::ArticulationComponent(Prim* owner)
    : PhysicsComponentBase(owner, "ArticulationComponent") {}

const std::string& ArticulationComponent::rootPath() const {
    return hasJointTree() && owner() ? owner()->getPath() : _rootPath;
}

using JointType = Asset::JointDesc::Type;

void ArticulationJoint::validateAndNormalize(const std::string& path) {
    // Both anchors must describe rigid frames before composing the zero pose.
    if (!pos0.allFinite() || !pos1.allFinite() ||
        !(std::abs(rot0.squaredNorm() - 1.f) <= 1e-4f) ||
        !(std::abs(rot1.squaredNorm() - 1.f) <= 1e-4f) || axis < 0 || axis > 2)
        throw std::invalid_argument(path + ": invalid joint frames for " +
                                    joint.name);
    rot0.normalize();
    rot1.normalize();

    if (joint.type == JointType::Fixed)
        return;
    if ((joint.type != JointType::Revolute &&
         joint.type != JointType::Prismatic) ||
        !std::isfinite(joint.loLimit) || !std::isfinite(joint.hiLimit) ||
        joint.loLimit > joint.hiLimit)
        throw std::invalid_argument(path + ": invalid joint limits for " +
                                    joint.name);
    if (!std::isfinite(joint.velocityLimit) || joint.velocityLimit < 0)
        throw std::invalid_argument(path + ": invalid velocity limit for " +
                                    joint.name);
    for (float value : {joint.kp, joint.kd, joint.armature, joint.effortLimit})
        if (!std::isfinite(value) || value < 0)
            throw std::invalid_argument(path + ": invalid joint drive for " +
                                        joint.name);
}

Asset::JointDesc ArticulationJoint::childJoint() const {
    auto result = joint;
    result.jointOffset = pos1;
    result.axis = rot1 * Eigen::Vector3f::Unit(axis);
    return result;
}

namespace {
struct Link {
    const Prim* prim;
    const ArticulationJoint* edge;
    int parent;
};

std::vector<Link>
resolveLinkTree(const Prim& root,
                const std::vector<ArticulationJoint>& joints) {
    const auto& path = root.getPath();
    if (root.getType() != PrimType::Xform || root.getRigidBody() ||
        joints.empty())
        throw std::invalid_argument(
            path + ": expected an articulation Xform with joints");

    // Resolve names after all siblings have loaded. File order breaks ties
    // between siblings, independently of mesh or resource traversal order.
    std::unordered_map<std::string, std::vector<const ArticulationJoint*>>
        children;
    std::unordered_set<std::string> inbound, names;
    for (const auto& edge : joints) {
        const auto& joint = edge.joint;
        if (joint.name.empty() || !names.insert(joint.name).second ||
            !inbound.insert(edge.child).second || !root.getChild(edge.parent) ||
            !root.getChild(edge.child))
            throw std::invalid_argument(
                path + ": duplicate or missing joint endpoint for " +
                joint.name);
        children[edge.parent].push_back(&edge);
    }

    const auto component = root.getArticulationComponent();
    const bool registered = component && component->isRegistered();
    const Prim* base = nullptr;
    root.forEachChild([&](const Prim& link) {
        const auto* body = link.getRigidBody();
        if (!body)
            return;
        if (!registered && link.getRigidBodyComponent()->isRegistered())
            throw std::invalid_argument(link.getPath() +
                                        ": registered as an independent actor");
        if (!link.isDynamicRigidBody() || !body->inertial || !link.isActive())
            throw std::invalid_argument(
                link.getPath() +
                ": expected an active dynamic link with inertia");
        link.computeRigidBodyPose();
        if (!inbound.count(link.getName())) {
            if (base)
                throw std::invalid_argument(path +
                                            ": disconnected articulation");
            base = &link;
        }
    });
    if (!base)
        throw std::invalid_argument(path + ": missing free base");

    // Each child has one inbound edge and the base has none. A cycle can
    // only occur in a disconnected component, checked by the final count.
    std::vector<Link> pending{{base, nullptr, -1}}, links;
    links.reserve(joints.size() + 1);
    while (!pending.empty()) {
        const auto link = pending.back();
        pending.pop_back();
        if (!link.prim->getRigidBody())
            throw std::invalid_argument(link.prim->getPath() +
                                        ": expected a rigid link");
        const int idx = static_cast<int>(links.size());
        links.push_back(link);
        const auto next = children.find(link.prim->getName());
        if (next == children.end())
            continue;
        for (auto it = next->second.rbegin(); it != next->second.rend(); ++it)
            pending.push_back({root.getChild((*it)->child), *it, idx});
    }
    if (links.size() != joints.size() + 1)
        throw std::invalid_argument(path + ": disconnected joints or cycle");
    return links;
}
} // namespace

void ArticulationComponent::setJointTree(
    Prim& root, std::vector<ArticulationJoint> joints) {
    auto component = root.getArticulationComponent();
    if (component && component->isRegistered())
        throw std::logic_error(
            root.getPath() + ": unregister the articulation before editing it");
    // Joint frames are immutable after attachment. Only link prims can change.
    for (auto& edge : joints)
        edge.validateAndNormalize(root.getPath());
    resolveLinkTree(root, joints);
    if (!component)
        component = root.addArticulationComponent();
    else if (!component->hasJointTree())
        throw std::invalid_argument(root.getPath() +
                                    ": existing articulation visual metadata");
    component->_joints = std::move(joints);
    component->markChanged();
}

void ArticulationComponent::validate() const {
    requireAttached();
    resolveLinkTree(*owner(), _joints);
}

Asset::ArticulationDesc ArticulationComponent::buildArticulationDesc() const {
    requireAttached();
    Asset::ArticulationDesc result;
    result.traversalOrder = "DFS";
    std::vector<std::string> bodies;
    std::vector<int> parents, counts;
    std::vector<Eigen::Vector3f> positions;
    std::vector<Eigen::Quaternionf> rotations;
    for (const auto& [link, edge, parent] :
         resolveLinkTree(*owner(), _joints)) {
        const auto* body = link->getRigidBody();
        const int idx = static_cast<int>(bodies.size());
        bodies.push_back(link->getName());
        parents.push_back(parent);
        positions.push_back(edge ? edge->relativeTranslation()
                                 : Eigen::Vector3f::Zero());
        rotations.push_back(edge ? edge->relativeRotation()
                                 : Eigen::Quaternionf::Identity());
        const bool movable = edge && edge->joint.type != JointType::Fixed;
        counts.push_back(movable ? 1 : 0);
        if (movable)
            result.joints[idx].push_back(edge->childJoint());
        result.inertials[idx] = *body->inertial;
        result.collisionGeoms[idx] = body->collisionGeoms;
    }
    result.skeletonTree = std::make_shared<Animation::SkeletonTree>(
        std::move(bodies), std::move(parents), std::move(positions),
        std::move(rotations), std::move(counts));
    return result;
}

void ArticulationComponent::create(Prim& root,
                                   const Asset::ArticulationDesc& data) {
    const auto* tree = data.skeletonTree.get();
    if (!tree || tree->numJoints() < 2 || root.hasChildren() ||
        root.hasArticulationComponent() || !data.sites.empty() ||
        !data.fixedFrames.empty())
        throw std::invalid_argument(root.getPath() +
                                    ": expected an empty root and a link tree "
                                    "without sites or auxiliary frames");

    // Materialize the zero pose on sibling prims so no rigid body inherits
    // another body's transform. The root prim supplies the world placement.
    std::vector<ArticulationJoint> joints;
    joints.reserve(tree->numJoints() - 1);
    std::vector<glm::mat4> poses;
    std::vector<int> ancestors;
    int created = 0;
    try {
        for (int i = 0; i < tree->numJoints(); ++i) {
            const auto& name = tree->nodeName(i);
            const int parent = tree->parentIndex(i);
            if (name.empty() || name.find('/') != std::string::npos ||
                root.getChild(name) ||
                (i == 0 ? parent != -1 : parent < 0 || parent >= i) ||
                !data.inertials.count(i) || !data.collisionGeoms.count(i))
                throw std::invalid_argument(
                    root.getPath() + ": invalid or incomplete link " + name);
            // Reordering a non-DFS descriptor would silently change DOF
            // indices.
            while (!ancestors.empty() && ancestors.back() != parent)
                ancestors.pop_back();
            if (i && ancestors.empty())
                throw std::invalid_argument(
                    root.getPath() + ": expected depth-first link order");
            ancestors.push_back(i);
            const auto& pos = tree->localTranslation(i);
            const auto& rot = tree->localRotation(i);
            if (!i && (!pos.isZero(1e-6f) ||
                       !rot.toRotationMatrix().isIdentity(1e-6f)))
                throw std::invalid_argument(
                    root.getPath() + ": author base pose on the root prim");
            if (i) {
                auto& edge = joints.emplace_back();
                edge.parent = tree->nodeName(parent);
                edge.child = name;
                const auto it = data.joints.find(i);
                if (it == data.joints.end() || it->second.empty()) {
                    edge.joint.type = JointType::Fixed;
                    edge.joint.name = name + "_fixed";
                } else {
                    const auto& joint = it->second.front();
                    if (it->second.size() != 1 || !(joint.axis.norm() > 0) ||
                        !joint.axis.allFinite())
                        throw std::invalid_argument(
                            root.getPath() + ": expected one joint axis for " +
                            name);
                    edge.joint = joint;
                    edge.pos1 = joint.jointOffset;
                    edge.rot1 = Eigen::Quaternionf::FromTwoVectors(
                        Eigen::Vector3f::UnitX(), joint.axis);
                }
                edge.rot0 = rot * edge.rot1;
                edge.pos0 = pos + rot * edge.pos1;
            }
            auto* prim = root.addChild(name, PrimType::Xform);
            ++created;
            Asset::RigidDesc body;
            body.name = name;
            body.inertial = data.inertials.at(i);
            body.collisionGeoms = data.collisionGeoms.at(i);
            prim->setRigidBody(body, true);
            poses.push_back(i ? poses[parent] *
                                    Animation::transformToMat4(rot, pos)
                              : glm::mat4(1.f));
            prim->setLocalMatrix(poses.back());
        }
        setJointTree(root, std::move(joints));
    } catch (...) {
        while (created)
            root.removeChild(tree->nodeName(--created));
        throw;
    }
}

void ArticulationComponent::requireVisualMetadata() const {
    requireAttached();
    if (hasJointTree())
        throw std::logic_error(
            "Cannot edit visual metadata on an authored articulation");
}

void ArticulationComponent::setAssetPath(std::string assetPath) {
    requireVisualMetadata();
    if (_assetPath == assetPath)
        return;
    _assetPath = std::move(assetPath);
    markChanged();
}

void ArticulationComponent::setRootPath(std::string rootPath) {
    requireVisualMetadata();
    if (_rootPath == rootPath)
        return;
    _rootPath = std::move(rootPath);
    markChanged();
}

void ArticulationComponent::setMeshAssetBasePath(
    std::string meshAssetBasePath) {
    requireVisualMetadata();
    if (_meshAssetBasePath == meshAssetBasePath)
        return;
    _meshAssetBasePath = std::move(meshAssetBasePath);
    markChanged();
}

void ArticulationComponent::setBodyCount(int bodyCount) {
    requireVisualMetadata();
    if (_bodyCount == bodyCount)
        return;
    _bodyCount = bodyCount;
    markChanged();
}

void ArticulationComponent::setRenderPrimCount(int renderPrimCount) {
    requireVisualMetadata();
    if (_renderPrimCount == renderPrimCount)
        return;
    _renderPrimCount = renderPrimCount;
    markChanged();
}

void ArticulationComponent::setSplitVisualGeoms(bool splitVisualGeoms) {
    requireVisualMetadata();
    if (_splitVisualGeoms == splitVisualGeoms)
        return;
    _splitVisualGeoms = splitVisualGeoms;
    markChanged();
}

void ArticulationComponent::setArticulationMetadata(
    std::string rootPath, std::string assetPath, std::string meshAssetBasePath,
    int bodyCount, int renderPrimCount, bool splitVisualGeoms) {
    requireVisualMetadata();
    const bool changed = _rootPath != rootPath || _assetPath != assetPath ||
                         _meshAssetBasePath != meshAssetBasePath ||
                         _bodyCount != bodyCount ||
                         _renderPrimCount != renderPrimCount ||
                         _splitVisualGeoms != splitVisualGeoms;
    if (!changed)
        return;
    _rootPath = std::move(rootPath);
    _assetPath = std::move(assetPath);
    _meshAssetBasePath = std::move(meshAssetBasePath);
    _bodyCount = bodyCount;
    _renderPrimCount = renderPrimCount;
    _splitVisualGeoms = splitVisualGeoms;
    markChanged();
}

} // namespace Scene
} // namespace KE
