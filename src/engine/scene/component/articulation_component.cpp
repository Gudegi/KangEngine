#include "engine/scene/component/articulation_component.hpp"
#include "animation/skeleton_math.hpp"
#include "asset/rigid_desc.hpp"
#include "engine/scene/component/rigid_body_component.hpp"
#include "engine/scene/component/transform_component.hpp"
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

    if (!std::isfinite(position) || !std::isfinite(velocity))
        throw std::invalid_argument(path + ": invalid initial state for " +
                                    joint.name);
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
    int axes = 0;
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
    // A spherical joint stores three adjacent scalar coordinates sharing
    // one pair of anchors. Only the first coordinate creates a tree edge.
    std::unordered_map<const ArticulationJoint*, int> axes;
    for (size_t i = 0; i < joints.size(); ++i) {
        const auto& edge = joints[i];
        const auto& joint = edge.joint;
        if (joint.name.empty() || !names.insert(joint.name).second ||
            !inbound.insert(edge.child).second || !root.getChild(edge.parent) ||
            !root.getChild(edge.child))
            throw std::invalid_argument(
                path + ": duplicate or missing joint endpoint for " +
                joint.name);
        children[edge.parent].push_back(&edge);
        int count = 1;
        while (i + count < joints.size() &&
               joints[i + count].child == edge.child)
            ++count;
        if (count != 1) {
            if (count != 3)
                throw std::invalid_argument(path +
                                            ": expected three rotation axes");
            for (int k = 0; k < count; ++k) {
                const auto& part = joints[i + k];
                if (part.parent != edge.parent || part.axis != k ||
                    part.joint.type != JointType::Revolute ||
                    !part.pos0.isApprox(edge.pos0) ||
                    !part.pos1.isApprox(edge.pos1) ||
                    !part.rot0.isApprox(edge.rot0) ||
                    !part.rot1.isApprox(edge.rot1) ||
                    (k && (part.joint.name.empty() ||
                           !names.insert(part.joint.name).second)))
                    throw std::invalid_argument(
                        path + ": invalid spherical joint " + edge.child);
            }
        }
        axes[&edge] = count;
        i += count - 1;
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
        const auto rigid = link.getRigidBodyComponent();
        if (inbound.count(link.getName())) {
            if (rigid->linearVelocity() != glm::vec3(0.f) ||
                rigid->angularVelocity() != glm::vec3(0.f))
                throw std::invalid_argument(
                    link.getPath() + ": set velocities on the free base");
        } else {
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
            pending.push_back(
                {root.getChild((*it)->child), *it, idx, axes.at(*it)});
    }
    if (links.size() != inbound.size() + 1)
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
    // File order only breaks ties between siblings. Keep the edges in DFS
    // order so resets never rebuild the link tree or consult live poses.
    const auto links = resolveLinkTree(root, joints);
    std::vector<ArticulationJoint> ordered;
    ordered.reserve(joints.size());
    for (const auto& link : links)
        for (int k = 0; k < link.axes; ++k)
            ordered.push_back(std::move(joints[link.edge - joints.data() + k]));
    if (!component)
        component = root.addArticulationComponent();
    else if (!component->hasJointTree())
        throw std::invalid_argument(root.getPath() +
                                    ": existing articulation visual metadata");
    component->_bodyCount = static_cast<int>(links.size());
    component->_joints = std::move(ordered);
    component->markChanged();
}

ArticulationComponent::DofState ArticulationComponent::initialDofState() const {
    requireAttached();
    if (!hasJointTree())
        throw std::logic_error(rootPath() + ": missing joint tree");
    DofState result;
    for (const auto& edge : _joints) {
        if (edge.joint.type == JointType::Fixed)
            continue;
        result.first.push_back(edge.position);
        result.second.push_back(edge.velocity);
    }
    return result;
}

void ArticulationComponent::setInitialDofState(
    const std::vector<float>& positions, const std::vector<float>& velocities) {
    requireAttached();
    if (!hasJointTree() || isRegistered())
        throw std::logic_error(rootPath() +
                               ": expected an unregistered joint tree");
    const size_t count =
        std::count_if(_joints.begin(), _joints.end(), [](const auto& edge) {
            return edge.joint.type != JointType::Fixed;
        });
    if (positions.size() != count || velocities.size() != count)
        throw std::invalid_argument(rootPath() +
                                    ": expected one state per DOF");
    for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(positions[i]) || !std::isfinite(velocities[i]))
            throw std::invalid_argument(rootPath() +
                                        ": invalid initial DOF state");

    prepareJointEdit();
    size_t idx = 0;
    for (auto& edge : _joints) {
        if (edge.joint.type == JointType::Fixed)
            continue;
        edge.position = positions[idx];
        edge.velocity = velocities[idx++];
    }
    markChanged();
}

void ArticulationComponent::setInitialJointState(size_t jointIdx,
                                                 float position,
                                                 float velocity) {
    requireAttached();
    auto& edge = _joints.at(jointIdx);
    if (isRegistered() || edge.joint.type == JointType::Fixed ||
        !std::isfinite(position) || !std::isfinite(velocity))
        throw std::invalid_argument(rootPath() + ": invalid joint state edit");
    if (position != edge.position)
        prepareJointEdit();
    edge.position = position;
    edge.velocity = velocity;
    markChanged();
    _owner->notifyEdit();
}

namespace {
bool samePose(const glm::mat4& a, const glm::mat4& b) {
    for (int i = 0; i < 4; ++i)
        if (!(glm::length(a[i] - b[i]) <= 1e-4f))
            return false;
    return true;
}

// The edges are already in DFS order. A file may store all links at rest
// or all at the initial coordinates, but not an unrelated or mixed pose.
bool linksAtRest(const Prim& root,
                 const std::vector<ArticulationJoint>& joints) {
    auto* base = root.getChild(joints.front().parent);
    if (!base || !samePose(base->computeLocalMatrix(), glm::mat4(1.f)))
        throw std::invalid_argument(root.getPath() +
                                    ": expected an untransformed base link");

    bool atRest = true, atInitial = true;
    for (const auto& edge : joints) {
        auto* parent = root.getChild(edge.parent);
        auto* child = root.getChild(edge.child);
        if (!parent || !child)
            throw std::invalid_argument(root.getPath() +
                                        ": missing joint link");
        const auto actual = child->computeLocalMatrix();
        const auto frame = parent->computeLocalMatrix() *
                           Animation::transformToMat4(edge.rot0, edge.pos0);
        const auto inverse = edge.rot1.conjugate();
        const auto anchor =
            Animation::transformToMat4(inverse, -(inverse * edge.pos1));
        const bool rest = samePose(actual, frame * anchor);
        atRest &= rest;
        if (edge.position == 0) {
            atInitial &= rest;
        } else if (atInitial) {
            const auto axis = Eigen::Vector3f::Unit(edge.axis);
            Eigen::Vector3f pos = Eigen::Vector3f::Zero();
            Eigen::Quaternionf rot = Eigen::Quaternionf::Identity();
            if (edge.joint.type == JointType::Revolute)
                rot = Eigen::AngleAxisf(edge.position, axis);
            else
                pos = axis * edge.position;
            atInitial = samePose(
                actual, frame * Animation::transformToMat4(rot, pos) * anchor);
        }
        if (!atRest && !atInitial)
            throw std::invalid_argument(
                child->getPath() + ": expected the rest or initial joint pose");
    }
    return atRest;
}
} // namespace

void ArticulationComponent::prepareJointEdit() {
    // Rebase imported poses once before replacing their initial coordinates.
    if (linksAtRest(*owner(), _joints))
        return;
    for (const auto& edge : _joints) {
        const auto pose = owner()->getChild(edge.parent)->computeLocalMatrix();
        auto* child = owner()->getChild(edge.child);
        child->setLocalMatrix(
            pose * Animation::transformToMat4(edge.relativeRotation(),
                                              edge.relativeTranslation()));
    }
}

void ArticulationComponent::validate() const {
    requireAttached();
    resolveLinkTree(*owner(), _joints);
    linksAtRest(*owner(), _joints);
}

Asset::ArticulationDesc
ArticulationComponent::buildArticulationDesc(bool validateInitialPose) const {
    requireAttached();
    Asset::ArticulationDesc result;
    result.traversalOrder = "DFS";
    std::vector<std::string> bodies;
    std::vector<int> parents, counts;
    std::vector<Eigen::Vector3f> positions;
    std::vector<Eigen::Quaternionf> rotations;
    const auto links = resolveLinkTree(*owner(), _joints);
    if (validateInitialPose)
        linksAtRest(*owner(), _joints);
    for (const auto& [link, edge, parent, axes] : links) {
        const auto* body = link->getRigidBody();
        const int idx = static_cast<int>(bodies.size());
        bodies.push_back(link->getName());
        parents.push_back(parent);
        positions.push_back(edge ? edge->relativeTranslation()
                                 : Eigen::Vector3f::Zero());
        rotations.push_back(edge ? edge->relativeRotation()
                                 : Eigen::Quaternionf::Identity());
        const bool movable = edge && edge->joint.type != JointType::Fixed;
        counts.push_back(movable ? axes : 0);
        if (movable)
            for (int k = 0; k < axes; ++k)
                result.joints[idx].push_back(edge[k].childJoint());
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
                    if (it->second.size() == 3) {
                        Eigen::Matrix3f basis;
                        for (int k = 0; k < 3; ++k) {
                            const auto& part = it->second[k];
                            if (!part.jointOffset.isApprox(joint.jointOffset))
                                throw std::invalid_argument(
                                    name + ": distinct joint anchors");
                            basis.col(k) = part.axis;
                        }
                        if (!basis.isUnitary(1e-5f) || basis.determinant() < 0)
                            throw std::invalid_argument(
                                name + ": expected right-handed rotation axes");
                        edge.joint = joint;
                        edge.pos1 = joint.jointOffset;
                        edge.rot1 = Eigen::Quaternionf(basis);
                    } else {
                        if (it->second.size() != 1 ||
                            !(joint.axis.norm() > 0) || !joint.axis.allFinite())
                            throw std::invalid_argument(
                                root.getPath() +
                                ": expected one joint axis for " + name);
                        edge.joint = joint;
                        edge.pos1 = joint.jointOffset;
                        edge.rot1 = Eigen::Quaternionf::FromTwoVectors(
                            Eigen::Vector3f::UnitX(), joint.axis);
                    }
                }
                edge.rot0 = rot * edge.rot1;
                edge.pos0 = pos + rot * edge.pos1;
                if (it != data.joints.end() && it->second.size() == 3) {
                    auto part = edge;
                    for (int k = 1; k < 3; ++k) {
                        part.axis = k;
                        part.joint = it->second[k];
                        joints.push_back(part);
                    }
                }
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
