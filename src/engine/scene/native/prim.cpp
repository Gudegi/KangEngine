///
/// Scene Prim Implementation
///

#include "prim.hpp"
#include "engine/scene/component/rigid_body_component.hpp"
#include "engine/scene/component/physics_inspection_component.hpp"
#include "engine/scene/component/transform_component.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/component/light_component.hpp"
#include "engine/scene/component/camera_component.hpp"
#include "engine/scene/component/material_binding_component.hpp"
#include "engine/scene/component/resource_component.hpp"
#include "engine/scene/component/selection_component.hpp"
#include "engine/scene/component/articulation_component.hpp"
#include "engine/scene/component/articulation_binding_component.hpp"
#include "engine/scene/component/collision_shape_component.hpp"
#include "engine/scene/scene_backend.hpp"
#include "geometry/primitive_mesh.hpp"
#include "utils/types.hpp"
#include <glm/ext/quaternion_transform.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/matrix_decompose.hpp>
#include <glm/ext/scalar_constants.hpp>
#include <glm/fwd.hpp>
#include <glm/geometric.hpp>
#include <glm/trigonometric.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <sstream>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include "xform_token.hpp"

namespace KE {
namespace Scene {

namespace {
bool isRenderableType(PrimType type) {
    return type == PrimType::Mesh || type == PrimType::MeshInstance;
}

} // namespace

Prim::Prim(const std::string& name, PrimType type, Prim* parent)
    : _name(name), _type(type), _parent(parent) {
    _renderable = isRenderableType(type);
    if (_type != PrimType::Resource) {
        _transformComponent =
            std::shared_ptr<TransformComponent>(new TransformComponent(this));
    }
    _selectionComponent =
        std::shared_ptr<SelectionComponent>(new SelectionComponent(this));
    if (_type == PrimType::Root) {
        _selectionComponent->setPickable(false);
        _selectionComponent->setSelectable(false);
        _selectionComponent->setManipulatable(false);
        _selectionComponent->setForceDraggable(false);
        _selectionComponent->setInteractionKind(InteractionKind::Helper);
    } else if (_type == PrimType::Resource) {
        _selectionComponent->setPickable(false);
        _selectionComponent->setManipulatable(false);
        _selectionComponent->setForceDraggable(false);
        _selectionComponent->setInteractionKind(InteractionKind::Resource);
    }

    // Initialize prim path
    if (parent == nullptr) {
        _path = "/"; // root
    } else if (parent->getPath() == "/") {
        _path = "/" + name;
    } else {
        _path = parent->getPath() + "/" + name;
    }
}

Prim::~Prim() {
    removePhysicsInspectionComponent();
    if (_rigidBodyComponent)
        _rigidBodyComponent->detach();
    if (_transformComponent)
        _transformComponent->detach();
    if (_meshComponent)
        _meshComponent->detach();
    if (_renderComponent)
        _renderComponent->detach();
    if (_lightComponent)
        _lightComponent->detach();
    if (_cameraComponent)
        _cameraComponent->detach();
    if (_materialBindingComponent)
        _materialBindingComponent->detach();
    if (_resourceComponent)
        _resourceComponent->detach();
    if (_selectionComponent)
        _selectionComponent->detach();
    if (_articulationComponent)
        _articulationComponent->detach();
    if (_articulationBindingComponent)
        _articulationBindingComponent->detach();
    if (_collisionShapeComponent)
        _collisionShapeComponent->detach();
}

void Prim::setStaged(bool staged) {
    if (_staged == staged)
        return;
    _staged = staged;
    for (auto* p = this; p; p = p->_parent) {
        if (staged)
            ++p->_stagedCount;
        else
            --p->_stagedCount;
    }
    if (_parent)
        _parent->markStructureChanged();
}

void Prim::observeEdits(const std::function<void(const Prim&)>* observer) {
    _editObserver = observer;
    for (auto& child : _children)
        child->observeEdits(observer);
}

Prim* Prim::addChild(const std::string& name, PrimType type) {
    if (_childrenMap.count(name))
        throw std::invalid_argument("Child name is occupied or reserved: " + name);
    auto child = std::make_unique<Prim>(name, type, this);
    Prim* childPtr = child.get();

    _childrenMap[name] = childPtr;
    _children.emplace_back(std::move(child));
    markStructureChanged();
    childPtr->_editObserver = _editObserver;
    childPtr->notifyEdit();

    return childPtr;
}

bool Prim::removeChild(const std::string& name) {
    auto mapIt = _childrenMap.find(name);
    if (mapIt == _childrenMap.end())
        return false;

    Prim* target = mapIt->second;
    if (target->containsStagedImport())
        return false;
    target->notifyEdit();
    _childrenMap.erase(mapIt);
    _children.erase(std::remove_if(_children.begin(), _children.end(),
                                   [target](const auto& child) {
                                       return child.get() == target;
                                   }),
                    _children.end());
    markWorldTransformDirtyRecursive();
    markStructureChanged();
    return true;
}

std::unique_ptr<Prim> Prim::takeChild(Prim& child, size_t& index) {
    auto it = std::find_if(_children.begin(), _children.end(),
                           [&](const auto& p) { return p.get() == &child; });
    if (it == _children.end() || child.containsStagedImport())
        throw std::invalid_argument("Cannot detach " + child._path);
    index = size_t(it - _children.begin());
    auto result = std::move(*it);
    _children.erase(it);
    _childrenMap.erase(child._name);
    child._parent = nullptr;
    child.observeEdits(nullptr);
    child.markWorldTransformDirtyRecursive();
    markStructureChanged();
    return result;
}

void Prim::restoreChild(std::unique_ptr<Prim>& child, size_t index) {
    if (_childrenMap.count(child->_name))
        throw std::invalid_argument("Object already exists at " + child->_path);
    _children.reserve(_children.size() + 1);
    _childrenMap.emplace(child->_name, child.get());
    child->_parent = this;
    child->observeEdits(_editObserver);
    child->markWorldTransformDirtyRecursive();
    _children.insert(_children.begin() + std::min(index, _children.size()), std::move(child));
    markStructureChanged();
}

bool Prim::reparent(Prim& parent, std::optional<size_t> index) {
    // Registered links must stay siblings for the lifetime of their binding.
    if (_rigidBodyComponent && _rigidBodyComponent->isRegistered() &&
        ((_parent && _parent->hasArticulationComponent()) ||
         parent.hasArticulationComponent()))
        return false;
    if (!_parent || !_transformComponent || !parent._transformComponent ||
        containsStagedImport() || parent._childrenMap.count(_name))
        return false;

    Prim* root = this;
    while (root->_parent)
        root = root->_parent;
    Prim* destination = &parent;
    while (destination->_parent) {
        if (destination == this)
            return false;
        destination = destination->_parent;
    }
    const float det = glm::determinant(parent.computeWorldMatrix());
    if (root != destination || !std::isfinite(det) || std::abs(det) < 1e-8f)
        return false;

    // Transfer ownership without detaching components or moving Prim objects.
    const glm::mat4 world = computeWorldMatrix();
    auto& siblings = _parent->_children;
    auto it = std::find_if(siblings.begin(), siblings.end(),
                           [this](const auto& p) { return p.get() == this; });
    if (it == siblings.end())
        return false;
    auto& children = parent._children;
    const size_t slot = std::min(index.value_or(children.size()), children.size());
    children.reserve(children.size() + 1);
    parent._childrenMap.emplace(_name, this);
    children.insert(children.begin() + slot, std::move(*it));
    siblings.erase(it);
    _parent->_childrenMap.erase(_name);
    _parent->markStructureChanged();
    _parent = &parent;

    const auto updatePaths = [](auto& self, Prim& node) -> void {
        const auto& prefix = node._parent->_path;
        node._path =
            prefix == "/" ? "/" + node._name : prefix + "/" + node._name;
        for (auto& child : node._children)
            self(self, *child);
    };
    updatePaths(updatePaths, *this);
    markStructureChanged();
    setWorldMatrix(world);
    return true;
}

void Prim::markStructureChanged() {
    for (auto* prim = this; prim; prim = prim->_parent)
        ++prim->_structureVersion;
}

Prim* Prim::getChild(const std::string& name) const {
    auto it = _childrenMap.find(name);
    if (it != _childrenMap.end() && !it->second->_staged) {
        return it->second;
    }
    return nullptr;
}

Prim* Prim::getPrimAtPath(const std::string& path) {
    // "/" → 루트
    if (path == "/" || path.empty()) {
        return this;
    }

    // "/World/Cube" 파싱
    std::string pathCopy = path;
    if (pathCopy[0] == '/') {
        pathCopy = pathCopy.substr(1); // "/" 제거
    }

    // 순차 탐색
    Prim* current = this;
    size_t start = 0;
    size_t end = pathCopy.find('/');

    while (end != std::string::npos) {
        std::string part = pathCopy.substr(start, end - start);
        if (!part.empty()) {
            current = current->getChild(part);
            if (!current)
                return nullptr;
        }
        start = end + 1;
        end = pathCopy.find('/', start);
    }

    // Last part
    std::string part = pathCopy.substr(start);
    if (!part.empty()) {
        current = current->getChild(part);
    }
    return current;
}

bool Prim::hasChildren() const {
    if (!_stagedCount)
        return !_children.empty();
    for (const auto& child : _children)
        if (!child->_staged)
            return true;
    return false;
}

std::vector<Prim*> Prim::getChildren() const {
    std::vector<Prim*> result;
    result.reserve(_children.size());
    for (const auto& child : _children) {
        if (!child->_staged)
            result.emplace_back(child.get());
    }
    return result;
}

void Prim::setMeshData(std::shared_ptr<MeshData> data) {
    if (!_meshComponent)
        addMeshComponent();
    _meshComponent->setMeshData(std::move(data));
}

std::shared_ptr<MeshData> Prim::getMeshData() const {
    return _meshComponent ? _meshComponent->meshData() : nullptr;
}

void Prim::setMeshSourcePath(const std::string& path) {
    if (!_meshComponent)
        addMeshComponent();
    _meshComponent->setMeshSourcePath(path);
}

const std::string& Prim::getMeshSourcePath() const {
    static const std::string empty;
    return _meshComponent ? _meshComponent->meshSourcePath() : empty;
}

std::shared_ptr<MeshData> Prim::resolveMeshData() const {
    return _meshComponent ? _meshComponent->resolveMeshData() : nullptr;
}

std::shared_ptr<MeshComponent> Prim::addMeshComponent() {
    if (_type != PrimType::Mesh && _type != PrimType::MeshInstance &&
        _type != PrimType::Resource)
        throw std::runtime_error(
            "Prim '" + _path +
            "' must be PrimType::Mesh, MeshInstance, or Resource to add a "
            "MeshComponent");
    if (_meshComponent)
        throw std::runtime_error("Prim '" + _path +
                                 "' already has a MeshComponent");
    _meshComponent = std::shared_ptr<MeshComponent>(new MeshComponent(this));
    return _meshComponent;
}

std::shared_ptr<MeshComponent> Prim::getMeshComponent() const {
    return _meshComponent;
}

bool Prim::removeMeshComponent() {
    if (!_meshComponent)
        return false;
    _meshComponent->detach();
    _meshComponent.reset();
    if (_renderComponent)
        _renderComponent->markChanged();
    return true;
}

std::shared_ptr<TransformComponent> Prim::getTransformComponent() const {
    return _transformComponent;
}

std::shared_ptr<RenderComponent> Prim::addRenderComponent() {
    if (_renderComponent)
        throw std::runtime_error("Prim '" + _path +
                                 "' already has a RenderComponent");
    _renderComponent =
        std::shared_ptr<RenderComponent>(new RenderComponent(this));
    markStructureChanged();
    return _renderComponent;
}

std::shared_ptr<RenderComponent> Prim::getRenderComponent() const {
    return _renderComponent;
}

bool Prim::removeRenderComponent() {
    if (!_renderComponent)
        return false;
    _renderComponent->detach();
    _renderComponent.reset();
    markStructureChanged();
    return true;
}

void Prim::setDisplayColor(glm::vec3 color) {
    const auto rgba = getDisplayColorAlpha();
    setDisplayColorAlpha(glm::vec4(color, rgba ? rgba->a : 1.0f));
}

std::optional<glm::vec3> Prim::getDisplayColor() const {
    const auto color = getDisplayColorAlpha();
    return color ? std::optional<glm::vec3>(glm::vec3(*color)) : std::nullopt;
}

void Prim::setDisplayColorAlpha(glm::vec4 color) {
    if (!_renderComponent)
        addRenderComponent();
    _renderComponent->setDisplayColor(color);
}

std::optional<glm::vec4> Prim::getDisplayColorAlpha() const {
    return _renderComponent ? _renderComponent->displayColor() : std::nullopt;
}

std::shared_ptr<MaterialBindingComponent> Prim::addMaterialBindingComponent() {
    if (_materialBindingComponent)
        throw std::runtime_error("Prim '" + _path +
                                 "' already has a MaterialBindingComponent");
    _materialBindingComponent = std::shared_ptr<MaterialBindingComponent>(
        new MaterialBindingComponent(this));
    return _materialBindingComponent;
}

std::shared_ptr<MaterialBindingComponent>
Prim::getMaterialBindingComponent() const {
    return _materialBindingComponent;
}

bool Prim::removeMaterialBindingComponent() {
    if (!_materialBindingComponent)
        return false;
    _materialBindingComponent->detach();
    _materialBindingComponent.reset();
    return true;
}

void Prim::setMaterial(Material* material) {
    if (!_materialBindingComponent)
        addMaterialBindingComponent();
    _materialBindingComponent->setMaterial(material);
}

Material* Prim::getMaterial() const {
    return _materialBindingComponent ? _materialBindingComponent->material()
                                     : nullptr;
}

std::shared_ptr<LightComponent> Prim::addLightComponent() {
    if (_type != PrimType::Light)
        throw std::runtime_error(
            "Prim '" + _path +
            "' must be PrimType::Light to add a LightComponent");
    if (_lightComponent)
        throw std::runtime_error("Prim '" + _path +
                                 "' already has a LightComponent");
    _lightComponent = std::shared_ptr<LightComponent>(new LightComponent(this));
    return _lightComponent;
}

std::shared_ptr<LightComponent> Prim::getLightComponent() const {
    return _lightComponent;
}

bool Prim::removeLightComponent() {
    if (!_lightComponent)
        return false;
    _lightComponent->detach();
    _lightComponent.reset();
    return true;
}

std::shared_ptr<CameraComponent> Prim::addCameraComponent() {
    if (_type != PrimType::Camera)
        throw std::runtime_error(
            "Prim '" + _path +
            "' must be PrimType::Camera to add a CameraComponent");
    if (_cameraComponent)
        throw std::runtime_error("Prim '" + _path +
                                 "' already has a CameraComponent");
    _cameraComponent =
        std::shared_ptr<CameraComponent>(new CameraComponent(this));
    return _cameraComponent;
}

std::shared_ptr<CameraComponent> Prim::getCameraComponent() const {
    return _cameraComponent;
}

bool Prim::removeCameraComponent() {
    if (!_cameraComponent)
        return false;
    _cameraComponent->detach();
    _cameraComponent.reset();
    return true;
}

std::shared_ptr<ResourceComponent> Prim::addResourceComponent() {
    if (_type != PrimType::Resource)
        throw std::runtime_error(
            "Prim '" + _path +
            "' must be PrimType::Resource to add a ResourceComponent");
    if (_resourceComponent)
        throw std::runtime_error("Prim '" + _path +
                                 "' already has a ResourceComponent");
    _resourceComponent =
        std::shared_ptr<ResourceComponent>(new ResourceComponent(this));
    return _resourceComponent;
}

std::shared_ptr<ResourceComponent> Prim::getResourceComponent() const {
    return _resourceComponent;
}

bool Prim::removeResourceComponent() {
    if (!_resourceComponent)
        return false;
    _resourceComponent->detach();
    _resourceComponent.reset();
    return true;
}

std::shared_ptr<SelectionComponent> Prim::addSelectionComponent() {
    if (_selectionComponent)
        throw std::runtime_error("Prim '" + _path +
                                 "' already has a SelectionComponent");
    _selectionComponent =
        std::shared_ptr<SelectionComponent>(new SelectionComponent(this));
    return _selectionComponent;
}

std::shared_ptr<SelectionComponent> Prim::getSelectionComponent() const {
    return _selectionComponent;
}

bool Prim::removeSelectionComponent() {
    if (!_selectionComponent)
        return false;
    _selectionComponent->detach();
    _selectionComponent.reset();
    return true;
}

std::shared_ptr<ArticulationComponent> Prim::addArticulationComponent() {
    if (_rigidBodyComponent)
        throw std::invalid_argument(
            getPath() + ": a rigid body cannot own an articulation");
    if (_articulationComponent)
        throw std::runtime_error("Prim '" + _path +
                                 "' already has an ArticulationComponent");
    _articulationComponent =
        std::shared_ptr<ArticulationComponent>(new ArticulationComponent(this));
    return _articulationComponent;
}

std::shared_ptr<ArticulationComponent>
Prim::getArticulationComponent() const {
    return _articulationComponent;
}

bool Prim::removeArticulationComponent() {
    if (!_articulationComponent)
        return false;
    _articulationComponent->detach();
    _articulationComponent.reset();
    return true;
}

std::shared_ptr<ArticulationBindingComponent>
Prim::addArticulationBindingComponent() {
    if (_articulationBindingComponent)
        throw std::runtime_error(
            "Prim '" + _path + "' already has an ArticulationBindingComponent");
    _articulationBindingComponent =
        std::shared_ptr<ArticulationBindingComponent>(
            new ArticulationBindingComponent(this));
    return _articulationBindingComponent;
}

std::shared_ptr<ArticulationBindingComponent>
Prim::getArticulationBindingComponent() const {
    return _articulationBindingComponent;
}

bool Prim::removeArticulationBindingComponent() {
    if (!_articulationBindingComponent)
        return false;
    _articulationBindingComponent->detach();
    _articulationBindingComponent.reset();
    return true;
}

std::shared_ptr<RigidBodyComponent>
Prim::addRigidBodyComponent(const Asset::RigidDesc& data, bool dynamic) {
    if (_rigidBodyComponent || _articulationComponent ||
        (_type != PrimType::Xform && _type != PrimType::Mesh))
        throw std::invalid_argument(getPath() +
                                    ": expected an unbound Xform or Mesh");
    _rigidBodyComponent = std::shared_ptr<RigidBodyComponent>(
        new RigidBodyComponent(this, data, dynamic));
    markStructureChanged();
    return _rigidBodyComponent;
}

void Prim::setRigidBody(const Asset::RigidDesc& data, bool dynamic) {
    if (_rigidBodyComponent)
        _rigidBodyComponent->setData(data, dynamic);
    else
        addRigidBodyComponent(data, dynamic);
}

const Asset::RigidDesc* Prim::getRigidBody() const {
    return _rigidBodyComponent ? &_rigidBodyComponent->data() : nullptr;
}

bool Prim::isDynamicRigidBody() const {
    return _rigidBodyComponent && _rigidBodyComponent->isDynamic();
}

glm::mat4 Prim::computeRigidBodyPose() const {
    if (!_rigidBodyComponent)
        throw std::invalid_argument(getPath() + ": missing rigid body");
    return computeRigidPose();
}

glm::mat4 Prim::computeRigidPose() const {
    for (const auto* parent = _parent; parent; parent = parent->_parent)
        if (parent->getRigidBody())
            throw std::invalid_argument(getPath() + ": nested rigid bodies");

    // Scale belongs on visual children or in the collider dimensions.
    // Actor poses contain only translation and a proper rotation.
    const auto world = _transformComponent->computeWorldMatrix();
    // Inverting a rotated parent can round the affine row during world sync.
    const glm::vec4 affineRow(world[0][3], world[1][3], world[2][3],
                              world[3][3]);
    if (!(glm::length(affineRow - glm::vec4(0, 0, 0, 1)) <= 1e-5f))
        throw std::invalid_argument(getPath() + ": invalid rigid transform");
    const glm::mat3 axes(world);
    const auto gram = glm::transpose(axes) * axes;
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(world[3][i]) ||
            !(glm::length(gram[i] - glm::mat3(1)[i]) < 1e-4f))
            throw std::invalid_argument(getPath() +
                                        ": expected a rigid transform");
    if (glm::determinant(axes) < 0)
        throw std::invalid_argument(getPath() + ": invalid rigid transform");
    return world;
}

bool Prim::removeRigidBodyComponent() {
    if (!_rigidBodyComponent)
        return false;
    _rigidBodyComponent->detach();
    _rigidBodyComponent.reset();
    markStructureChanged();
    return true;
}

std::shared_ptr<PhysicsInspectionComponent> Prim::addPhysicsInspectionComponent() {
    if (_physicsInspectionComponent)
        throw std::logic_error("Prim already has a PhysicsInspectionComponent");
    _physicsInspectionComponent = std::shared_ptr<PhysicsInspectionComponent>(
        new PhysicsInspectionComponent(this));
    return _physicsInspectionComponent;
}

bool Prim::removePhysicsInspectionComponent() {
    if (!_physicsInspectionComponent)
        return false;
    _physicsInspectionComponent->detach();
    _physicsInspectionComponent.reset();
    return true;
}

std::shared_ptr<CollisionShapeComponent> Prim::addCollisionShapeComponent() {
    if (_collisionShapeComponent)
        throw std::runtime_error("Prim '" + _path +
                                 "' already has a CollisionShapeComponent");
    _collisionShapeComponent =
        std::shared_ptr<CollisionShapeComponent>(
            new CollisionShapeComponent(this));
    return _collisionShapeComponent;
}

std::shared_ptr<CollisionShapeComponent>
Prim::getCollisionShapeComponent() const {
    return _collisionShapeComponent;
}

bool Prim::removeCollisionShapeComponent() {
    if (!_collisionShapeComponent)
        return false;
    _collisionShapeComponent->detach();
    _collisionShapeComponent.reset();
    return true;
}

LightType Prim::getLightType(LightType defaultType) const {
    return _lightComponent ? _lightComponent->type() : defaultType;
}

void Prim::setDirectionalLight(const DirectionalLight& light) {
    if (!_lightComponent)
        addLightComponent();
    _lightComponent->setDirectionalLight(light);
}

DirectionalLight Prim::getDirectionalLight() {
    return _lightComponent ? _lightComponent->directionalLight()
                           : DirectionalLight{};
}

void Prim::setPointLight(const PointLight& light) {
    if (!_lightComponent)
        addLightComponent();
    _lightComponent->setPointLight(light);
}

PointLight Prim::getPointLight() {
    if (_lightComponent)
        return _lightComponent->pointLight();
    PointLight light;
    light.position = getLocalTranslation();
    return light;
}

void Prim::setSpotLight(const SpotLight& light) {
    if (!_lightComponent)
        addLightComponent();
    _lightComponent->setSpotLight(light);
}

SpotLight Prim::getSpotLight() {
    if (_lightComponent)
        return _lightComponent->spotLight();
    SpotLight light;
    light.position = getLocalTranslation();
    return light;
}

void Prim::setRectLight(const RectLight& light) {
    if (!_lightComponent)
        addLightComponent();
    _lightComponent->setRectLight(light);
}

RectLight Prim::getRectLight() const {
    return _lightComponent ? _lightComponent->rectLight() : RectLight{};
}

void Prim::setDomeLight(const DomeLight& light) {
    if (!_lightComponent)
        addLightComponent();
    _lightComponent->setDomeLight(light);
}

DomeLight Prim::getDomeLight() const {
    return _lightComponent ? _lightComponent->domeLight() : DomeLight{};
}

bool Prim::isActiveInHierarchy() const {
    for (const Prim* prim = this; prim; prim = prim->_parent) {
        if (!prim->_active)
            return false;
    }
    return true;
}

bool Prim::isVisibleInHierarchy() const {
    for (const Prim* prim = this; prim; prim = prim->_parent) {
        if (!prim->_visible)
            return false;
    }
    return true;
}

void Prim::setVisible(bool visible) {
    if (_visible == visible)
        return;
    _visible = visible;
    notifyEdit();
    if (_renderComponent)
        _renderComponent->markChanged();
}

void Prim::setActive(bool active) {
    if (_active == active)
        return;
    _active = active;
    notifyEdit();
}

Prim* Prim::resolveManipulationTarget() {
    for (Prim* prim = this; prim; prim = prim->_parent) {
        switch (prim->_manipulationPolicy) {
        case ManipulationPolicy::Inherit:
            break;
        case ManipulationPolicy::Self:
            return prim;
        case ManipulationPolicy::Parent:
            return prim->_parent ? prim->_parent : prim;
        case ManipulationPolicy::Root:
            return prim;
        case ManipulationPolicy::Disabled:
            return nullptr;
        }
    }
    return this;
}

const Prim* Prim::resolveManipulationTarget() const {
    return const_cast<Prim*>(this)->resolveManipulationTarget();
}

Prim* Prim::defineManipulationGroup(SceneBackend* scene,
                                    const std::string& path) {
    if (!scene)
        return nullptr;
    Prim* prim = scene->definePrim(path, PrimType::Xform);
    if (prim)
        prim->setManipulationPolicy(ManipulationPolicy::Root);
    return prim;
}

MeshData Prim::createSquareData(float scale) { return createCubeData(scale); }

MeshData Prim::createCubeData(float scale) {
    return Geometry::createCube(scale);
}

MeshData Prim::createPlaneData(float scale) {
    return Geometry::createPlane(scale, UpAxis::Y);
}

MeshData Prim::createPlaneData(float scale, UpAxis upAxis) {
    return Geometry::createPlane(scale, upAxis);
}

MeshData Prim::createSphereData(float radius, int numLongitudes,
                                int numLatitudes) {
    return Geometry::createSphere(radius, numLongitudes, numLatitudes);
}

MeshData Prim::createRectangleData(float xScale, float yScale, float zScale) {
    return Geometry::createBox(xScale, yScale, zScale);
}

MeshData Prim::createCylinderData(float radius, float length, int segments) {
    return Geometry::createCylinder(radius, length, UpAxis::Y, segments);
}

MeshData Prim::createCylinderData(float radius, float length, UpAxis upAxis,
                                  int segments) {
    return Geometry::createCylinder(radius, length, upAxis, segments);
}

MeshData Prim::createArrowData(float baseRadius, float baseHeight,
                               int segments) {
    return Geometry::createArrow(baseRadius, baseHeight, UpAxis::Y, -1.0f,
                                 -1.0f, segments);
}

MeshData Prim::createArrowData(float baseRadius, float baseHeight,
                               UpAxis upAxis, float capRadius, float capHeight,
                               int segments) {
    return Geometry::createArrow(baseRadius, baseHeight, upAxis, capRadius,
                                 capHeight, segments);
}

MeshData Prim::createCapsuleData(float radius, float height, UpAxis upAxis,
                                 int segments) {
    return Geometry::createCapsule(radius, height, upAxis, segments);
}

MeshData Prim::createConeData(float radius, float height, UpAxis upAxis,
                              int segments) {
    return Geometry::createCone(radius, height, upAxis, segments);
}

void Prim::traverse(std::function<void(Prim*)> func) {
    if (_staged || !isActiveInHierarchy())
        return;
    func(this);
    for (auto& child : _children) {
        child->traverse(func);
    }
}

void Prim::setAttributeValue(const Token& name, AttributeValue value) {
    if (XformTokens::isXformAttribute(name)) {
        getTransformComponentOrThrow().setXformAttribute(name, std::move(value));
        return;
    }
    _Attributes[name] = std::move(value);
    notifyEdit();
}

const AttributeValue* Prim::findAttribute(const Token& name) const {
    if (XformTokens::isXformAttribute(name)) {
        if (!_transformComponent)
            return nullptr;
        const auto& attributes = _transformComponent->_xformAttributes;
        const auto it = attributes.find(name);
        return it != attributes.end() ? &it->second : nullptr;
    }
    const auto it = _Attributes.find(name);
    return it != _Attributes.end() ? &it->second : nullptr;
}

std::unordered_map<Token, AttributeValue, Token::Hash>
Prim::getAttributes() const {
    auto attributes = _Attributes;
    if (_transformComponent) {
        const auto& xform = _transformComponent->_xformAttributes;
        attributes.insert(xform.begin(), xform.end());
    }
    return attributes;
}

void Prim::setXformOpOrder(const std::vector<std::string>& order) {
    getTransformComponentOrThrow().setXformOpOrder(order);
}

void Prim::markWorldTransformDirtyRecursive() {
    if (_transformComponent)
        _transformComponent->markWorldTransformDirtyRecursive();
}

TransformComponent& Prim::getTransformComponentOrThrow() {
    if (!_transformComponent) {
        throw std::runtime_error("Prim '" + _path +
                                 "' has no TransformComponent");
    }
    return *_transformComponent;
}

const TransformComponent& Prim::getTransformComponentOrThrow() const {
    if (!_transformComponent) {
        throw std::runtime_error("Prim '" + _path +
                                 "' has no TransformComponent");
    }
    return *_transformComponent;
}

void Prim::setLocalTranslation(glm::vec3 trans) {
    getTransformComponentOrThrow().setLocalTranslation(trans);
}

void Prim::setLocalScale(glm::vec3 scale) {
    getTransformComponentOrThrow().setLocalScale(scale);
}

void Prim::setLocalRotation(glm::quat quat) {
    getTransformComponentOrThrow().setLocalRotation(quat);
}

void Prim::setLocalRotationAxisAngle(glm::vec3 axis, float angleRadians) {
    getTransformComponentOrThrow().setLocalRotationAxisAngle(axis,
                                                            angleRadians);
}

void Prim::setLocalMatrix(const glm::mat4& matrix) {
    getTransformComponentOrThrow().setLocalMatrix(matrix);
}

void Prim::setWorldTranslation(glm::vec3 trans) {
    getTransformComponentOrThrow().setWorldTranslation(trans);
}

void Prim::setWorldRotation(glm::quat quat) {
    getTransformComponentOrThrow().setWorldRotation(quat);
}

void Prim::setWorldRotationAxisAngle(glm::vec3 axis, float angleRadians) {
    getTransformComponentOrThrow().setWorldRotationAxisAngle(axis,
                                                            angleRadians);
}

void Prim::setWorldMatrix(const glm::mat4& matrix) {
    getTransformComponentOrThrow().setWorldMatrix(matrix);
}

glm::vec3 Prim::getLocalTranslation() {
    return getTransformComponentOrThrow().getLocalTranslation();
}

glm::quat Prim::getLocalRotation() {
    return getTransformComponentOrThrow().getLocalRotation();
}

glm::vec3 Prim::getWorldTranslation() {
    return getTransformComponentOrThrow().getWorldTranslation();
}

glm::quat Prim::getWorldRotation() {
    return getTransformComponentOrThrow().getWorldRotation();
}

glm::mat4 Prim::computeLocalMatrix() {
    return getTransformComponentOrThrow().computeLocalMatrix();
}

glm::mat4 Prim::computeWorldMatrix() {
    return getTransformComponentOrThrow().computeWorldMatrix();
}

glm::mat4 Prim::computeModelMatrix() {
    return getTransformComponentOrThrow().computeModelMatrix();
}

} // namespace Scene
} // namespace KE
