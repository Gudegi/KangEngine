///
/// Scene Prim (USD-like hierarchy)
///

#ifndef _SCENE_PRIM_HPP_
#define _SCENE_PRIM_HPP_

#include <glm/fwd.hpp>
#include <functional>
#include <glm/gtc/quaternion.hpp>
#include <unordered_map>
#include <string>
#include <stdexcept>
#include <memory>
#include <vector>
#include <map>
#include <optional>
#include <cstdint>
#include "../scene_backend.hpp"
#include "engine/scene/types/light.hpp"
#include "engine/scene/types/attribute_value.hpp"
#include "token.hpp"
#include "utils/types.hpp"

namespace KE {

class Material;
class App;
namespace Asset {
struct RigidDesc;
class SceneImport;
}

namespace Scene {

class RenderComponent;
class TransformComponent;
class MeshComponent;
class LightComponent;
class CameraComponent;
class MaterialBindingComponent;
class ResourceComponent;
class SelectionComponent;
class ArticulationComponent;
class ArticulationBindingComponent;
class CollisionShapeComponent;
class RigidBodyComponent;
class PhysicsInspectionComponent;

// Prim 타입
enum class PrimType {
    Root,         // "/" 루트
    Xform,        // Transform (그룹)
    Mesh,         // Mesh 데이터 owner
    MeshInstance, // Mesh geometry reference with its own scene identity
    Camera,       // Camera
    Light,        // Light
    Resource      // Shared asset/resource entry, not renderable by itself
};

// ray pick같은 걸로 조작할 때 정책
enum class ManipulationPolicy {
    Inherit, // Use the nearest ancestor policy, or Self if none exists.
    Self,    // Manipulate this prim.
    Parent,  // Manipulate this prim's parent.
    Root,    // Manipulate the prim that declares this policy for its subtree.
    Disabled // Do not allow interactive manipulation.
};

// Scene Graph Node (USD Prim처럼)
class Prim {
  private:
    friend class ::KE::App;
    // Editor history retains the original subtree, including inactive children.
    std::unique_ptr<Prim> takeChild(Prim& child, size_t& index);
    void restoreChild(std::unique_ptr<Prim>& child, size_t index);
    friend class TransformComponent;
    friend class ScenePhysicsSystem;
    friend class Asset::SceneImport;
    // Reserve the name while registration spans frames. Inactive authored
    // prims remain visible to editors and serializers.
    bool _staged = false;
    size_t _stagedCount = 0;
    void setStaged(bool staged);

    std::string _name; // "Cube"
    std::string _path; // "/World/Cube"
    PrimType _type;
    Prim* _parent; // 부모 (소유하지 않음)
    uint64_t _structureVersion = 1;
    // The owning App installs one observer for its current scene document.
    const std::function<void(const Prim&)>* _editObserver = nullptr;
    std::vector<std::unique_ptr<Prim>> _children; // 자식들
    std::map<std::string, Prim*> _childrenMap;    // 빠른 탐색용

    // 데이터 (타입에 따라 다름)
    std::unordered_map<Token, AttributeValue, Token::Hash> _Attributes;
    std::shared_ptr<TransformComponent> _transformComponent;
    std::shared_ptr<MeshComponent> _meshComponent;
    std::shared_ptr<RenderComponent> _renderComponent;
    std::shared_ptr<LightComponent> _lightComponent;
    std::shared_ptr<CameraComponent> _cameraComponent;
    std::shared_ptr<MaterialBindingComponent> _materialBindingComponent;
    std::shared_ptr<ResourceComponent> _resourceComponent;
    std::shared_ptr<SelectionComponent> _selectionComponent;
    std::shared_ptr<ArticulationComponent> _articulationComponent;
    std::shared_ptr<ArticulationBindingComponent> _articulationBindingComponent;
    std::shared_ptr<CollisionShapeComponent> _collisionShapeComponent;
    std::shared_ptr<RigidBodyComponent> _rigidBodyComponent;
    std::shared_ptr<PhysicsInspectionComponent> _physicsInspectionComponent;

    bool _renderable = false; // true for prim types that can submit geometry
    bool _visible = true; // runtime show/hide toggle(just render visibility)
    bool _active = true;  // Scene traversal / update participation
    ManipulationPolicy _manipulationPolicy = ManipulationPolicy::Inherit;

    void setAttributeValue(const Token& name, AttributeValue value);
    void markStructureChanged();
    glm::mat4 computeRigidPose() const;
    void markWorldTransformDirtyRecursive();
    TransformComponent& getTransformComponentOrThrow();
    const TransformComponent& getTransformComponentOrThrow() const;

  public:
    Prim(const std::string& name, PrimType type, Prim* parent = nullptr);
    ~Prim();

    // Prim addresses are stable scene identities used by children and systems.
    Prim(Prim&&) = delete;
    Prim& operator=(Prim&&) = delete;
    Prim(const Prim&) = delete;
    Prim& operator=(const Prim&) = delete;

    // 계층 구조
    Prim* addChild(const std::string& name, PrimType type);
    bool removeChild(const std::string& name);
    // Move within one scene and preserve world pose. Path-based consumers
    // must refresh their bindings after moving a subtree.
    bool reparent(Prim& parent, std::optional<size_t> index = {});
    Prim* getChild(const std::string& name) const;
    Prim* getPrimAtPath(const std::string& path); // "/World/Cube" 경로로 탐색
    bool hasChildren() const;
    bool containsStagedImport() const { return _stagedCount != 0; }
    bool isStaged() const { return _staged; }
    std::vector<Prim*> getChildren() const;
    // Includes inactive children. The visitor must not change the hierarchy.
    template <typename Visitor> void forEachChild(Visitor&& visit) const {
        for (const auto& child : _children)
            if (!child->_staged)
                visit(*child);
    }

    // Getters
    const std::string& getName() const { return _name; }
    const std::string& getPath() const { return _path; }
    PrimType getType() const { return _type; }
    Prim* getParent() const { return _parent; }
    // Changes when descendants are added or removed; poses do not invalidate
    // membership.
    uint64_t structureVersion() const { return _structureVersion; }
    void observeEdits(const std::function<void(const Prim&)>* observer);
    void notifyEdit() const {
        if (_editObserver)
            (*_editObserver)(*this);
    }

    // Mesh 데이터 (type == Mesh일 때만)
    void setMeshData(std::shared_ptr<MeshData> data);
    std::shared_ptr<MeshData> getMeshData() const;
    void setMeshSourcePath(const std::string& path);
    const std::string& getMeshSourcePath() const;
    std::shared_ptr<MeshData> resolveMeshData() const;
    std::shared_ptr<MeshComponent> addMeshComponent();
    std::shared_ptr<MeshComponent> getMeshComponent() const;
    bool hasMeshComponent() const { return _meshComponent != nullptr; }
    bool removeMeshComponent();

    std::shared_ptr<TransformComponent> getTransformComponent() const;
    bool hasTransformComponent() const {
        return _transformComponent != nullptr;
    }

    std::shared_ptr<RenderComponent> addRenderComponent();
    std::shared_ptr<RenderComponent> getRenderComponent() const;
    bool hasRenderComponent() const { return _renderComponent != nullptr; }
    bool removeRenderComponent();

    std::shared_ptr<MaterialBindingComponent> addMaterialBindingComponent();
    std::shared_ptr<MaterialBindingComponent>
    getMaterialBindingComponent() const;
    bool hasMaterialBindingComponent() const {
        return _materialBindingComponent != nullptr;
    }
    bool removeMaterialBindingComponent();
    void setMaterial(Material* material);
    Material* getMaterial() const;

    std::shared_ptr<LightComponent> addLightComponent();
    std::shared_ptr<LightComponent> getLightComponent() const;
    bool hasLightComponent() const { return _lightComponent != nullptr; }
    bool removeLightComponent();

    std::shared_ptr<CameraComponent> addCameraComponent();
    std::shared_ptr<CameraComponent> getCameraComponent() const;
    bool hasCameraComponent() const { return _cameraComponent != nullptr; }
    bool removeCameraComponent();

    std::shared_ptr<ResourceComponent> addResourceComponent();
    std::shared_ptr<ResourceComponent> getResourceComponent() const;
    bool hasResourceComponent() const { return _resourceComponent != nullptr; }
    bool removeResourceComponent();

    std::shared_ptr<SelectionComponent> addSelectionComponent();
    std::shared_ptr<SelectionComponent> getSelectionComponent() const;
    bool hasSelectionComponent() const {
        return _selectionComponent != nullptr;
    }
    bool removeSelectionComponent();

    std::shared_ptr<ArticulationComponent> addArticulationComponent();
    std::shared_ptr<ArticulationComponent> getArticulationComponent() const;
    bool hasArticulationComponent() const {
        return _articulationComponent != nullptr;
    }
    bool removeArticulationComponent();

    std::shared_ptr<ArticulationBindingComponent>
    addArticulationBindingComponent();
    std::shared_ptr<ArticulationBindingComponent>
    getArticulationBindingComponent() const;
    bool hasArticulationBindingComponent() const {
        return _articulationBindingComponent != nullptr;
    }
    bool removeArticulationBindingComponent();

    std::shared_ptr<RigidBodyComponent>
    addRigidBodyComponent(const Asset::RigidDesc& data, bool dynamic);
    std::shared_ptr<RigidBodyComponent> getRigidBodyComponent() const {
        return _rigidBodyComponent;
    }
    bool hasRigidBodyComponent() const {
        return _rigidBodyComponent != nullptr;
    }
    bool removeRigidBodyComponent();

    // Descriptor access for file exchange and explicit actor creation.
    void setRigidBody(const Asset::RigidDesc& data, bool dynamic);
    const Asset::RigidDesc* getRigidBody() const;
    glm::mat4 computeRigidBodyPose() const;
    bool isDynamicRigidBody() const;

    std::shared_ptr<PhysicsInspectionComponent> addPhysicsInspectionComponent();
    std::shared_ptr<PhysicsInspectionComponent>
    getPhysicsInspectionComponent() const {
        return _physicsInspectionComponent;
    }
    bool hasPhysicsInspectionComponent() const {
        return _physicsInspectionComponent != nullptr;
    }
    bool removePhysicsInspectionComponent();

    std::shared_ptr<CollisionShapeComponent> addCollisionShapeComponent();
    std::shared_ptr<CollisionShapeComponent> getCollisionShapeComponent() const;
    bool hasCollisionShapeComponent() const {
        return _collisionShapeComponent != nullptr;
    }
    bool removeCollisionShapeComponent();

    static MeshData createCubeData(float scale);
    static MeshData createSquareData(float scale); // Deprecated.
    static MeshData createPlaneData(float scale);  // Y-up by default
    static MeshData createPlaneData(float scale, UpAxis upAxis);
    static MeshData createSphereData(float radius, int numLongitudes,
                                     int numLatitudes);
    static MeshData createRectangleData(float xScale, float yScale,
                                        float zScale);
    static MeshData createCylinderData(float radius, float length,
                                       int segments = 32);
    static MeshData createCylinderData(float radius, float length,
                                       UpAxis upAxis, int segments = 32);
    static MeshData createArrowData(float baseRadius, float baseHeight,
                                    int segments = 32);
    static MeshData createArrowData(float baseRadius, float baseHeight,
                                    UpAxis upAxis, float capRadius = -1.0f,
                                    float capHeight = -1.0f, int segments = 32);
    static MeshData createCapsuleData(float radius, float height,
                                      UpAxis upAxis = UpAxis::Y,
                                      int segments = 32);
    static MeshData createConeData(float radius, float height,
                                   UpAxis upAxis = UpAxis::Y,
                                   int segments = 32);

    // Creates an Xform prim that manipulates as one group when any child is
    // picked.
    static Prim* defineManipulationGroup(SceneBackend* scene,
                                         const std::string& path);

    // Scene geometry axes: creates three colored arrow mesh prims that behave
    // like normal scene objects.
    static std::vector<Prim*> defineCoordinateAxes(
        SceneBackend* scene, const std::string& basePath, float length = 1.0f,
        float radius = 0.025f, int segments = 16,
        glm::vec3 origin = glm::vec3(0.0f),
        glm::quat orientation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f));

    // Instanced points: 1 sphere MeshData shared -> 1 Prim per point
    static std::vector<Prim*>
    definePoints(SceneBackend* scene, const std::string& basePath,
                 const std::vector<glm::vec3>& points, float radius = 0.01f,
                 glm::vec4 color = glm::vec4(1.f), int segments = 8);

    // Instanced lines: 1 unit capsule MeshData shared -> 1 Prim per segment
    // Each prim: translate(center) * rotate(Y->dir) * scale(1, length, 1)
    // Note: caps become ellipsoidal under non-uniform Y scale
    static std::vector<Prim*>
    defineLines(SceneBackend* scene, const std::string& basePath,
                const std::vector<glm::vec3>& vertices,
                const std::vector<unsigned int>& indices, float radius = 0.005f,
                glm::vec4 color = glm::vec4(1.f), int segments = 8);

    // 순회
    void traverse(std::function<void(Prim*)> func);

    template <typename T> void setAttribute(const Token& name, const T& value) {
        setAttributeValue(name, value);
    }

    template <typename T>
    void setAttribute(const std::string& name, const T& value) {
        setAttribute(Token(name), value);
    }

    template <typename T> T getAttribute(const Token& name) const {
        const auto* value = findAttribute(name);
        if (!value)
            throw std::out_of_range("Attribute not found: " + name.str());
        return std::get<T>(*value);
    }

    template <typename T> T getAttribute(const std::string& name) const {
        return getAttribute<T>(Token(name));
    }

    template <typename T>
    T getAttribute(const Token& name, const T& defaultValue) const {
        const auto* value = findAttribute(name);
        return value ? std::get<T>(*value) : defaultValue;
    }

    template <typename T>
    T getAttribute(const std::string& name, const T& defaultValue) const {
        return getAttribute<T>(Token(name), defaultValue);
    }

    bool hasAttribute(const Token& name) const {
        return findAttribute(name) != nullptr;
    }

    bool hasAttribute(const std::string& name) const {
        return hasAttribute(Token(name));
    }

    // Borrowed values are valid until the attribute or its component changes.
    const AttributeValue* findAttribute(const Token& name) const;
    const auto& customAttributes() const { return _Attributes; }

    // Inspection snapshot; xform values remain owned by TransformComponent.
    std::unordered_map<Token, AttributeValue, Token::Hash> getAttributes() const;
    bool hasCustomAttributes() const { return !_Attributes.empty(); }

    bool isRenderable() const { return _renderable; }
    bool isVisible() const { return _visible; }
    void setVisible(bool visible);
    bool isActive() const { return _active; }
    bool isActiveInHierarchy() const;
    bool isVisibleInHierarchy() const;
    void setActive(bool a);
    ManipulationPolicy getManipulationPolicy() const {
        return _manipulationPolicy;
    }
    void setManipulationPolicy(ManipulationPolicy policy) {
        if (_manipulationPolicy == policy)
            return;
        _manipulationPolicy = policy;
        notifyEdit();
    }
    Prim* resolveManipulationTarget();
    const Prim* resolveManipulationTarget() const;

    void setXformOpOrder(const std::vector<std::string>& order);

    void setDisplayColor(glm::vec3 color);
    std::optional<glm::vec3> getDisplayColor() const;
    void setDisplayColorAlpha(glm::vec4 color);
    std::optional<glm::vec4> getDisplayColorAlpha() const;

    LightType getLightType(LightType defaultType = LightType::Point) const;
    // Local authoring values. Direction follows emitted rays; position is parent-relative.
    void setDirectionalLight(const DirectionalLight& light);
    DirectionalLight getDirectionalLight();
    void setPointLight(const PointLight& light);
    PointLight getPointLight();
    void setSpotLight(const SpotLight& light);
    SpotLight getSpotLight();
    void setRectLight(const RectLight& light);
    RectLight getRectLight() const;
    void setDomeLight(const DomeLight& light);
    DomeLight getDomeLight() const;

    void setLocalTranslation(glm::vec3 trans);
    void setLocalScale(glm::vec3 scale);
    void setLocalRotation(glm::quat quat);
    void setLocalRotationAxisAngle(glm::vec3 axis, float angleRadians);
    void setLocalMatrix(const glm::mat4& matrix);
    void setWorldTranslation(glm::vec3 trans);
    void setWorldRotation(glm::quat quat);
    void setWorldRotationAxisAngle(glm::vec3 axis, float angleRadians);
    void setWorldMatrix(const glm::mat4& matrix);

    glm::vec3 getLocalTranslation();
    glm::quat getLocalRotation();
    glm::vec3 getWorldTranslation();
    glm::quat getWorldRotation();

    void addTranslateOp(glm::vec3 trans) { setLocalTranslation(trans); }
    void addScaleOp(glm::vec3 scale) { setLocalScale(scale); }
    void addRotateQuaternionOp(glm::quat quat) { setLocalRotation(quat); }

    glm::mat4 computeLocalMatrix();
    glm::mat4 computeWorldMatrix();
    glm::mat4 computeModelMatrix();
};

} // namespace Scene
} // namespace KE

#endif
