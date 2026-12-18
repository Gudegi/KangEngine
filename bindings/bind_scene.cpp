///
/// Scene Backend Python Bindings
/// With USD Stage access for Python OpenUSD integration
///

#include <pybind11/pybind11.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include "engine/scene/scene_backend.hpp"
#include "asset/rigid_desc.hpp"
#include "engine/graphics/backend/base/graphics_device.hpp"
#include "engine/scene/types/camera.hpp"
#include "engine/scene/types/light.hpp"
#include "engine/scene/component/transform_component.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/component/light_component.hpp"
#include "engine/scene/component/camera_component.hpp"
#include "engine/scene/component/material_binding_component.hpp"
#include "engine/scene/component/resource_component.hpp"
#include "engine/scene/component/selection_component.hpp"
#include "engine/scene/component/articulation_component.hpp"
#include "engine/scene/component/rigid_body_component.hpp"
#include "engine/scene/component/scene_physics_session.hpp"
#include "engine/scene/component/articulation_binding_component.hpp"
#include "engine/scene/component/collision_shape_component.hpp"
#include "engine/scene/scene_resource_manager.hpp"
#include "engine/scene/native/prim.hpp"
#include "engine/scene/native/token.hpp"
#include "engine/graphics/material/material.hpp"
#include "geometry/primitive_mesh.hpp"
#include "py_array_view.hpp"
#include "py_texture_source.hpp"

#ifdef KANGENGINE_USE_USD
#include "engine/scene/usd/usd_scene.hpp"
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usd/prim.h>
#endif

namespace py = pybind11;

namespace {
// Resolve the transform order once. Several scene prims can follow one body
// (an articulation placement and its base link, for example).
class ScenePoseWriter {
  public:
    using Target =
        std::pair<std::shared_ptr<KE::Scene::TransformComponent>, size_t>;

    explicit ScenePoseWriter(std::vector<Target> targets)
        : _targets(std::move(targets)) {}

    // Selection changes rarely. Reuse the pose targets without a second map
    // or any inspection work in write().
    std::optional<size_t>
    bodyIndex(const KE::Scene::TransformComponent& target) {
        if (_selected < _targets.size() &&
            _targets[_selected].first.get() == &target)
            return _targets[_selected].second;
        for (size_t i = 0; i < _targets.size(); ++i) {
            if (_targets[i].first.get() == &target) {
                _selected = i;
                return _targets[i].second;
            }
        }
        return std::nullopt;
    }

    void write(const FloatArray& poses) const {
        if (poses.ndim() != 2 || poses.shape(1) != 7)
            throw py::value_error("Expected world poses [N, 7] (xyz, xyzw)");
        const size_t count = poses.shape(0);
        for (const auto& [transform, bodyIdx] : _targets) {
            if (!transform || bodyIdx >= count)
                throw py::value_error("Invalid scene pose target");
            const float* p = poses.data() + 7 * bodyIdx;
            const glm::quat q(p[6], p[3], p[4], p[5]);
            if (!(glm::dot(q, q) > 1e-12f))
                throw py::value_error("Invalid world pose quaternion");
            auto world = glm::mat4_cast(glm::normalize(q));
            world[3] = glm::vec4(p[0], p[1], p[2], 1.f);
            transform->setWorldMatrix(world);
        }
    }

  private:
    std::vector<Target> _targets;
    size_t _selected = 0;
};
} // namespace

void bind_scene(py::module& m) {
    py::module scene = m.attr("scene");

    py::class_<ScenePoseWriter>(scene, "_ScenePoseWriter")
        .def(py::init<std::vector<ScenePoseWriter::Target>>())
        .def("body_index", &ScenePoseWriter::bodyIndex)
        .def("write", &ScenePoseWriter::write, py::arg("poses").noconvert());

    using KE::Scene::ScenePhysicsSession;
    py::class_<ScenePhysicsSession>(scene, "_ScenePhysicsSession")
        .def(py::init<>())
        .def("capture_registered", &ScenePhysicsSession::captureRegistered)
        .def("bind_external", &ScenePhysicsSession::bindExternal,
             py::return_value_policy::reference)
        .def_property_readonly("valid", &ScenePhysicsSession::valid)
        .def("release", &ScenePhysicsSession::release);

    py::class_<KE::Scene::DirectionalLight>(
        scene, "DirectionalLight",
        "Infinite-distance light used as the scene's main sun light.")
        .def(py::init<>())
        .def_readwrite("direction", &KE::Scene::DirectionalLight::direction,
                       "Local direction of emitted rays; (0, -1, 0) shines down in Y-up.")
        .def_readwrite("color", &KE::Scene::DirectionalLight::color)
        .def_readwrite("intensity", &KE::Scene::DirectionalLight::intensity)
        .def_readwrite("ambient", &KE::Scene::DirectionalLight::ambient);

    py::class_<KE::Scene::PointLight>(scene, "PointLight",
                                      "Finite local scene light.")
        .def(py::init<>())
        .def_readwrite("position", &KE::Scene::PointLight::position,
                       "Owning prim's parent-relative translation, in scene units.")
        .def_readwrite("color", &KE::Scene::PointLight::color)
        .def_readwrite("intensity", &KE::Scene::PointLight::intensity)
        .def_readwrite("range", &KE::Scene::PointLight::range);

    py::class_<KE::Scene::SpotLight>(scene, "SpotLight",
                                     "Finite cone-shaped scene light.")
        .def(py::init<>())
        .def_readwrite("position", &KE::Scene::SpotLight::position,
                       "Owning prim's parent-relative translation, in scene units.")
        .def_readwrite("direction", &KE::Scene::SpotLight::direction,
                       "Local direction of emitted rays.")
        .def_readwrite("color", &KE::Scene::SpotLight::color)
        .def_readwrite("intensity", &KE::Scene::SpotLight::intensity)
        .def_readwrite("range", &KE::Scene::SpotLight::range)
        .def_readwrite("inner_cone_angle",
                       &KE::Scene::SpotLight::innerConeAngle)
        .def_readwrite("outer_cone_angle",
                       &KE::Scene::SpotLight::outerConeAngle);

    py::class_<KE::Scene::LightEmission>(scene, "LightEmission",
        "Authored USD-compatible emission; exposure is in stops, temperature in kelvin.")
        .def(py::init<>())
        .def_readwrite("color", &KE::Scene::LightEmission::color)
        .def_readwrite("intensity", &KE::Scene::LightEmission::intensity)
        .def_readwrite("exposure", &KE::Scene::LightEmission::exposure)
        .def_readwrite("normalize", &KE::Scene::LightEmission::normalize)
        .def_readwrite("enable_color_temperature", &KE::Scene::LightEmission::enableColorTemperature)
        .def_readwrite("color_temperature", &KE::Scene::LightEmission::colorTemperature)
        .def_readwrite("diffuse", &KE::Scene::LightEmission::diffuse)
        .def_readwrite("specular", &KE::Scene::LightEmission::specular);
    py::class_<KE::Scene::RectLight, KE::Scene::LightEmission>(scene, "RectLight",
        "Local XY rectangle emitting toward -Z; transform belongs to the owning prim.")
        .def(py::init<>())
        .def_readwrite("width", &KE::Scene::RectLight::width)
        .def_readwrite("height", &KE::Scene::RectLight::height)
        .def_readwrite("texture_path", &KE::Scene::RectLight::texturePath);
    py::class_<KE::Scene::DomeLight, KE::Scene::LightEmission>(scene, "DomeLight",
        "Infinite environment light.")
        .def(py::init<>())
        .def_readwrite("texture_path", &KE::Scene::DomeLight::texturePath)
        .def_readwrite("texture_format", &KE::Scene::DomeLight::textureFormat);

    py::enum_<KE::Scene::LightType>(
        scene, "LightType",
        "Light prim subtype used by renderer scene-light sync.")
        .value("DIRECTIONAL", KE::Scene::LightType::Directional)
        .value("POINT", KE::Scene::LightType::Point)
        .value("SPOT", KE::Scene::LightType::Spot)
        .value("RECT", KE::Scene::LightType::Rect)
        .value("DOME", KE::Scene::LightType::Dome);


    // Scene-owned viewport and light value types.
    py::class_<KE::Camera>(scene, "Camera",
                           "View camera used by KangEngine applications.")
        .def("get_camera_pos", &KE::Camera::getCameraPos,
             "Return the camera position.")
        .def("get_target_pos", &KE::Camera::getTargetPos,
             "Return the current camera target point.")
        .def("get_camera_look_dir", &KE::Camera::getCameraLookDir,
             "Return the normalized forward/look direction.")
        .def("get_camera_up_dir", &KE::Camera::getCameraUpDir,
             "Return the normalized up direction.")
        .def("get_camera_right_dir", &KE::Camera::getCameraRightDir,
             "Return the normalized right direction.")
        .def("get_fov", &KE::Camera::getFoV,
             "Return the vertical field of view in degrees.")
        .def("get_near_plane", &KE::Camera::getNearPlane,
             "Return the near clipping distance.")
        .def("get_far_plane", &KE::Camera::getFarPlane,
             "Return the far clipping distance.")
        .def("set_camera_pos", &KE::Camera::setCameraPos, py::arg("position"),
             "Set the camera position.")
        .def("set_target_pos", &KE::Camera::setTargetPos, py::arg("target"),
             "Set the camera target point.")
        .def("set_fov", &KE::Camera::setFoV, py::arg("fov"),
             "Set the vertical field of view in degrees.")
        .def("set_near_plane", &KE::Camera::setNearPlane, py::arg("distance"),
             "Set the near clipping distance.")
        .def("set_far_plane", &KE::Camera::setFarPlane, py::arg("distance"),
             "Set the far clipping distance.");

    // Token class
    py::class_<KE::Scene::Token>(
        scene, "Token", "Interned-style attribute key used by scene prims.")
        .def(py::init<>(), "Create an empty token.")
        .def(py::init<const std::string&>(), py::arg("value"),
             "Create a token from a string.")
        .def("id", &KE::Scene::Token::id,
             "Return the token's stable numeric id.")
        .def("str", &KE::Scene::Token::str, "Return the token string.")
        .def("__eq__", &KE::Scene::Token::operator==)
        .def("__ne__", &KE::Scene::Token::operator!=)
        .def("__repr__", [](const KE::Scene::Token& t) {
            return "Token('" + t.str() + "')";
        });

    // PrimType enum
    py::enum_<KE::Scene::PrimType>(
        scene, "PrimType",
        "Scene prim categories used by KangEngine's scene graph.")
        .value("ROOT", KE::Scene::PrimType::Root)
        .value("XFORM", KE::Scene::PrimType::Xform)
        .value("MESH", KE::Scene::PrimType::Mesh)
        .value("MESH_INSTANCE", KE::Scene::PrimType::MeshInstance)
        .value("CAMERA", KE::Scene::PrimType::Camera)
        .value("LIGHT", KE::Scene::PrimType::Light)
        .value("RESOURCE", KE::Scene::PrimType::Resource);

    py::enum_<KE::Scene::ResourceType>(
        scene, "ResourceType",
        "Kind of shared resource represented by a ResourceComponent.")
        .value("UNKNOWN", KE::Scene::ResourceType::Unknown)
        .value("MESH", KE::Scene::ResourceType::Mesh)
        .value("MATERIAL", KE::Scene::ResourceType::Material)
        .value("TEXTURE", KE::Scene::ResourceType::Texture)
        .value("SHADER_SOURCE", KE::Scene::ResourceType::ShaderSource)
        .value("PIPELINE", KE::Scene::ResourceType::Pipeline);
    py::enum_<KE::Scene::ShaderLanguage>(scene, "ShaderLanguage")
        .value("GLSL", KE::Scene::ShaderLanguage::GLSL)
        .value("WGSL", KE::Scene::ShaderLanguage::WGSL);
    py::enum_<KE::Scene::AuthoredPipelineType>(scene, "PipelineType")
        .value("GRAPHICS", KE::Scene::AuthoredPipelineType::Graphics)
        .value("COMPUTE", KE::Scene::AuthoredPipelineType::Compute);
    scene.attr("InvalidResourceHandle") =
        py::int_(KE::Scene::InvalidResourceHandle);

    py::enum_<KE::Scene::ArticulationPrimRole>(
        scene, "ArticulationPrimRole",
        "Role of a Prim inside an articulated character/robot.")
        .value("ROOT", KE::Scene::ArticulationPrimRole::Root)
        .value("BODY_FRAME", KE::Scene::ArticulationPrimRole::BodyFrame)
        .value("VISUAL_GEOM", KE::Scene::ArticulationPrimRole::VisualGeom)
        .value("COLLISION_GEOM",
               KE::Scene::ArticulationPrimRole::CollisionGeom);

    py::enum_<KE::Scene::CollisionShapeType>(
        scene, "CollisionShapeType",
        "Collision shape type mirrored onto debug collision prims.")
        .value("SPHERE", KE::Scene::CollisionShapeType::Sphere)
        .value("CAPSULE", KE::Scene::CollisionShapeType::Capsule)
        .value("CYLINDER", KE::Scene::CollisionShapeType::Cylinder)
        .value("BOX", KE::Scene::CollisionShapeType::Box)
        .value("CONVEX_MESH", KE::Scene::CollisionShapeType::ConvexMesh);

    py::enum_<KE::Scene::ManipulationPolicy>(
        scene, "ManipulationPolicy",
        "How viewport manipulation resolves from a picked prim.")
        .value("INHERIT", KE::Scene::ManipulationPolicy::Inherit)
        .value("SELF", KE::Scene::ManipulationPolicy::Self)
        .value("PARENT", KE::Scene::ManipulationPolicy::Parent)
        .value("ROOT", KE::Scene::ManipulationPolicy::Root)
        .value("DISABLED", KE::Scene::ManipulationPolicy::Disabled);

    py::enum_<KE::Scene::CameraProjectionType>(
        scene, "CameraProjectionType",
        "Projection mode used by scene CameraComponent.")
        .value("PERSPECTIVE", KE::Scene::CameraProjectionType::Perspective)
        .value("ORTHOGRAPHIC", KE::Scene::CameraProjectionType::Orthographic);

    py::class_<KE::Scene::RenderComponent,
               std::shared_ptr<KE::Scene::RenderComponent>>(
        scene, "RenderComponent",
        "Renderer-independent visual state attached to one scene prim. "
        "Renderer handles are owned by SceneRenderSystem, not by this object.")
        .def_property_readonly("attached",
                               &KE::Scene::RenderComponent::isAttached,
                               "Return whether this component is attached.")
        .def_property_readonly("owner", &KE::Scene::RenderComponent::owner,
                               py::return_value_policy::reference,
                               "Return the owning prim, or None after detach.")
        .def_property("visible", &KE::Scene::RenderComponent::isVisible,
                      &KE::Scene::RenderComponent::setVisible,
                      "Get or set local render visibility. Registered "
                      "components sync this change to the renderer.")
        .def_property("display_color", &KE::Scene::RenderComponent::displayColor,
                      &KE::Scene::RenderComponent::setDisplayColor,
                      "Linear RGBA multiplier; None means unauthored white.")
        .def_property("double_sided",
                      &KE::Scene::RenderComponent::isDoubleSided,
                      &KE::Scene::RenderComponent::setDoubleSided,
                      "Get or set double-sided rendering. Registered "
                      "components sync this change to the renderer.")
        .def_property("casts_shadow", &KE::Scene::RenderComponent::castsShadow,
                      &KE::Scene::RenderComponent::setCastsShadow,
                      "Get or set shadow casting. Registered components sync "
                      "this change to the renderer.")
        .def_property_readonly("alpha_mode",
                               &KE::Scene::RenderComponent::alphaMode,
                               "Return the alpha rendering mode.")
        .def_property_readonly("alpha_cutoff",
                               &KE::Scene::RenderComponent::alphaCutoff,
                               "Return the alpha-mask cutoff.")
        .def_property("transform_source",
                      &KE::Scene::RenderComponent::transformSource,
                      &KE::Scene::RenderComponent::setTransformSource,
                      "Get or set the transform data source.")
        .def_property_readonly("mesh_data",
                               &KE::Scene::RenderComponent::resolveMeshData,
                               "Resolve mesh data from the owning prim.")
        .def_property_readonly("version", &KE::Scene::RenderComponent::version,
                               "Return the visual state version.")
        .def("__repr__", [](const KE::Scene::RenderComponent& c) {
            const KE::Scene::Prim* owner = c.owner();
            const std::string path = owner ? owner->getPath() : "<detached>";
            return "<RenderComponent path='" + path +
                   "' version=" + std::to_string(c.version()) + ">";
        });

    py::class_<KE::Scene::TransformComponent,
               std::shared_ptr<KE::Scene::TransformComponent>>(
        scene, "TransformComponent",
        "Local/world transform state attached to every scene prim.")
        .def_property_readonly("attached",
                               &KE::Scene::TransformComponent::isAttached,
                               "Return whether this component is attached.")
        .def_property_readonly("owner", &KE::Scene::TransformComponent::owner,
                               py::return_value_policy::reference,
                               "Return the owning prim, or None after detach.")
        .def_property_readonly("version",
                               &KE::Scene::TransformComponent::version,
                               "Return the transform state version.")
        .def("set_local_translation",
             &KE::Scene::TransformComponent::setLocalTranslation,
             py::arg("translation"), "Set local translation.")
        .def("set_local_scale", &KE::Scene::TransformComponent::setLocalScale,
             py::arg("scale"), "Set local scale.")
        .def("set_local_quat_wxyz",
             &KE::Scene::TransformComponent::setLocalRotation,
             py::arg("quat_wxyz"), "Set parent-relative rotation from WXYZ values or a Quat.")
        .def("set_local_rotation_axis_angle",
             &KE::Scene::TransformComponent::setLocalRotationAxisAngle,
             py::arg("axis"), py::arg("angle_radians"),
             "Set local rotation from an axis and an angle in radians.")
        .def("set_local_matrix", &KE::Scene::TransformComponent::setLocalMatrix,
             py::arg("matrix"), "Set the local transform matrix.")
        .def("set_world_translation",
             &KE::Scene::TransformComponent::setWorldTranslation,
             py::arg("translation"), "Set world translation.")
        .def("set_world_quat_wxyz",
             &KE::Scene::TransformComponent::setWorldRotation,
             py::arg("quat_wxyz"), "Set world-space rotation from WXYZ values or a Quat.")
        .def("set_world_rotation_axis_angle",
             &KE::Scene::TransformComponent::setWorldRotationAxisAngle,
             py::arg("axis"), py::arg("angle_radians"),
             "Set world rotation from an axis and an angle in radians.")
        .def("set_world_matrix", &KE::Scene::TransformComponent::setWorldMatrix,
             py::arg("matrix"), "Set the world transform matrix.")
        .def("get_local_translation",
             &KE::Scene::TransformComponent::getLocalTranslation,
             "Return the effective parent-relative translation.")
        .def("get_local_quat",
             &KE::Scene::TransformComponent::getLocalRotation,
             "Return the effective parent-relative quaternion rotation.")
        .def("get_world_translation",
             &KE::Scene::TransformComponent::getWorldTranslation,
             "Return the effective world-space translation.")
        .def("get_world_quat",
             &KE::Scene::TransformComponent::getWorldRotation,
             "Return the effective world-space quaternion rotation.")
        .def("compute_local_matrix",
             &KE::Scene::TransformComponent::computeLocalMatrix,
             "Return the cached/computed local matrix.")
        .def("compute_world_matrix",
             &KE::Scene::TransformComponent::computeWorldMatrix,
             "Return the cached/computed world matrix.")
        .def("compute_model_matrix",
             &KE::Scene::TransformComponent::computeModelMatrix,
             "Return the model matrix, currently equal to world matrix.")
        .def("__repr__", [](const KE::Scene::TransformComponent& c) {
            const KE::Scene::Prim* owner = c.owner();
            const std::string path = owner ? owner->getPath() : "<detached>";
            return "<TransformComponent path='" + path +
                   "' version=" + std::to_string(c.version()) + ">";
        });

    py::class_<KE::Scene::MeshComponent,
               std::shared_ptr<KE::Scene::MeshComponent>>(
        scene, "MeshComponent",
        "Geometry payload/reference attached to a renderable mesh prim.")
        .def_property_readonly("attached",
                               &KE::Scene::MeshComponent::isAttached,
                               "Return whether this component is attached.")
        .def_property_readonly("owner", &KE::Scene::MeshComponent::owner,
                               py::return_value_policy::reference,
                               "Return the owning prim, or None after detach.")
        .def_property("mesh_data", &KE::Scene::MeshComponent::meshData,
                      &KE::Scene::MeshComponent::setMeshData,
                      "Get or set directly attached mesh data.")
        .def_property("mesh_source_path",
                      &KE::Scene::MeshComponent::meshSourcePath,
                      &KE::Scene::MeshComponent::setMeshSourcePath,
                      "Get or set the source path for MeshInstance prims.")
        .def_property("resource_handle",
                      &KE::Scene::MeshComponent::resourceHandle,
                      &KE::Scene::MeshComponent::setResourceHandle,
                      "Get or set the optional SceneResourceManager handle.")
        .def("resolve_mesh_data", &KE::Scene::MeshComponent::resolveMeshData,
             "Return direct mesh data or resolved source mesh data.")
        .def_property_readonly("version", &KE::Scene::MeshComponent::version,
                               "Return the mesh component version.")
        .def("__repr__", [](const KE::Scene::MeshComponent& c) {
            const KE::Scene::Prim* owner = c.owner();
            const std::string path = owner ? owner->getPath() : "<detached>";
            return "<MeshComponent path='" + path +
                   "' version=" + std::to_string(c.version()) + ">";
        });

    py::class_<KE::Scene::MaterialBindingComponent,
               std::shared_ptr<KE::Scene::MaterialBindingComponent>>(
        scene, "MaterialBindingComponent",
        "Scene-level non-owning binding from one prim to a renderer material.")
        .def_property_readonly("attached",
                               &KE::Scene::MaterialBindingComponent::isAttached,
                               "Return whether this component is attached.")
        .def_property_readonly("owner",
                               &KE::Scene::MaterialBindingComponent::owner,
                               py::return_value_policy::reference,
                               "Return the owning prim, or None after detach.")
        .def_property(
            "material", &KE::Scene::MaterialBindingComponent::material,
            &KE::Scene::MaterialBindingComponent::setMaterial,
            py::return_value_policy::reference,
            "Get or set the bound material. The component does not own it.")
        .def("clear_material",
             &KE::Scene::MaterialBindingComponent::clearMaterial,
             "Clear the material binding.")
        .def_property_readonly("version",
                               &KE::Scene::MaterialBindingComponent::version,
                               "Return the material binding version.")
        .def("__repr__", [](const KE::Scene::MaterialBindingComponent& c) {
            const KE::Scene::Prim* owner = c.owner();
            const std::string path = owner ? owner->getPath() : "<detached>";
            return "<MaterialBindingComponent path='" + path +
                   "' version=" + std::to_string(c.version()) + ">";
        });

    py::class_<KE::Scene::ResourceComponent,
               std::shared_ptr<KE::Scene::ResourceComponent>>(
        scene, "ResourceComponent",
        "Lightweight resource metadata attached to a Resource prim.")
        .def_property_readonly("attached",
                               &KE::Scene::ResourceComponent::isAttached,
                               "Return whether this component is attached.")
        .def_property_readonly("owner", &KE::Scene::ResourceComponent::owner,
                               py::return_value_policy::reference,
                               "Return the owning prim, or None after detach.")
        .def_property("type", &KE::Scene::ResourceComponent::type,
                      &KE::Scene::ResourceComponent::setType,
                      "Get or set the resource type.")
        .def_property("handle", &KE::Scene::ResourceComponent::handle,
                      &KE::Scene::ResourceComponent::setHandle,
                      "Get or set the SceneResourceManager handle.")
        .def_property("uri", &KE::Scene::ResourceComponent::uri,
                      &KE::Scene::ResourceComponent::setUri,
                      "Get or set the resource URI/path.")
        .def_property("display_name",
                      &KE::Scene::ResourceComponent::displayName,
                      &KE::Scene::ResourceComponent::setDisplayName,
                      "Get or set a user-facing resource name.")
        .def_property_readonly("version",
                               &KE::Scene::ResourceComponent::version,
                               "Return the resource metadata version.")
        .def("__repr__", [](const KE::Scene::ResourceComponent& c) {
            const KE::Scene::Prim* owner = c.owner();
            const std::string path = owner ? owner->getPath() : "<detached>";
            return "<ResourceComponent path='" + path +
                   "' version=" + std::to_string(c.version()) + ">";
        });

    using KE::Scene::RigidBodyComponent;
    py::class_<RigidBodyComponent, std::shared_ptr<RigidBodyComponent>>(
        scene, "RigidBodyComponent",
        "Authored physics properties and body-local colliders.")
        .def_property_readonly("attached", &RigidBodyComponent::isAttached)
        .def_property_readonly("owner", &RigidBodyComponent::owner,
                               py::return_value_policy::reference)
        .def_property_readonly("version", &RigidBodyComponent::version)
        .def_property_readonly("dynamic", &RigidBodyComponent::isDynamic)
        .def_property_readonly("linear_velocity",
                               &RigidBodyComponent::linearVelocity)
        .def_property_readonly("angular_velocity",
                               &RigidBodyComponent::angularVelocity)
        .def("set_initial_velocity", &RigidBodyComponent::setInitialVelocity,
             py::arg("linear"), py::arg("angular"),
             "Set world-space center-of-mass and angular velocities in m/s and "
             "rad/s.")
        .def_property_readonly("registered", &RigidBodyComponent::isRegistered)
        .def_property_readonly("data", &RigidBodyComponent::data,
                               py::return_value_policy::copy)
        .def("set_data", &RigidBodyComponent::setData, py::arg("data"),
             py::kw_only(), py::arg("dynamic"));

    py::class_<KE::Scene::ArticulationComponent,
               std::shared_ptr<KE::Scene::ArticulationComponent>>(
        scene, "ArticulationComponent",
        "Authored joint tree or imported articulation visual metadata.")
        .def_property_readonly(
            "initial_dof_state",
            &KE::Scene::ArticulationComponent::initialDofState)
        .def("set_initial_dof_state",
             &KE::Scene::ArticulationComponent::setInitialDofState,
             py::arg("positions"), py::arg("velocities"),
             "Set DFS-ordered joint coordinates (rad or m) and velocities.")
        .def_property_readonly("has_joint_tree",
                               &KE::Scene::ArticulationComponent::hasJointTree)
        .def_property_readonly("registered",
                               &KE::Scene::ArticulationComponent::isRegistered)
        .def_property_readonly("attached",
                               &KE::Scene::ArticulationComponent::isAttached,
                               "Return whether this component is attached.")
        .def_property_readonly("owner",
                               &KE::Scene::ArticulationComponent::owner,
                               py::return_value_policy::reference,
                               "Return the owning prim, or None after detach.")
        .def_property("asset_path",
                      &KE::Scene::ArticulationComponent::assetPath,
                      &KE::Scene::ArticulationComponent::setAssetPath,
                      "Imported articulation asset path or URI.")
        .def_property("root_path", &KE::Scene::ArticulationComponent::rootPath,
                      &KE::Scene::ArticulationComponent::setRootPath,
                      "Scene root prim path for this articulation.")
        .def_property("mesh_asset_base_path",
                      &KE::Scene::ArticulationComponent::meshAssetBasePath,
                      &KE::Scene::ArticulationComponent::setMeshAssetBasePath,
                      "Shared mesh resource base path, if any.")
        .def_property("body_count",
                      &KE::Scene::ArticulationComponent::bodyCount,
                      &KE::Scene::ArticulationComponent::setBodyCount,
                      "Number of body frame prims.")
        .def_property("render_prim_count",
                      &KE::Scene::ArticulationComponent::renderPrimCount,
                      &KE::Scene::ArticulationComponent::setRenderPrimCount,
                      "Number of renderable visual prims.")
        .def_property("split_visual_geoms",
                      &KE::Scene::ArticulationComponent::splitVisualGeoms,
                      &KE::Scene::ArticulationComponent::setSplitVisualGeoms,
                      "Whether visual geoms were instantiated as split child "
                      "prims.")
        .def("set_articulation_metadata",
             &KE::Scene::ArticulationComponent::setArticulationMetadata,
             py::arg("root_path"), py::arg("asset_path"),
             py::arg("mesh_asset_base_path"), py::arg("body_count"),
             py::arg("render_prim_count"), py::arg("split_visual_geoms"),
             "Set all root articulation metadata fields at once.")
        .def_property_readonly("version",
                               &KE::Scene::ArticulationComponent::version,
                               "Return the articulation metadata version.")
        .def("__repr__", [](const KE::Scene::ArticulationComponent& c) {
            const KE::Scene::Prim* owner = c.owner();
            const std::string path = owner ? owner->getPath() : "<detached>";
            return "<ArticulationComponent path='" + path +
                   "' body_count=" + std::to_string(c.bodyCount()) +
                   " render_prim_count=" + std::to_string(c.renderPrimCount()) +
                   ">";
        });

    py::class_<KE::Scene::ArticulationBindingComponent,
               std::shared_ptr<KE::Scene::ArticulationBindingComponent>>(
        scene, "ArticulationBindingComponent",
        "Metadata binding a Prim to an articulated body/frame.")
        .def_property_readonly(
            "attached", &KE::Scene::ArticulationBindingComponent::isAttached,
            "Return whether this component is attached.")
        .def_property_readonly("owner",
                               &KE::Scene::ArticulationBindingComponent::owner,
                               py::return_value_policy::reference,
                               "Return the owning prim, or None after detach.")
        .def_property("role", &KE::Scene::ArticulationBindingComponent::role,
                      &KE::Scene::ArticulationBindingComponent::setRole,
                      "Role of this prim inside the articulation.")
        .def_property("body_index",
                      &KE::Scene::ArticulationBindingComponent::bodyIndex,
                      &KE::Scene::ArticulationBindingComponent::setBodyIndex,
                      "Articulation body index this prim belongs to.")
        .def_property("body_name",
                      &KE::Scene::ArticulationBindingComponent::bodyName,
                      &KE::Scene::ArticulationBindingComponent::setBodyName,
                      "Articulation body name this prim belongs to.")
        .def_property(
            "articulation_root_path",
            &KE::Scene::ArticulationBindingComponent::articulationRootPath,
            &KE::Scene::ArticulationBindingComponent::setArticulationRootPath,
            "Root prim path of the owning articulation.")
        .def("set_binding",
             &KE::Scene::ArticulationBindingComponent::setBinding,
             py::arg("role"), py::arg("body_index"), py::arg("body_name"),
             py::arg("articulation_root_path"),
             "Set all binding fields at once.")
        .def_property_readonly(
            "version", &KE::Scene::ArticulationBindingComponent::version,
            "Return the articulation binding version.")
        .def("__repr__", [](const KE::Scene::ArticulationBindingComponent& c) {
            const KE::Scene::Prim* owner = c.owner();
            const std::string path = owner ? owner->getPath() : "<detached>";
            return "<ArticulationBindingComponent path='" + path +
                   "' role=" + KE::Scene::articulationPrimRoleLabel(c.role()) +
                   " body_index=" + std::to_string(c.bodyIndex()) + ">";
        });

    py::class_<KE::Scene::CollisionShapeComponent,
               std::shared_ptr<KE::Scene::CollisionShapeComponent>>(
        scene, "CollisionShapeComponent",
        "Scene-side metadata for a collision shape debug prim.")
        .def_property_readonly("attached",
                               &KE::Scene::CollisionShapeComponent::isAttached,
                               "Return whether this component is attached.")
        .def_property_readonly("owner",
                               &KE::Scene::CollisionShapeComponent::owner,
                               py::return_value_policy::reference,
                               "Return the owning prim, or None after detach.")
        .def_property_readonly("shape_type",
                               &KE::Scene::CollisionShapeComponent::shapeType,
                               "Primitive collision shape type.")
        .def_property_readonly(
            "size",
            [](const KE::Scene::CollisionShapeComponent& c) {
                return c.size();
            },
            "Shape size descriptor. Interpretation depends on shape type.")
        .def_property_readonly(
            "local_position",
            [](const KE::Scene::CollisionShapeComponent& c) {
                return c.localPosition();
            },
            "Body-local collision shape position.")
        .def_property_readonly(
            "local_rotation",
            [](const KE::Scene::CollisionShapeComponent& c) {
                return c.localRotation();
            },
            "Body-local collision shape rotation.")
        .def_property_readonly("has_from_to",
                               &KE::Scene::CollisionShapeComponent::hasFromTo,
                               "Whether this shape was authored by from/to.")
        .def_property_readonly(
            "from_position",
            [](const KE::Scene::CollisionShapeComponent& c) {
                return c.fromPosition();
            },
            "Body-local from endpoint when has_from_to is true.")
        .def_property_readonly(
            "to_position",
            [](const KE::Scene::CollisionShapeComponent& c) {
                return c.toPosition();
            },
            "Body-local to endpoint when has_from_to is true.")
        .def_property_readonly(
            "static_friction",
            &KE::Scene::CollisionShapeComponent::staticFriction,
            "Reference PhysX static friction.")
        .def_property_readonly(
            "dynamic_friction",
            &KE::Scene::CollisionShapeComponent::dynamicFriction,
            "Reference PhysX dynamic friction.")
        .def_property_readonly("restitution",
                               &KE::Scene::CollisionShapeComponent::restitution,
                               "Reference PhysX restitution.")
        .def_property_readonly(
            "condim", &KE::Scene::CollisionShapeComponent::condim,
            "Imported MuJoCo contact dimensionality, if any.")
        .def_property_readonly(
            "margin", &KE::Scene::CollisionShapeComponent::margin,
            "Imported MuJoCo margin mapped to contactOffset, if any.")
        .def_property_readonly(
            "source_geom_index",
            &KE::Scene::CollisionShapeComponent::sourceGeomIndex,
            "Index of the source collision geom inside the body descriptor.")
        .def_property_readonly("version",
                               &KE::Scene::CollisionShapeComponent::version,
                               "Return the collision shape metadata version.")
        .def("__repr__", [](const KE::Scene::CollisionShapeComponent& c) {
            const KE::Scene::Prim* owner = c.owner();
            const std::string path = owner ? owner->getPath() : "<detached>";
            return "<CollisionShapeComponent path='" + path + "' shape=" +
                   KE::Scene::collisionShapeTypeLabel(c.shapeType()) +
                   " geom_index=" + std::to_string(c.sourceGeomIndex()) + ">";
        });

    py::class_<KE::Scene::ShaderSourceResource>(scene, "ShaderSourceResource")
        .def(py::init<>())
        .def_readwrite("stage", &KE::Scene::ShaderSourceResource::stage)
        .def_readwrite("language", &KE::Scene::ShaderSourceResource::language)
        .def_readwrite("source", &KE::Scene::ShaderSourceResource::source)
        .def_readwrite("entry_point",
                       &KE::Scene::ShaderSourceResource::entryPoint);

    py::class_<KE::Scene::PipelineResource>(scene, "PipelineResource")
        .def(py::init<>())
        .def_readwrite("type", &KE::Scene::PipelineResource::type)
        .def_readwrite("shader_sources",
                       &KE::Scene::PipelineResource::shaderSources)
        .def_readwrite("variants", &KE::Scene::PipelineResource::variants)
        .def_readwrite("state_summary",
                       &KE::Scene::PipelineResource::stateSummary);

    py::class_<KE::Scene::SceneResourceManager>(
        scene, "SceneResourceManager",
        "Scene resource manager mirrored into metadata-only /.Resources prims.")
        .def(py::init<KE::Scene::SceneBackend*>(), py::arg("scene") = nullptr,
             "Create a SceneResourceManager optionally bound to a scene "
             "backend.")
        .def("bind_scene", &KE::Scene::SceneResourceManager::bindScene,
             py::arg("scene"), "Bind the scene used for Resource prim mirrors.")
        // TODO: Use explicit file/pixel names for texture source registration.
        .def(
            "register_texture_source",
            [](KE::Scene::SceneResourceManager& resources,
               const std::string& name, const std::string& imagePath, bool srgb,
               bool flip, const KE::Backend::SamplerDesc& sampler) {
                return resources.registerTextureSource(
                    name, {imagePath, srgb, flip, sampler});
            },
            py::arg("name"), py::arg("image_path"), py::kw_only(),
            py::arg("srgb") = false, py::arg("flip") = true,
            py::arg("sampler") = KE::Backend::SamplerDesc(),
            "Register an immutable image file source without creating a GPU "
            "texture.")
        .def(
            "register_texture_image",
            [](KE::Scene::SceneResourceManager& resources,
               const std::string& name, const py::array& pixels, bool srgb,
               bool flip, const KE::Backend::SamplerDesc& sampler) {
                return resources.registerTextureSource(
                    name, textureSourceFromArray(pixels, srgb, flip, sampler));
            },
            py::arg("name"), py::arg("pixels").noconvert(), py::kw_only(),
            py::arg("srgb") = false, py::arg("flip") = true,
            py::arg("sampler") = KE::Backend::SamplerDesc(),
            "Copy contiguous uint8 [height, width, 3 or 4] pixels into an "
            "immutable source.")
        .def("register_mesh", &KE::Scene::SceneResourceManager::registerMesh,
             py::arg("name"), py::arg("mesh"), py::arg("uri") = "",
             "Register mesh data; the same mesh object keeps its handle and metadata.")
        .def("_material_handle",
             &KE::Scene::SceneResourceManager::materialHandle,
             py::arg("material"))
        .def("_texture_handle", &KE::Scene::SceneResourceManager::textureHandle,
             py::arg("texture"))
        .def("register_material",
             &KE::Scene::SceneResourceManager::registerMaterial,
             py::arg("name"), py::arg("material"), py::arg("uri") = "",
             py::keep_alive<1, 3>(),
             "Register a non-owned material and return a resource handle.")
        .def(
            "register_texture",
            [](KE::Scene::SceneResourceManager& resources,
               const std::string& name, KE::Backend::Texture* texture,
               const std::string& uri) {
                return resources.registerTexture(name, texture, uri);
            },
            py::arg("name"), py::arg("texture"), py::arg("uri") = "",
            "Register a non-owned texture and return a resource handle.")
        .def("register_shader_source",
             &KE::Scene::SceneResourceManager::registerShaderSource,
             py::arg("name"), py::arg("shader_source"), py::arg("uri") = "",
             "Register authored shader source metadata and return a resource "
             "handle.")
        .def("register_pipeline",
             &KE::Scene::SceneResourceManager::registerPipeline,
             py::arg("name"), py::arg("pipeline"), py::arg("uri") = "",
             "Register an authored graphics or compute pipeline definition.")
        .def("mesh", &KE::Scene::SceneResourceManager::mesh, py::arg("handle"),
             "Return mesh data for a handle, or None.")
        .def("material", &KE::Scene::SceneResourceManager::material,
             py::arg("handle"), py::return_value_policy::reference,
             "Return material for a handle, or None.")
        .def("texture", &KE::Scene::SceneResourceManager::texture,
             py::arg("handle"), py::return_value_policy::reference,
             "Return texture for a handle, or None.")
        .def("shader_source", &KE::Scene::SceneResourceManager::shaderSource,
             py::arg("handle"), py::return_value_policy::reference_internal,
             "Return authored shader source metadata, or None.")
        .def("pipeline", &KE::Scene::SceneResourceManager::pipeline,
             py::arg("handle"), py::return_value_policy::reference_internal,
             "Return authored pipeline metadata, or None.")
        .def("resource_prim", &KE::Scene::SceneResourceManager::resourcePrim,
             py::arg("handle"), py::return_value_policy::reference,
             "Return mirrored Resource prim for a handle, or None.")
        .def("usage_count", &KE::Scene::SceneResourceManager::usageCount,
             py::arg("handle"),
             "Return how many scene prim bindings currently reference this "
             "resource.")
        .def("usage_paths", &KE::Scene::SceneResourceManager::usagePaths,
             py::arg("handle"),
             "Return scene prim paths that currently reference this resource.")
        .def("add_external_usage",
             &KE::Scene::SceneResourceManager::addExternalUsage,
             py::arg("handle"), py::arg("path"),
             "Track a non-scene consumer of a resource.")
        .def("remove_external_usage",
             &KE::Scene::SceneResourceManager::removeExternalUsage,
             py::arg("handle"), py::arg("path"),
             "Stop tracking a non-scene consumer of a resource.")
        .def("is_used", &KE::Scene::SceneResourceManager::isUsed,
             py::arg("handle"),
             "Return whether at least one scene prim binding references this "
             "resource.")
        .def("invalidate_usage_cache",
             &KE::Scene::SceneResourceManager::invalidateUsageCache,
             "Mark cached resource usage counts dirty after direct scene or "
             "material mutation.")
        .def("clear", &KE::Scene::SceneResourceManager::clear,
             "Clear all registered resource records and their metadata mirror "
             "prims.")
        .def("__len__", &KE::Scene::SceneResourceManager::size);

    py::class_<KE::Scene::LightComponent,
               std::shared_ptr<KE::Scene::LightComponent>>(
        scene, "LightComponent",
        "Renderer-independent light state attached to one Light prim.")
        .def_property_readonly("attached",
                               &KE::Scene::LightComponent::isAttached,
                               "Return whether this component is attached.")
        .def_property_readonly("owner", &KE::Scene::LightComponent::owner,
                               py::return_value_policy::reference,
                               "Return the owning prim, or None after detach.")
        .def_property_readonly("type", &KE::Scene::LightComponent::type,
                               "Return the immutable light subtype.")
        .def_property_readonly("version", &KE::Scene::LightComponent::version,
                               "Return the light state version.")
        .def("set_directional_light",
             &KE::Scene::LightComponent::setDirectionalLight, py::arg("light"),
             "Set this component from directional light data.")
        .def("directional_light", &KE::Scene::LightComponent::directionalLight,
             "Return local directional light values; direction follows emitted rays.")
        .def("set_point_light", &KE::Scene::LightComponent::setPointLight,
             py::arg("light"), "Set this component from point light data.")
        .def("point_light", &KE::Scene::LightComponent::pointLight,
             "Return point light values with parent-relative position.")
        .def("set_spot_light", &KE::Scene::LightComponent::setSpotLight,
             py::arg("light"), "Set this component from spot light data.")
        .def("spot_light", &KE::Scene::LightComponent::spotLight,
             "Return spot light values with parent-relative position and local ray direction.")
        .def("set_rect_light", &KE::Scene::LightComponent::setRectLight, py::arg("light"))
        .def("rect_light", &KE::Scene::LightComponent::rectLight,
             "Return authored rectangle dimensions and emission, without applying the prim transform.")
        .def("set_dome_light", &KE::Scene::LightComponent::setDomeLight, py::arg("light"))
        .def("dome_light", &KE::Scene::LightComponent::domeLight)
        .def("__repr__", [](const KE::Scene::LightComponent& c) {
            const KE::Scene::Prim* owner = c.owner();
            const std::string path = owner ? owner->getPath() : "<detached>";
            return "<LightComponent path='" + path +
                   "' version=" + std::to_string(c.version()) + ">";
        });

    py::class_<KE::Scene::CameraComponent,
               std::shared_ptr<KE::Scene::CameraComponent>>(
        scene, "CameraComponent",
        "Renderer-independent authored camera state attached to one Camera "
        "prim.")
        .def_property_readonly("attached",
                               &KE::Scene::CameraComponent::isAttached,
                               "Return whether this component is attached.")
        .def_property_readonly("owner", &KE::Scene::CameraComponent::owner,
                               py::return_value_policy::reference,
                               "Return the owning prim, or None after detach.")
        .def_property_readonly("projection_type",
                               &KE::Scene::CameraComponent::projectionType,
                               "Return the camera projection mode.")
        .def_property_readonly("version", &KE::Scene::CameraComponent::version,
                               "Return the camera state version.")
        .def("set_perspective", &KE::Scene::CameraComponent::setPerspective,
             py::arg("vertical_fov_degrees"), py::arg("near_plane"),
             py::arg("far_plane"), "Set perspective projection settings.")
        .def("set_orthographic", &KE::Scene::CameraComponent::setOrthographic,
             py::arg("vertical_size"), py::arg("near_plane"),
             py::arg("far_plane"), "Set orthographic projection settings.")
        .def("vertical_fov_degrees",
             &KE::Scene::CameraComponent::verticalFovDegrees,
             "Return perspective vertical field of view in degrees.")
        .def("orthographic_size", &KE::Scene::CameraComponent::orthographicSize,
             "Return orthographic vertical size.")
        .def("near_plane", &KE::Scene::CameraComponent::nearPlane,
             "Return near clipping distance.")
        .def("far_plane", &KE::Scene::CameraComponent::farPlane,
             "Return far clipping distance.")
        .def("position", &KE::Scene::CameraComponent::position,
             "Return world-space camera position from the owning Prim "
             "transform.")
        .def("forward", &KE::Scene::CameraComponent::forward,
             "Return world-space camera forward direction.")
        .def("up", &KE::Scene::CameraComponent::up,
             "Return world-space camera up direction.")
        .def("view_matrix", &KE::Scene::CameraComponent::viewMatrix,
             "Return view matrix from the owning Prim transform.")
        .def("projection_matrix", &KE::Scene::CameraComponent::projectionMatrix,
             py::arg("aspect"), "Return projection matrix for an aspect ratio.")
        .def("view_projection_matrix",
             &KE::Scene::CameraComponent::viewProjectionMatrix,
             py::arg("aspect"),
             "Return projection * view matrix for an aspect ratio.")
        .def("__repr__", [](const KE::Scene::CameraComponent& c) {
            const KE::Scene::Prim* owner = c.owner();
            const std::string path = owner ? owner->getPath() : "<detached>";
            return "<CameraComponent path='" + path +
                   "' version=" + std::to_string(c.version()) + ">";
        });

    // Prim class
    py::class_<KE::Scene::Prim>(
        scene, "Prim",
        "USD-like scene graph node with hierarchy, transform, and mesh data.")
        .def(py::init<const std::string&, KE::Scene::PrimType,
                      KE::Scene::Prim*>(),
             py::arg("name"), py::arg("type"), py::arg("parent") = nullptr,
             "Create a prim with an optional parent.")
        // Getters
        .def("get_name", &KE::Scene::Prim::getName,
             "Return this prim's local name.")
        .def("get_path", &KE::Scene::Prim::getPath,
             "Return this prim's absolute scene path.")
        .def("get_type", &KE::Scene::Prim::getType, "Return this prim's type.")
        .def("get_parent", &KE::Scene::Prim::getParent,
             py::return_value_policy::reference,
             "Return this prim's parent, or None for the root.")
        // Hierarchy
        .def("add_child", &KE::Scene::Prim::addChild, py::arg("name"),
             py::arg("type"), py::return_value_policy::reference,
             "Create and return a child prim.")
        .def("get_child", &KE::Scene::Prim::getChild, py::arg("name"),
             py::return_value_policy::reference,
             "Return a direct child by name.")
        .def("get_prim_at_path", &KE::Scene::Prim::getPrimAtPath,
             py::arg("path"), py::return_value_policy::reference,
             "Find a descendant prim by absolute path.")
        .def("get_children", &KE::Scene::Prim::getChildren,
             py::return_value_policy::reference,
             "Return direct child prims.")
        .def("_set_visual_batch",
             [](KE::Scene::Prim& prim, uint32_t count) {
                 auto selection = prim.getSelectionComponent();
                 if (!selection)
                     selection = prim.addSelectionComponent();
                 selection->setBatchInstanceCount(count);
                 selection->setManipulatable(false);
                 prim.setManipulationPolicy(KE::Scene::ManipulationPolicy::Disabled);
             },
             py::arg("count"))
        .def(
            "set_pickable",
            [](KE::Scene::Prim& prim, bool pickable) {
                auto selection = prim.getSelectionComponent();
                if (!selection)
                    selection = prim.addSelectionComponent();
                selection->setPickable(pickable);
            },
            py::arg("pickable"),
            "Choose whether ray picking can hit this prim.")
        // Components
        .def("add_render_component", &KE::Scene::Prim::addRenderComponent,
             "Attach and return this prim's render component.")
        .def("get_render_component", &KE::Scene::Prim::getRenderComponent,
             "Return this prim's render component, or None.")
        .def("has_render_component", &KE::Scene::Prim::hasRenderComponent,
             "Return whether this prim has a render component.")
        .def("remove_render_component", &KE::Scene::Prim::removeRenderComponent,
             "Detach this prim's render component.")
        .def("get_transform_component", &KE::Scene::Prim::getTransformComponent,
             "Return this prim's mandatory transform component.")
        .def("has_transform_component", &KE::Scene::Prim::hasTransformComponent,
             "Return whether this prim has a transform component.")
        .def("add_mesh_component", &KE::Scene::Prim::addMeshComponent,
             "Attach and return this Mesh/MeshInstance prim's mesh component.")
        .def("get_mesh_component", &KE::Scene::Prim::getMeshComponent,
             "Return this prim's mesh component, or None.")
        .def("has_mesh_component", &KE::Scene::Prim::hasMeshComponent,
             "Return whether this prim has a mesh component.")
        .def("remove_mesh_component", &KE::Scene::Prim::removeMeshComponent,
             "Detach this prim's mesh component.")
        .def("add_material_binding_component",
             &KE::Scene::Prim::addMaterialBindingComponent,
             "Attach and return this prim's material binding component.")
        .def("get_material_binding_component",
             &KE::Scene::Prim::getMaterialBindingComponent,
             "Return this prim's material binding component, or None.")
        .def("has_material_binding_component",
             &KE::Scene::Prim::hasMaterialBindingComponent,
             "Return whether this prim has a material binding component.")
        .def("remove_material_binding_component",
             &KE::Scene::Prim::removeMaterialBindingComponent,
             "Detach this prim's material binding component.")
        .def("add_light_component", &KE::Scene::Prim::addLightComponent,
             "Attach and return this Light prim's light component.")
        .def("get_light_component", &KE::Scene::Prim::getLightComponent,
             "Return this prim's light component, or None.")
        .def("has_light_component", &KE::Scene::Prim::hasLightComponent,
             "Return whether this prim has a light component.")
        .def("remove_light_component", &KE::Scene::Prim::removeLightComponent,
             "Detach this prim's light component.")
        .def("add_camera_component", &KE::Scene::Prim::addCameraComponent,
             "Attach and return this Camera prim's camera component.")
        .def("get_camera_component", &KE::Scene::Prim::getCameraComponent,
             "Return this prim's camera component, or None.")
        .def("has_camera_component", &KE::Scene::Prim::hasCameraComponent,
             "Return whether this prim has a camera component.")
        .def("remove_camera_component", &KE::Scene::Prim::removeCameraComponent,
             "Detach this prim's camera component.")
        .def("add_resource_component", &KE::Scene::Prim::addResourceComponent,
             "Attach and return this Resource prim's resource component.")
        .def("get_resource_component", &KE::Scene::Prim::getResourceComponent,
             "Return this prim's resource component, or None.")
        .def("has_resource_component", &KE::Scene::Prim::hasResourceComponent,
             "Return whether this prim has a resource component.")
        .def("remove_resource_component",
             &KE::Scene::Prim::removeResourceComponent,
             "Detach this prim's resource component.")
        .def("add_articulation_component",
             &KE::Scene::Prim::addArticulationComponent,
             "Attach and return this prim's articulation root component.")
        .def("get_articulation_component",
             &KE::Scene::Prim::getArticulationComponent,
             "Return this prim's articulation root component, or None.")
        .def("has_articulation_component",
             &KE::Scene::Prim::hasArticulationComponent,
             "Return whether this prim has an articulation root component.")
        .def("remove_articulation_component",
             &KE::Scene::Prim::removeArticulationComponent,
             "Detach this prim's articulation root component.")
        .def("add_articulation_binding_component",
             &KE::Scene::Prim::addArticulationBindingComponent,
             "Attach and return this prim's articulation binding component.")
        .def("get_articulation_binding_component",
             &KE::Scene::Prim::getArticulationBindingComponent,
             "Return this prim's articulation binding component, or None.")
        .def("has_articulation_binding_component",
             &KE::Scene::Prim::hasArticulationBindingComponent,
             "Return whether this prim has an articulation binding component.")
        .def("remove_articulation_binding_component",
             &KE::Scene::Prim::removeArticulationBindingComponent,
             "Detach this prim's articulation binding component.")
        .def("add_rigid_body_component",
             &KE::Scene::Prim::addRigidBodyComponent, py::arg("data"),
             py::kw_only(), py::arg("dynamic"))
        .def("get_rigid_body_component",
             &KE::Scene::Prim::getRigidBodyComponent)
        .def("has_rigid_body_component",
             &KE::Scene::Prim::hasRigidBodyComponent)
        .def("remove_rigid_body_component",
             &KE::Scene::Prim::removeRigidBodyComponent)
        .def("set_rigid_body", &KE::Scene::Prim::setRigidBody, py::arg("data"),
             py::kw_only(), py::arg("dynamic"),
             "Copy colliders and inertia from a RigidDesc. Visuals remain on "
             "scene prims.")
        .def("get_rigid_body", &KE::Scene::Prim::getRigidBody,
             py::return_value_policy::copy,
             "Return a copy of the authored RigidDesc, or None.")
        .def("is_dynamic_rigid_body", &KE::Scene::Prim::isDynamicRigidBody)
        .def(
            "compute_rigid_body_pose",
            [](const KE::Scene::Prim& prim) {
                const auto m = prim.computeRigidBodyPose();
                return py::make_tuple(glm::vec3(m[3]),
                                      glm::normalize(glm::quat_cast(m)));
            },
            "Return the validated world position and orientation of a rigid "
            "body.")
        .def("create_articulation", &KE::Scene::ArticulationComponent::create,
             py::arg("data"),
             "Create physical links on an empty Xform. Author visuals "
             "separately.")
        .def(
            "get_articulation",
            [](const KE::Scene::Prim& prim) -> py::object {
                const auto component = prim.getArticulationComponent();
                return component && component->hasJointTree()
                           ? py::cast(component->buildArticulationDesc())
                           : py::none();
            },
            "Build the DFS physics description from the current links and "
            "joint frames.")
        .def(
            "remove_articulation",
            [](KE::Scene::Prim& prim) {
                const auto component = prim.getArticulationComponent();
                return component && component->hasJointTree() &&
                       prim.removeArticulationComponent();
            },
            "Remove the joints and keep the rigid body prims.")
        .def("add_collision_shape_component",
             &KE::Scene::Prim::addCollisionShapeComponent,
             "Attach and return this prim's collision shape metadata "
             "component.")
        .def("get_collision_shape_component",
             &KE::Scene::Prim::getCollisionShapeComponent,
             "Return this prim's collision shape component, or None.")
        .def("has_collision_shape_component",
             &KE::Scene::Prim::hasCollisionShapeComponent,
             "Return whether this prim has a collision shape component.")
        .def("remove_collision_shape_component",
             &KE::Scene::Prim::removeCollisionShapeComponent,
             "Detach this prim's collision shape component.")
        // Mesh data
        .def("set_mesh_data", &KE::Scene::Prim::setMeshData,
             py::arg("mesh_data"), "Attach mesh data to this prim.")
        .def("get_mesh_data", &KE::Scene::Prim::getMeshData,
             "Return mesh data attached directly to this prim.")
        .def("set_mesh_source_path", &KE::Scene::Prim::setMeshSourcePath,
             py::arg("path"), "Set a source path for mesh instancing.")
        .def("get_mesh_source_path", &KE::Scene::Prim::getMeshSourcePath,
             "Return the mesh source path for mesh instances.")
        .def("resolve_mesh_data", &KE::Scene::Prim::resolveMeshData,
             "Return direct mesh data or resolved source mesh data.")
        // Static mesh creation (returns shared_ptr for set_mesh_data
        // compatibility)
        .def_static(
            "create_square_data",
            [](float scale) {
                return std::make_shared<KE::Scene::MeshData>(
                    KE::Geometry::createCube(scale));
            },
            py::arg("scale") = 1.0f, "Create square mesh data.")
        .def_static(
            "create_plane_data",
            [](float scale, KE::UpAxis upAxis) {
                return std::make_shared<KE::Scene::MeshData>(
                    KE::Geometry::createPlane(scale, upAxis));
            },
            py::arg("scale"), py::arg("up_axis") = KE::UpAxis::Y,
            "Create plane mesh data.")
        .def_static(
            "create_sphere_data",
            [](float radius, int numLongitudes, int numLatitudes) {
                return std::make_shared<KE::Scene::MeshData>(
                    KE::Geometry::createSphere(radius, numLongitudes,
                                               numLatitudes));
            },
            py::arg("radius"), py::arg("num_longitudes"),
            py::arg("num_latitudes"), "Create sphere mesh data.")
        .def_static(
            "create_rectangle_data",
            [](float xScale, float yScale, float zScale) {
                return std::make_shared<KE::Scene::MeshData>(
                    KE::Geometry::createBox(xScale, yScale, zScale));
            },
            py::arg("x_scale"), py::arg("y_scale"), py::arg("z_scale"),
            "Create box/rectangle mesh data.")
        .def_static(
            "create_cylinder_data",
            [](float radius, float length, KE::UpAxis upAxis, int segments) {
                return std::make_shared<KE::Scene::MeshData>(
                    KE::Geometry::createCylinder(radius, length, upAxis,
                                                 segments));
            },
            py::arg("radius"), py::arg("length"),
            py::arg("up_axis") = KE::UpAxis::Y, py::arg("segments") = 32,
            "Create cylinder mesh data.")
        .def_static(
            "create_capsule_data",
            [](float radius, float height, KE::UpAxis upAxis, int segments) {
                return std::make_shared<KE::Scene::MeshData>(
                    KE::Geometry::createCapsule(radius, height, upAxis,
                                                segments));
            },
            py::arg("radius"), py::arg("height"),
            py::arg("up_axis") = KE::UpAxis::Y, py::arg("segments") = 32,
            "Create capsule mesh data.")
        .def_static("define_manipulation_group",
                    &KE::Scene::Prim::defineManipulationGroup, py::arg("scene"),
                    py::arg("path"), py::return_value_policy::reference,
                    "Create an Xform prim that manipulates as a group.")
        // Transform ops
        .def("set_local_translation", &KE::Scene::Prim::setLocalTranslation,
             py::arg("translation"), "Set local translation.")
        .def("set_local_scale", &KE::Scene::Prim::setLocalScale,
             py::arg("scale"), "Set local scale.")
        .def("set_local_quat_wxyz", &KE::Scene::Prim::setLocalRotation,
             py::arg("quat_wxyz"), "Set parent-relative rotation from WXYZ values or a Quat.")
        .def("set_local_rotation_axis_angle",
             &KE::Scene::Prim::setLocalRotationAxisAngle, py::arg("axis"),
             py::arg("angle_radians"),
             "Set local rotation from an axis and an angle in radians.")
        .def("set_local_matrix", &KE::Scene::Prim::setLocalMatrix,
             py::arg("matrix"), "Set local transform matrix.")
        .def("set_world_translation", &KE::Scene::Prim::setWorldTranslation,
             py::arg("translation"), "Set world translation.")
        .def("set_world_quat_wxyz", &KE::Scene::Prim::setWorldRotation,
             py::arg("quat_wxyz"), "Set world-space rotation from WXYZ values or a Quat.")
        .def("set_world_rotation_axis_angle",
             &KE::Scene::Prim::setWorldRotationAxisAngle, py::arg("axis"),
             py::arg("angle_radians"),
             "Set world rotation from an axis and an angle in radians.")
        .def("set_world_matrix", &KE::Scene::Prim::setWorldMatrix,
             py::arg("matrix"), "Set world transform matrix.")
        .def("get_local_translation", &KE::Scene::Prim::getLocalTranslation,
             "Return the effective parent-relative translation.")
        .def("get_local_quat", &KE::Scene::Prim::getLocalRotation,
             "Return the effective parent-relative quaternion rotation.")
        .def("get_world_translation", &KE::Scene::Prim::getWorldTranslation,
             "Return the effective world-space translation.")
        .def("get_world_quat", &KE::Scene::Prim::getWorldRotation,
             "Return the effective world-space quaternion rotation.")
        .def("add_translate_op", &KE::Scene::Prim::addTranslateOp,
             py::arg("translation"),
             "Compatibility alias for local translation.")
        .def("add_scale_op", &KE::Scene::Prim::addScaleOp, py::arg("scale"),
             "Compatibility alias for local scale.")
        // Display color
        .def("set_display_color", &KE::Scene::Prim::setDisplayColor,
             py::arg("color"), "Set linear RGB tint, preserving opacity.")
        .def("get_display_color", &KE::Scene::Prim::getDisplayColor,
             "Return RGB tint, or None if unauthored.")
        .def("set_display_color_alpha", &KE::Scene::Prim::setDisplayColorAlpha,
             py::arg("color"), "Set linear RGB tint and opacity multiplier.")
        .def("get_display_color_alpha", &KE::Scene::Prim::getDisplayColorAlpha,
             "Return RGBA tint, or None if unauthored.")
        .def("set_material", &KE::Scene::Prim::setMaterial, py::arg("material"),
             "Bind a non-owned material to this prim at the scene level.")
        .def("get_material", &KE::Scene::Prim::getMaterial,
             py::return_value_policy::reference,
             "Return the bound material, or None.")
        // Light data
        .def("get_light_type", &KE::Scene::Prim::getLightType,
             py::arg("default_type") = KE::Scene::LightType::Point,
             "Return the light subtype for a Light prim.")
        .def("set_directional_light", &KE::Scene::Prim::setDirectionalLight,
             py::arg("light"),
             "Attach directional light data to this Light prim.")
        .def("set_rect_light", &KE::Scene::Prim::setRectLight, py::arg("light"))
        .def("get_rect_light", &KE::Scene::Prim::getRectLight)
        .def("set_dome_light", &KE::Scene::Prim::setDomeLight, py::arg("light"))
        .def("get_dome_light", &KE::Scene::Prim::getDomeLight)
        .def("get_directional_light", &KE::Scene::Prim::getDirectionalLight,
             "Return local directional light values; direction follows emitted rays.")
        .def("set_point_light", &KE::Scene::Prim::setPointLight,
             py::arg("light"), "Attach point light data to this Light prim.")
        .def("get_point_light", &KE::Scene::Prim::getPointLight,
             "Return point light values with parent-relative position.")
        .def("set_spot_light", &KE::Scene::Prim::setSpotLight, py::arg("light"),
             "Attach spot light data to this Light prim.")
        .def("get_spot_light", &KE::Scene::Prim::getSpotLight,
             "Return spot light values with parent-relative position and local ray direction.")
        // Model matrix
        .def("compute_model_matrix", &KE::Scene::Prim::computeModelMatrix,
             "Compute this prim's model matrix.")
        .def("compute_local_matrix", &KE::Scene::Prim::computeLocalMatrix,
             "Compute this prim's local transform matrix.")
        .def("compute_world_matrix", &KE::Scene::Prim::computeWorldMatrix,
             "Compute this prim's world transform matrix.")
        .def("is_visible", &KE::Scene::Prim::isVisible,
             "Return local visibility state.")
        .def("set_visible", &KE::Scene::Prim::setVisible, py::arg("visible"),
             "Set local visibility state.")
        .def("is_visible_in_hierarchy", &KE::Scene::Prim::isVisibleInHierarchy,
             "Return visibility after parent hierarchy is considered.")
        .def("is_active", &KE::Scene::Prim::isActive,
             "Return local active state.")
        .def("set_active", &KE::Scene::Prim::setActive, py::arg("active"),
             "Set local active state.")
        .def("is_active_in_hierarchy", &KE::Scene::Prim::isActiveInHierarchy,
             "Return active state after parent hierarchy is considered.")
        .def("get_manipulation_policy", &KE::Scene::Prim::getManipulationPolicy,
             "Return this prim's manipulation policy.")
        .def("_is_manipulatable",
             [](const KE::Scene::Prim& prim) {
                 auto selection = prim.getSelectionComponent();
                 return !selection || selection->isManipulatable();
             })
        .def("set_manipulation_policy", &KE::Scene::Prim::setManipulationPolicy,
             py::arg("policy"), "Set this prim's manipulation policy.")
        .def("resolve_manipulation_target",
             py::overload_cast<>(&KE::Scene::Prim::resolveManipulationTarget),
             py::return_value_policy::reference,
             "Resolve which prim should be manipulated from this prim.")
        // setAttribute with specific types
        .def(
            "set_attribute_vec3",
            [](KE::Scene::Prim& self, const std::string& name,
               const glm::vec3& value) { self.setAttribute(name, value); },
            py::arg("name"), py::arg("value"), "Set a vec3 attribute.")
        .def(
            "set_attribute_vec4",
            [](KE::Scene::Prim& self, const std::string& name,
               const glm::vec4& value) { self.setAttribute(name, value); },
            py::arg("name"), py::arg("value"), "Set a vec4 attribute.")
        .def(
            "set_attribute_quat",
            [](KE::Scene::Prim& self, const std::string& name,
               const glm::quat& value) { self.setAttribute(name, value); },
            py::arg("name"), py::arg("value"), "Set a quaternion attribute.")
        .def(
            "set_attribute_float",
            [](KE::Scene::Prim& self, const std::string& name, float value) {
                self.setAttribute(name, value);
            },
            py::arg("name"), py::arg("value"), "Set a float attribute.")
        .def(
            "set_attribute_int",
            [](KE::Scene::Prim& self, const std::string& name, int value) {
                self.setAttribute(name, value);
            },
            py::arg("name"), py::arg("value"), "Set an integer attribute.")
        .def(
            "set_attribute_string",
            [](KE::Scene::Prim& self, const std::string& name,
               const std::string& value) { self.setAttribute(name, value); },
            py::arg("name"), py::arg("value"), "Set a string attribute.")
        // getAttribute with specific types
        .def(
            "get_attribute_vec3",
            [](KE::Scene::Prim& self, const std::string& name) {
                return self.getAttribute<glm::vec3>(name);
            },
            py::arg("name"), "Get a vec3 attribute.")
        .def(
            "get_attribute_vec4",
            [](KE::Scene::Prim& self, const std::string& name) {
                return self.getAttribute<glm::vec4>(name);
            },
            py::arg("name"), "Get a vec4 attribute.")
        .def(
            "get_attribute_quat",
            [](KE::Scene::Prim& self, const std::string& name) {
                return self.getAttribute<glm::quat>(name);
            },
            py::arg("name"), "Get a quaternion attribute.")
        .def(
            "get_attribute_float",
            [](KE::Scene::Prim& self, const std::string& name) {
                return self.getAttribute<float>(name);
            },
            py::arg("name"), "Get a float attribute.")
        .def(
            "get_attribute_int",
            [](KE::Scene::Prim& self, const std::string& name) {
                return self.getAttribute<int>(name);
            },
            py::arg("name"), "Get an integer attribute.")
        .def(
            "get_attribute_string",
            [](KE::Scene::Prim& self, const std::string& name) {
                return self.getAttribute<std::string>(name);
            },
            py::arg("name"), "Get a string attribute.")
        .def("has_attribute",
             py::overload_cast<const std::string&>(
                 &KE::Scene::Prim::hasAttribute, py::const_),
             py::arg("name"), "Return true when an attribute exists.")
        .def("traverse", &KE::Scene::Prim::traverse, py::arg("callback"),
             "Traverse this prim subtree and call callback for each prim.");

    // BackendType enum
    py::enum_<KE::Scene::BackendType>(scene, "BackendType",
                                      "Scene backend implementation type.")
        .value("NATIVE", KE::Scene::BackendType::Native)
        .value("USD", KE::Scene::BackendType::USD);

    // SceneBackend interface
    py::class_<KE::Scene::SceneBackend>(
        scene, "SceneBackend",
        "Abstract scene backend interface for native and USD scenes.")
        .def("get_backend_type", &KE::Scene::SceneBackend::getBackendType,
             "Return the backend implementation type.")
        .def("load_scene", &KE::Scene::SceneBackend::loadScene, py::arg("path"),
             "Load a scene from a file.")
        .def("save_scene", &KE::Scene::SceneBackend::saveScene, py::arg("path"),
             "Save a scene to a file.")
        .def("load_mesh", &KE::Scene::SceneBackend::loadMesh,
             py::arg("prim_path"), "Load mesh data for a prim path.")
        .def("list_meshes", &KE::Scene::SceneBackend::listMeshes,
             "Return mesh prim paths known by this scene.")
        .def("define_prim", &KE::Scene::SceneBackend::definePrim,
             py::arg("path"), py::arg("type"),
             py::return_value_policy::reference,
             "Define and return a prim at a scene path.")
        .def("get_prim_at_path", &KE::Scene::SceneBackend::getPrimAtPath,
             py::arg("path"), py::return_value_policy::reference,
             "Return a prim at a scene path, or None if it does not exist.")
        .def("remove_prim", &KE::Scene::SceneBackend::removePrim,
             py::arg("path"),
             "Remove a prim subtree. Components registered by an App detach "
             "their renderer resources during destruction.")
        .def("get_root_prim", &KE::Scene::SceneBackend::getRootPrim,
             py::return_value_policy::reference, "Return the scene root prim.");

#ifdef KANGENGINE_USE_USD
    // USDScene with direct USD Stage access!
    py::class_<KE::Scene::USDScene, KE::Scene::SceneBackend>(scene, "USDScene")
        .def(py::init<>(), "Create a new USD Scene")

        // Backend interface
        .def("get_backend_type", &KE::Scene::USDScene::getBackendType)
        .def("load_scene", &KE::Scene::USDScene::loadScene)
        .def("save_scene", &KE::Scene::USDScene::saveScene)
        .def("load_mesh", &KE::Scene::USDScene::loadMesh)
        .def("list_meshes", &KE::Scene::USDScene::listMeshes)

        // USD-specific API
        .def("create_new", &KE::Scene::USDScene::createNew,
             "Create new in-memory USD stage")
        // Note: get_prim, create_* methods return UsdPrim which requires
        // custom type casters. For now, use them for side effects only.
        .def(
            "create_xform",
            [](KE::Scene::USDScene& self, const std::string& path) {
                self.createXform(path);
            },
            "Create Xform (transform/group) at path")
        .def(
            "create_mesh",
            [](KE::Scene::USDScene& self, const std::string& path) {
                self.createMesh(path);
            },
            "Create Mesh at path")
        .def(
            "create_sphere",
            [](KE::Scene::USDScene& self, const std::string& path,
               double radius) { self.createSphere(path, radius); },
            "Create Sphere at path", py::arg("path"), py::arg("radius") = 1.0)
        .def(
            "create_cube",
            [](KE::Scene::USDScene& self, const std::string& path,
               double size) { self.createCube(path, size); },
            "Create Cube at path", py::arg("path"), py::arg("size") = 1.0)
        .def("print_hierarchy", &KE::Scene::USDScene::printHierarchy,
             "Print scene hierarchy (debug)");

    // NOTE: get_stage() would require custom USD type casters to work.
    // For now, use file-based workflow:
    //   1. Create scene with Python USD → Save to file
    //   2. Load file in KangEngine → Render
    //   3. Export from KangEngine → Edit with Python USD
    // This is actually the recommended workflow for production pipelines!
#endif

    // Factory
    scene.def("create_backend", &KE::Scene::SceneFactory::createBackend,
              "Create a scene backend", py::arg("type"));

    // Helper function
    scene.def(
        "load_mesh_from_usd",
        [](const std::string& usd_path,
           const std::string& prim_path) -> KE::Scene::MeshData {
#ifdef KANGENGINE_USE_USD
            auto backend = KE::Scene::SceneFactory::createBackend(
                KE::Scene::BackendType::USD);
            backend->loadScene(usd_path);
            return backend->loadMesh(prim_path);
#else
            throw std::runtime_error("USD support not compiled");
#endif
        },
        py::arg("usd_path"), py::arg("prim_path"),
        "Load mesh from USD file (helper function)");

    // USD 지원 확인
    scene.def("has_usd_support", []() -> bool {
#ifdef KANGENGINE_USE_USD
        return true;
#else
        return false;
#endif
    });
}
