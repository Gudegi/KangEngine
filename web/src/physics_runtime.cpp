#include "physics_runtime.hpp"
#include "physics_actors.hpp"
#include "engine/core/ui/scene_widgets.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "geometry/primitive_mesh.hpp"
#include "physics/force_drag_controller.hpp"

#include <emscripten.h>
#include <imgui.h>
#include <algorithm>
#include <cmath>

namespace KE::Web {
namespace {
constexpr unsigned MaxBoxes = 100;
constexpr float BoxSize = 0.52f;

} // namespace

void PhysicsActors::addBox(PhysicsWorld& world) {
    const unsigned i = unsigned(boxes.size());
    auto* prim = assets.scene.definePrim("/boxes/box_" + std::to_string(i),
                                         Scene::PrimType::Mesh);
    if (boxes.empty()) {
        prim->setMeshData(
            std::make_shared<Scene::MeshData>(Geometry::createCube(BoxSize)));
        assets.bind(*prim, glm::vec4(1));
    } else {
        const auto* first = boxes.front().prim;
        prim->setMeshData(first->getMeshData());
        prim->getMeshComponent()->setResourceHandle(
            first->getMeshComponent()->resourceHandle());
        prim->setMaterial(first->getMaterial());
    }
    constexpr ColorType palette[] = {
        ColorType::PASTEL_BLUE, ColorType::PASTEL_PINK, ColorType::DARK_GREEN};
    prim->setDisplayColorAlpha(ColorLibrary::getVec4(palette[i % 3]));
    const glm::vec3 position{(int(i % 5) - 2) * 0.67f, 2.f + (i / 25) * 0.7f,
                             (int((i / 5) % 5) - 1) * 0.65f};
    boxes.push_back(
        {prim, world.createDynamicBox(glm::vec3(BoxSize / 2), position)});
}

void PhysicsActors::prepareRobot(const Asset::ArticulationDesc& data) {
    if (!data.skeletonTree || !data.skeletonTree->numJoints())
        throw std::runtime_error("No bodies in robot");
    model = ArticulationTemplate::create(data);
    visualAsset = std::make_shared<Bridge::ArticulationVisualBridgeAsset>(
        Bridge::ArticulationVisualBridgeAsset::fromData(data));
}

Bridge::ArticulationVisualBridge PhysicsActors::addRobot(PhysicsWorld& world,
                                                         bool fixedBase) {
    auto visual = assets.addRobot(*visualAsset);
    robot = Articulation::build(world, model,
                                fixedBase ? ArticulationConfig::fixedBase()
                                          : ArticulationConfig::freeBase());
    bridge.add(robot, visual);
    for (size_t i = 0; i < visual.renderPrims().size(); ++i) {
        const auto body = visual.renderPrimBodyIndices()[i];
        linkByPath[visual.renderPrims()[i]->getPath()] =
            model->sourceFrames()[body].bodyIndex;
    }
    names = robot.getDofNames();
    limits = robot.getDofLimits();
    targets = robot.getDofPositions();
    return visual;
}

void PhysicsRuntime::setup(PhysicsActors& actors) {
    auto& assets = actors.assets;
    auto* floor = assets.scene.definePrim("/floor", Scene::PrimType::Mesh);
    floor->setMeshData(std::make_shared<Scene::MeshData>(
        Geometry::createPlane(12, UpAxis::Y)));
    assets.bind(*floor, ColorLibrary::getVec4(ColorType::LIGHT_GRAY));
    if (actors.model)
        actors.addRobot(world(), _fixedBase);
    else
        for (int i = 0; i < 10; ++i)
            actors.addBox(world());
}

struct PhysicsRuntime::State : PhysicsActors {
    int joint = 0;
    ForceDragController drag;
    glm::mat4 inverseProjectionView{1};
    float dragDepth = 0;
    std::optional<RayPickResult> anchor;
    unsigned pendingBoxes = 0;
    float gravity = -9.81f;
    bool gravityChanged = false;
    bool poseChanged = false;
    std::string editedBox;
    glm::vec3 position{}, rotation{}, velocity{}, angularVelocity{};
    float mass = 1;
    Box* selectedBox(const std::string& path) {
        for (auto& box : boxes)
            if (box.prim->getPath() == path)
                return &box;
        return nullptr;
    }
    physx::PxRigidBody* selectedBody(const Scene::Prim& prim) {
        const auto& path = prim.getPath();
        if (auto* box = selectedBox(path))
            return box->actor;
        auto it = linkByPath.find(path);
        if (it != linkByPath.end())
            return robot.link(it->second);
        // Picking maps visuals to links. A Scene Graph selection can name
        // the body frame directly, including a link without its own mesh.
        if (model) {
            const auto binding = prim.getArticulationBindingComponent();
            if (binding &&
                binding->role() == Scene::ArticulationPrimRole::BodyFrame)
                return robot.link(
                    model->sourceFrames()[binding->bodyIndex()].bodyIndex);
        }
        return nullptr;
    }

    std::string impulsePath;
    physx::PxVec3 impulse{0};

    ~State() {
        drag.clearBindings();
        for (auto& box : boxes)
            box.actor->release();
    }

    Scene::RenderSceneFrame snapshot() {
        for (int i = 0; i < robot.numLinks(); ++i)
            if (!robot.link(i)->getGlobalPose().isValid())
                throw std::runtime_error("Invalid PhysX link pose");
        bridge.sync();
        for (auto& box : boxes) {
            const auto pose = box.actor->getGlobalPose();
            if (!pose.isValid())
                throw std::runtime_error("Invalid PhysX box pose");
            box.prim->setWorldMatrix(pxToMat4(pose));
        }
        return assets.collect();
    }

    void step(PhysicsRuntime& runtime, glm::vec2 pointer) {
        auto& world = runtime.world();
        // Consume changes at the fixed-step boundary, including while
        // single-stepping.
        if (gravityChanged) {
            world.getScene()->setGravity({0, gravity, 0});
            for (auto& box : boxes)
                box.actor->wakeUp();
            if (model)
                robot.raw()->wakeUp();
            gravityChanged = false;
        }
        while (pendingBoxes) {
            addBox(world);
            --pendingBoxes;
        }
        if (!impulsePath.empty()) {
            if (auto* box = selectedBox(impulsePath))
                box->actor->addForce(impulse, physx::PxForceMode::eIMPULSE);
            impulsePath.clear();
        }
        runtime.beforeStep(*this);
        if (driveChanged) {
            robot.setDriveTargets(targets, kp, kd);
            driveChanged = false;
        }
        if (anchor || drag.active()) {
            const auto target =
                inverseProjectionView * glm::vec4(pointer, dragDepth, 1);
            const auto point = glm::vec3(target) / target.w;
            if (anchor)
                drag.begin(*anchor, point);
            else
                drag.update(point);
            anchor.reset();
        }
        world.step();
        ++steps;
        runtime.afterStep(*this);
    }
};

PhysicsRuntime::PhysicsRuntime() : PhysicsRuntime(PhysicsConfig::yUp(), 60) {
    _embedded = false;
    _world->addDefaultGround();
}

PhysicsRuntime::PhysicsRuntime(PhysicsConfig config, double stepHz) {
    if (!(stepHz > 0 && stepHz <= 1e6))
        throw std::invalid_argument("Invalid simulation rate");
    config.cpuDispatcherThreads = 0;
    config.enableGPU = false;
    config.dt = float(1.0 / stepHz);
    _world = std::make_unique<PhysicsWorld>(config);
    _clock.setStepHz(stepHz);
    _clock.setMaxCatchUpSteps(int(stepHz / 15));
}

PhysicsRuntime::~PhysicsRuntime() = default;

ImportedAsset PhysicsRuntime::load(const std::string& path) {
    auto next = std::make_unique<State>();
    if (!path.empty()) {
        next->prepareRobot(readRobot(path));
    } else if (_reset) {
        next->model = _state->model;
        next->visualAsset = _state->visualAsset;
    }

    // Keep the current scene and its actor bindings until the new one is valid.
    setup(*next);
    ImportedAsset asset(next->snapshot());
    _world->clearContacts();
    _state = std::move(next);
    if (!_embedded)
        _world->getScene()->setGravity({0, _state->gravity, 0});
    _clock.reset();
    if (!_reset)
        _clock.setPaused(_embedded || bool(_state->model));
    _reset = false;
    _dragging = false;
    return asset;
}

AssetScene& PhysicsRuntime::assets() const { return _state->assets; }

bool PhysicsRuntime::hasRobot() const { return bool(_state->model); }

bool PhysicsRuntime::setDriveTarget(const std::string& name, float value) {
    auto& s = *_state;
    const auto it = std::find(s.names.begin(), s.names.end(), name);
    if (it == s.names.end() || !std::isfinite(value) || _reset)
        return false;
    const auto joint = it - s.names.begin();
    const auto [lower, upper] = s.limits[joint];
    if (lower < upper && (value < lower || value > upper))
        return false;
    s.targets[joint] = value;
    s.driveChanged = true;
    return true;
}

void PhysicsRuntime::setVisible(Scene::Prim& prim, bool visible) {
    prim.setVisible(visible);
    // Publish inherited visibility even when the simulation is paused.
    _state->poseChanged = true;
}

void PhysicsRuntime::pause() {
    _clock.setPaused(true);
    _clock.reset();
    pointer({}, false);
}

void PhysicsRuntime::pointer(glm::vec2 ndc, bool down) {
    _pointer = ndc;
    _dragging = down;
    if (!down && _state) {
        _state->anchor.reset();
        _state->drag.clearBindings();
    }
}

void PhysicsRuntime::pick(const RenderPickHit& hit, const std::string& path,
                          const glm::mat4& viewProjection) {
    if (!_dragging || !hit.hit)
        return;
    auto& s = *_state;
    s.drag.clearBindings();
    if (auto* box = s.selectedBox(path)) {
        s.drag.registerRigid(*box->actor, hit.handle);
    } else if (auto link = s.linkByPath.find(path);
               link != s.linkByPath.end()) {
        std::vector<RenderableHandle> handles(s.robot.numLinks(),
                                              InvalidHandle);
        handles[link->second] = hit.handle;
        s.drag.registerArticulation(s.robot, handles);
    } else
        return;
    // Freeze a screen-parallel plane through the picked surface.
    const auto clip = viewProjection * glm::vec4(hit.position, 1);
    s.dragDepth = clip.z / clip.w;
    s.inverseProjectionView = glm::inverse(viewProjection);
    s.anchor.emplace();
    static_cast<RenderPickHit&>(*s.anchor) = hit;
}

void PhysicsRuntime::loadScene(SceneInput& scene, Renderer& renderer,
                               RenderBackend& backend) {
    if (_embedded)
        scene.loadNativeBatches(renderer, backend, load().frame);
    else
        scene.loadLocal(renderer, backend, load().frame);
}

bool PhysicsRuntime::advance(double delta, SceneInput& scene,
                             Renderer& renderer, RenderBackend& backend) {
    const bool reset = _reset;
    if (reset)
        loadScene(scene, renderer, backend);
    auto& s = *_state;

    // Run fixed substeps, then publish only the last pose to the renderer.
    const int count = _clock.advance(delta);
    for (int i = 0; i < count; ++i)
        s.step(*this, _pointer);

    // Paused Inspector edits change the visible pose without advancing time.
    if (count || s.poseChanged) {
        if (!_embedded)
            scene.updateSimulation(s.snapshot());
        else
            scene.updateNativeBatches(backend, s.snapshot());
        s.poseChanged = false;
        s.editedBox.clear();
    }

    const auto pos = s.model ? s.robot.link(0)->getGlobalPose().p
                             : s.boxes.front().actor->getGlobalPose().p;
    EM_ASM(
        {
            viewer.physics = ({
                steps : $0,
                paused : !!$1,
                boxes : $2,
                links : $3,
                dofs : $4,
                y : $5,
                dragging : !!$6,
                gravity : $7,
                actors : $8,
                fixedBase : !!$10,
                resources : $11,
                contacts : $12,
                z : $13,
                hz : $14
            });
            viewer.objects = $9;
        },
        s.steps, _clock.isPaused(), s.boxes.size(), s.robot.numLinks(),
        s.targets.size(), pos.y, s.drag.active(), s.gravity,
        _world->numBodyActors(), scene.objectCount(), _fixedBase,
        s.assets.resources.size(), _world->numContacts(), pos.z, stepHz());
    publish(s);
    return reset;
}

// Demo geometry stays fixed until the simulation is rebuilt.
static std::shared_ptr<const Scene::InspectedBody>
inspectBody(const physx::PxRigidBody* actor, int pickedShapeIdx) {
    auto body = std::make_shared<Scene::InspectedBody>();
    body->pickedShapeIdx = pickedShapeIdx;
    if (!actor) {
        body->kind = "static";
        body->shapes.push_back({0, "plane"});
        return body;
    }

    body->kind = "dynamic";
    for (physx::PxU32 i = 0; i < actor->getNbShapes(); ++i) {
        physx::PxShape* shape;
        if (!actor->getShapes(&shape, 1, i))
            continue;
        auto& row = body->shapes.emplace_back();
        row.idx = static_cast<int>(i);
        const auto pose = shape->getLocalPose();
        row.localPosition = pxToGlm(pose.p);
        row.localRotation = pxToGlm(pose.q);
        const auto& geometry = shape->getGeometry();
        using Type = physx::PxGeometryType;
        if (geometry.getType() == Type::eBOX) {
            row.type = "box";
            row.size =
                2.f * pxToGlm(static_cast<const physx::PxBoxGeometry&>(geometry)
                                  .halfExtents);
        } else if (geometry.getType() == Type::eSPHERE) {
            row.type = "sphere";
            row.size.x =
                static_cast<const physx::PxSphereGeometry&>(geometry).radius;
        } else if (geometry.getType() == Type::eCAPSULE) {
            const auto& cap =
                static_cast<const physx::PxCapsuleGeometry&>(geometry);
            row.type = "capsule";
            row.size = {cap.radius, 2.f * cap.halfHeight, 0};
        } else if (geometry.getType() == Type::eCONVEXMESH) {
            const auto& hull =
                static_cast<const physx::PxConvexMeshGeometry&>(geometry);
            row.type = "convex_mesh";
            row.meshScale = pxToGlm(hull.scale.scale);
            const auto& mesh = *hull.convexMesh;
            row.vertices = mesh.getNbVertices();
            for (physx::PxU32 p = 0; p < mesh.getNbPolygons(); ++p) {
                physx::PxHullPolygon face;
                if (mesh.getPolygonData(p, face))
                    row.triangles += face.mNbVerts - 2;
            }
        } else {
            row.type = "unknown";
        }
    }
    return body;
}

void PhysicsRuntime::drawInspector(Scene::Prim& prim, SceneColliders& display) {
    auto* body = _state->selectedBody(prim);
    if (!body && prim.getPath() != "/floor") {
        display.clearInspection();
        return;
    }
    auto current = prim.getPhysicsInspectionComponent();
    auto info =
        current ? current->body() : inspectBody(body, display.pickedShapeIdx);
    std::optional<Scene::BodyMotion> motion;
    if (body)
        motion = Scene::BodyMotion{body->getMass(),
                                   pxToGlm(body->getLinearVelocity()),
                                   pxToGlm(body->getAngularVelocity())};
    display.inspect(prim, std::move(info), motion);
    SceneWidgets::runtimeDetails(prim);
}

bool PhysicsRuntime::drawBodyEditor(const std::string& selection) {
    auto& s = *_state;
    auto* box = s.selectedBox(selection);
    if (!box || !paused())
        return false;
    auto& actor = *box->actor;
    EditorWidgets::section("World transform");
    if (s.editedBox != selection) {
        const auto pose = actor.getGlobalPose();
        s.position = pxToGlm(pose.p);
        s.rotation = glm::degrees(glm::eulerAngles(pxToGlm(pose.q)));
        s.velocity = pxToGlm(actor.getLinearVelocity());
        s.angularVelocity = pxToGlm(actor.getAngularVelocity());
        s.mass = actor.getMass();
        s.editedBox = selection;
    }
    EditorWidgets::vector3("Translation", &s.position.x,
                           SceneWidgets::positionSpeed, false, 1000);
    EditorWidgets::vector3("Rotation (degrees)", &s.rotation.x, 0.5f, false,
                           360);
    // A rigid pose cannot change the dimensions of the collision box.
    glm::vec3 scale(1);
    EditorWidgets::vector3("Scale", &scale.x, SceneWidgets::scaleSpeed, true);
    EditorWidgets::section("Rigid body");
    EditorWidgets::vector3("Linear velocity (m/s)", &s.velocity.x, 0.01f, false,
                           100);
    EditorWidgets::vector3("Angular velocity (rad/s)", &s.angularVelocity.x,
                           0.01f, false, 100);
    ImGui::DragFloat(EditorWidgets::fieldId("##Mass (kg)"), &s.mass, 0.01f,
                     0.001f, 10000, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    if (EditorWidgets::button("Apply body", "primary")) {
        pointer({}, false);
        _world->discardContacts({&actor});
        const glm::quat q(glm::radians(s.rotation));
        actor.setGlobalPose(physx::PxTransform(
            toPxVec3(s.position), physx::PxQuat(q.x, q.y, q.z, q.w)));
        // Geometry stays fixed. The inertia of a uniform box scales with mass.
        actor.setMassSpaceInertiaTensor(actor.getMassSpaceInertiaTensor() *
                                        (s.mass / actor.getMass()));
        actor.setMass(s.mass);
        actor.setLinearVelocity(toPxVec3(s.velocity));
        actor.setAngularVelocity(toPxVec3(s.angularVelocity));
        s.poseChanged = true;
    }
    EditorWidgets::alignEnd(EditorWidgets::buttonWidth("Reload values"));
    if (EditorWidgets::button("Reload values", "quiet"))
        s.editedBox.clear();
    return true;
}

// The standalone demo owns live actors, without authored rigid components.
// Read their shapes only when the viewport requests a debug overlay.
void PhysicsRuntime::drawInspection(SceneColliders& display,
                                    const glm::mat4& vp, ImVec2 origin,
                                    ImVec2 size,
                                    const Scene::Prim* selection) const {
    display.hasContacts = _world->contactReportsEnabled();
    if (!display.visible() || !_state || size.x <= 0 || size.y <= 0)
        return;

    SceneWidgets::ColliderPreview preview{ImGui::GetWindowDrawList(), origin,
                                          size, 0};
    preview.draw->PushClipRect(origin, {origin.x + size.x, origin.y + size.y},
                               true);
    if (display.staticVisible()) {
        // Limit the infinite plane outline to the visible floor mesh.
        preview.tint(selection && selection->getPath() == "/floor" &&
                             display.pickedShapeIdx == 0
                         ? ColorType::YELLOW
                         : ColorType::PINK);
        const glm::vec4 corners[] = {
            {-6, 0, -6, 1}, {6, 0, -6, 1}, {6, 0, 6, 1}, {-6, 0, 6, 1}};
        for (int i = 0; i < 4; ++i)
            preview.line(vp * corners[i], vp * corners[(i + 1) % 4]);
        if (display.showStatic)
            preview.line(vp * corners[0], vp * corners[2]);
    }
    const auto* selected = selection && display.pickedShapeIdx >= 0
                               ? _state->selectedBody(*selection)
                               : nullptr;
    glm::vec4 weighted(0);
    auto drawBody = [&](const physx::PxRigidBody& body, bool robot) {
        const auto clip = vp * pxToMat4(body.getGlobalPose());
        if (display.bodyAxes)
            preview.axes(clip);
        if (display.bodyCOM || (robot && display.robotCOM)) {
            const auto center =
                clip * glm::vec4(pxToGlm(body.getCMassLocalPose().p), 1);
            if (display.bodyCOM)
                preview.marker(center, ColorType::PASTEL_YELLOW);
            if (robot)
                weighted += center * body.getMass();
        }
        if (!display.dynamicVisible())
            return;
        const auto count = body.getNbShapes();
        for (physx::PxU32 i = 0; i < count; ++i) {
            physx::PxShape* shape;
            if (!body.getShapes(&shape, 1, i))
                continue;
            preview.tint(selected == &body &&
                                 static_cast<int>(i) == display.pickedShapeIdx
                             ? ColorType::YELLOW
                             : ColorType::GREEN);
            const auto local = clip * pxToMat4(shape->getLocalPose());
            const auto& geometry = shape->getGeometry();
            using Type = physx::PxGeometryType;
            using Primitive = ColliderLines::Type;
            auto draw = [&](Primitive type, glm::vec3 dimensions) {
                preview.primitive(local, type, dimensions, display.showDynamic,
                                  display.simpleDynamic);
            };
            if (geometry.getType() == Type::eBOX) {
                const auto& box =
                    static_cast<const physx::PxBoxGeometry&>(geometry);
                draw(Primitive::Box, pxToGlm(box.halfExtents));
            } else if (geometry.getType() == Type::eSPHERE) {
                const auto& ball =
                    static_cast<const physx::PxSphereGeometry&>(geometry);
                draw(Primitive::Sphere, {ball.radius, 0, 0});
            } else if (geometry.getType() == Type::eCAPSULE) {
                const auto& cap =
                    static_cast<const physx::PxCapsuleGeometry&>(geometry);
                draw(Primitive::Capsule, {cap.radius, cap.halfHeight, 0});
            } else if (geometry.getType() == Type::eCONVEXMESH) {
                const auto& hull =
                    static_cast<const physx::PxConvexMeshGeometry&>(geometry);
                const auto& mesh = *hull.convexMesh;
                for (physx::PxU32 p = 0; p < mesh.getNbPolygons(); ++p) {
                    physx::PxHullPolygon face;
                    if (!mesh.getPolygonData(p, face))
                        continue;
                    const auto* indices =
                        mesh.getIndexBuffer() + face.mIndexBase;
                    auto vertex = [&](int j) {
                        const auto v = mesh.getVertices()[indices[j]];
                        return local *
                               glm::vec4(pxToGlm(hull.scale.transform(v)), 1);
                    };
                    for (int j = 0; j < face.mNbVerts; ++j) {
                        preview.line(vertex(j),
                                     vertex((j + 1) % face.mNbVerts));
                        if (display.showDynamic && j > 1 &&
                            j + 1 < face.mNbVerts)
                            preview.line(vertex(0), vertex(j));
                    }
                }
            }
        }
    };
    if (display.dynamicVisible() || display.bodyAxes || display.bodyCOM)
        for (const auto& box : _state->boxes)
            drawBody(*box.actor, false);
    if (_state->model &&
        (display.dynamicVisible() || display.bodyAxes || display.bodyCOM ||
         display.robotCOM || display.jointAxes)) {
        for (int i = 0; i < _state->robot.numLinks(); ++i) {
            const auto* link = _state->robot.link(i);
            drawBody(*link, true);
            if (display.jointAxes && link->getInboundJoint())
                preview.axes(vp *
                             pxToMat4(link->getGlobalPose() *
                                      link->getInboundJoint()->getChildPose()));
        }
        if (display.robotCOM && weighted.w > 0)
            preview.marker(weighted, ColorType::PASTEL_PURPLE, 7.f);
    }
    SceneWidgets::drawContacts(preview, display, _world.get(), vp);
    preview.draw->PopClipRect();
}

std::string PhysicsRuntime::pickCollider(SceneColliders& display,
                                         const glm::mat4& vp,
                                         glm::vec2 ndc) const {
    display.pickedShapeIdx = -1;
    const InspectionRay ray(vp, ndc);
    physx::PxQueryFilterData filter;
    if (!display.staticVisible())
        filter.flags.clear(physx::PxQueryFlag::eSTATIC);
    if (!display.dynamicVisible())
        filter.flags.clear(physx::PxQueryFlag::eDYNAMIC);
    physx::PxRaycastBuffer hit;
    if (!_state || !_world->getScene()->raycast(
                       toPxVec3(ray.origin), toPxVec3(ray.direction),
                       ray.length, hit, physx::PxHitFlag::eDEFAULT, filter))
        return {};
    auto* actor = hit.block.actor;
    for (physx::PxU32 i = 0; i < actor->getNbShapes(); ++i) {
        physx::PxShape* shape;
        if (actor->getShapes(&shape, 1, i) && shape == hit.block.shape) {
            display.pickedShapeIdx = static_cast<int>(i);
            break;
        }
    }
    if (actor->is<physx::PxRigidStatic>())
        return "/floor";
    for (const auto& box : _state->boxes)
        if (box.actor == actor)
            return box.prim->getPath();
    for (const auto& [path, index] : _state->linkByPath)
        if (_state->robot.link(index) == actor)
            return path;
    return {};
}

void PhysicsRuntime::drawPanel(const std::string& selection) {
    if (!EditorWidgets::disclosure("PhysX CPU", "", true))
        return;
    auto& s = *_state;
    ImGui::TextUnformatted(paused() ? "Paused" : "Running");
    ImGui::Text("%.0f Hz   %u steps   %.2f s", _clock.getStepHz(), s.steps,
                s.steps / _clock.getStepHz());
    s.gravityChanged |= ImGui::SliderFloat(
        EditorWidgets::fieldId("##Gravity Y"), &s.gravity, -20, 10, "%.2f");
    if (s.model) {
        if (EditorWidgets::option("Fixed base", &_fixedBase))
            reset(true);
        ImGui::Text("%d links / %d DOFs", s.robot.numLinks(),
                    s.robot.numDofs());
        if (!s.targets.empty()) {
            ImGui::SliderInt(EditorWidgets::fieldId("##DOF"), &s.joint, 0,
                             int(s.targets.size() - 1));
            EditorWidgets::hint(s.names[s.joint].c_str());
            auto [lo, hi] = s.limits[s.joint];
            if (!(lo < hi) || lo < -1000 || hi > 1000) {
                lo = -3.14f;
                hi = 3.14f;
            }
            s.driveChanged |=
                ImGui::SliderFloat(EditorWidgets::fieldId("##PD target"),
                                   &s.targets[s.joint], lo, hi);
            ImGui::BeginDisabled(!_clock.isPaused());
            if (EditorWidgets::button("Apply joint pose", "primary", -1)) {
                pointer({}, false);
                const auto& links = s.robot.links();
                _world->discardContacts({links.begin(), links.end()});
                s.robot.setDofState(s.targets,
                                    std::vector<float>(s.targets.size(), 0.f));
                s.poseChanged = true;
            }
            ImGui::EndDisabled();
        }
    } else {
        ImGui::BeginDisabled(s.boxes.size() + s.pendingBoxes >= MaxBoxes);
        if (ImGui::Button("Add box"))
            ++s.pendingBoxes;
        ImGui::SameLine();
        if (ImGui::Button("Fill to 100"))
            s.pendingBoxes = MaxBoxes - unsigned(s.boxes.size());
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::Text("%zu + %u", s.boxes.size(), s.pendingBoxes);
        ImGui::TextUnformatted("Impulse on selected box");
        ImGui::BeginDisabled(!s.selectedBox(selection));
        for (int axis = 0; axis < 3; ++axis) {
            for (int sign : {-1, 1}) {
                if (axis || sign > 0)
                    ImGui::SameLine();
                const char label[] = {sign > 0 ? '+' : '-', char('X' + axis),
                                      0};
                if (ImGui::Button(label)) {
                    s.impulsePath = selection;
                    s.impulse = physx::PxVec3(0);
                    s.impulse[axis] = float(sign) * 0.65f;
                }
            }
        }
        ImGui::EndDisabled();
    }
    EditorWidgets::hint("Shift + drag a body to pull. Pause to edit its pose.");
}

} // namespace KE::Web
