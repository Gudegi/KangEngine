#include "physics_runtime.hpp"
#include "asset_input.hpp"
#include "bridge/physics_bridge.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "geometry/primitive_mesh.hpp"
#include "physics/articulation.hpp"
#include "physics/force_drag_controller.hpp"

#include <emscripten.h>
#include <imgui.h>
#include <algorithm>
#include <cmath>

namespace KE::Web {
namespace {
constexpr unsigned MaxBoxes = 100;
constexpr float BoxSize = 0.52f;
constexpr double StepHz = 60;
} // namespace

struct PhysicsRuntime::State {
    struct Box {
        Scene::Prim* prim;
        physx::PxRigidDynamic* actor;
    };
    AssetScene assets;
    std::vector<Box> boxes;
    std::shared_ptr<ArticulationTemplate> model;
    // Imported visual files are removed from MEMFS immediately after loading.
    std::shared_ptr<Bridge::ArticulationVisualBridgeAsset> visualAsset;
    Articulation robot;
    Bridge::PhysicsBridge bridge;
    std::map<std::string, int> linkByPath;
    std::vector<std::string> names;
    std::vector<float> targets;
    std::vector<std::array<float, 2>> limits;
    int joint = 0;
    bool driveChanged = false;
    ForceDragController drag;
    glm::mat4 inverseProjectionView{1};
    float dragDepth = 0;
    std::optional<RayPickResult> anchor;
    unsigned steps = 0, pendingBoxes = 0;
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
    std::string impulsePath;
    physx::PxVec3 impulse{0};

    ~State() {
        drag.clearBindings();
        for (auto& box : boxes)
            box.actor->release();
    }

    void addBox(PhysicsWorld& world) {
        const unsigned i = unsigned(boxes.size());
        auto* prim = assets.scene.definePrim("/boxes/box_" + std::to_string(i),
                                             Scene::PrimType::Mesh);
        if (boxes.empty()) {
            prim->setMeshData(std::make_shared<Scene::MeshData>(
                Geometry::createCube(BoxSize)));
            assets.bind(*prim, glm::vec4(1));
        } else {
            const auto* first = boxes.front().prim;
            prim->setMeshData(first->getMeshData());
            prim->getMeshComponent()->setResourceHandle(
                first->getMeshComponent()->resourceHandle());
            prim->setMaterial(first->getMaterial());
        }
        constexpr ColorType palette[] = {ColorType::PASTEL_BLUE,
                                         ColorType::PASTEL_PINK,
                                         ColorType::DARK_GREEN};
        prim->setDisplayColorAlpha(ColorLibrary::getVec4(palette[i % 3]));
        const glm::vec3 position{(int(i % 5) - 2) * 0.67f,
                                 2.f + (i / 25) * 0.7f,
                                 (int((i / 5) % 5) - 1) * 0.65f};
        boxes.push_back(
            {prim, world.createDynamicBox(glm::vec3(BoxSize / 2), position)});
    }

    void initialize(PhysicsWorld& world, bool fixedBase) {
        auto* floor = assets.scene.definePrim("/floor", Scene::PrimType::Mesh);
        floor->setMeshData(std::make_shared<Scene::MeshData>(
            Geometry::createPlane(12, UpAxis::Y)));
        assets.bind(*floor, ColorLibrary::getVec4(ColorType::LIGHT_GRAY));
        if (!model) {
            for (int i = 0; i < 10; ++i)
                addBox(world);
            return;
        }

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

    void step(PhysicsWorld& world, glm::vec2 pointer) {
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
        if (driveChanged) {
            robot.setDriveTargets(targets, 60, 4);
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
    }
};

PhysicsRuntime::PhysicsRuntime() {
    PhysicsConfig config;
    config.cpuDispatcherThreads = 0;
    config.enableGPU = false;
    config.dt = float(1.0 / StepHz);
    _world = std::make_unique<PhysicsWorld>(config);
    _world->addDefaultGround();
    _clock.setStepHz(StepHz);
    _clock.setMaxCatchUpSteps(4);
}

PhysicsRuntime::~PhysicsRuntime() = default;

ImportedAsset PhysicsRuntime::load(const std::string& path) {
    auto next = std::make_unique<State>();
    if (!path.empty()) {
        auto data = readRobot(path);
        if (!data.skeletonTree || !data.skeletonTree->numJoints())
            throw std::runtime_error("No bodies in robot");
        next->model = ArticulationTemplate::create(data);
        next->visualAsset =
            std::make_shared<Bridge::ArticulationVisualBridgeAsset>(
                Bridge::ArticulationVisualBridgeAsset::fromData(data));
    } else if (_reset) {
        next->model = _state->model;
        next->visualAsset = _state->visualAsset;
    }

    // Keep the current scene and its actor bindings until the new one is valid.
    next->initialize(*_world, _fixedBase);
    ImportedAsset asset(next->snapshot());
    _state = std::move(next);
    _world->getScene()->setGravity({0, _state->gravity, 0});
    _clock.reset();
    _clock.setPaused(_reset || bool(_state->model));
    _reset = false;
    _dragging = false;
    return asset;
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

bool PhysicsRuntime::advance(double delta, SceneInput& scene,
                             Renderer& renderer, RenderBackend& backend) {
    const bool reset = _reset;
    if (reset)
        scene.loadLocal(renderer, backend, load().frame);
    auto& s = *_state;

    // Run fixed substeps, then publish only the last pose to the renderer.
    const int count = _clock.advance(delta);
    for (int i = 0; i < count; ++i)
        s.step(*_world, _pointer);

    // Paused Inspector edits change the visible pose without advancing time.
    if (count || s.poseChanged) {
        scene.updateSimulation(s.snapshot());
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
                resources : $11
            });
            viewer.objects = $9;
        },
        s.steps, _clock.isPaused(), s.boxes.size(), s.robot.numLinks(),
        s.targets.size(), pos.y, s.drag.active(), s.gravity,
        _world->numBodyActors(), scene.objectCount(), _fixedBase,
        s.assets.resources.size());
    return reset;
}

void PhysicsRuntime::drawInspector(const std::string& selection) {
    auto& s = *_state;
    auto* box = s.selectedBox(selection);
    if (!box)
        return;
    if (!_clock.isPaused()) {
        ImGui::TextDisabled("Pause to edit this body.");
        return;
    }
    auto& actor = *box->actor;
    ImGui::SeparatorText("Rigid body");
    if (ImGui::Button("Reload body") || s.editedBox != selection) {
        const auto pose = actor.getGlobalPose();
        s.position = pxToGlm(pose.p);
        s.rotation = glm::degrees(glm::eulerAngles(pxToGlm(pose.q)));
        s.velocity = pxToGlm(actor.getLinearVelocity());
        s.angularVelocity = pxToGlm(actor.getAngularVelocity());
        s.mass = actor.getMass();
        s.editedBox = selection;
    }
    constexpr auto clamp = ImGuiSliderFlags_AlwaysClamp;
    ImGui::DragFloat3("Position", &s.position.x, 0.01f, -1000, 1000, "%.2f",
                      clamp);
    ImGui::DragFloat3("Rotation (deg)", &s.rotation.x, 0.5f, -360, 360, "%.1f",
                      clamp);
    ImGui::DragFloat3("Linear (m/s)", &s.velocity.x, 0.01f, -100, 100, "%.2f",
                      clamp);
    ImGui::DragFloat3("Spin (rad/s)", &s.angularVelocity.x, 0.01f, -100, 100,
                      "%.2f", clamp);
    ImGui::DragFloat("Mass (kg)", &s.mass, 0.01f, 0.001f, 10000, "%.3f", clamp);
    if (ImGui::Button("Apply body")) {
        pointer({}, false);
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
}

void PhysicsRuntime::drawPanel(const std::string& selection) {
    if (!ImGui::CollapsingHeader("PhysX CPU", ImGuiTreeNodeFlags_DefaultOpen))
        return;
    auto& s = *_state;
    if (ImGui::Button(paused() ? "Run" : "Pause"))
        togglePause();
    ImGui::SameLine();
    if (ImGui::Button("Step"))
        step();
    ImGui::SameLine();
    if (ImGui::Button("Reset"))
        _reset = true;
    ImGui::Text("%.0f Hz   %u steps   %.2f s", StepHz, s.steps,
                s.steps / StepHz);
    s.gravityChanged |=
        ImGui::SliderFloat("Gravity Y", &s.gravity, -20, 10, "%.2f");
    if (s.model) {
        if (ImGui::Checkbox("Fixed base", &_fixedBase))
            _reset = true;
        ImGui::Text("%d links / %d DOFs", s.robot.numLinks(),
                    s.robot.numDofs());
        if (!s.targets.empty()) {
            ImGui::SliderInt("DOF", &s.joint, 0, int(s.targets.size() - 1));
            ImGui::TextUnformatted(s.names[s.joint].c_str());
            auto [lo, hi] = s.limits[s.joint];
            if (!(lo < hi) || lo < -1000 || hi > 1000) {
                lo = -3.14f;
                hi = 3.14f;
            }
            s.driveChanged |=
                ImGui::SliderFloat("PD target", &s.targets[s.joint], lo, hi);
            ImGui::BeginDisabled(!_clock.isPaused());
            if (ImGui::Button("Apply joint pose")) {
                pointer({}, false);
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
    ImGui::TextWrapped("Shift + drag a body to pull. Pause to edit its pose.");
}

} // namespace KE::Web
