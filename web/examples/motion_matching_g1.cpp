#include "common/gallery.hpp"
#include "viewer_content.hpp"
#include "asset_input.hpp"
#include "animation/articulation_motion_mapper.hpp"
#include "animation/motion_matching_search.hpp"
#include "animation/skeleton_motion_player.hpp"
#include "engine/scene/types/camera.hpp"
#include <array>
#include "engine/graphics/renderer/render_backend/render_debug_draw.hpp"
#include "scene_reader.hpp"
#include "animation/trajectory_spring.hpp"
#include "asset/mjcf_loader.hpp"
#include "geometry/primitive_mesh.hpp"
#include <emscripten.h>

namespace KE::Web {
class MatchingRuntime : public ViewerContent {
  public:
    MatchingRuntime(Viewport view, const uint8_t* data, size_t size);
    Scene::RenderSceneFrame snapshot(RenderBackend& backend);
    void resetCamera(Camera& camera);
    void advance(double delta) override;
    void control(int action, int frame) override;
    void move(float forward, float right, bool run);

  private:
    struct Reference {
        Eigen::Vector3d position;
        Eigen::Quaterniond heading;
    };
    struct Clip {
        std::string name;
        double fps;
        std::vector<Reference> samples;
    };
    size_t positionCount;
    std::vector<double> horizons;
    double interval, untilSearch = 0, bias, spring;
    float walkSpeed, runSpeed, pathHeight, lookHeight, lineWidth;
    glm::vec4 pathColor;
    bool follow, showPath;
    glm::vec3 target;
    ColorMaterial common, ground{ColorStyle::Checkerboard};
    AssetScene assets;
    Bridge::ArticulationVisualBridge robot;
    std::unique_ptr<Animation::ArticulationMotionMapper> mapper;
    std::unique_ptr<Animation::MotionMatchingSearch> index;
    std::unique_ptr<Animation::SkeletonMotionPlayer> player;
    std::vector<Clip> clips;
    std::vector<double> mean, scale, weights;
    std::vector<int> joints;
    std::vector<Eigen::Vector3f> positions, velocities;
    Eigen::Quaterniond rotation;
    Eigen::Vector3d translation;
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    double facing = 0;
    glm::vec2 input{};
    glm::vec3 center{};
    std::vector<Scene::Prim*> arrows;
    Animation::MotionMatch match{};
    unsigned steps = 0, transitions = 0;
    bool paused = false, single = false, resetPending = false;
    double remainder = 0;

    void reset();
    void place(size_t motion, size_t frame, bool initial);
    size_t frameIndex() const;
    Reference reference() const;
    std::vector<Reference> predict(const Reference& ref) const;
    std::vector<double> query() const;
    void step();
};

namespace {
using namespace Animation;
using Eigen::Quaterniond;
using Eigen::Vector3d;

constexpr double Tick = 1.0 / 60;

} // namespace

MatchingRuntime::MatchingRuntime(Viewport view, const uint8_t* data,
                                 size_t size)
    : ViewerContent(view) {
    // KMM1 stores 36 free-root G1 coordinates and a filtered reference track.
    Reader reader(data, size);
    if (reader.u32() != 0x314d4d4b)
        throw std::invalid_argument("Invalid G1 motion database");
    const auto& cfg = gallery();
    walkSpeed = cfg["walk"].as<float>();
    runSpeed = cfg["run"].as<float>();
    follow = cfg["follow"].as<bool>();
    interval = cfg["interval"].as<double>();
    bias = cfg["bias"].as<double>();
    spring = cfg["spring"].as<double>();
    if (!std::isfinite(interval) || interval < 1e-6)
        throw std::invalid_argument("Invalid search interval");

    const auto count = reader.u32(), rows = reader.u32();
    horizons = cfg["horizons"].as<std::vector<double>>();
    positionCount = cfg["positions"].size();
    const size_t dimension =
        3 * (positionCount + cfg["velocities"].size()) + 4 * horizons.size();
    if (!dimension || count != cfg["clips"].as<unsigned>() ||
        rows != cfg["candidates"].as<unsigned>())
        throw std::invalid_argument(
            "Gallery config does not match motion library");
    mean.resize(dimension);
    scale.resize(dimension);
    weights.resize(dimension);
    if (!count || count > 1024 || rows > size / (dimension * 4))
        throw std::invalid_argument("Invalid G1 database size");
    for (auto* values : {&mean, &scale, &weights})
        for (auto& x : *values)
            x = reader.number();
    for (double x : scale)
        if (x <= 0)
            throw std::invalid_argument("Invalid feature normalization");

    auto model = Asset::MJCFLoader::load("/g1/g1_29dof.xml", 1, "DFS",
                                         Utils::CoordinateSystem::ZUpXForward);
    auto layout = ArticulationCoordinateLayout::fromData(model, true);
    if (layout.nq() != 36 || layout.nv() != 35)
        throw std::invalid_argument("Expected the free-root G1 model");
    const auto& tree = *layout.skeletonTreePtr();
    for (auto group : {"positions", "velocities"})
        for (const auto& name : cfg[group])
            joints.push_back(tree.index(name.as<std::string>()));
    positions.resize(joints.size());
    velocities.resize(joints.size());
    for (int id : joints)
        if (id < 0)
            throw std::invalid_argument("Missing G1 feature joint");
    mapper = std::make_unique<ArticulationMotionMapper>(layout);
    std::vector<SkeletonMotion> motions;
    std::vector<MotionMatchingClipInfo> metadata;
    for (unsigned i = 0; i < count; ++i) {
        const auto frames = reader.u32(), candidates = reader.u32();
        const float fps = reader.number();
        auto name = reader.string();
        if (fps <= 0 || candidates >= frames ||
            frames > reader.remaining() / (43 * 4))
            throw std::invalid_argument("Invalid G1 clip timing");
        metadata.push_back({frames, candidates, fps});
        std::vector<float> q(frames * 36);
        for (auto& x : q)
            x = reader.number();
        motions.push_back(mapper->toSkeletonMotion(
            ArticulationMotion(layout, frames, fps, name, std::move(q),
                               std::vector<float>(frames * 35))));
        Clip clip{name, fps, {}};
        clip.samples.resize(frames);
        for (auto& sample : clip.samples) {
            const auto p = reader.vec3();
            const auto r = reader.vec4();
            sample.position = Vector3d(p.x, p.y, p.z);
            sample.heading = unitQuaternion(Quaterniond(r.x, r.y, r.z, r.w));
        }
        clips.push_back(std::move(clip));
    }
    if (reader.remaining() != rows * dimension * 4)
        throw std::invalid_argument("Invalid G1 search matrix");
    std::vector<double> features(rows * dimension);
    for (auto& x : features)
        x = reader.number();
    index = std::make_unique<MotionMatchingSearch>(
        std::move(features), dimension, std::move(metadata));
    player = std::make_unique<SkeletonMotionPlayer>(std::move(motions));
    player->setTransitionHalfLife(cfg["transition"].as<float>());
    assets.resources.registerMaterial("/common", &common);
    assets.resources.registerMaterial("/ground", &ground);
    robot = assets.addRobot(
        Bridge::ArticulationVisualBridgeAsset::fromData(model), &common);
    robot.setPickable(false);
    auto* floor = assets.scene.definePrim("/ground", Scene::PrimType::Mesh);
    floor->setMeshData(std::make_shared<Scene::MeshData>(
        Geometry::createPlane(cfg["ground"].as<float>(), UpAxis::Z)));
    assets.bindColor(*floor, ground);
    pathHeight = cfg["pathHeight"].as<float>();
    lookHeight = cfg["lookHeight"].as<float>();
    pathColor = rgba(cfg["pathColor"]);
    lineWidth = cfg["width"].as<float>();
    showPath = cfg["showPath"].as<bool>();
    const float radius = cfg["radius"].as<float>();
    arrows.resize(1 + horizons.size());
    for (size_t i = 0; i < arrows.size(); ++i) {
        auto* arrow = assets.scene.definePrim(
            "/look_arrow_" + std::to_string(i), Scene::PrimType::Mesh);
        const float length = cfg[i ? "pathLength" : "lookLength"].as<float>();
        arrow->setMeshData(std::make_shared<Scene::MeshData>(
            Geometry::createArrow(radius, length * 0.82f, UpAxis::X, 2 * radius,
                                  length * 0.18f, 12)));
        assets.bindColor(*arrow, common);
        arrow->setDisplayColorAlpha(i ? pathColor : rgba(cfg["lookColor"]));
        arrow->setVisible(i ? showPath : cfg["showLook"].as<bool>());
        arrows[i] = arrow;
    }
    reset();
    view.scene.loadNativeBatches(view.renderer, view.backend,
                                 snapshot(view.backend));
    resetCamera(view.camera);
}

size_t MatchingRuntime::frameIndex() const {
    const auto& clip = clips[player->motionIndex()];
    return size_t(
        matchingFrame(player->time(), clip.fps, clip.samples.size(), true));
}

MatchingRuntime::Reference MatchingRuntime::reference() const {
    const auto& source = clips[player->motionIndex()].samples[frameIndex()];
    return {rotation * source.position + translation,
            (rotation * source.heading).normalized()};
}

void MatchingRuntime::place(size_t motion, size_t frame, bool initial) {
    const auto target =
        initial ? Reference{Vector3d::Zero(), Quaterniond::Identity()}
                : reference();
    const auto& clip = clips[motion];
    const auto& source = clip.samples[frame];
    rotation = (target.heading * source.heading.conjugate()).normalized();
    translation = target.position - rotation * source.position;
    if (initial)
        player->resetPlaced(motion, 0, rotation.cast<float>(),
                            translation.cast<float>());
    else
        player->transitionPlaced(motion, frame / clip.fps,
                                 rotation.cast<float>(),
                                 translation.cast<float>());
}

void MatchingRuntime::reset() {
    place(0, 0, true);
    steps = transitions = 0;
    velocity.setZero();
    facing = remainder = untilSearch = 0;
    match = {};
    const auto globals = player->state().computeGlobalPositions();
    for (size_t i = 0; i < joints.size(); ++i) {
        positions[i] = globals[joints[i]];
        velocities[i].setZero();
    }
}

std::vector<MatchingRuntime::Reference>
MatchingRuntime::predict(const Reference& ref) const {
    const auto& clip = clips[player->motionIndex()];
    const size_t frame = frameIndex();
    const auto& a = clip.samples[frame];
    const auto& b = clip.samples[std::min(frame + 1, clip.samples.size() - 1)];
    const Vector3d linear = rotation * ((b.position - a.position) * clip.fps);
    const Vector3d angular =
        rotation *
        (quatToRotationVector(b.heading * a.heading.conjugate()) * clip.fps);
    const Quaterniond goal(Eigen::AngleAxisd(facing, Vector3d::UnitZ()));
    std::vector<Reference> path(horizons.size());
    for (size_t i = 0; i < path.size(); ++i) {
        const double horizon = horizons[i];
        path[i].position = std::get<0>(trajectorySpringPosition(
            ref.position, linear, Vector3d::Zero(), velocity, spring, horizon));
        path[i].heading = trajectorySpringRotation(ref.heading, angular, goal,
                                                   spring, horizon)
                              .first;
    }
    return path;
}

// Match the walking feature order in Python. Query the smoothed pose before
// projecting joint limits, so display-only corrections never feed back.
std::vector<double> MatchingRuntime::query() const {
    const auto ref = reference();
    const auto inverse = ref.heading.conjugate();
    const auto path = predict(ref);
    std::vector<double> values(mean.size());
    for (size_t i = 0; i < joints.size(); ++i) {
        Eigen::Map<Vector3d> value(values.data() + 3 * i);
        if (i < positionCount)
            value = inverse * (positions[i].cast<double>() - ref.position);
        else
            value = inverse * velocities[i].cast<double>();
    }
    const auto offsetStart = 3 * joints.size();
    const auto directionStart = offsetStart + 2 * path.size();
    for (size_t i = 0; i < path.size(); ++i) {
        const Vector3d offset = inverse * (path[i].position - ref.position);
        const Vector3d direction =
            inverse * (path[i].heading * Vector3d::UnitX());
        values[offsetStart + 2 * i] = offset.x();
        values[offsetStart + 2 * i + 1] = offset.y();
        values[directionStart + 2 * i] = direction.x();
        values[directionStart + 2 * i + 1] = direction.y();
    }
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = (values[i] - mean[i]) / scale[i] * weights[i];
    return values;
}

void MatchingRuntime::step() {
    const auto previous = positions;
    double remaining = Tick;
    while (remaining > 1e-12) {
        if (untilSearch <= 1e-10 ||
            player->time() >= player->duration() - 1e-10) {
            match =
                index->search(query(), {size_t(player->motionIndex()),
                                        player->time(), bias, std::nullopt});
            if (match.motionIndex != size_t(player->motionIndex()) ||
                match.frameIndex != frameIndex()) {
                place(match.motionIndex, match.frameIndex, false);
                ++transitions;
            }
            untilSearch = interval;
        }
        const auto dt = std::min(
            {remaining, untilSearch, player->duration() - player->time()});
        if (!(dt > 0))
            throw std::runtime_error("No motion sample left after search");
        player->advance(dt);
        untilSearch -= dt;
        remaining -= dt;
        const auto globals = player->state().computeGlobalPositions();
        for (size_t i = 0; i < joints.size(); ++i) {
            positions[i] = globals[joints[i]];
            velocities[i] =
                (positions[i] - previous[i]) / float(Tick - remaining);
        }
    }
    ++steps;
}

void MatchingRuntime::resetCamera(Camera& camera) {
    const auto root = player->rootPosition();
    center = {root.x(), root.y(), root.z()};
    const auto& cfg = gallery();
    target = vec3(cfg["target"]);
    camera.init(vec3(cfg["eye"]), target, UpAxis::Z);
}

Scene::RenderSceneFrame MatchingRuntime::snapshot(RenderBackend& backend) {
    const auto pose = mapper->toArticulationCoordinates(player->state(), true);
    robot.fk().state() = mapper->toSkeletonState(pose.q);
    robot.applyPose();

    // Match draw_trajectory() in motion_matching_common.py.
    const auto ref = reference();
    const auto path = predict(ref);
    const auto root = player->rootPosition();
    arrows[0]->setLocalTranslation({root.x(), root.y(), lookHeight});
    arrows[0]->setLocalRotationAxisAngle({0, 0, 1}, float(facing));
    glm::vec3 start(ref.position.x(), ref.position.y(), pathHeight);
    std::vector<glm::vec3> starts, ends;
    for (size_t i = 0; i < path.size(); ++i) {
        const auto& p = path[i].position;
        const glm::vec3 end(p.x(), p.y(), pathHeight);
        const Vector3d forward = path[i].heading * Vector3d::UnitX();
        arrows[i + 1]->setLocalTranslation(end);
        arrows[i + 1]->setLocalRotationAxisAngle(
            {0, 0, 1}, float(std::atan2(forward.y(), forward.x())));
        starts.push_back(start);
        ends.push_back(end);
        start = end;
    }
    if (showPath)
        backend.debugDraw().logLines("/motion_matching/desired_trajectory",
                                     starts, ends, {pathColor}, lineWidth);
    return assets.collect();
}

void MatchingRuntime::move(float forward, float right, bool run) {
    input = glm::vec2(forward, right);
    if (glm::length(input) > 0)
        input = glm::normalize(input) * (run ? runSpeed : walkSpeed);
}

void MatchingRuntime::control(int action, int) {
    paused = action != 1;
    single = action == 2;
    resetPending = resetPending || action == 3;
}

void MatchingRuntime::advance(double delta) {
    if (resetPending)
        reset();
    auto& camera = view.camera;
    const auto eye = camera.getCameraPos();
    const auto focus = camera.getTargetPos();
    // LocomotionInput maps W to +X and D to -Y regardless of camera orbit.
    velocity = Vector3d(input.x, -input.y, 0);
    if (velocity.squaredNorm() > 0)
        facing = std::atan2(velocity.y(), velocity.x());
    const auto previous = steps;
    if (!paused)
        remainder += std::clamp(delta, 0., 0.1);
    if (single)
        step();
    while (remainder >= Tick) {
        step();
        remainder -= Tick;
    }
    const auto ref = reference().position;
    const glm::vec3 p(ref.x(), ref.y(), ref.z());
    if (previous != steps || resetPending) {
        view.scene.updateNativeBatches(view.backend, snapshot(view.backend));
        const auto root = player->rootPosition();
        const glm::vec3 next(root.x(), root.y(), root.z());
        const auto offset = next - center;
        if (follow) {
            target += offset;
            camera.setTargetPos(focus + offset);
            camera.setCameraPos(eye + offset);
        }
        center = next;
    }
    resetPending = single = false;
    EM_ASM(
        {
            viewer.matching = ({
                steps : $0,
                paused : !!$1,
                name : UTF8ToString($2),
                cost : $3,
                transitions : $4,
                motion : $5,
                frame : $6,
                candidates : $7,
                x : $8,
                y : $9,
                speed : $10,
                clips : $11,
                target : [ $12, $13, $14 ]
            });
        },
        steps, paused, clips[player->motionIndex()].name.c_str(), match.cost,
        transitions, player->motionIndex(), match.frameIndex,
        index->numFrames(), p.x, p.y, velocity.norm(), clips.size(), target.x,
        target.y, target.z);
}

extern "C" EMSCRIPTEN_KEEPALIVE int viewer_matching_start(const uint8_t* data,
                                                          size_t size) {
    return openContent<MatchingRuntime>(data, size);
}

extern "C" EMSCRIPTEN_KEEPALIVE void
viewer_matching_move(float forward, float right, int run) {
    if (auto* runtime = dynamic_cast<MatchingRuntime*>(activeContent()))
        runtime->move(forward, right, run);
}

} // namespace KE::Web
