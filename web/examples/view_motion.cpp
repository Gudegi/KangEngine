#include "common/gallery.hpp"
#include "viewer_content.hpp"
#include "asset_input.hpp"
#include "scene_reader.hpp"
#include "engine/graphics/renderer/render_backend/render_debug_draw.hpp"
#include "geometry/primitive_mesh.hpp"
#include <emscripten.h>
#include <algorithm>
#include <cmath>

namespace KE::Web {
class WalkRuntime : public ViewerContent {
  public:
    WalkRuntime(Viewport view, const uint8_t* data, size_t size);
    Scene::RenderSceneFrame snapshot();
    void advance(double delta) override;
    void control(int action, int frame) override;
    void options(float speed, bool inPlace, bool skeleton);

  private:
    ColorMaterial common, ground{ColorStyle::Checkerboard};
    AssetScene assets;
    Bridge::ArticulationVisualBridge robot;
    Animation::SkeletonMotion motion;
    double frame = 0;
    float speed = 1;
    bool playing = false, inPlace = false, skeleton = false, dirty = true;
};

WalkRuntime::WalkRuntime(Viewport view, const uint8_t* data, size_t size)
    : ViewerContent(view) {
    const auto& cfg = gallery();
    speed = cfg["speed"].as<float>();
    Reader reader(data, size);
    if (reader.u32() != 0x3241574b) // KWA2
        throw std::invalid_argument("Invalid KW walk data");
    assets.resources.registerMaterial("/common", &common);
    assets.resources.registerMaterial("/ground", &ground);
    auto* floor = assets.scene.definePrim("/ground", Scene::PrimType::Mesh);
    floor->setMeshData(std::make_shared<Scene::MeshData>(
        Geometry::createPlane(cfg["ground"].as<float>(), UpAxis::Z)));
    assets.bindColor(*floor, ground);
    robot = Bridge::ArticulationVisualBridge::fromMJCF("/kw.xml", &assets.scene,
                                                       "/kw");
    for (auto* prim : robot.bodyPrims())
        assets.bindColor(*prim, common);

    // Root XYZ and local WXYZ rotations in the MJCF depth-first order.
    const auto frames = reader.u32(), joints = reader.u32();
    const float fps = reader.number();
    if (!frames || joints != unsigned(robot.numBodies()) || fps <= 0 ||
        frames != cfg["frames"].as<unsigned>() ||
        fps != cfg["fps"].as<float>() ||
        reader.remaining() !=
            uint64_t(frames) * (3 + 4 * joints) * sizeof(float))
        throw std::invalid_argument("KW walk does not match the skeleton");
    std::vector<float> roots(frames * 3), rotations(frames * joints * 4);
    for (float& v : roots)
        v = reader.number();
    for (float& v : rotations)
        v = reader.number();
    motion = Animation::SkeletonMotion(robot.fk().skeletonPtr(), fps, "Walk",
                                       std::move(roots), std::move(rotations));
    motion.validateFrameData();
    view.scene.loadNativeBatches(view.renderer, view.backend, snapshot());
    view.camera.init(vec3(cfg["eye"]), vec3(cfg["target"]), UpAxis::Z);
}

void WalkRuntime::control(int action, int frame) {
    playing = action == 1;
    if (action == 2)
        this->frame = std::clamp(frame, 0, motion.numFrames() - 1);
    dirty = true;
}

void WalkRuntime::options(float rate, bool stationary, bool bones) {
    if (std::isfinite(rate))
        speed = std::clamp(rate, 0.f, 4.f);
    inPlace = stationary;
    skeleton = bones;
    dirty = true;
}

Scene::RenderSceneFrame WalkRuntime::snapshot() {
    auto& state = robot.fk().state();
    motion.sampleInto(std::floor(frame) / motion.fps(), state, false);
    if (inPlace)
        state.setRootTranslation({0, 0, state.rootTranslation().z()});
    robot.applyPose();
    return assets.collect();
}

void WalkRuntime::advance(double) {
    if (!dirty && !playing)
        return;
    // view_motion.py advances by playback_speed source frames per render.
    if (playing)
        frame = std::fmod(frame + speed, motion.numFrames());
    view.scene.updateNativeBatches(view.backend, snapshot());
    const auto& state = robot.fk().state();
    auto& debug = view.renderer.debugDraw();
    if (skeleton) {
        std::vector<glm::vec3> joints, starts, ends;
        for (auto& p : state.computeGlobalPositions())
            joints.emplace_back(p.x(), p.y(), p.z());
        for (int i = 0; i < motion.numJoints(); ++i) {
            const int parent = state.skeletonTree().parentIndex(i);
            if (parent >= 0) {
                starts.push_back(joints[parent]);
                ends.push_back(joints[i]);
            }
        }
        debug.logLines("/bones", starts, ends, {{1, 0.65f, 0.1f, 1}}, 3, false,
                       true);
        debug.logPoints("/joints", joints, {{1, 1, 1, 1}}, 7, false, true);
    } else if (dirty) {
        debug.clearLines("/bones");
        debug.clearPoints("/joints");
    }
    dirty = false;
    const auto& root = state.rootTranslation();
    EM_ASM(
        {
            viewer.walk = ({
                frame : $0,
                count : $1,
                fps : $2,
                playing : !!$3,
                speed : $4,
                inPlace : !!$5,
                skeleton : !!$6,
                root : [ $7, $8, $9 ]
            });
        },
        int(frame), motion.numFrames(), motion.fps(), playing, speed, inPlace,
        skeleton, root.x(), root.y(), root.z());
}
extern "C" EMSCRIPTEN_KEEPALIVE int viewer_walk_start(const uint8_t* data,
                                                      size_t size) {
    return openContent<WalkRuntime>(data, size);
}

extern "C" EMSCRIPTEN_KEEPALIVE void
viewer_walk_options(float speed, int inPlace, int skeleton) {
    if (auto* runtime = dynamic_cast<WalkRuntime*>(activeContent()))
        runtime->options(speed, inPlace, skeleton);
}

} // namespace KE::Web
