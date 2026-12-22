#include "kangEngine.hpp"
#include "bridge/skeletal_visual_bridge.hpp"
#include "engine/core/tasks/background_tasks.hpp"

#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <imgui.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

using namespace KE;
using namespace KE::Bridge;

namespace {

std::string defaultBvhPath() {
    return KE::getAssetPath(
        "external/SMPL_AMASS_T_HDM_bk_01-01_01_120_poses.bvh");
}

glm::vec4 presetColor(ColorType type, float alpha = 1.0f) {
    const Color& color = ColorLibrary::get(type);
    return glm::vec4(color.r, color.g, color.b, alpha);
}

} // namespace

class BvhCharacterCppApp : public App {
  public:
    std::string bvhPath = defaultBvhPath();
    float importScale = 1.0f;
    std::optional<BackgroundTasks> tasks;
    std::unique_ptr<BackgroundTask<Animation::SkeletonMotion>> loader;
    std::chrono::steady_clock::time_point loadStart;
    std::string loadError;

    VertexColorMaterial skeletonMaterial;
    VertexColorMaterial groundMaterial{VertexColorStyle::Checkerboard};
    Animation::SkeletonMotion motion;
    SkeletalVisualBridge skeletonVisualBridge;
    MotionSequencerPanel motionPanel;

    bool animate = true;
    bool showSkeleton = true;
    bool showJoints = true;
    bool spaceWasDown = false;
    bool lWasDown = false;
    bool jWasDown = false;
    float time = 0.0f;

    ~BvhCharacterCppApp() override {
        // Join before App::close() releases the scene and render resources.
        loader.reset();
        tasks.reset();
        close();
    }

    void setup() override {
        getCamera().setCameraPos(glm::vec3(0.0f, 1.2f, 3.0f));
        getCamera().setTargetPos(glm::vec3(0.0f, 0.9f, 0.0f));
        getRenderer().setLight(
            DirectionalLight{glm::normalize(glm::vec3(-0.25f, -0.8f, -0.5f)),
                             glm::vec3(1.0f), 0.9f, glm::vec3(0.18f)});

        getRenderer().settings().background.checkerColor1 =
            presetColor(ColorType::WHITE);
        getRenderer().settings().background.checkerColor2 =
            presetColor(ColorType::PASTEL_GREEN);

        MeshPrimDesc ground;
        ground.material = &groundMaterial;
        ground.path = "/ground";
        ground.meshData = Scene::Prim::createPlaneData(20.0f, _upAxis);
        ground.doubleSided = true;
        addMeshPrim(std::move(ground));

        if (tasks)
            beginLoad();
        else
            attachMotion(loadBVHMotion(bvhPath, importScale, "/bvh_character"));
    }

    void beginLoad() {
        if (loader)
            return;
        loadError.clear();
        loadStart = std::chrono::steady_clock::now();
        try {
            loader = Asset::BVHLoader::loadMotionAsync(
                *tasks, bvhPath, importScale, false, {TaskPriority::Interactive, {}});
        } catch (const std::exception& error) {
            loadError = error.what();
        }
    }

    void pollLoad() {
        if (!loader || !loader->done())
            return;
        auto completed = std::move(loader);
        try {
            auto loaded = completed->result();
            if (!loaded)
                return;

            // Only roll back paths created by this request.
            if (getScene()->getPrimAtPath("/bvh_character") ||
                getScene()->getPrimAtPath("/bvh_skeleton"))
                throw std::runtime_error("BVH scene paths are already in use");
            try {
                Scene::defineSkeletonTree(getScene(),
                                          "/bvh_character/skeleton_tree",
                                          loaded->skeletonTree());
                attachMotion(std::move(*loaded));
            } catch (...) {
                removePrim("/bvh_skeleton");
                removePrim("/bvh_character");
                throw;
            }
        } catch (const std::exception& error) {
            loadError = error.what();
        }
    }

    void attachMotion(Animation::SkeletonMotion loaded) {
        const std::string motionName =
            loaded.motionName().empty()
                ? std::filesystem::path(bvhPath).filename().string()
                : std::filesystem::path(loaded.motionName())
                      .filename()
                      .string();

        SkeletalVisualConfig visualConfig;
        visualConfig.boneRadius = 0.008f;
        visualConfig.jointRadius = 0.025f;
        visualConfig.visible = showSkeleton;
        visualConfig.showJoints = showJoints;
        auto bridge = SkeletalVisualBridge::define(this, &skeletonMaterial,
                                                   "/bvh_skeleton", loaded,
                                                   0.0f, true, visualConfig);
        if (getGraphicsDevice())
            checkError();

        motionPanel.setMotion(motionName, loaded.numFrames(), loaded.fps());
        motionPanel.setPlaying(animate);
        motionPanel.setFrameChangedCallback(
            [this](int frame) { applyFrame(frame); });
        motionPanel.setPlayingChangedCallback(
            [this](bool playing) { animate = playing; });
        skeletonVisualBridge = std::move(bridge);
        motion = std::move(loaded);

        std::cout << "BVH C++ character loaded: " << bvhPath << "\n";
        std::cout << "joints=" << motion.numJoints()
                  << " frames=" << motion.numFrames() << " fps=" << motion.fps()
                  << "\n";
    }

    void updateSkeleton(const Animation::SkeletonState& state) {
        skeletonVisualBridge.setVisible(showSkeleton);
        skeletonVisualBridge.setShowJoints(showJoints);
        skeletonVisualBridge.applyState(state);
    }

    void applyFrame(int frame) {
        frame = std::clamp(frame, 0, motion.numFrames() - 1);
        time = static_cast<float>(frame) / motion.fps();
        updateSkeleton(motion.sample(time, motionPanel.loop()));
        motionPanel.setCurrentTime(time);
        time = motionPanel.currentTime();
    }

    void applyVisibility() {
        updateSkeleton(motion.sample(time, motionPanel.loop()));
    }

    void preRender() override {
        // Poll independently of UI visibility and present frame zero first.
        if (motion.numFrames() == 0) {
            pollLoad();
            return;
        }

        const bool spaceDown = isKeyPressed(GLFW_KEY_SPACE);
        if (spaceDown && !spaceWasDown) {
            animate = !animate;
            motionPanel.setPlaying(animate);
        }
        spaceWasDown = spaceDown;

        const bool lDown = isKeyPressed(GLFW_KEY_L);
        if (lDown && !lWasDown) {
            showSkeleton = !showSkeleton;
            applyVisibility();
        }
        lWasDown = lDown;

        const bool jDown = isKeyPressed(GLFW_KEY_J);
        if (jDown && !jWasDown) {
            showJoints = !showJoints;
            applyVisibility();
        }
        jWasDown = jDown;

        if (animate) {
            time += getDeltaTime() * motionPanel.timeScale();
            motionPanel.setCurrentTime(time);
            time = motionPanel.currentTime();
            updateSkeleton(motion.sample(time, motionPanel.loop()));
        }
        if (getGraphicsDevice())
            checkError();
    }

    void drawLoadStatus() {
        if (loader) {
            const std::chrono::duration<double> elapsed =
                std::chrono::steady_clock::now() - loadStart;
            const bool cancelling = loader->cancellationRequested();
            const auto progress = loader->progress();
            ImGui::Text("%s (%.1f s)",
                        cancelling ? "Cancelling" : progress.stage.c_str(),
                        elapsed.count());
            const float fraction =
                progress.total ? static_cast<float>(progress.completed) /
                                     static_cast<float>(progress.total)
                               : -static_cast<float>(ImGui::GetTime());
            ImGui::ProgressBar(fraction, ImVec2(-1, 0));
            if (!cancelling && ImGui::Button("Cancel"))
                loader->cancel();
            return;
        }

        if (loadError.empty())
            ImGui::TextUnformatted("Loading cancelled");
        else
            ImGui::TextWrapped("BVH load failed: %s", loadError.c_str());
        if (ImGui::Button("Retry"))
            beginLoad();
    }

    void render() override {
        if (_hideUI)
            return;

        // Leave room for the longest loading status even for short filenames.
        if (tasks && motion.numFrames() == 0)
            ImGui::SetNextWindowSizeConstraints(
                ImVec2(14.0f * ImGui::GetFontSize(), 0), ImVec2(FLT_MAX, FLT_MAX));
        else if (tasks)
            ImGui::SetNextWindowSize(ImVec2(0, 0), ImGuiCond_Once);
        ImGui::Begin("BVH Character C++");
        ImGui::Text("%s", std::filesystem::path(bvhPath).filename().c_str());
        if (motion.numFrames() == 0) {
            if (tasks)
                drawLoadStatus();
            ImGui::End();
            return;
        }
        ImGui::Text("joints=%d frames=%d fps=%.2f", motion.numJoints(),
                    motion.numFrames(), motion.fps());
        ImGui::Text("Space: pause/resume    L: skeleton    J: joints");
        if (ImGui::Checkbox("animate", &animate))
            motionPanel.setPlaying(animate);
        if (ImGui::Checkbox("show skeleton", &showSkeleton))
            applyVisibility();
        if (ImGui::Checkbox("show joints", &showJoints))
            applyVisibility();

        const float duration = std::max(motion.duration(), 1e-6f);
        const float playbackDuration = std::max(
            static_cast<float>(motion.numFrames()) / motion.fps(), 1e-6f);
        const float displayTime =
            std::min(std::fmod(time, playbackDuration), duration);
        ImGui::Text("time %.3f / %.3f", displayTime, duration);
        ImGui::End();

        motionPanel.buildPanel();
    }
};

int main(int argc, char** argv) try {
    BvhCharacterCppApp app;
    // Usage: view_bvh_character [--async] [file.bvh] [scale]
    int arg = 1;
    if (arg < argc && std::string_view(argv[arg]) == "--async") {
        app.tasks.emplace();
        ++arg;
    }
    if (arg < argc)
        app.bvhPath = argv[arg++];
    if (arg < argc)
        app.importScale = std::stof(argv[arg]);
    app.initialize(1920, 1080, false, UpAxis::Y);
    app.start(false);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "BVH viewer failed: " << error.what() << '\n';
    return 1;
}
