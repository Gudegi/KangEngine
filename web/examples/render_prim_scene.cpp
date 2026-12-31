#include "common/scene.hpp"
#include "engine/graphics/renderer/render_backend/render_debug_draw.hpp"
#include <glm/gtc/matrix_transform.hpp>

namespace KE::Web {

class PrimScene : public ArchiveScene {
  public:
    PrimScene(Viewport view, const uint8_t* data, size_t size)
        : ArchiveScene(view, data, size) {
        const auto& cfg = gallery();
        parent = document->scene.getPrimAtPath("/box");
        child = document->scene.getPrimAtPath("/box/box2");
        if (!parent || !child)
            throw std::runtime_error("Hierarchy requires /box/box2");
        parentRest = parent->computeLocalMatrix();
        childAxesLength = cfg["childLength"].as<float>();
        view.renderer.debugDraw().logAxes(
            "/debug/box_axes",
            glm::translate(glm::mat4(1), vec3(cfg["axesOrigin"])),
            cfg["axesLength"].as<float>(), cfg["axesWidth"].as<float>());
        transformParent(cfg["x"].as<float>(), 0, 1);
    }

    void transformParent(float x, float tilt, float scale) {
        // Apply the controls relative to the transform authored by Python.
        auto transform =
            glm::rotate(glm::mat4(1), glm::radians(tilt), glm::vec3(0, 0, 1)) *
            parentRest;
        transform[3] = parentRest[3];
        transform[3].x = x;
        parent->setLocalMatrix(glm::scale(transform, glm::vec3(scale)));
        const auto local = child->getLocalTranslation();
        const auto world = child->getWorldTranslation();
        const auto axes = glm::mat3_cast(child->getWorldRotation());
        view.renderer.debugDraw().logLines(
            "/debug/box2_axes", {world, world, world},
            {world + axes[0] * childAxesLength,
             world + axes[1] * childAxesLength,
             world + axes[2] * childAxesLength},
            {{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}}, 1.2f);
        view.scene.updateNativeBatches(view.backend, frame());
        EM_ASM(
            {
                viewer.child =
                    ({local : [ $0, $1, $2 ], world : [ $3, $4, $5 ]});
            },
            local.x, local.y, local.z, world.x, world.y, world.z);
    }

  private:
    Scene::Prim* parent;
    Scene::Prim* child;
    glm::mat4 parentRest;
    float childAxesLength;
};

extern "C" EMSCRIPTEN_KEEPALIVE int viewer_hierarchy_start(const uint8_t* data,
                                                           size_t size) {
    return openContent<PrimScene>(data, size);
}

extern "C" EMSCRIPTEN_KEEPALIVE void viewer_hierarchy(float x, float tilt,
                                                      float scale) {
    if (auto* scene = dynamic_cast<PrimScene*>(activeContent()))
        scene->transformParent(x, tilt, scale);
}

} // namespace KE::Web
