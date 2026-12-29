#ifndef _DEBUG_DRAW_HPP_
#define _DEBUG_DRAW_HPP_

#include "engine/graphics/renderer/rasterizer.hpp"
#include "engine/scene/scene_backend.hpp"
#include <cstddef>
#include <glm/gtc/quaternion.hpp>
#include <memory>
#include <string>
#include <vector>

namespace KE {
class App;
class Material;
namespace Scene {

class RenderComponent;

class DebugDraw {
  public:
    static bool makeArrowTransform(const glm::vec3& start, const glm::vec3& end,
                                   glm::mat4& transform);
    static bool makeLineTransform(const glm::vec3& start, const glm::vec3& end,
                                  glm::mat4& transform);

    // Scene-backed debug lines. Useful when the caller wants explicit prims.
    static std::vector<Prim*>
    logLines(SceneBackend* scene, const std::string& basePath,
             const std::vector<glm::vec3>& starts,
             const std::vector<glm::vec3>& ends,
             const std::vector<glm::vec4>& colors = {}, float radius = 0.005f,
             int segments = 8);

    static std::vector<Prim*>
    logArrows(SceneBackend* scene, const std::string& basePath,
              const std::vector<glm::vec3>& starts,
              const std::vector<glm::vec3>& ends,
              const std::vector<glm::vec4>& colors = {}, float radius = 0.02f,
              int segments = 12);

    static std::vector<Prim*>
    logCoordinateAxes(SceneBackend* scene, const std::string& basePath,
                      glm::vec3 origin = glm::vec3(0.0f),
                      glm::quat orientation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
                      float length = 1.0f, float radius = 0.005f,
                      int segments = 8);

    // Instanced debug geometry uses external world transforms and casts no shadows.
    // worldScale converts complete line instances, including their rounded caps.
    static RenderableHandle logLines(App* app, Material* material,
                                     const std::string& path,
                                     const std::vector<glm::vec3>& starts,
                                     const std::vector<glm::vec3>& ends,
                                     const std::vector<glm::vec4>& colors = {},
                                     float radius = 0.005f, int segments = 8,
                                     float worldScale = 1.0f);
    static std::shared_ptr<RenderComponent>
    logLineComponent(App* app, Material* material, const std::string& path,
                     const std::vector<glm::vec3>& starts,
                     const std::vector<glm::vec3>& ends,
                     const std::vector<glm::vec4>& colors = {},
                     float radius = 0.005f, int segments = 8,
                     float worldScale = 1.0f);

    static RenderableHandle logLines(App* app, Material* material,
                                     const std::string& path,
                                     const float* starts, const float* ends,
                                     const float* colors, size_t count,
                                     size_t colorCount, float radius = 0.005f,
                                     int segments = 8);

    static void updateLines(App* app, RenderableHandle handle,
                            const std::vector<glm::vec3>& starts,
                            const std::vector<glm::vec3>& ends,
                            const std::vector<glm::vec4>& colors = {},
                            float worldScale = 1.0f);
    static void updateLines(App* app, RenderComponent& component,
                            const std::vector<glm::vec3>& starts,
                            const std::vector<glm::vec3>& ends,
                            const std::vector<glm::vec4>& colors = {});

    static void updateLines(App* app, RenderableHandle handle,
                            const float* starts, const float* ends,
                            const float* colors, size_t count,
                            size_t colorCount);

    static RenderableHandle logArrows(App* app, Material* material,
                                      const std::string& path,
                                      const std::vector<glm::vec3>& starts,
                                      const std::vector<glm::vec3>& ends,
                                      const std::vector<glm::vec4>& colors = {},
                                      float radius = 0.02f, int segments = 12);
    static std::shared_ptr<RenderComponent>
    logArrowComponent(App* app, Material* material,
                      const std::string& path,
                      const std::vector<glm::vec3>& starts,
                      const std::vector<glm::vec3>& ends,
                      const std::vector<glm::vec4>& colors = {},
                      float radius = 0.02f, int segments = 12);

    static RenderableHandle logArrows(App* app, Material* material,
                                      const std::string& path,
                                      const float* starts, const float* ends,
                                      const float* colors, size_t count,
                                      size_t colorCount, float radius = 0.02f,
                                      int segments = 12);

    static void updateArrows(App* app, RenderableHandle handle,
                             const std::vector<glm::vec3>& starts,
                             const std::vector<glm::vec3>& ends,
                             const std::vector<glm::vec4>& colors = {});
    static void updateArrows(App* app, RenderComponent& component,
                             const std::vector<glm::vec3>& starts,
                             const std::vector<glm::vec3>& ends,
                             const std::vector<glm::vec4>& colors = {});

    static void updateArrows(App* app, RenderableHandle handle,
                             const float* starts, const float* ends,
                             const float* colors, size_t count,
                             size_t colorCount);

    static RenderableHandle logCoordinateAxes(
        App* app, Material* material, const std::string& path,
        glm::vec3 origin = glm::vec3(0.0f),
        glm::quat orientation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
        float length = 1.0f, float radius = 0.005f, int segments = 8);
};

namespace DebugGeometry {

void appendLine(std::vector<glm::vec3>& starts, std::vector<glm::vec3>& ends,
                const glm::vec3& start, const glm::vec3& end);
// Light
void appendDirectionArrowWire(std::vector<glm::vec3>& starts,
                              std::vector<glm::vec3>& ends,
                              const glm::vec3& origin,
                              const glm::vec3& direction, float length);
void appendSphereWire(std::vector<glm::vec3>& starts,
                      std::vector<glm::vec3>& ends, const glm::vec3& center,
                      float radius, int segments = 64);
void appendConeWire(std::vector<glm::vec3>& starts,
                    std::vector<glm::vec3>& ends, const glm::vec3& apex,
                    const glm::vec3& direction, float range,
                    float outerConeAngle, int segments = 64);
void appendRectLightWire(std::vector<glm::vec3>& starts,
                         std::vector<glm::vec3>& ends,
                         const glm::mat4& world, float width, float height);
// A fixed-size environment glyph, not a finite influence volume.
void appendDomeLightWire(std::vector<glm::vec3>& starts,
                         std::vector<glm::vec3>& ends,
                         const glm::vec3& origin);
// Camera
void appendCameraGlyphWire(std::vector<glm::vec3>& starts,
                           std::vector<glm::vec3>& ends,
                           const glm::vec3& position, const glm::vec3& forward,
                           const glm::vec3& up, float size);
void appendPerspectiveFrustumWire(std::vector<glm::vec3>& starts,
                                  std::vector<glm::vec3>& ends,
                                  const glm::vec3& position,
                                  const glm::vec3& forward, const glm::vec3& up,
                                  float verticalFovRadians, float aspect,
                                  float nearPlane, float farPlane);
void appendOrthographicFrustumWire(
    std::vector<glm::vec3>& starts, std::vector<glm::vec3>& ends,
    const glm::vec3& position, const glm::vec3& forward, const glm::vec3& up,
    float verticalSize, float aspect, float nearPlane, float farPlane);

} // namespace DebugGeometry

} // namespace Scene
} // namespace KE

#endif
