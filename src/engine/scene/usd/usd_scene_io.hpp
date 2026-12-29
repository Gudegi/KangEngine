#pragma once

// Exchange snapshots or retain a composed USD stage for editor projects.
#ifdef KANGENGINE_USE_USD
#include "engine/scene/io/scene_document.hpp"
#include <filesystem>

namespace KE::Scene::USDSceneIO {

std::unique_ptr<SceneDocument> read(const std::filesystem::path& file);
std::unique_ptr<SceneDocument>
readLinked(const std::filesystem::path& file,
           const std::optional<std::string>& edits = std::nullopt);

// History owns only the edited field values, including absent overrides.
struct Opinions {
    std::optional<bool> visible;
    std::optional<glm::dvec3> translation;
    std::optional<glm::dmat4> transform;
    std::optional<float> focalLength;
    std::optional<glm::vec2> clippingRange;
    std::optional<glm::vec3> color;
    std::optional<float> intensity;
};

struct Change {
    std::string path;
    Opinions before, after;
};

bool canEdit(const LinkedStage& link, const std::string& path, bool transform);
bool canEditSettings(const LinkedStage& link, const std::string& path);
float intensityScale(const LinkedStage& link, const std::string& path);
Opinions opinions(const LinkedStage& link, const std::string& path);
Opinions editTransform(const LinkedStage& link, const std::string& path,
                       const glm::mat4& local, Opinions values);
void apply(LinkedStage& link, const std::vector<Change>& changes);
std::string capture(const LinkedStage& link);
std::string source(const LinkedStage& link);
std::string exportLayer(const LinkedStage& link,
                        const std::filesystem::path& file);
void protectSource(const LinkedStage& link, const std::filesystem::path& file);

void write(const std::filesystem::path& file,
           const SceneResourceManager& resources, UpAxis upAxis,
           double metersPerUnit, const SceneEditorState& editor,
           const std::optional<SceneViewport>& viewport = std::nullopt);

} // namespace KE::Scene::USDSceneIO
#endif
