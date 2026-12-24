#pragma once

// Exchange editable scenes without retaining a USD stage in the App.
#ifdef KANGENGINE_USE_USD
#include "engine/scene/io/scene_document.hpp"
#include <filesystem>

namespace KE::Scene::USDSceneIO {

std::unique_ptr<SceneDocument> read(const std::filesystem::path& file);
void write(const std::filesystem::path& file,
           const SceneResourceManager& resources, UpAxis upAxis,
           double metersPerUnit, const SceneEditorState& editor,
           const std::optional<SceneViewport>& viewport = std::nullopt);

} // namespace KE::Scene::USDSceneIO
#endif
