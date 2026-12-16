#pragma once

// Editable .kscene YAML. A loader or scene directory resolves external meshes.
#include "scene_document.hpp"

#include <filesystem>
#include <functional>
#include <string_view>

namespace KE::Scene::SceneArchive {

using MeshLoader = std::function<MeshData(const std::string& source)>;

std::unique_ptr<SceneDocument> read(std::string_view text,
                                    const MeshLoader& loadMesh = {});
std::unique_ptr<SceneDocument> read(std::string_view text,
                                    const std::filesystem::path& directory);
// Pass the destination scene directory to keep file-backed OBJ references.
std::string write(const SceneResourceManager& resources, UpAxis upAxis,
                  double metersPerUnit,
                  const std::filesystem::path& directory = {},
                  const SceneEditorState& editor = {});

} // namespace KE::Scene::SceneArchive
