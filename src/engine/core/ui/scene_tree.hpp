#pragma once

#include <imgui.h>
#include <string>

namespace KE {

// The panel owns interaction state. Native prims and streamed snapshots retain
// their own traversal, permissions and mutation paths.
class SceneTree {
  public:
    struct Row {
        const std::string& path;
        const char* type;
        bool branch;
        bool selected;
        bool visible;
        bool effective;
        bool editable;
        bool external;
        bool unusedResource;
        unsigned batchInstanceCount = 0;
    };

    struct Action {
        bool toggleVisibility;
        bool select;
        bool open;
    };

    static bool isResource(const std::string& path) {
        return path == "/.Resources" || path.rfind("/.Resources/", 0) == 0;
    }

    void clearFilter() { _filter[0] = 0; }
    bool filtering() const { return _filter[0] != 0; }
    bool matches(const std::string& path) const {
        return !filtering() || path.find(_filter) != std::string::npos;
    }

    bool begin(const char* notice = nullptr) {
        ImGui::SetNextItemWidth(-1);
        ImGui::InputTextWithHint("##filter", "Filter paths", _filter,
                                 sizeof(_filter));
        if (notice)
            ImGui::TextWrapped("%s", notice);
        if (!ImGui::BeginTable("ScenePrimTree", 2,
                               ImGuiTableFlags_Resizable |
                                   ImGuiTableFlags_RowBg |
                                   ImGuiTableFlags_BordersInnerV))
            return false;
        ImGui::TableSetupColumn("Scene", ImGuiTableColumnFlags_WidthStretch,
                                0.65f);
        ImGui::TableSetupColumn("Type", ImGuiTableColumnFlags_WidthStretch,
                                0.35f);
        ImGui::TableHeadersRow();
        return true;
    }

    void requestDelete(const std::string& path) {
        _pendingDelete = path;
        _openDelete = true;
    }

    // Confirm outside traversal so deleting a subtree cannot invalidate rows.
    std::string confirmDelete() {
        if (_openDelete) {
            ImGui::OpenPopup("Delete Prim");
            _openDelete = false;
        }
        std::string result;
        if (ImGui::BeginPopupModal("Delete Prim", nullptr,
                                   ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextUnformatted(_pendingDelete.c_str());
            ImGui::TextUnformatted("This also deletes all children.");
            if (ImGui::Button("Cancel")) {
                _pendingDelete.clear();
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            if (ImGui::Button("Delete")) {
                result.swap(_pendingDelete);
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }
        return result;
    }

  private:
    char _filter[128] = {};
    std::string _pendingDelete;
    bool _openDelete = false;
};

} // namespace KE
