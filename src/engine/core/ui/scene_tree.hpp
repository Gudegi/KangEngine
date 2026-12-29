#pragma once

#include <imgui.h>
#include <functional>
#include <string>
#include <string_view>
#include <utility>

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
        bool movable = false;
        const char* caption = nullptr;
        bool acceptsChildren = movable;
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

    bool begin(const char* notice = nullptr, bool allowMove = false, bool brand = false) {
        const auto* payload = ImGui::GetDragDropPayload();
        if (allowMove && payload && payload->IsDataType("KE_SCENE_PRIM")) {
            // Reuse the filter row so the objects under the pointer stay put.
            ImGui::Button("Drop here for Root (/)", ImVec2(-1, 0));
            dropTarget("/");
        } else {
            ImGui::SetNextItemWidth(-1);
            ImGui::InputTextWithHint("##filter", brand ? "Search by path" : "Filter paths", _filter,
                                     sizeof(_filter));
        }
        if (notice)
            ImGui::TextWrapped("%s", notice);
        if (brand) {
            if (!ImGui::BeginTable("SceneOutline", 2, ImGuiTableFlags_NoSavedSettings |
                                    ImGuiTableFlags_NoPadOuterX | ImGuiTableFlags_SizingStretchProp))
                return false;
            ImGui::TableSetupColumn("Object", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("Visible", ImGuiTableColumnFlags_WidthFixed,
                                    ImGui::GetFrameHeight());
            return true;
        }
        if (!ImGui::BeginTable("ScenePrimTree", 2,
                               ImGuiTableFlags_Resizable |
                                   ImGuiTableFlags_RowBg |
                                   ImGuiTableFlags_BordersInnerV))
            return false;
        ImGui::TableSetupColumn("Scene", ImGuiTableColumnFlags_WidthStretch, 0.65f);
        ImGui::TableSetupColumn("Type", ImGuiTableColumnFlags_WidthStretch, 0.35f);
        ImGui::TableHeadersRow();
        return true;
    }

    void dragDrop(const Row& row) {
        if (row.movable && ImGui::BeginDragDropSource(ImGuiDragDropFlags_PayloadAutoExpire)) {
            ImGui::SetDragDropPayload("KE_SCENE_PRIM", row.path.c_str(), row.path.size() + 1);
            ImGui::Text("Move %s", row.path.c_str());
            ImGui::EndDragDropSource();
        }
        if (row.acceptsChildren)
            dropTarget(row.path);
    }

    std::pair<std::string, std::string> takeMove() {
        return std::exchange(_move, {});
    }

    // Expand once per selection, preserving searches and manual collapses.
    void revealSelection(std::string_view path) {
        if (filtering() || path == _lastSelection)
            return;
        _lastSelection = path;
        const auto slash = path.rfind('/');
        _reveal = slash == path.npos ? std::string_view{} : path.substr(0, slash);
    }

    void revealParent(const std::string& path) {
        clearFilter();
        _reveal = path == "/" ? "" : path;
    }

    void expandForMove(const std::string& path) {
        if (_reveal == path || (!_reveal.empty() && _reveal.rfind(path + "/", 0) == 0)) {
            ImGui::SetNextItemOpen(true);
            if (_reveal == path)
                _reveal.clear();
        }
    }

    void requestDelete(const std::string& path) {
        _pendingDelete = path;
        _openDelete = true;
    }

    // Confirm outside traversal so deleting a subtree cannot invalidate rows.
    std::string confirmDelete(const std::function<size_t(const std::string&)>& countChildren = {},
                              bool undoable = false) {
        if (_openDelete) {
            if (countChildren)
                _descendants = countChildren(_pendingDelete);
            ImGui::OpenPopup("Delete Prim");
            _openDelete = false;
        }
        std::string result;
        if (ImGui::BeginPopupModal("Delete Prim", nullptr,
                                   ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextUnformatted(_pendingDelete.c_str());
            if (countChildren)
                ImGui::Text("Descendants to delete: %zu", _descendants);
            else
                ImGui::TextUnformatted("This also deletes all children.");
            if (!undoable)
                ImGui::TextUnformatted("You cannot undo this action.");
            if (ImGui::Button("Cancel") || ImGui::IsKeyReleased(ImGuiKey_Escape)) {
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
    void dropTarget(const std::string& parent) {
        if (!ImGui::BeginDragDropTarget())
            return;
        if (const auto* payload = ImGui::AcceptDragDropPayload(
                "KE_SCENE_PRIM", ImGuiDragDropFlags_AcceptBeforeDelivery |
                                     ImGuiDragDropFlags_AcceptNoPreviewTooltip)) {
            const std::string path = static_cast<const char*>(payload->Data);
            const auto slash = path.rfind('/');
            if (parent == (slash ? path.substr(0, slash) : "/"))
                ImGui::SetTooltip("Already under %s", parent.c_str());
            else if (parent == path || parent.rfind(path + "/", 0) == 0)
                ImGui::SetTooltip("Cannot move into this subtree.");
            else if (payload->IsDelivery())
                _move = {path, parent};
            else
                ImGui::SetTooltip("Move %s under %s", path.c_str(), parent.c_str());
        }
        ImGui::EndDragDropTarget();
    }

    std::pair<std::string, std::string> _move;
    std::string _lastSelection, _reveal;
    char _filter[128] = {};
    std::string _pendingDelete;
    size_t _descendants = 0;
    bool _openDelete = false;
};

} // namespace KE
