#include "preferences.hpp"
#include "engine/core/app/app.hpp"
#include "engine/graphics/renderer/selection_outline_processor.hpp"
#include "imgui_theme.hpp"
#include "renderer_widgets.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>

namespace KE {
namespace fs = std::filesystem;

fs::path Preferences::settingsPath(const char* filename) {
#ifdef _WIN32
    if (const char* path = std::getenv("APPDATA"); path && *path)
        return fs::path(path) / "KangEngine" / filename;
#else
    if (const char* path = std::getenv("XDG_CONFIG_HOME"); path && *path)
        return fs::path(path) / "kangengine" / filename;
    if (const char* home = std::getenv("HOME"); home && *home)
        return fs::path(home) / ".config/kangengine" / filename;
#endif
    return {};
}

namespace {
SelectionOutlineConfig* outlineConfig(App& app) {
    if (app.getRenderer().capabilities().selectionOutline)
        if (auto* outline = app.getSelectionOutlineProcessor())
            return &outline->config();
    return nullptr;
}

constexpr const char* pages[] = {
    ICON_FA_PALETTE "   Interface", ICON_FA_COMPASS "   Navigation",
    ICON_FA_DESKTOP "   Display", ICON_FA_CUBE "   Viewport"};
constexpr const char* editorAddonsKey = "editor_addons";
constexpr const char* editorFoldersKey = "editor_addon_folders";

// Validate saved values against the bounds used by the controls.
template <typename T> struct NumberSetting {
    const char* key;
    T min, max;

    T read(const YAML::Node& values, T fallback) const {
        const auto value = values[key].template as<T>(fallback);
        return value >= min && value <= max ? value : fallback;
    }
};

constexpr NumberSetting<int> theme{"theme", 0, IM_ARRAYSIZE(editorThemes) - 1};
constexpr NumberSetting<int> uiScale{"ui_scale", 75, 175};
constexpr NumberSetting<int> fontSize{"font_size", 12, 22};
constexpr NumberSetting<float> orbit{"orbit", .05f, 2.f};
constexpr NumberSetting<float> look{"look", orbit.min, orbit.max};
constexpr NumberSetting<float> zoomFactor{"zoom_factor", .5f, .99f};
// Keep limits saved by the former slider until the user picks a preset.
constexpr NumberSetting<float> renderHz{"render_hz", 1.f, 360.f};
constexpr NumberSetting<float> gizmoScale{"gizmo_scale", .5f, 2.f};
constexpr NumberSetting<float> moveSpeed{"move_speed", 0.f,
                                         RendererWidgets::maxMoveSpeed};
constexpr NumberSetting<float> outlineRadius{"outline_radius",
                                             RendererWidgets::minOutlineRadius,
                                             RendererWidgets::maxOutlineRadius};

// The label is drawn in the first column. Keep its hidden ID on the widget.
const char* row(const char* id) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(id + 2);
    ImGui::TableSetColumnIndex(1);
    ImGui::SetNextItemWidth(-1);
    return id;
}

} // namespace

Preferences::Preferences(App& app)
    : _app(app), _path(settingsPath("preferences.yaml")) {
    if (std::ifstream file(_path); file) {
        try {
            _values = YAML::Load(file);
        } catch (const YAML::Exception& error) {
            std::cerr << "Cannot load " << _path << ": " << error.what()
                      << '\n';
        }
    }
    if (!_values.IsMap())
        _values = YAML::Node(YAML::NodeType::Map);
    apply(false);
}

std::vector<std::string> Preferences::recentFiles() const {
    return _values["recent_files"].as<std::vector<std::string>>(
        std::vector<std::string>{});
}

void Preferences::rememberFile(const std::string& path) {
    if (!_app.getWindow())
        return;
    std::error_code error;
    const auto file = fs::absolute(path, error).lexically_normal().string();
    if (error)
        return;

    constexpr size_t limit = 4;
    auto files = recentFiles();
    if (!files.empty() && files.front() == file)
        return;
    files.erase(std::remove(files.begin(), files.end(), file), files.end());
    files.insert(files.begin(), file);
    if (files.size() > limit)
        files.resize(limit);
    store("recent_files", files);
}

Preferences::~Preferences() {
    if (_dirty)
        save();
}

void Preferences::apply(bool reset) {
    const auto& values = _values;
    auto toggle = [&](const char* key, bool fallback) {
        return values[key].as<bool>(fallback);
    };
    _theme = theme.read(values, brandThemeIndex);
    _scale = uiScale.read(values, 100);
    _app._panelManager.showTooltips = toggle("tooltips", true);
    _appearanceChanged = true;

    auto& input = _app.inputController();
    if (reset || !_app._inputSet) {
        const InputController defaults;
        if (reset ||
            (!_app._moveSpeedSet && input.moveSpeed == defaults.moveSpeed)) {
            const float factor = _app.editorNavigation() ? 1.5f : 1.f;
            input.moveSpeed = moveSpeed.read(values, defaults.moveSpeed * factor);
        }
        if (reset || input.orbitSensitivity == defaults.orbitSensitivity)
            input.orbitSensitivity =
                orbit.read(values, defaults.orbitSensitivity);
        if (reset || input.lookSensitivity == defaults.lookSensitivity)
            input.lookSensitivity = look.read(values, defaults.lookSensitivity);
        if (reset || input.zoomFactor == defaults.zoomFactor)
            input.zoomFactor = zoomFactor.read(values, defaults.zoomFactor);
        input.invertY = toggle("invert_y", !reset && input.invertY);
        input.invertScroll =
            toggle("invert_scroll", !reset && input.invertScroll);
    }

    if (_app.getWindow() && (reset || (!_app._vsyncSet && values["vsync"])))
        _app.setVSync(toggle("vsync", true));
    if (reset || (!_app._renderHzSet && values[renderHz.key]))
        _app.setRenderHz(renderHz.read(values, 0.f));
    _showFPS = toggle("show_fps", true);
    _showAxes = toggle("show_axes", true);
    _app._gizmo.scale = gizmoScale.read(values, 1.f);
    if (auto* config = outlineConfig(_app)) {
        const auto defaults = reset ? SelectionOutlineConfig{} : *config;
        config->enabled = toggle("outline", defaults.enabled);
        config->radius = outlineRadius.read(values, defaults.radius);
        const auto& c = defaults.color;
        const auto rgba = values["outline_color"].as<std::array<float, 4>>(
            std::array<float, 4>{c.r, c.g, c.b, c.a});
        for (int i = 0; i < 4; ++i)
            config->color[i] = rgba[i] >= 0 && rgba[i] <= 1 ? rgba[i] : c[i];
    }
}

static std::vector<std::string> readList(const YAML::Node& ids) {
    std::vector<std::string> result;
    if (ids && ids.IsSequence())
        for (const auto& id : ids)
            if (id.IsScalar())
                result.push_back(id.Scalar());
    return result;
}

std::vector<std::string> Preferences::editorAddons() const {
    return readList(_values[editorAddonsKey]);
}

std::vector<std::string> Preferences::editorAddonFolders() const {
    return readList(_values[editorFoldersKey]);
}

bool Preferences::saveEditorAddons(const std::vector<std::string>& ids,
                                   const std::vector<std::string>& folders) {
    // A failed opt-in must not be saved later by an unrelated settings edit.
    auto next = YAML::Clone(_values);
    const auto setList = [&](const char* key,
                             const std::vector<std::string>& values) {
        if (values.empty())
            next.remove(key);
        else
            next[key] = values;
    };
    setList(editorAddonsKey, ids);
    setList(editorFoldersKey, folders);
    if (!write(next))
        return false;
    _values.reset(next);
    _dirty = _saveFailed = false;
    return true;
}

void Preferences::save() {
    _dirty = false;
    _saveFailed = !write(_values);
}

bool Preferences::write(const YAML::Node& values) const {
    if (_path.empty())
        return false;

    std::error_code error;
    fs::create_directories(_path.parent_path(), error);
    auto temp = _path;
    temp += ".tmp";
    std::ofstream file(temp);
    file << values << '\n';
    file.close();
    if (file)
        fs::rename(temp, _path, error);
    if (!file || error) {
        std::cerr << "Cannot save preferences to " << _path << '\n';
        return false;
    }
    return true;
}

void Preferences::beforeFrame() {
    // Changing the atlas is only safe between ImGui frames.
    if (_appearanceChanged) {
        // Workspaces are registered during setup, after preferences load.
        auto& panels = _app._panelManager;
        _fontSize = fontSize.read(_values, panels.defaultFontSize(_theme));
        _app.getUiScale().setUserScale(_scale / 100.f);
        panels.applyAppearance(_theme, _scale / 100.f, _fontSize);
        _appearanceChanged = false;
    }
}

void Preferences::setVSync(bool enabled) {
    _app.setVSync(enabled);
    store("vsync", _app.getVSync());
}

void Preferences::menu() {
    if (!ImGui::BeginMenu("Settings"))
        return;
    if (ImGui::MenuItem("Preferences...", ImGui::GetIO().ConfigMacOSXBehaviors ? "Cmd+," : "Ctrl+,"))
        _open = true;
    auto& layout = _app.panelLayout();
    if (const auto* addons = layout.findPanel(PanelLayout::PANEL_ADDONS))
        layout.panelMenuItem(*addons);
    ImGui::Separator();
    if (ImGui::MenuItem("VSync", nullptr, _app.getVSync(),
                        _app.getWindow() != nullptr))
        setVSync(!_app.getVSync());
    if (ImGui::MenuItem("Show FPS", nullptr, &_showFPS))
        store("show_fps", _showFPS);
    ImGui::Separator();
    if (ImGui::MenuItem("Restore Defaults..."))
        _confirmReset = true;
    ImGui::EndMenu();
}

void Preferences::drawPage() {
    auto group = [](const char* title) {
        ImGui::Spacing();
        ImGui::SeparatorText(title);
        return ImGui::BeginTable(title, 2, ImGuiTableFlags_SizingStretchSame);
    };
    auto checkbox = [&](const char* id, bool& value, const char* key) {
        if (ImGui::Checkbox(row(id), &value))
            store(key, value);
    };
    auto slider = [&](const char* id, float& value,
                      NumberSetting<float> setting, const char* format) {
        if (ImGui::SliderFloat(row(id), &value, setting.min, setting.max,
                               format, ImGuiSliderFlags_AlwaysClamp))
            store(setting.key, value);
    };
    switch (_page) {
    case 0:
        if (group("Appearance")) {
            if (ImGui::Combo(
                    row("##Theme"), &_theme,
                    [](void*, int i) { return editorThemes[i].name; }, nullptr,
                    IM_ARRAYSIZE(editorThemes))) {
                store(theme.key, _theme);
                _appearanceChanged = true;
            }
            auto size = [&](const char* id, int& value,
                            NumberSetting<int> setting, const char* format) {
                ImGui::SliderInt(row(id), &value, setting.min, setting.max,
                                 format, ImGuiSliderFlags_AlwaysClamp);
                if (ImGui::IsItemDeactivatedAfterEdit()) {
                    store(setting.key, value);
                    _appearanceChanged = true;
                }
            };
            size("##UI scale", _scale, uiScale, "%d%%");
            size("##Font size", _fontSize, fontSize, "%d px");
            ImGui::EndTable();
        }
        if (group("Hints")) {
            checkbox("##Show tooltips", _app._panelManager.showTooltips,
                     "tooltips");
            ImGui::EndTable();
        }
        break;
    case 1: {
        auto& input = _app.inputController();
        if (group("Camera")) {
            if (RendererWidgets::cameraMoveSpeed(input.moveSpeed,
                                                 row("##Move speed"), _app.editorNavigation()))
                store(moveSpeed.key, input.moveSpeed);
            slider("##Orbit sensitivity", input.orbitSensitivity, orbit,
                   "%.3f deg/px");
            slider("##Look sensitivity", input.lookSensitivity, look,
                   "%.3f deg/px");
            float zoom = 100.f * (1.f - input.zoomFactor);
            if (ImGui::SliderFloat(row("##Zoom per step"), &zoom,
                                   std::round(100.f * (1.f - zoomFactor.max)),
                                   std::round(100.f * (1.f - zoomFactor.min)),
                                   "%.0f%%", ImGuiSliderFlags_AlwaysClamp)) {
                input.zoomFactor = 1.f - zoom / 100.f;
                store(zoomFactor.key, input.zoomFactor);
            }
            ImGui::EndTable();
        }
        if (group("Direction")) {
            checkbox("##Invert mouse Y", input.invertY, "invert_y");
            checkbox("##Invert scroll", input.invertScroll, "invert_scroll");
            ImGui::EndTable();
        }
        break;
    }
    case 2:
        if (group("Frame rate")) {
            bool vsync = _app.getVSync();
            ImGui::BeginDisabled(!_app.getWindow());
            if (ImGui::Checkbox(row("##VSync"), &vsync))
                setVSync(vsync);
            ImGui::EndDisabled();
            char label[32];
            auto fpsLabel = [&](float hz) -> const char* {
                if (hz == 0)
                    return "Unlimit";
                std::snprintf(label, sizeof(label), "%g", hz);
                return label;
            };
            const float current = _app.getRenderHz();
            if (ImGui::BeginCombo(row("##FPS limit"), fpsLabel(current))) {
                for (float hz : {30.f, 60.f, 90.f, 120.f, 144.f, 0.f}) {
                    const bool selected = current == hz;
                    if (ImGui::Selectable(fpsLabel(hz), selected)) {
                        _app.setRenderHz(hz);
                        store(renderHz.key, hz);
                    }
                    if (selected)
                        ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }
            ImGui::EndTable();
            ImGui::TextDisabled("Limits rendering only. VSync still applies.");
        }
        if (group("Menu bar")) {
            checkbox("##Show FPS", _showFPS, "show_fps");
            ImGui::EndTable();
        }
        break;
    case 3:
        if (group("Selection outline")) {
            if (auto* config = outlineConfig(_app)) {
                const auto before = *config;
                RendererWidgets::selectionOutline(*config, row);
                if (before.enabled != config->enabled)
                    store("outline", config->enabled);
                if (before.radius != config->radius)
                    store(outlineRadius.key, config->radius);
                const auto& c = config->color;
                if (before.color != c)
                    store("outline_color",
                          std::array<float, 4>{c.r, c.g, c.b, c.a});
            } else {
                ImGui::TableNextColumn();
                ImGui::TextDisabled("Unavailable on this renderer");
            }
            ImGui::EndTable();
        }
        if (group("Gizmos")) {
            slider("##Transform size", _app._gizmo.scale, gizmoScale, "%.2fx");
            checkbox("##Show view axes", _showAxes, "show_axes");
            ImGui::EndTable();
        }
        break;
    }
}

void Preferences::drawWindow() {
    const auto* viewport = ImGui::GetMainViewport();
    const float em = ImGui::GetFontSize();
    ImGui::SetNextWindowSize({std::min(46 * em, viewport->WorkSize.x),
                              std::min(28 * em, viewport->WorkSize.y)});
    ImGui::SetNextWindowPos(viewport->GetWorkCenter(),
                            em == _lastFontSize ? ImGuiCond_Appearing
                                                : ImGuiCond_Always,
                            {.5f, .5f});
    _lastFontSize = em;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {em, em * .75f});
    if (ImGui::Begin(
            ICON_FA_GEAR "  Preferences", &_open,
            ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoSavedSettings |
                ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse)) {
        const float footer = editorTheme().brand ? 3 * ImGui::GetStyle().ItemSpacing.y + 1 : em;
        const float height = ImGui::GetContentRegionAvail().y -
                             ImGui::GetFrameHeightWithSpacing() - footer;
        const float nav =
            std::min(11 * em, ImGui::GetContentRegionAvail().x * .31f);
        ImGui::PushStyleColor(ImGuiCol_ChildBg,
                              ImGui::GetStyleColorVec4(ImGuiCol_MenuBarBg));
        ImGui::BeginChild("Categories", {nav, height}, ImGuiChildFlags_Borders);
        ImGui::PushStyleVar(ImGuiStyleVar_SelectableTextAlign, {.12f, .5f});
        for (int i = 0; i < IM_ARRAYSIZE(pages); ++i) {
            ImGui::Spacing();
            if (ImGui::Selectable(pages[i], _page == i, 0, {0, 1.75f * em}))
                _page = i;
            if (_page == i) {
                const auto p = ImGui::GetItemRectMin();
                ImGui::GetWindowDrawList()->AddRectFilled(
                    p, {p.x + .22f * em, ImGui::GetItemRectMax().y},
                    ImGui::GetColorU32(ImGuiCol_CheckMark));
            }
        }
        ImGui::PopStyleVar();
        ImGui::EndChild();
        ImGui::PopStyleColor();
        ImGui::SameLine(0, em);
        ImGui::BeginChild("Options", {0, height});
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {em * .6f, em * .65f});
        drawPage();
        ImGui::PopStyleVar();
        ImGui::EndChild();

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();
        if (ImGui::Button(ICON_FA_ARROW_ROTATE_LEFT "  Restore Defaults..."))
            _confirmReset = true;
        if (ImGui::GetWindowWidth() > 33 * em || _saveFailed) {
            ImGui::SameLine();
            ImGui::TextDisabled("%s", _saveFailed
                                          ? "Save failed"
                                          : "Changes save automatically");
        }
        ImGui::SameLine(ImGui::GetWindowWidth() - 7 * em);
        if (ImGui::Button("Close", {6 * em, 0}))
            _open = false;
    }
    ImGui::End();
    ImGui::PopStyleVar();
}

bool Preferences::closeWindow() {
    if (!_open)
        return false;
    _open = false;
    return true;
}

void Preferences::draw() {
    if (!ImGui::GetIO().WantTextInput &&
        ImGui::Shortcut(ImGuiMod_Ctrl | ImGuiKey_Comma,
                        ImGuiInputFlags_RouteGlobal))
        _open = true;
    if (_open)
        drawWindow();

    constexpr auto title = "Restore defaults?";
    if (_confirmReset) {
        ImGui::OpenPopup(title);
        _confirmReset = false;
    }
    if (ImGui::BeginPopupModal(title, nullptr,
                               ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextUnformatted("Reset all four preferences categories?\nScene "
                               "and motion data will be kept.");
        ImGui::Spacing();
        if (ImGui::Button("Cancel"))
            ImGui::CloseCurrentPopup();
        ImGui::SetItemDefaultFocus();
        ImGui::SameLine();
        if (ImGui::Button("Restore Defaults")) {
            const auto previous = _values;
            _values.reset(YAML::Node(YAML::NodeType::Map));
            for (const char* key : {editorAddonsKey, editorFoldersKey})
                if (previous[key])
                    _values[key] = previous[key];
            apply(true);
            _dirty = true;
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
    if (_dirty && !ImGui::IsAnyItemActive())
        save();
}

} // namespace KE
