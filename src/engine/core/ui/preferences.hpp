#pragma once

#include <filesystem>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace KE {
class App;

class Preferences {
  public:
    explicit Preferences(App& app);
    ~Preferences();
    static std::filesystem::path settingsPath(const char* filename);
    void beforeFrame();
    void menu();
    void openWindow() { _open = true; }
    void draw();
    bool closeWindow();
    std::vector<std::string> recentFiles() const;
    void rememberFile(const std::string& path);
    void clearRecentFiles() { store("recent_files", std::vector<std::string>{}); }
    bool showFPS() const { return _showFPS; }
    bool showAxes() const { return _showAxes; }
    std::vector<std::string> editorAddons() const;
    std::vector<std::string> editorAddonFolders() const;
    bool saveEditorAddons(const std::vector<std::string>& ids,
                          const std::vector<std::string>& folders);

  private:
    void apply(bool reset);
    void save();
    bool write(const YAML::Node& values) const;
    void drawPage();
    void drawWindow();
    void setVSync(bool enabled);

    // Persist only edits made here, never a snapshot of the running app.
    template <typename T> void store(const char* key, const T& value) {
        _values[key] = value;
        _dirty = true;
    }

    App& _app;
    std::filesystem::path _path;
    YAML::Node _values;
    bool _dirty = false;
    bool _saveFailed = false;
    bool _appearanceChanged = false;
    bool _open = false;
    bool _confirmReset = false;
    float _lastFontSize = 0;
    int _page = 0;
    int _theme, _scale;
    int _fontSize = 0;
    bool _showFPS, _showAxes;
};

} // namespace KE
