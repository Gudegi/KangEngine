#pragma once

#include <memory>
#include <string>

struct GLFWwindow;

namespace KE {

struct ToolbarGaps;
class PanelLayout;

// Cocoa delivers menu selections outside the ImGui frame. The app consumes
// them with the same input and document guards as its keyboard shortcuts.
class MacEditor {
  public:
    MacEditor(GLFWwindow* window, bool projectMenus, PanelLayout& layout);
    ~MacEditor();
    float layoutTitlebar(float toolbarHeight);
    void setDragAreas(const ToolbarGaps& gaps, float height, float inset, bool enabled);
    std::string takeCommand(bool available, bool editable);

  private:
    struct Impl;
    std::unique_ptr<Impl> _impl;
};

} // namespace KE
