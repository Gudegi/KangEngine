#include "engine/core/ui/file_dialog.hpp"

#include <ImGuiFileDialog.h>
#include <algorithm>
#include <filesystem>

namespace KE {
namespace {

ImGuiFileDialogFlags commonFlags() {
    return ImGuiFileDialogFlags_Modal |
           ImGuiFileDialogFlags_DontShowHiddenFiles |
           ImGuiFileDialogFlags_DisableThumbnailMode;
}

IGFD::FileDialogConfig configFor(const std::string& path,
                                 const std::string& fileName = {}) {
    IGFD::FileDialogConfig config;
    config.path = path.empty() ? "." : path;
    config.fileName = fileName;
    config.countSelectionMax = 1;
    config.flags = commonFlags();
    return config;
}

} // namespace

FileDialogService& FileDialogService::instance() {
    static FileDialogService service;
    return service;
}

void FileDialogService::openFile(const std::string& key,
                                 const std::string& title,
                                 const std::string& filters,
                                 const std::string& path) {
    _directoryKeys.erase(key);
    ImGuiFileDialog::Instance()->OpenDialog(
        key, title, filters.empty() ? nullptr : filters.c_str(),
        configFor(path));
}

void FileDialogService::openSave(const std::string& key,
                                 const std::string& title,
                                 const std::string& filters,
                                 const std::string& path,
                                 const std::string& fileName) {
    _directoryKeys.erase(key);
    auto config = configFor(path, fileName);
    config.flags |= ImGuiFileDialogFlags_ConfirmOverwrite;
    ImGuiFileDialog::Instance()->OpenDialog(
        key, title, filters.empty() ? nullptr : filters.c_str(), config);
}

void FileDialogService::openDirectory(const std::string& key,
                                      const std::string& title,
                                      const std::string& path) {
    _directoryKeys.insert(key);
    ImGuiFileDialog::Instance()->OpenDialog(key, title, nullptr,
                                            configFor(path));
}

FileDialogResult FileDialogService::display(const std::string& key) {
    FileDialogResult result;
    auto* dialog = ImGuiFileDialog::Instance();
    // Several panels poll different keys. Only size the dialog being drawn.
    if (!dialog->IsOpened(key))
        return result;
    const auto available = ImGui::GetMainViewport()->WorkSize;
    const float font = ImGui::GetFontSize();
    ImGui::SetNextWindowSize({std::min(42 * font, available.x * 0.9f),
                              std::min(28 * font, available.y * 0.9f)},
                             ImGuiCond_Appearing);
    if (!dialog->Display(key))
        return result;

    result.finished = true;
    if (dialog->IsOk()) {
        if (_directoryKeys.count(key)) {
            result.path = dialog->GetCurrentPath();
        } else {
            // IGFD only recognizes an absolute filename when it already exists.
            const auto name = dialog->GetCurrentFileName();
            result.path = std::filesystem::u8path(name).is_absolute() ? name : dialog->GetFilePathName();
        }
    }
    _directoryKeys.erase(key);
    dialog->Close();
    return result;
}

void FileDialogService::close() { ImGuiFileDialog::Instance()->Close(); }

} // namespace KE
