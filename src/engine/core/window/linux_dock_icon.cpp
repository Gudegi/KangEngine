#include "window.hpp"
#include "utils/asset_path.hpp"
#include <fmt/base.h>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

namespace KE {
namespace {

std::string readDesktopAsset(const char* name) {
    const std::string path = getAssetPath(std::string("branding/") + name);
    try {
        std::ifstream input;
        input.exceptions(std::ios::failbit | std::ios::badbit);
        input.open(path, std::ios::binary);
        return {std::istreambuf_iterator<char>(input),
                std::istreambuf_iterator<char>()};
    } catch (const std::ios_base::failure& error) {
        throw std::runtime_error("Failed to read desktop asset '" + path +
                                 "': " + error.what());
    }
}

void writeDesktopFile(const std::filesystem::path& path,
                      const std::string& content) {
    std::ifstream input(path, std::ios::binary);
    if (input &&
        std::string(std::istreambuf_iterator<char>(input), {}) == content)
        return;

    std::filesystem::create_directories(path.parent_path());
    auto temporary = path;
    temporary += "." + std::to_string(getpid()) + ".tmp";
    try {
        std::ofstream output;
        output.open(temporary, std::ios::binary | std::ios::trunc);
        output.write(content.data(), content.size());
        output.close();
        if (!output)
            throw std::runtime_error("Failed to write desktop file '" +
                                     path.string() + "'");
        // Concurrent viewers must never expose a partly written icon or entry.
        std::filesystem::rename(temporary, path);
    } catch (...) {
        std::error_code error;
        std::filesystem::remove(temporary, error);
        throw;
    }
}

} // namespace

void Window::initDockIcon() {
    // Attempt once per process, even when the user data directory is read-only.
    static const bool attempted = [] {
        try {
            std::filesystem::path dataHome;
            if (const char* value = std::getenv("XDG_DATA_HOME"))
                dataHome = value;
            if (!dataHome.is_absolute()) {
                const char* home = std::getenv("HOME");
                if (!home || !std::filesystem::path(home).is_absolute())
                    throw std::runtime_error("no absolute user data directory");
                dataHome = std::filesystem::path(home) / ".local/share";
            }

            const auto icon = readDesktopAsset("favicon-512.png");
            const auto desktop = readDesktopAsset("KangEngine.desktop");
            writeDesktopFile(
                dataHome / "icons/hicolor/512x512/apps/kangengine.png", icon);
            writeDesktopFile(dataHome / "applications/KangEngine.desktop",
                             desktop);
        } catch (const std::exception& error) {
            fmt::println(stderr, "Failed to register KangEngine Dock icon: {}",
                         error.what());
        }
        return true;
    }();
    (void)attempted;
}

} // namespace KE
