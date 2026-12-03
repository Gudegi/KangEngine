#include "window.hpp"
#include "utils/asset_path.hpp"
#include <fmt/base.h>
#import <AppKit/AppKit.h>

namespace KE {

void Window::initDockIcon() {
    // GLFW has initialized NSApp on the main thread before showing a window.
    static const bool attempted = [] {
        @autoreleasepool {
            const std::string path = getAssetPath("branding/favicon-512.png");
            NSString* imagePath = [NSString stringWithUTF8String:path.c_str()];
            NSImage* image =
                imagePath ? [[NSImage alloc] initWithContentsOfFile:imagePath]
                          : nil;
            if (image)
                NSApp.applicationIconImage = image;
            else
                fmt::println(stderr, "Failed to load KangEngine Dock icon: {}",
                             path);
        }
        return true;
    }();
    (void)attempted;
}

} // namespace KE
