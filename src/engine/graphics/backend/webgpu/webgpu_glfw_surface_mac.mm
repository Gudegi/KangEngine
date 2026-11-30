// Objective-C++ is needed to attach Dawn's Metal layer to the GLFW Cocoa view.
#include "webgpu_glfw_surface.hpp"
#include <webgpu/webgpu_cpp.h>
#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>
#import <QuartzCore/CAMetalLayer.h>

namespace KE::Backend {

bool isGlfwSurfaceVisible(GLFWwindow* window) {
    NSWindow* nativeWindow = glfwGetCocoaWindow(window);
    return (nativeWindow.occlusionState & NSWindowOcclusionStateVisible) != 0;
}

wgpu::Surface createGlfwSurface(const wgpu::Instance& instance,
                                GLFWwindow* window) {
    @autoreleasepool {
        NSWindow* nativeWindow = glfwGetCocoaWindow(window);
        NSView* view = [nativeWindow contentView];
        CAMetalLayer* layer = [CAMetalLayer layer];
        layer.contentsScale = [nativeWindow backingScaleFactor];
        // Double buffering limits the number of queued presentation frames.
        layer.maximumDrawableCount = 2;
        [view setWantsLayer:YES];
        [view setLayer:layer];
        wgpu::SurfaceSourceMetalLayer source;
        source.layer = layer;
        wgpu::SurfaceDescriptor desc;
        desc.nextInChain = &source;
        return instance.CreateSurface(&desc);
    }
}

} // namespace KE::Backend
