#include "mac_display_link.hpp"

#include "engine/graphics/backend/webgpu/webgpu_glfw_surface.hpp"
#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>
#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>

#include <algorithm>
#include <utility>

@interface KEDisplayLinkTarget : NSObject
@property(nonatomic) CFTimeInterval targetTime;
- (void)displayTick:(CADisplayLink*)link API_AVAILABLE(macos(14.0));
@end

@implementation KEDisplayLinkTarget
- (void)displayTick:(CADisplayLink*)link {
    // App consumes the latest target after the run loop returns, so a callback
    // delivered during event processing cannot start a nested frame.
    self.targetTime = link.targetTimestamp;
}
@end

namespace KE {
namespace {

// Keep the regular App loop available if the display link stops signaling.
constexpr double MaxTickWaitSeconds = 0.1;
// Bound the time before App can poll GLFW input while waiting for a tick.
constexpr double EventPollIntervalSeconds = 1.0 / 60.0;

} // namespace

struct API_AVAILABLE(macos(14.0)) MacDisplayLink::Impl {
    GLFWwindow* window = nullptr;
    KEDisplayLinkTarget* target = nil;
    CADisplayLink* link = nil;
    NSInteger refreshRate = 0;
    double waitDeadline = 0.0;
    double previousTarget = 0.0;
};

MacDisplayLink::MacDisplayLink(GLFWwindow* window) {
    if (@available(macOS 14.0, *)) {
        if (!NSThread.isMainThread)
            return;

        @autoreleasepool {
            NSWindow* nativeWindow = glfwGetCocoaWindow(window);
            NSView* view = nativeWindow.contentView;
            auto impl = std::make_unique<Impl>();
            impl->window = window;
            impl->target = [KEDisplayLinkTarget new];
            impl->link = [view displayLinkWithTarget:impl->target
                                           selector:@selector(displayTick:)];
            if (!impl->link)
                return;
            impl->link.paused = YES;
            [impl->link addToRunLoop:NSRunLoop.mainRunLoop
                            forMode:NSRunLoopCommonModes];
            _impl = std::move(impl);
        }
    }
}

MacDisplayLink::~MacDisplayLink() {
    if (@available(macOS 14.0, *)) {
        if (_impl)
            [_impl->link invalidate];
    }
}

void MacDisplayLink::pause() {
    if (@available(macOS 14.0, *)) {
        if (_impl && !_impl->link.paused) {
            _impl->link.paused = YES;
            _impl->target.targetTime = 0.0;
            _impl->previousTarget = 0.0;
        }
    }
}

MacDisplayLink::Tick MacDisplayLink::waitForTick() {
    if (@available(macOS 14.0, *)) {
        if (!_impl)
            return Tick::Unavailable;

        @autoreleasepool {
            auto& state = *_impl;
            if (!Backend::isGlfwSurfaceVisible(state.window)) {
                pause();
                return Tick::Unavailable;
            }

            // Follow the window's display when it moves between monitors.
            NSWindow* nativeWindow = glfwGetCocoaWindow(state.window);
            const NSInteger rate = nativeWindow.screen.maximumFramesPerSecond;
            if (rate != state.refreshRate) {
                const float hz = static_cast<float>(rate);
                state.link.preferredFrameRateRange =
                    hz > 0 ? CAFrameRateRangeMake(hz, hz, hz)
                           : CAFrameRateRangeDefault;
                state.refreshRate = rate;
            }

            const double now = CACurrentMediaTime();
            if (state.link.paused) {
                state.waitDeadline = now + MaxTickWaitSeconds;
                state.link.paused = NO;
            }
            if (!detail::canConsumeDisplayTarget(state.target.targetTime, state.previousTarget, now) &&
                now < state.waitDeadline) {
                // Service the display link directly without a GLFW wakeup event.
                CFRunLoopRunInMode(
                    kCFRunLoopDefaultMode,
                    std::min(EventPollIntervalSeconds, state.waitDeadline - now),
                    true);
            }

            // A tick may have arrived while drawing or servicing Cocoa events.
            const double afterWait = CACurrentMediaTime();
            const double target = state.target.targetTime;
            state.target.targetTime = 0.0;
            if (detail::canConsumeDisplayTarget(target, state.previousTarget, afterWait)) {
                state.previousTarget = target;
                state.waitDeadline = afterWait + MaxTickWaitSeconds;
                return Tick::Ready;
            }
            if (afterWait < state.waitDeadline)
                return Tick::Pending;
            state.waitDeadline = afterWait + MaxTickWaitSeconds;
        }
    }
    return Tick::Unavailable;
}

} // namespace KE
