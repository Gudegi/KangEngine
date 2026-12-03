#pragma once

#include <memory>

struct GLFWwindow;

namespace KE {

namespace detail {

// The Cocoa run loop can return just after the target even when the callback
// arrived on time. Consume that tick once, allowing 1 ms of dispatch latency.
constexpr bool canConsumeDisplayTarget(double target, double previousTarget, double now) {
    constexpr double lateToleranceSeconds = 0.001;
    return target > previousTarget && target >= now - lateToleranceSeconds;
}

} // namespace detail

// Supplies frame-start timing from the Cocoa view. Dawn owns drawable acquisition.
class MacDisplayLink {
  public:
    // Ready starts one frame. Pending lets App pump events and wait again.
    // Unavailable returns control to App's regular scheduler for this iteration.
    enum class Tick { Ready, Pending, Unavailable };

    explicit MacDisplayLink(GLFWwindow* window);
    ~MacDisplayLink();

    Tick waitForTick();
    void pause();

  private:
    struct Impl;
    std::unique_ptr<Impl> _impl;
};

} // namespace KE
