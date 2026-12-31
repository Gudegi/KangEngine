#pragma once

#include "display_timing.hpp"
#include <memory>

struct GLFWwindow;

namespace KE {

namespace detail {

// Allow 1 ms of Cocoa dispatch jitter on either side. An early callback
// after a timer-driven frame must not immediately start a second frame.
constexpr bool canConsumeDisplayTarget(double target, double previousTarget,
                                       double now, double nextStart) {
    constexpr double tolerance = 0.001;
    return target > previousTarget && target >= now - tolerance &&
           now >= nextStart - tolerance;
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
