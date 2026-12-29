#pragma once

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

// Keep the display cadence through short dispatch delays. After a stall,
// start a new interval instead of submitting catch-up frames.
constexpr double nextDisplayStart(double scheduled, double now, double interval) {
    if (interval <= 0.0)
        return 0.0;
    const bool missed = scheduled == 0.0 || now - scheduled >= interval * 0.5;
    return (missed ? now : scheduled) + interval;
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
