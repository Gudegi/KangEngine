#pragma once

#include <memory>

struct GLFWwindow;

namespace KE {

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
