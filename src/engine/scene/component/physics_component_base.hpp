#pragma once

#include "engine/scene/component/component.hpp"
#include <functional>
#include <utility>

namespace KE::Scene {

// The owning system releases the runtime object before the prim detaches.
// Keeping the callback here lets scene-only builds use the same components.
class PhysicsComponentBase : public ComponentBase {
  public:
    bool isRegistered() const { return bool(_onDetach); }

  protected:
    using ComponentBase::ComponentBase;

  private:
    friend class Prim;
    friend class ScenePhysicsSession;
    friend class ScenePhysicsSystem;

    void unregister() {
        // A moved-from std::function may still hold a small callback.
        // Clear registration before notifying the simulation owner.
        auto callback = std::exchange(_onDetach, {});
        if (callback)
            callback();
    }

    void detach() {
        unregister();
        detachBase();
    }

    std::function<void()> _onDetach;
};

} // namespace KE::Scene
