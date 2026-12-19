// Verify editor preview lifetime and force picking without a window.
#include "engine/core/app/scene_physics_preview.hpp"
#include "engine/core/ui/scene_colliders.hpp"
#include "engine/graphics/renderer/renderer_types.hpp"
#include "engine/scene/component/rigid_body_component.hpp"
#include "engine/scene/native/native_scene.hpp"
#include "engine/scene/native/prim.hpp"
#include "engine/scene/native/xform_token.hpp"
#include <stdexcept>

using namespace KE;
using namespace KE::Scene;

namespace {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
} // namespace

int main() {
    NativeScene scene;
    auto& root = *scene.getRootPrim();
    auto* body = scene.definePrim("/Box", PrimType::Xform);
    body->setLocalTranslation({0, 0, 2});
    body->setLocalRotationAxisAngle({0, 0, 1}, 0.4f);
    const auto local = body->computeLocalMatrix();
    const auto order =
        body->getAttribute<std::vector<std::string>>(XformTokens::opOrder);
    Asset::RigidDesc data;
    auto& shape = data.collisionGeoms.emplace_back();
    shape.type = Asset::CollisionGeomDesc::Type::Box;
    shape.size[0] = shape.size[1] = shape.size[2] = 0.25f;
    SceneColliders colliders;
    require(colliders.bodies(root).empty(), "unexpected collider");
    body->setRigidBody(data, true);
    require(colliders.bodies(root).size() == 1, "missed added body");
    body->removeRigidBodyComponent();
    require(colliders.bodies(root).empty(), "removed body still listed");
    body->setRigidBody(data, true);

    RayPickResult pick;
    pick.prim = body->addChild("Visual", PrimType::Xform);
    pick.hit = true;
    pick.handle = 1;
    pick.position = {0, 0, 2};
    const glm::vec3 origin{0, -5, 2};

    ScenePhysicsPreview preview;
    using Action = ScenePhysicsPreview::Action;
    InputController input;
    const auto press = [&](char key) {
        const auto action = preview.actionForShortcut(
            input.shortcut(key, false, false, !preview.running()));
        return action && preview.apply(*action, root, UpAxis::Z);
    };
    require(!press('R') && !preview.active(), "reset started a preview");
    require(press(' ') && preview.paused() && preview.advance(0),
            "single step from edit mode failed");
    const auto height = body->getWorldTranslation().z;
    require(height < 2 && height > 1.9998f && !preview.advance(1),
            "single step must advance exactly one 240 Hz tick");
    require(press('\r') && preview.running() && preview.advance(1.0 / 60),
            "resume failed");
    require(press(' ') && preview.paused() && !preview.advance(1),
            "space while running must pause without stepping");
    press('\r');
    preview.apply(Action::Reset, root, UpAxis::Z);
    require(preview.running() && preview.advance(1.0 / 60),
            "toolbar reset interrupted playback");
    require(press('R') && preview.paused() && !preview.advance(1) &&
                body->getWorldTranslation().z == 2,
            "keyboard reset must hold the initial pose");
    preview.apply(Action::Step, root, UpAxis::Z);
    require(preview.advance(1) && body->getWorldTranslation().z == height,
            "paused step depended on elapsed time");
    preview.apply(Action::Stop, root, UpAxis::Z);
    require(!preview.active() && body->computeLocalMatrix() == local,
            "stop did not restore authored pose");

    for (int i = 0; i < 5; ++i) {
        preview.play(root, UpAxis::Z);
        require(preview.beginDrag(pick, origin), "drag did not start");
        require(preview.updateDrag({1, 0, 2}, origin), "drag update failed");
        preview.advance(1.0 / 60);
        preview.endDrag();
        preview.pause();
        const auto p = body->getWorldTranslation();
        require(p.z < 2 && p.x > 0, "expected gravity and drag on the parent");
        require(!preview.advance(1) && body->getWorldTranslation() == p,
                "pause advanced simulation");
        preview.reset();
        require(preview.paused() && body->getWorldTranslation().z == 2,
                "reset did not restore the initial pose");
        preview.play(root, UpAxis::Z);
        preview.advance(1.0 / 60);
        preview.stop();
        require(!body->getRigidBodyComponent()->isRegistered() &&
                    body->computeLocalMatrix() == local &&
                    body->getAttribute<std::vector<std::string>>(
                        XformTokens::opOrder) == order &&
                    !body->hasAttribute(XformTokens::transform),
                "stop lost edit data or leaked a registration");
    }
    preview.play(root, UpAxis::Z);
    preview.beginDrag(pick, origin);
    scene.removePrim("/Box");
    require(colliders.bodies(root).empty(), "deleted body still listed");
    preview.advance(1.0 / 60);
    require(!preview.active(), "deleted target left a drag binding");
}
