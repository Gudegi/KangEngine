#include "scene_editor.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "engine/scene/component/render_component.hpp"
#include "geometry/primitive_mesh.hpp"

namespace KE::Web {

void SceneEditor::demo() {
    auto mesh = std::make_shared<Scene::MeshData>(Geometry::createCube());
    _shapes["Cube"] = mesh;
    auto* first = assets.scene.definePrim("/cube0", Scene::PrimType::Mesh);
    first->setMeshData(mesh);
    assets.bind(*first, glm::vec4(1));
    first->getRenderComponent()->setDoubleSided(false);
    first->setDisplayColorAlpha(ColorLibrary::getVec4(ColorType::DARK_GREEN));
    first->setLocalTranslation({-0.55f, 0.0f, 0.35f});

    // Keep the fixture instanced, with one shared material and per-Prim tint.
    auto* second = assets.scene.definePrim("/cube1", Scene::PrimType::Mesh);
    second->setMeshData(mesh);
    second->getMeshComponent()->setResourceHandle(
        first->getMeshComponent()->resourceHandle());
    second->setMaterial(first->getMaterial());
    second->setDisplayColorAlpha(ColorLibrary::getVec4(ColorType::PASTEL_PINK));
    second->setLocalTranslation({0.55f, 0.0f, -0.65f});
}

} // namespace KE::Web
