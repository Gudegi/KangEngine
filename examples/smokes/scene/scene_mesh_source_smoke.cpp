// Check that saved mesh definitions still describe the authored geometry.
#include "asset/mesh_loader.hpp"
#include "engine/scene/io/scene_archive.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "geometry/primitive_mesh.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace KE;
using namespace KE::Scene;

namespace {
namespace fs = std::filesystem;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

struct Fixture {
    fs::path root =
        fs::temp_directory_path() /
        ("ke_scene_mesh_" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()));
    Fixture() {
        if (!fs::create_directory(root))
            throw std::runtime_error("Cannot create scene fixture");
    }
    ~Fixture() {
        std::error_code error;
        fs::remove_all(root, error);
    }
};

void add(SceneDocument& doc, const std::string& name,
         const std::shared_ptr<MeshData>& mesh) {
    if (doc.materials.empty()) {
        doc.materials.push_back(std::make_unique<PBRMaterial>());
        doc.resources.registerMaterial("Shared", doc.materials.front().get());
    }
    auto* prim = doc.scene.definePrim("/" + name, PrimType::Mesh);
    const auto handle =
        doc.resources.registerMesh(name, mesh, "scene://mesh/" + name);
    prim->setMeshData(mesh);
    prim->getMeshComponent()->setResourceHandle(handle);
    prim->setMaterial(doc.materials.front().get());
    prim->addRenderComponent();
}

void checkMesh(SceneDocument& doc, const std::string& name,
               const MeshData& expected) {
    const auto* prim = doc.scene.getPrimAtPath("/" + name);
    require(prim && prim->getMeshData(), "missing mesh");
    const auto& mesh = *prim->getMeshData();
    require(mesh.vertices == expected.vertices &&
                mesh.indices == expected.indices &&
                mesh.normals == expected.normals &&
                mesh.colors == expected.colors && mesh.uvs == expected.uvs &&
                mesh.tangents == expected.tangents,
            "geometry changed");
}

void reject(const std::string& text, const fs::path& directory,
            const std::string& reason) {
    try {
        SceneArchive::read(text, directory);
    } catch (const std::exception& e) {
        if (std::string(e.what()).find(reason) != std::string::npos)
            return;
        throw;
    }
    throw std::runtime_error("Expected rejection: " + reason);
}

void checkPrimitives() {
    SceneDocument doc;
    auto cube = std::make_shared<MeshData>(Geometry::createCube(1.25f));
    auto box = std::make_shared<MeshData>(Geometry::createBox(1, 2, 3));
    auto ball = std::make_shared<MeshData>(Geometry::createSphere(0.7f, 13, 7));
    add(doc, "Cube", cube);
    add(doc, "Box", box);
    add(doc, "Ball", ball);
    add(doc, "Twin", ball);
    auto text =
        SceneArchive::write(doc.resources, doc.upAxis, doc.metersPerUnit);
    require(text.find("vertices:") == std::string::npos &&
                text.find("type: Cube") != std::string::npos &&
                text.find("type: Box") != std::string::npos &&
                text.find("type: Sphere") != std::string::npos,
            "missing primitive recipe");
    auto copy = SceneArchive::read(text);
    checkMesh(*copy, "Cube", *cube);
    checkMesh(*copy, "Box", *box);
    checkMesh(*copy, "Ball", *ball);
    require(copy->scene.getPrimAtPath("/Ball")->getMeshData() ==
                copy->scene.getPrimAtPath("/Twin")->getMeshData(),
            "lost shared sphere");

    cube->vertices[0].x += 0.4f;
    box->colors.resize(box->vertices.size(), glm::vec3(1, 0, 0));
    ball->uvs[0].x = 0.25f;
    text = SceneArchive::write(doc.resources, doc.upAxis, doc.metersPerUnit);
    require(text.find("type: Cube") == std::string::npos &&
                text.find("type: Box") == std::string::npos &&
                text.find("type: Sphere") == std::string::npos,
            "used stale recipe");
    copy = SceneArchive::read(text);
    checkMesh(*copy, "Cube", *cube);
    checkMesh(*copy, "Box", *box);
    checkMesh(*copy, "Ball", *ball);

    const std::string header = "version: 1\nupAxis: Y\nmetersPerUnit: "
                               "1\nscene: {}\nresources:\n  meshes:\n    M: ";
    reject(header + "{type: Sphere, radius: 1, longitudes: 1, latitudes: 9}",
           {}, "resolution");
    reject(
        header +
            "{type: Sphere, radius: 1, longitudes: 999999, latitudes: 999999}",
        {}, "resolution");
    reject(header + "{type: Box, size: [1, 1, 1], vertices: []}", {},
           "vertices");
    reject(header + "{source: body.obj, type: Cube, size: 1}", {}, "type");
}

void checkObj() {
    Fixture fixture;
    const auto initial = fixture.root / "initial";
    const auto moved = fixture.root / "moved";
    fs::create_directories(initial / "meshes");
    const auto path = initial / "meshes" / "quad.obj";
    std::ofstream(initial / "meshes" / "quad.mtl")
        << "newmtl Red\nKd 1 0 0\nnewmtl Blue\nKd 0 0 1\n";
    std::ofstream(path)
        << "mtllib quad.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
        << "usemtl Red\nf 1 2 3\nusemtl Blue\nf 1 3 4\n";
    const auto obj = Asset::loadObjWithMaterials(path.string());
    require(obj.subsets.size() == 2, "missing OBJ fixture subsets");
    SceneDocument doc;
    auto red = std::make_shared<MeshData>(obj.subsets[0].meshData);
    add(doc, "A", red);
    add(doc, "B", std::make_shared<MeshData>(obj.subsets[1].meshData));
    add(doc, "C", red);
    add(doc, "Independent",
        std::make_shared<MeshData>(obj.subsets[1].meshData));
    add(doc, "Whole", std::make_shared<MeshData>(obj.meshData));
    const auto text = SceneArchive::write(doc.resources, doc.upAxis,
                                          doc.metersPerUnit, initial);
    require(text.find("source: meshes/quad.obj") != std::string::npos &&
                text.find("subset: Red") != std::string::npos &&
                text.find("subset: Blue") != std::string::npos &&
                text.find("vertices:") == std::string::npos,
            "wrong OBJ references");

    std::ofstream(initial / "scene.kscene") << text;
    fs::rename(initial, moved);
    std::ifstream file(moved / "scene.kscene");
    const std::string saved(std::istreambuf_iterator<char>(file), {});
    auto copy = SceneArchive::read(saved, moved);
    checkMesh(*copy, "A", *red);
    checkMesh(*copy, "B", obj.subsets[1].meshData);
    checkMesh(*copy, "Whole", obj.meshData);
    require(copy->scene.getPrimAtPath("/A")->getMeshData() ==
                copy->scene.getPrimAtPath("/C")->getMeshData(),
            "lost shared OBJ subset");
    require(copy->scene.getPrimAtPath("/B")->getMeshData() !=
                copy->scene.getPrimAtPath("/Independent")->getMeshData(),
            "merged independent resources from the same file");
    require(text == SceneArchive::write(copy->resources, copy->upAxis,
                                        copy->metersPerUnit, moved),
            "unstable OBJ references");
    auto missing = text;
    missing.replace(missing.find("subset: Red"), 11, "subset: Absent");
    reject(missing, moved, "Absent");
    reject(text, initial, "quad.obj");

    // The original document still points to the old directory.
    const auto embedded = SceneArchive::write(doc.resources, doc.upAxis,
                                              doc.metersPerUnit, moved);
    const auto standalone = SceneArchive::read(embedded);
    checkMesh(*standalone, "A", *red);
    checkMesh(*standalone, "B", obj.subsets[1].meshData);
    checkMesh(*standalone, "Whole", obj.meshData);

    auto edited = copy->scene.getPrimAtPath("/A")->getMeshData();
    edited->vertices[0].z = 1;
    auto independent = copy->scene.getPrimAtPath("/Independent")->getMeshData();
    independent->tangents.at(0).w += 0.25f;
    auto whole = copy->scene.getPrimAtPath("/Whole")->getMeshData();
    std::swap(whole->indices.at(0), whole->indices.at(2));
    const auto changed = SceneArchive::write(copy->resources, copy->upAxis,
                                             copy->metersPerUnit, moved);
    require(changed.find("subset: Red") == std::string::npos &&
                changed.find("subset: Blue") != std::string::npos,
            "lost OBJ subset edit");
    const auto restored = SceneArchive::read(changed, moved);
    checkMesh(*restored, "A", *edited);
    checkMesh(*restored, "B", obj.subsets[1].meshData);
    checkMesh(*restored, "Independent", *independent);
    checkMesh(*restored, "Whole", *whole);
}
} // namespace

int main() {
    checkPrimitives();
    checkObj();
    std::cout << "PASS: scene mesh sources\n";
}
