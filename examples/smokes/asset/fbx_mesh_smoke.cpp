#include "asset/fbx_loader.hpp"
#include "engine/core/tasks/background_tasks.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

// Two triangles share an edge and UVs but have opposite bitangent signs.
constexpr char Model[] = R"(; FBX 7.4.0 project file
FBXHeaderExtension: {
 FBXHeaderVersion: 1003
 FBXVersion: 7400
}
GlobalSettings: {
 Properties70: {
  P: "UpAxis", "int", "Integer", "",1
  P: "FrontAxis", "int", "Integer", "",2
  P: "CoordAxis", "int", "Integer", "",0
  P: "UnitScaleFactor", "double", "Number", "",1
 }
}
Objects: {
 Geometry: 1, "Geometry::Fold", "Mesh" {
  Vertices: *12 { a: 0,0,0,1,0,0,0,1,1,0,-1,-1 }
  PolygonVertexIndex: *6 { a: 0,1,-3,1,0,-4 }
  LayerElementNormal: 0 {
   MappingInformationType: "ByPolygonVertex"
   ReferenceInformationType: "Direct"
   Normals: *18 { a: 0,-1,1,0,-1,1,0,-1,1,0,-1,1,0,-1,1,0,-1,1 }
  }
  LayerElementUV: 0 {
   MappingInformationType: "ByPolygonVertex"
   ReferenceInformationType: "Direct"
   UV: *12 { a: 0,0,1,0,0,1,1,0,0,0,0,1 }
  }
  LayerElementTangent: 0 {
   MappingInformationType: "ByPolygonVertex"
   ReferenceInformationType: "Direct"
   Tangents: *18 { a: 1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0 }
  }
  LayerElementBinormal: 0 {
   MappingInformationType: "ByPolygonVertex"
   ReferenceInformationType: "Direct"
   Binormals: *18 { a: 0,1,1,0,1,1,0,1,1,0,-1,-1,0,-1,-1,0,-1,-1 }
  }
  Layer: 0 {
   LayerElement: { Type: "LayerElementUV"
    TypedIndex: 0 }
   LayerElement: { Type: "LayerElementTangent"
    TypedIndex: 0 }
   LayerElement: { Type: "LayerElementBinormal"
    TypedIndex: 0 }
  }
 }
 Model: 2, "Model::Fold", "Mesh" {
  Properties70: {
   P: "Lcl Translation", "Lcl Translation", "", "A",10,0,0
   P: "Lcl Rotation", "Lcl Rotation", "", "A",0,0,90
   P: "Lcl Scaling", "Lcl Scaling", "", "A",-2,3,1
   P: "GeometricTranslation", "Vector3D", "Vector", "",1,0,0
  }
 }
 Model: 3, "Model::Parent", "Null" {
  Properties70: {
   P: "Lcl Translation", "Lcl Translation", "", "A",100,0,0
  }
 }
}
Connections: {
 C: "OO",1,2
 C: "OO",2,3
 C: "OO",3,0
}
)";

void checkMesh(const KE::Scene::MeshData& mesh, float firstSign) {
    require(mesh.indices.size() == 6 && mesh.vertices.size() == 6,
            "Opposite tangent signs must split shared vertices");
    require(mesh.normals.size() == 6 && mesh.tangents.size() == 6,
            "Missing tangent frame");
    const auto near = [](glm::vec3 a, glm::vec3 b) {
        return glm::length(a - b) < 1e-5f;
    };
    require(near(mesh.vertices[0], {1.10f, -0.02f, 0.0f}) &&
                near(mesh.vertices[2], {1.07f, -0.02f, 0.01f}),
            "Parent, node, geometry and unit transforms must apply once");
    for (size_t i = 0; i < 6; i += 3) {
        const auto a = mesh.vertices.at(mesh.indices[i]);
        const auto b = mesh.vertices.at(mesh.indices[i + 1]);
        const auto c = mesh.vertices.at(mesh.indices[i + 2]);
        const auto normal = glm::normalize(glm::cross(b - a, c - a));
        require(near(normal, glm::normalize(glm::vec3(1, 0, 3))),
                "Reflection must preserve front faces");
        for (size_t j = i; j < i + 3; ++j) {
            const auto index = mesh.indices[j];
            const auto t = mesh.tangents[index];
            require(near(mesh.normals[index], normal),
                    "Wrong normal transform");
            require(near(glm::vec3(t), {0, -1, 0}) &&
                        t.w == (i == 0 ? firstSign : -firstSign),
                    "Wrong tangent or reflected bitangent sign");
        }
    }
}
} // namespace

int main() {
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() /
                      ("kang_fbx_mesh_" + std::to_string(stamp) + ".fbx");
    try {
        KE::BackgroundTasks tasks(2);
        auto check = [&](const std::string& source, float firstSign) {
            std::ofstream(path) << source;
            auto pending =
                KE::Asset::FBXLoader::loadMeshesAsync(tasks, path.string());
            const auto meshes = KE::Asset::FBXLoader::loadMeshes(path.string());
            require(meshes.size() == 1, "Expected a single static mesh");
            checkMesh(meshes.front().meshData, firstSign);
            pending->wait();
            const auto loaded = pending->result();
            require(loaded && loaded->size() == 1, "Missing async static mesh");
            checkMesh(loaded->front().meshData, firstSign);
            const auto parts =
                KE::Asset::FBXLoader::loadSkinnedMeshes(path.string());
            require(parts.size() == 1, "Expected one unskinned part");
            checkMesh(parts.front().skinnedMeshData.mesh, firstSign);
        };
        check(Model, -1.0f);
        const auto zUp = KE::Asset::FBXLoader::loadMeshes(
            path.string(), std::nullopt, KE::UpAxis::Z);
        const auto& mesh = zUp.at(0).meshData;
        require(glm::length(mesh.vertices.at(2) -
                            glm::vec3(1.07f, -0.01f, -0.02f)) < 1e-5f,
                "Z-up conversion must include parent and geometry transforms");
        require(glm::length(mesh.tangents.at(0) - glm::vec4(0, 0, -1, -1)) <
                    1e-5f,
                "Z-up conversion must preserve the reflected tangent frame");

        // Without an authored frame, MikkTSpace still needs a UV seam.
        std::string generated = Model;
        const auto start = generated.find("  LayerElementTangent:");
        generated.erase(start, generated.find("  Layer:") - start);
        check(generated, -1.0f);

        // Explicit signs override UV orientation when no bitangent is given.
        std::string authored = Model;
        const auto binormal = authored.find("  LayerElementBinormal:");
        authored.erase(binormal, authored.find("  Layer:") - binormal);
        authored.insert(authored.find("  }", authored.find("Tangents:")),
                        "   TangentsW: *6 { a: -1,-1,-1,1,1,1 }\n");
        check(authored, 1.0f);
        std::filesystem::remove(path);
    } catch (const std::exception& error) {
        std::filesystem::remove(path);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
