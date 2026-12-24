// Exercise linked editing without a renderer or Python USD bindings.
#include "engine/scene/usd/usd_scene_data.hpp"
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdGeom/imageable.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>

using namespace KE::Scene;
using namespace pxr;
namespace fs = std::filesystem;
namespace usd = KE::Scene::USDSceneIO;

namespace {
void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

struct Fixture {
    fs::path root =
        fs::temp_directory_path() /
        ("ke_layer_" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()));

    Fixture() {
        require(fs::create_directory(root), "Cannot create fixture");
        std::ofstream(root / "part.usda") << R"(#usda 1.0
def Mesh "Part" {
    point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0,1,2]
    uniform token subdivisionScheme = "none"
}
)";
    }
    ~Fixture() {
        std::error_code error;
        fs::remove_all(root, error);
    }
};

std::string bytes(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    require(bool(file), "Missing fixture");
    return {std::istreambuf_iterator<char>(file), {}};
}

void check(const fs::path& file, const TfToken& axis, double units) {
    {
        const auto base = SdfLayer::CreateAnonymous("base.usda");
        require(base->ImportFromString(R"(#usda 1.0
(
    defaultPrim = "World"
    startTimeCode = 2
    endTimeCode = 10
    timeCodesPerSecond = 48
)
def Xform "World" {
    custom int KE:sceneVersion = 1
    def Xform "Rig" {
        double3 xformOp:translate = (10,0,0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Camera "Lens" {
            custom string KE:originalName = "Main Camera"
            double3 xformOp:translate = (2,3.123456789,4)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }
    }
    def Mesh "Shape" (references = @./part.usda@</Part>) {}
    def Xform "Stack" {
        double3 xformOp:translate = (1,2,3)
        float3 xformOp:scale = (2,3,4)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }
    def Xform "Matrix" {
        matrix4d xformOp:transform = ((1.123456789,0,0,0),(0,1,0,0),(0,0,1,0),(1,2,3,1))
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }
    def Xform "Hidden" {
        token visibility = "invisible"
        def Cube "Child" {}
    }
    def Xform "Off" (active = false) {
        def Cube "Child" {}
    }
}
)"),
                "Cannot create stage");
        const auto root = SdfPath::AbsoluteRootPath();
        base->SetField(root, UsdGeomTokens->metersPerUnit, units);
        base->SetField(root, UsdGeomTokens->upAxis, axis);
        require(base->Export(file.string()), "Cannot write fixture");
    }

    const auto part = file.parent_path() / "part.usda";
    const auto original = bytes(file), dependency = bytes(part);
    const std::string camera = "/Rig/Main Camera";
    const auto verify = [&](SceneDocument& doc, bool edited) {
        auto* lens = doc.scene.getPrimAtPath(camera);
        auto* mesh = doc.scene.getPrimAtPath("/Shape");
        const float x = 2 + (edited ? 1 / units : 0);
        require(lens && lens->computeLocalMatrix()[3].x == x &&
                    lens->computeWorldMatrix()[3].x == x + 10,
                "Camera space");
        require(mesh && mesh->getMeshData() && mesh->isActive() &&
                    mesh->isVisibleInHierarchy() != edited,
                "Mesh state");
        require(!doc.scene.getPrimAtPath("/Off/Child")->isActiveInHierarchy() &&
                    !doc.scene.getPrimAtPath("/Hidden/Child")
                         ->isVisibleInHierarchy(),
                "Inactive or hidden descendants");
    };

    std::string text;
    {
        auto first = usd::readLinked(file);
        auto other = usd::readLinked(file);
        auto& link = *first->usd;
        const auto empty = usd::capture(link);
        require(link.stage->GetSessionLayer()->IsEmpty(),
                "Import leaked edits");
        require(!link.stage->GetPrimAtPath(SdfPath("/World/Off")).IsActive(),
                "Temporary activation persisted");
        auto local = first->scene.getPrimAtPath(camera)->computeLocalMatrix();
        local[3].x += 1 / units;
        const auto move = usd::editTransform(link, camera, local, {});
        require(move.translation && move.translation->y == 3.123456789,
                "Unedited translation lost precision");
        auto* matrix = first->scene.getPrimAtPath("/Matrix");
        auto pose = matrix->computeLocalMatrix();
        pose[3].x = 12;
        const auto shift = usd::editTransform(link, "/Matrix", pose, {});
        require(shift.transform && (*shift.transform)[0][0] == 1.123456789,
                "Unedited basis lost precision");
        auto stack = first->scene.getPrimAtPath("/Stack")->computeLocalMatrix();
        stack[3].x = 9;
        const auto offset = usd::editTransform(link, "/Stack", stack, {});
        usd::apply(link, {{"/Stack", {}, offset}, {"/Matrix", {}, shift}});
        auto changed = usd::readLinked(file, usd::capture(link));
        require(
            changed->scene.getPrimAtPath("/Stack")->computeLocalMatrix() ==
                    stack &&
                changed->scene.getPrimAtPath("/Matrix")->computeLocalMatrix() ==
                    pose,
            "Transform stack changed on reopen");
        usd::apply(link, {{"/Stack", offset, {}}, {"/Matrix", shift, {}}});
        require(usd::capture(link) == empty,
                "Undo retained a matrix or op order");
        usd::Opinions hide;
        hide.visible = false;
        usd::apply(link, {{camera, {}, move}, {"/Shape", {}, hide}});
        text = usd::capture(link);
        require(text.find("Lens") != std::string::npos &&
                    text.find("points") == std::string::npos &&
                    text.find("Material") == std::string::npos &&
                    text.find("Preview") == std::string::npos,
                "Unexpected edit payload");
        verify(*other, false);
        require(usd::capture(*other->usd) == empty, "Shared edit layer");
        usd::apply(link, {{camera, move, {}}, {"/Shape", hide, {}}});
        require(usd::capture(link) == empty, "Undo retained an override");
    }
    auto reopened = usd::readLinked(file, text);
    verify(*reopened, true);
    auto clean = usd::read(file);
    verify(*clean, false);

    const auto output =
        file.parent_path() / (file.filename().string() + ".layout.usda");
    std::ofstream(output) << usd::exportLayer(*reopened->usd, output);
    const auto stage = UsdStage::Open(output.string());
    require(stage && stage->GetCompositionErrors().empty() &&
                stage->GetDefaultPrim().GetName() == TfToken("World") &&
                UsdGeomGetStageUpAxis(stage) == axis &&
                UsdGeomGetStageMetersPerUnit(stage) == units &&
                stage->GetStartTimeCode() == 2 &&
                stage->GetEndTimeCode() == 10 &&
                stage->GetTimeCodesPerSecond() == 48,
            "Export metadata");
    const auto lens = stage->GetPrimAtPath(SdfPath("/World/Rig/Lens"));
    require(UsdGeomXformCache().GetLocalToWorldTransform(lens)[3][0] ==
                    12 + 1 / units &&
                UsdGeomImageable(stage->GetPrimAtPath(SdfPath("/World/Shape")))
                        .ComputeVisibility() == UsdGeomTokens->invisible,
            "Exported layout");
    require(bytes(file) == original && bytes(part) == dependency,
            "Source changed");
}
} // namespace

int main() try {
    Fixture fixture;
    check(fixture.root / "cm.usda", UsdGeomTokens->y, 0.01);
    check(fixture.root / "cm.usdc", UsdGeomTokens->y, 0.01);
    check(fixture.root / "meters.usda", UsdGeomTokens->z, 1);
    std::cout << "PASS: linked USD layer round trip\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
