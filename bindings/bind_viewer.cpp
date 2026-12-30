///
/// Application, UI, and input Python bindings
///

#include "../src/kangEngine.hpp"
#include "animation/rotation_degrees.hpp"
#include "animation/skeleton_motion.hpp"
#include "../src/engine/graphics/backend/graphics_factory.hpp"
#include "../src/engine/graphics/material/material.hpp"
#include "../src/engine/graphics/material/colors.hpp"
#include "engine/graphics/material/phongMaterials.hpp"
#include "engine/core/tasks/background_tasks.hpp"
#include "engine/core/ui/file_dialog.hpp"
#include "engine/core/ui/base_panel.hpp"
#include "engine/core/ui/workflow_widgets.hpp"
#include "engine/core/ui/preferences.hpp"
#include "engine/core/ui/collider_lines.hpp"
#include "engine/core/ui/renderer_widgets.hpp"
#include "engine/core/ui/scene_widgets.hpp"
#include "engine/core/ui/imgui_rhi_renderer.hpp"
#include "py_array_view.hpp"
#include "py_render_image.hpp"
#include "py_render_backend.hpp"
#include "py_texture_source.hpp"
#include "engine/graphics/renderer/render_backend/native/native_render_extension.hpp"
#include "engine/scene/component/render_component.hpp"
#include "engine/scene/component/camera_component.hpp"
#include "engine/scene/component/light_component.hpp"
#include "engine/scene/component/rigid_body_component.hpp"
#include "engine/scene/component/mesh_component.hpp"
#include "geometry/primitive_mesh.hpp"
#include "engine/scene/component/transform_component.hpp"
#include "engine/scene/io/scene_document.hpp"
#include "engine/scene/usd/usd_scene_io.hpp"
#include "utils/coordinate_system.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <algorithm>
#include <array>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <optional>
#include <unordered_set>

namespace py = pybind11;
using namespace KE;

namespace {
// Validate caller-owned destinations once, without coercion or temporary arrays.
struct CameraOutputs {
    size_t count;
    int width = 0, height = 0;
    bool withAlpha = false;
    CameraCudaStream cuda;
    py::object torch, stream;

    template <class T>
    T* get(const py::object& output, const char* name, const char* dtype, int channels) {
        if (output.is_none())
            return nullptr;
        const bool host = py::isinstance<py::array>(output);
        if (width && host == bool(cuda))
            throw py::type_error("Camera outputs must be all NumPy or all CUDA tensors");
        T* data;
        py::ssize_t shape[4]{};
        const int rank = channels == 1 ? 3 : 4;
        if (host) {
            using Array = py::array_t<T, py::array::c_style>;
            if (!Array::check_(output))
                throw py::type_error(std::string(name) + " must be C-contiguous " + dtype);
            auto array = py::reinterpret_borrow<Array>(output);
            if (array.ndim() != rank)
                throw std::invalid_argument(std::string("Invalid camera output rank for ") + name);
            std::copy_n(array.shape(), rank, shape);
            data = array.mutable_data();
        } else {
            if (!torch)
                torch = py::module_::import("torch");
            if (!py::isinstance(output, torch.attr("Tensor")) ||
                !output.attr("is_cuda").cast<bool>() ||
                !output.attr("dtype").is(torch.attr(dtype)) ||
                !output.attr("is_contiguous")().cast<bool>())
                throw py::type_error(std::string(name) + " must be a contiguous CUDA " + dtype + " tensor");
            if (output.attr("requires_grad").cast<bool>() || output.attr("is_neg")().cast<bool>())
                throw std::invalid_argument("Camera outputs require writable tensors without gradients or negation");
            const auto dims = output.attr("shape").cast<py::tuple>();
            if (py::len(dims) != size_t(rank))
                throw std::invalid_argument(std::string("Invalid camera output rank for ") + name);
            for (int i = 0; i < rank; ++i)
                shape[i] = dims[i].cast<py::ssize_t>();
            const int device = output.attr("get_device")().cast<int>();
            if (!stream) {
                stream = torch.attr("cuda").attr("current_stream")(device);
                cuda = {device, stream.attr("cuda_stream").cast<uint64_t>()};
            } else if (cuda.deviceId != device) {
                throw std::invalid_argument("Camera tensors must use one CUDA device");
            }
            data = reinterpret_cast<T*>(output.attr("data_ptr")().cast<uintptr_t>());
            // Retain allocator ownership until all writes on this stream finish.
            output.attr("record_stream")(stream);
        }
        if (channels == 4) {
            withAlpha = shape[3] == 4;
            channels = withAlpha ? 4 : 3;
        }
        if ((rank == 4 && shape[3] != channels) || size_t(shape[0]) != count ||
            shape[1] <= 0 || shape[1] > INT_MAX || shape[2] <= 0 || shape[2] > INT_MAX ||
            (width && (width != shape[2] || height != shape[1])))
            throw std::invalid_argument(std::string("Invalid camera output shape for ") + name);
        width = int(shape[2]);
        height = int(shape[1]);
        if (!data || uintptr_t(data) % alignof(T))
            throw std::invalid_argument(std::string("Invalid camera output pointer for ") + name);
        return data;
    }
};
} // namespace

// Trampoline class for App - allows Python to override virtual methods
class PyApp : public App {
    // Look up borrowed views without creating new Python wrappers.
    static py::handle borrowedView(const void* ptr,
                                   const std::type_info& type) {
        const auto* info = py::detail::get_type_info(type);
        return py::detail::get_object_handle(ptr, info);
    }

    static void retainView(const void* ptr, const std::type_info& type,
                           py::handle owner) {
        if (auto wrapper = borrowedView(ptr, type))
            py::detail::keep_alive_impl(wrapper, owner);
    }

    static void retainPrims(Scene::Prim* prim, py::handle owner) {
        retainView(prim, typeid(Scene::Prim), owner);
        prim->forEachChild([&](auto& child) { retainPrims(&child, owner); });
    }

    bool isTextureBorrowed(const Backend::Texture* texture) const override {
        py::gil_scoped_acquire gil;
        return bool(borrowedView(texture, typeid(Backend::Texture)));
    }

  public:
    using App::App;

    static void setEditorSubtree(App& app, const std::shared_ptr<EditorSubtree>& tree,
                                 bool present) {
        app.setSubtreePresent(*tree, present);
        if (tree->root)
            retainPrims(tree->root.get(), py::cast(tree));
    }

    std::string sceneOpenWarning() const override {
        py::gil_scoped_acquire gil;
        if (auto warning = py::get_override(this, "_scene_open_warning"))
            return warning().cast<std::string>();
        return {};
    }

    void onSceneReplaced(const std::shared_ptr<Scene::SceneBackend>& previous,
                         const Scene::SceneDocument* document) override {
        py::gil_scoped_acquire gil;

        // A borrowed Python wrapper can outlive the scene currently in the App.
        using Owner = std::shared_ptr<Scene::SceneBackend>;
        py::capsule owner(new Owner(previous), [](void* value) {
            delete static_cast<Owner*>(value);
        });
        retainView(previous.get(), typeid(Scene::SceneBackend), owner);
        retainPrims(previous->getRootPrim(), owner);
        if (document)
            for (const auto& material : document->materials)
                retainView(material.get(), typeid(*material), owner);

        if (auto reset = py::get_override(this, "_on_scene_replaced"))
            reset(_upAxis);
    }

    void setup() override { PYBIND11_OVERRIDE_PURE(void, App, setup); }
    void preUpdate() override {
        PYBIND11_OVERRIDE_NAME(void, App, "pre_update", preUpdate);
    }
    void fixedUpdate(double fixedDt) override {
        PYBIND11_OVERRIDE_NAME(void, App, "fixed_update", fixedUpdate, fixedDt);
    }
    void preRender() override {
        PYBIND11_OVERRIDE_NAME(void, App, "pre_render", preRender);
    }
    void render() override { PYBIND11_OVERRIDE_PURE(void, App, render); }
    void postRender() override {
        PYBIND11_OVERRIDE_NAME(void, App, "post_render", postRender);
    }
    void onFrameStartedInternal() override {
        PYBIND11_OVERRIDE_NAME(void, App, "_on_frame_started_internal",
                               onFrameStartedInternal);
    }
    void onFrameRenderedInternal() override {
        PYBIND11_OVERRIDE_NAME(void, App, "_on_frame_rendered_internal",
                               onFrameRenderedInternal);
    }
    void onRayPicked(const RayPickResult& result) override {
        PYBIND11_OVERRIDE_NAME(void, App, "on_ray_picked", onRayPicked, result);
    }
    void onRayPickHover(const RayPickResult& result) override {
        PYBIND11_OVERRIDE_NAME(void, App, "on_ray_pick_hover", onRayPickHover,
                               result);
    }
    void onForceDragBegin(const RayPickResult& result,
                          const glm::vec3& target) override {
        PYBIND11_OVERRIDE_NAME(void, App, "on_force_drag_begin",
                               onForceDragBegin, result, target);
    }
    void onForceDragUpdate(const RayPickResult& result,
                           const glm::vec3& target) override {
        PYBIND11_OVERRIDE_NAME(void, App, "on_force_drag_update",
                               onForceDragUpdate, result, target);
    }
    void onForceDragEnd() override {
        PYBIND11_OVERRIDE_NAME(void, App, "on_force_drag_end", onForceDragEnd);
    }
};

// The Python runtime exists only between Play/Step and Stop. Bind the
// inspector to the same session so it cannot outlive a replaced scene.
class PyPhysicsPreview final : public Scene::ScenePhysicsPreview::Session {
  public:
    PyPhysicsPreview(App& app, py::object runtime)
        : _app(app), _runtime(std::move(runtime)) {}

    void start() {
        _runtime.attr("sync_after_simulation")();
        auto& display = _app._colliders;
        display.clearInspection();
        display.hasForce = _runtime.attr("has_contact_forces").cast<bool>();
        display.readMotion = [this](const Scene::Prim& prim) {
            py::gil_scoped_acquire gil;
            return _runtime.attr("_inspection_motion")(
                py::cast(&prim, py::return_value_policy::reference))
                .cast<std::optional<Scene::BodyMotion>>();
        };
        display.readContacts = [this](SceneColliders& state, bool velocities) {
            py::gil_scoped_acquire gil;
            auto rows = _runtime.attr("_inspection_contacts")(velocities)
                            .cast<FloatArray>();
            if (rows.ndim() != 2 || rows.shape(1) != 13)
                throw py::value_error("Expected contact data [N, 13]");
            // World position, normal, force, separation and relative velocity.
            state.points.resize(rows.shape(0));
            for (size_t i = 0; i < state.points.size(); ++i) {
                const auto* p = rows.data() + 13 * i;
                state.points[i] = {{p[0], p[1], p[2]}, {p[3], p[4], p[5]},
                                   {p[6], p[7], p[8]}, {p[10], p[11], p[12]}, p[9]};
            }
        };
    }

    ~PyPhysicsPreview() override {
        auto& display = _app._colliders;
        display.readMotion = {};
        display.readContacts = {};
        display.hasForce = true;
        display.clearInspection();
        py::gil_scoped_acquire gil;
        try {
            _runtime.attr("release")();
        } catch (py::error_already_set& e) {
            e.discard_as_unraisable("Releasing scene physics preview");
        }
        _runtime = {};
    }

    bool advance(int steps) override {
        py::gil_scoped_acquire gil;
        return _runtime.attr("advance")(steps).cast<bool>();
    }
    void reset() override {
        py::gil_scoped_acquire gil;
        _runtime.attr("reset")();
    }
    void beginDrag(const RayPickResult& pick, glm::vec3 origin) override {
        py::gil_scoped_acquire gil;
        _runtime.attr("begin_drag")(origin, pick.position);
    }
    void updateDrag(glm::vec3 target, glm::vec3 origin) override {
        py::gil_scoped_acquire gil;
        _runtime.attr("update_drag")(origin, target);
    }
    void endDrag() override {
        py::gil_scoped_acquire gil;
        _runtime.attr("end_drag")();
    }

  private:
    App& _app;
    py::object _runtime;
};

// TODO: Share clip data access with MotionSequencerPanel::MotionSequence while retaining nonzero frame origins.
class SingleMotionSequence : public UI::SequenceInterface {
  public:
    SingleMotionSequence(int frameMin, int frameMax, const std::string& label)
        : _frameMin(frameMin), _frameMax(frameMax), _label(label),
          _start(frameMin), _end(frameMax) {}

    int GetFrameMin() const override { return _frameMin; }
    int GetFrameMax() const override { return _frameMax; }
    int GetItemCount() const override { return 1; }
    const char* GetItemLabel(int) const override { return _label.c_str(); }
    const char* GetCollapseFmt() const override { return "%d Frames"; }

    void Get(int, int** start, int** end, int* type,
             unsigned int* color) override {
        if (start)
            *start = &_start;
        if (end)
            *end = &_end;
        if (type)
            *type = 0;
        if (color)
            *color = editorTheme().trackColor(0);
    }

  private:
    int _frameMin = 0;
    int _frameMax = 0;
    std::string _label;
    int _start = 0;
    int _end = 0;
};

// App callbacks still run with hidden UI. A window can have an idle context,
// while a headless renderer may have no ImGui context at all.
static bool hasImGuiFrame() {
    return GImGui && GImGui->WithinFrameScope;
}

void bind_imgui(py::module& m) {
    py::module imgui =
        m.def_submodule("imgui", "Small Dear ImGui wrapper for Python apps");
    py::class_<RendererWidgets::RenderResultView>(imgui, "_RenderResultView")
        .def(py::init<>())
        .def("select", &RendererWidgets::RenderResultView::select)
        .def("draw", &RendererWidgets::RenderResultView::draw);

    imgui.attr("WindowFlags_None") =
        py::int_(static_cast<int>(ImGuiWindowFlags_None));
    imgui.attr("WindowFlags_NoTitleBar") =
        py::int_(static_cast<int>(ImGuiWindowFlags_NoTitleBar));
    imgui.attr("WindowFlags_NoBackground") =
        py::int_(static_cast<int>(ImGuiWindowFlags_NoBackground));
    imgui.attr("WindowFlags_NoResize") =
        py::int_(static_cast<int>(ImGuiWindowFlags_NoResize));
    imgui.attr("WindowFlags_NoMove") =
        py::int_(static_cast<int>(ImGuiWindowFlags_NoMove));
    imgui.attr("WindowFlags_NoScrollbar") =
        py::int_(static_cast<int>(ImGuiWindowFlags_NoScrollbar));
    imgui.attr("WindowFlags_NoInputs") =
        py::int_(static_cast<int>(ImGuiWindowFlags_NoInputs));
    imgui.attr("WindowFlags_HorizontalScrollbar") =
        py::int_(static_cast<int>(ImGuiWindowFlags_HorizontalScrollbar));
    imgui.attr("WindowFlags_AlwaysVerticalScrollbar") =
        py::int_(static_cast<int>(ImGuiWindowFlags_AlwaysVerticalScrollbar));
    imgui.def(
        "begin",
        [](const std::string& name, int flags) {
            return hasImGuiFrame() &&
                   ImGui::Begin(name.c_str(), nullptr,
                                static_cast<ImGuiWindowFlags>(flags));
        },
        py::arg("name"), py::arg("flags") = 0);
    imgui.def("_begin_graph_editor", []() {
        if (!hasImGuiFrame())
            return false;
        const auto* viewport = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(viewport->WorkPos);
        ImGui::SetNextWindowSize(viewport->WorkSize);
        ImGui::SetNextWindowBgAlpha(1.f);
        const bool visible = ImGui::Begin("##GraphEditor", nullptr, ImGuiWindowFlags_NoDecoration |
                            ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoDocking |
                            ImGuiWindowFlags_NoSavedSettings);
        // The full window has room for looser spacing than a docked timeline.
        const auto& style = ImGui::GetStyle();
        const float gap = ImGui::GetFontSize() * 0.5f;
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(style.ItemSpacing.x, gap));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(gap, gap * 0.5f));
        return visible;
    });
    imgui.def("_end_graph_editor", []() {
        if (hasImGuiFrame()) {
            ImGui::PopStyleVar(2);
            ImGui::End();
        }
    });
    imgui.def("end", []() {
        if (hasImGuiFrame())
            ImGui::End();
    });
    imgui.def("collapsing_header", [](const std::string& label) {
        return hasImGuiFrame() && ImGui::CollapsingHeader(label.c_str());
    }, py::arg("label"));
    imgui.def("_section", [](const std::string& label, bool align) {
        if (hasImGuiFrame())
            EditorWidgets::section(label.c_str(), align);
    }, py::arg("label"), py::kw_only(), py::arg("align") = false);
    imgui.def("_editor_brand", []() { return hasImGuiFrame() && editorTheme().brand; });
    py::dict projectFiles;
    for (const auto& item : projectFileMenu)
        projectFiles[item.action] = item.title;
    imgui.attr("_project_file_items") = projectFiles;
    imgui.def("_motion_legend_width", []() {
        if (!hasImGuiFrame())
            return 0.f;
        const float width = ImGui::GetContentRegionAvail().x / panelScale();
        return width > 4 * 96.f ? std::min(width * .25f, BrandStyle::toolWidth - BrandStyle::padding) : 0.f;
    });
    imgui.def("_editor_disclosure", [](const char* label, const char* detail, bool open, bool secondary) {
        return hasImGuiFrame() && EditorWidgets::disclosure(label, detail, open, secondary);
    }, py::arg("label"), py::arg("detail") = "", py::arg("open") = false, py::arg("secondary") = false);
    imgui.def("_motion_header", [](const char* title, const char* detail, const char* badge,
                                  bool joint, bool dirty, bool model) {
        using Icon = EditorWidgets::Icon;
        const auto icon = model ? Icon::Link : joint ? Icon::Person : Icon::Motion;
        if (hasImGuiFrame())
            EditorWidgets::motionHeader(title, detail, badge, icon, dirty);
    }, py::arg("title"), py::arg("detail"), py::arg("badge"),
       py::kw_only(), py::arg("joint") = false, py::arg("dirty") = false, py::arg("model") = false);
    imgui.def("_motion_list_header", []() {
        return hasImGuiFrame() && EditorWidgets::motionListHeader();
    });
    imgui.def("_motion_asset", [](const char* id, const char* name, const char* detail,
                                  bool visible, bool selected, const char* path, bool skeletal, int track) {
        using Icon = EditorWidgets::Icon;
        const auto icon = skeletal ? Icon::Person : Icon::Link;
        bool toggle = false;
        const bool pressed = hasImGuiFrame() && EditorWidgets::motionAsset(id, name, detail, icon,
            visible ? Icon::Eye : Icon::Hidden,
            visible && editorTheme().brand ? editorTheme().motionColor(track) :
                ImGui::GetStyleColorVec4(visible ? ImGuiCol_CheckMark : ImGuiCol_TextDisabled),
            path, selected, &toggle);
        return std::make_pair(pressed, toggle);
    });
    imgui.def("_review_opacity", [](const char* id, float opacity, bool visible) {
        if (!hasImGuiFrame())
            return opacity;
        ImGui::PushID(id);
        ImGui::BeginDisabled(!visible);
        EditorWidgets::fieldLabel("Opacity", 5.f * ImGui::GetFontSize());
        ImGui::SetNextItemWidth(-1.f);
        float percent = 100.f * opacity;
        if (ImGui::SliderFloat("##opacity", &percent, 1.f, 100.f, "%.0f%%", ImGuiSliderFlags_AlwaysClamp))
            opacity = percent * .01f;
        ImGui::EndDisabled();
        ImGui::PopID();
        return opacity;
    });
    imgui.def("_retarget_input", [](const char* key, const char* action, const char* name,
                                    const char* detail, bool target, bool robot) {
        using Icon = EditorWidgets::Icon;
        return hasImGuiFrame() && EditorWidgets::motionAsset(key, name, detail,
            robot ? Icon::Link : Icon::Person, Icon::Folder,
            target ? editorTheme().warning : editorTheme().primary, action);
    });
    imgui.def("_retarget_target", [](const char* name, const char* owner, bool selected) {
        return hasImGuiFrame() && EditorWidgets::targetRow(name, owner, selected);
    });
    imgui.def("_clip_rows", [](int count, int reveal, const py::function& draw) {
        if (!hasImGuiFrame())
            return;
        ImGuiListClipper clipper;
        clipper.Begin(count);
        if (reveal >= 0 && reveal < count)
            clipper.IncludeItemByIndex(reveal);
        while (clipper.Step())
            draw(clipper.DisplayStart, clipper.DisplayEnd);
    });
    imgui.def("_reveal_item", []() {
        if (hasImGuiFrame() && !ImGui::IsItemVisible())
            ImGui::SetScrollHereY();
    });
    imgui.def("_editor_search", [](const char* hint, const std::string& value) {
        if (!hasImGuiFrame())
            return value;
        char buffer[4096];
        ImStrncpy(buffer, value.c_str(), IM_ARRAYSIZE(buffer));
        ImGui::PushID(hint);
        ImGui::SetNextItemWidth(-1);
        const bool changed = ImGui::InputTextWithHint("##search", hint, buffer, IM_ARRAYSIZE(buffer));
        ImGui::PopID();
        return changed ? std::string(buffer) : value;
    });
    imgui.def("_action_row", [](const char* label, std::string_view icon, const char* tooltip) {
        using Icon = EditorWidgets::Icon;
        const auto glyph = icon == "frame" ? Icon::Frame : icon == "camera" ? Icon::Camera :
                           icon == "folder" ? Icon::Folder : Icon::Edit;
        return hasImGuiFrame() && EditorWidgets::actionRow(label, glyph, tooltip);
    });
    imgui.attr("_editor_icons") = py::dict(
        py::arg("previous") = ICON_FA_BACKWARD_STEP, py::arg("next") = ICON_FA_FORWARD_STEP,
        py::arg("undo") = ICON_FA_ARROW_ROTATE_LEFT, py::arg("redo") = ICON_FA_ARROW_ROTATE_RIGHT,
        py::arg("copy") = ICON_FA_COPY, py::arg("paste") = ICON_FA_PASTE,
        py::arg("duplicate") = ICON_FA_CLONE);
    using MotionIcon = EditorWidgets::Icon;
    py::enum_<MotionIcon>(imgui, "_MotionIcon")
        .value("camera", MotionIcon::Camera).value("light", MotionIcon::Light)
        .value("cube", MotionIcon::Cube).value("bolt", MotionIcon::Bolt)
        .value("sphere", MotionIcon::Sphere).value("stairs", MotionIcon::Stairs)
        .value("floor", MotionIcon::Floor)
        .value("retarget", MotionIcon::Retarget).value("motion", MotionIcon::Motion)
        .value("target", MotionIcon::Target).value("rotate", MotionIcon::Rotate)
        .value("move", MotionIcon::Axes).value("key", MotionIcon::Key)
        .value("channels", MotionIcon::Channels).value("curve", MotionIcon::Curve)
        .value("pin", MotionIcon::Pin).value("add_key", MotionIcon::KeyAdd);
    imgui.def("_editor_option", [](const char* label, bool value) {
        if (hasImGuiFrame())
            EditorWidgets::option(label, &value);
        return value;
    });
    imgui.def("_editor_header", [](const char* title, const char* detail,
                                   const char* badge, MotionIcon icon) {
        if (hasImGuiFrame())
            EditorWidgets::motionHeader(title, detail, badge, icon, false);
    });
    imgui.def("_editor_button", [](const char* label, const char* tone, bool wide,
                                   const char* tooltip, float width, const char* icon,
                                   std::optional<MotionIcon> symbol) {
        if (!hasImGuiFrame())
            return false;
        if (symbol || !icon)
            return EditorWidgets::button(label, tone, wide ? -1.f : width, tooltip, symbol);
        ImGui::PushID(label);
        const bool clicked = editorTheme().brand && !width && std::string_view(tone) == "quiet"
            ? EditorWidgets::iconButton(icon, tooltip ? tooltip : label, ImGui::GetFrameHeight())
            : EditorWidgets::button(icon, tone, width, tooltip ? tooltip : label);
        ImGui::PopID();
        return clicked;
    }, py::arg("label"), py::arg("tone") = "neutral", py::kw_only(),
       py::arg("wide") = false, py::arg("tooltip") = nullptr, py::arg("width") = 0.f,
       py::arg("icon") = nullptr, py::arg("symbol") = py::none());
    imgui.def("_editor_row_height", []() {
        return hasImGuiFrame() ? ImGui::GetFrameHeightWithSpacing() : 0.f;
    });
    imgui.def("_editor_row", [](const std::vector<std::string>& labels, const char* caption,
                                bool stretch, bool segmented, bool symbols) {
        return hasImGuiFrame() ? EditorWidgets::buttonRow(labels, caption, stretch, segmented, symbols)
                               : std::make_pair(0.f, 1);
    }, py::arg("labels"), py::arg("caption"), py::arg("stretch"), py::arg("segmented") = false,
       py::arg("symbols") = false);
    imgui.def("_field_label", [](const char* label, float minEm) {
        if (hasImGuiFrame())
            EditorWidgets::fieldLabel(label, minEm * ImGui::GetFontSize());
    }, py::arg("label"), py::arg("min_em") = 6.f);
    imgui.def("_align_end", [](const std::vector<std::string>& labels, bool inset) {
        if (!hasImGuiFrame() || labels.empty())
            return;
        float width = ImGui::GetStyle().ItemSpacing.x * (labels.size() - 1);
        if (inset)
            width += ImGui::GetStyle().WindowPadding.x;
        for (const auto& label : labels)
            width += EditorWidgets::buttonWidth(label.c_str());
        EditorWidgets::alignEnd(width);
    }, py::arg("labels"), py::kw_only(), py::arg("inset") = false);
    imgui.def("_toolbar_divider", []() {
        if (hasImGuiFrame())
            EditorWidgets::toolbarDivider();
    });
    imgui.def("_editor_steps", [](const std::vector<std::string>& labels, size_t current) {
        if (hasImGuiFrame())
            EditorWidgets::steps(labels, current);
    }, py::arg("labels"), py::arg("current"));
    imgui.def("_editor_status", [](const char* text, std::string_view tone, bool singleLine) {
        if (hasImGuiFrame())
            EditorWidgets::status(text, tone, singleLine);
    }, py::arg("text"), py::arg("tone") = "selected", py::arg("single_line") = false);
    imgui.def("_editor_progress", [](float fraction) {
        if (hasImGuiFrame())
            EditorWidgets::progress(fraction);
    }, py::arg("fraction") = -1.f);
    py::class_<EditorWidgets::SearchPicker>(imgui, "_SearchPicker")
        .def(py::init<std::vector<std::string>>(), py::arg("items"))
        .def("draw", [](EditorWidgets::SearchPicker& picker, const char* label, int selected) {
            return hasImGuiFrame() ? picker.draw(label, selected) : selected;
        }, py::arg("label"), py::arg("selected"));
    imgui.def("_editor_summary", [](const char* title, const char* detail,
                                   const char* badge, std::string_view tone) {
        if (hasImGuiFrame())
            EditorWidgets::summary(title, detail, badge, tone);
    }, py::arg("title"), py::arg("detail"), py::kw_only(),
       py::arg("badge") = "", py::arg("tone") = "selected");
    imgui.def("_channel_row", [](int index, const char* label, int depth, int count,
                                 bool group, bool open, bool selected, bool pinned, bool locked) {
        return hasImGuiFrame() ? EditorWidgets::channelRow(index, label, depth, count, group, open,
                                                           selected, pinned, locked) : "";
    });
    imgui.def("_editor_mapping_row", [](const char* id, const char* source, const char* target,
                                        bool selected, bool conflict) {
        return hasImGuiFrame() && EditorWidgets::mappingRow(id, source, target, selected, conflict);
    }, py::arg("id"), py::arg("source"), py::arg("target"), py::kw_only(),
       py::arg("selected") = false, py::arg("conflict") = false);
    // Measure rigid surfaces in their displayed pose, including mesh instances.
    // A rotated link's bounding box can be lower than the actual sole.
    imgui.def("_editor_mesh_floor", [](Scene::Prim& root, UpAxis up) -> std::optional<float> {
        const int axis = up == UpAxis::Z ? 2 : 1;
        std::optional<float> height;
        const auto visit = [&](auto& self, Scene::Prim& prim) -> void {
            if (const auto mesh = prim.resolveMeshData()) {
                const auto world = prim.computeWorldMatrix();
                const glm::vec3 row(world[0][axis], world[1][axis], world[2][axis]);
                for (const auto& vertex : mesh->vertices) {
                    const float y = glm::dot(row, vertex) + world[3][axis];
                    if (!height || y < *height)
                        height = y;
                }
            }
            for (auto* child : prim.getChildren())
                self(self, *child);
        };
        visit(visit, root);
        return height;
    });
    imgui.def("_contact_points", [](App& app, const FloatArray& positions,
                                    const py::array_t<bool, py::array::c_style>& planted,
                                    const std::vector<std::string>& labels) {
        auto* viewport = dynamic_cast<ViewportPanel*>(
            app.panelLayout().findPanel(PanelLayout::PANEL_VIEWPORT));
        if (!viewport || !hasImGuiFrame())
            return;
        const auto points = vec3ArrayView(positions, "positions");
        if (labels.size() != points.count || planted.size() != py::ssize_t(points.count))
            throw py::value_error("Expected one label and flag per contact point");
        EditorWidgets::contactPoints(viewport->imageMin(), viewport->imageSize(),
            app.getProjectionMatrix() * app.getViewMatrix(), points.data, planted.data(), labels);
    });
    imgui.def("_motion_trace", [](App& app, const FloatArray& positions, int focus,
                                  const std::optional<IntArray>& parents,
                                  const std::string& tone, int firstFrame) {
        auto* viewport = dynamic_cast<ViewportPanel*>(
            app.panelLayout().findPanel(PanelLayout::PANEL_VIEWPORT));
        if (!viewport || !hasImGuiFrame())
            return;
        const auto points = vec3ArrayView(positions, "positions");
        if (focus < 0 || size_t(focus) >= points.count)
            throw py::value_error("Trace focus must identify a displayed point");
        if (parents) {
            if (parents->size() != py::ssize_t(points.count))
                throw py::value_error("Expected a parent for each joint");
            for (py::ssize_t i = 0; i < parents->size(); ++i)
                if (parents->data()[i] >= parents->size())
                    throw py::value_error("Parent outside the displayed pose");
        }
        EditorWidgets::motionTrace(viewport->imageMin(), viewport->imageSize(),
            app.getProjectionMatrix() * app.getViewMatrix(), points.data, points.count,
            parents ? parents->data() : nullptr, focus, tone, firstFrame);
    });
    imgui.def("_begin_motion_preview_actions", [](App& app, bool header) {
        if (!hasImGuiFrame())
            return false;
        if (header)
            return EditorWidgets::beginMotionPreviewActions(ImGui::GetCursorScreenPos(),
                ImGui::GetContentRegionAvail(), 0, true);
        auto* viewport = dynamic_cast<ViewportPanel*>(
            app.panelLayout().findPanel(PanelLayout::PANEL_VIEWPORT));
        return viewport && EditorWidgets::beginMotionPreviewActions(
            viewport->imageMin(), viewport->imageSize(), viewport->bottomToolSize().y, false);
    }, py::arg("app"), py::kw_only(), py::arg("header"));
    imgui.def("_editor_viewport_pair", [](App& app, const char* source, const char* target,
                                         const std::optional<glm::vec3>& a,
                                         const std::optional<glm::vec3>& b) {
        auto* viewport = dynamic_cast<ViewportPanel*>(
            app.panelLayout().findPanel(PanelLayout::PANEL_VIEWPORT));
        if (viewport && hasImGuiFrame())
            EditorWidgets::viewportPair(viewport->imageMin(), viewport->imageSize(), viewport->bottomToolSize(),
                app.getProjectionMatrix() * app.getViewMatrix(), source, target, a, b);
    }, py::arg("app"), py::arg("source"), py::arg("target"),
       py::arg("source_point") = py::none(), py::arg("target_point") = py::none());
    imgui.def("_editor_hint", [](const char* label, bool align) {
        if (!hasImGuiFrame())
            return;
        if (align)
            ImGui::AlignTextToFramePadding();
        EditorWidgets::hint(label);
    }, py::arg("label"), py::arg("align") = false);
    imgui.def("_editor_color", [](std::string_view tone) {
        if (!hasImGuiFrame())
            throw std::runtime_error("Read editor colors inside a draw callback");
        const auto& color = editorTheme().action(tone);
        return glm::vec4(color.x, color.y, color.z, color.w);
    });
    imgui.def("_property_row", [](const char* label, const char* value) {
        if (hasImGuiFrame())
            EditorWidgets::propertyRow(label, value);
    }, py::arg("label"), py::arg("value"));
    imgui.def("_plot_lines", [](const char* label, py::array_t<float, py::array::c_style> samples,
                                int first) {
        if (samples.ndim() != 1 || samples.size() > INT_MAX / 2 ||
            first < 0 || first >= samples.size())
            throw py::value_error("Expected a 1D sample ring and a valid first index");
        if (hasImGuiFrame())
            ImGui::PlotLines(label, samples.data(), static_cast<int>(samples.size()), first,
                             nullptr, FLT_MAX, FLT_MAX, {-1.f, 3.f * ImGui::GetFontSize()});
    }, py::arg("label"), py::arg("samples").noconvert(), py::arg("first") = 0);
    imgui.def("_key_summary", [](bool pose, const std::string& axes) {
        if (hasImGuiFrame())
            EditorWidgets::keySummary(pose, axes);
    });
    imgui.def("_pose_axes", [](const char* caption) {
        if (hasImGuiFrame())
            EditorWidgets::poseRow("", caption);
    });
    imgui.def("_editor_rotation", [](const char* label, glm::quat rotation,
                                     const std::optional<glm::quat>& relativeTo, const char* row) {
        if (!hasImGuiFrame())
            return;
        if (relativeTo)
            rotation = glm::inverse(*relativeTo) * rotation;
        auto degrees = Animation::rotationDegrees(rotation);
        if (row)
            EditorWidgets::poseRow(label, row, &degrees.x);
        else
            EditorWidgets::vector3(label, &degrees.x, 0, true);
    }, py::arg("label"), py::arg("rotation"), py::kw_only(),
       py::arg("relative_to") = py::none(), py::arg("row") = nullptr);
    imgui.def("_editor_vector3", [](const char* label, std::array<float, 3> values,
                                    float speed, bool readOnly, const char* row) {
        bool changed = false;
        if (hasImGuiFrame()) {
            if (row && readOnly)
                EditorWidgets::poseRow(label, row, values.data());
            else
                changed = EditorWidgets::vector3(label, values.data(), speed, readOnly);
        }
        return py::make_tuple(changed, values);
    }, py::arg("label"), py::arg("values"), py::kw_only(), py::arg("speed") = 0.01f,
       py::arg("read_only") = false, py::arg("row") = nullptr);
    imgui.def("_loading_status", [](const char* label, const char* stage,
                                    float fraction, const char* error) {
        return hasImGuiFrame() && EditorWidgets::loadingStatus(label, stage, fraction, error);
    });
    imgui.def("_animation_progress", [](int done, int total, int frame,
                                         const std::string& path) {
        if (!hasImGuiFrame())
            return false;
        constexpr auto title = "Render Animation";
        if (total && !ImGui::IsPopupOpen(title))
            ImGui::OpenPopup(title);
        if (!ImGui::BeginPopupModal(title, nullptr,
                                    ImGuiWindowFlags_AlwaysAutoResize |
                                    ImGuiWindowFlags_NoSavedSettings))
            return false;
        bool cancel = false;
        if (total) {
            const float width = 26.f * ImGui::GetFontSize();
            ImGui::Text("Frame %d     %d / %d saved", frame, done, total);
            ImGui::ProgressBar(float(done) / total, ImVec2(width, 0.f));
            ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + width);
            ImGui::TextUnformatted(path.c_str());
            ImGui::PopTextWrapPos();
            cancel = ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape);
        }
        if (!total || cancel)
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        return cancel;
    });
    imgui.def("_combo", [](const std::string& label, int index,
                           const std::vector<std::string>& choices) {
        if (hasImGuiFrame() && ImGui::BeginCombo(label.c_str(), choices.at(index).c_str())) {
            for (size_t i = 0; i < choices.size(); ++i) {
                const bool selected = static_cast<int>(i) == index;
                if (ImGui::Selectable(choices[i].c_str(), selected))
                    index = static_cast<int>(i);
                if (selected)
                    ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        return index;
    });
    imgui.def("_input_int", [](const std::string& label, int value) {
        if (hasImGuiFrame())
            ImGui::InputInt(label.c_str(), &value, 0, 0);
        return value;
    });
    imgui.def("_curve_value", [](const char* label, float value, bool enter) {
        const bool commit = hasImGuiFrame() && ImGui::InputFloat(
            label, &value, 0.f, 0.f, "%.4f", enter ? ImGuiInputTextFlags_EnterReturnsTrue : 0);
        return py::make_tuple(commit, value);
    }, py::arg("label"), py::arg("value"), py::arg("enter") = true);
    imgui.def("_rotation_samples", [](const Animation::SkeletonMotion& motion, int jointIdx) {
        if (jointIdx < 0 || jointIdx >= motion.numJoints())
            throw std::invalid_argument("Joint outside the skeleton");
        py::array_t<float> samples({motion.numFrames(), 3});
        auto values = samples.mutable_unchecked<2>();
        for (int i = 0; i < motion.numFrames(); ++i) {
            const auto q = motion.localRotation(i, jointIdx);
            const auto angles = Animation::rotationDegrees({q.w(), q.x(), q.y(), q.z()});
            for (int axis = 0; axis < 3; ++axis)
                values(i, axis) = angles[axis];
        }
        return samples;
    });
    imgui.def("_editing_value", [] {
        return ImGui::GetCurrentContext() &&
               (ImGui::IsMouseDown(ImGuiMouseButton_Left) || ImGui::GetIO().WantTextInput);
    });
    imgui.def("begin_disabled", [](bool disabled) {
        if (hasImGuiFrame())
            ImGui::BeginDisabled(disabled);
    }, py::arg("disabled") = true);
    imgui.def("end_disabled", []() {
        if (hasImGuiFrame())
            ImGui::EndDisabled();
    });
    imgui.def("dock_window", [](const std::string& name, const std::string& target,
                                 const std::string& position, float ratio) {
        ImGuiDir direction = ImGuiDir_None;
        if (position == "above") direction = ImGuiDir_Up;
        else if (position == "below") direction = ImGuiDir_Down;
        else if (position == "left")
            direction = ImGuiDir_Left;
        else if (position == "right")
            direction = ImGuiDir_Right;
        else if (position != "tab")
            throw py::value_error(
                "position must be above, below, left, right, or tab");
        if (ratio <= 0.0f || ratio >= 1.0f)
            throw py::value_error("Dock ratio must be between zero and one");
        if (!hasImGuiFrame())
            return false;
        ImGuiWindow* window = ImGui::FindWindowByName(target.c_str());
        if (!window || window->DockId == 0) return false;
        const ImGuiID root = window->DockId;
        ImGuiID destination = root;
        if (direction != ImGuiDir_None) {
            ImGuiID remaining = 0;
            destination = ImGui::DockBuilderSplitNode(root, direction, ratio, nullptr, &remaining);
            ImGui::DockBuilderDockWindow(target.c_str(), remaining);
        }
        ImGui::DockBuilderDockWindow(name.c_str(), destination);
        ImGui::DockBuilderFinish(root);
        if (ImGuiDockNode* node = ImGui::DockBuilderGetNode(destination)) {
            node->SelectedTabId = ImHashStr("#TAB", 0, ImHashStr(name.c_str()));
            if (node->TabBar)
                node->TabBar->NextSelectedTabId = node->SelectedTabId;
        }
        ImGui::SetNextWindowFocus();
        return true;
    }, py::arg("name"), py::arg("target"), py::arg("position") = "tab",
       py::arg("ratio") = 0.25f,
       "Dock once relative to an existing window; retry while false.");
    imgui.def("content_region_avail", []() {
        const ImVec2 size =
            hasImGuiFrame() ? ImGui::GetContentRegionAvail() : ImVec2();
        return py::make_tuple(size.x, size.y);
    });
    imgui.def(
        "dock_window_below",
        [](const std::string& name, const std::string& target, float ratio) {
            if (ratio <= 0.0f || ratio >= 1.0f)
                throw py::value_error("Dock ratio must be between zero and one");
            if (!hasImGuiFrame())
                return false;
            ImGuiWindow* window = ImGui::FindWindowByName(target.c_str());
            if (!window || window->DockId == 0)
                return false;
            const ImGuiID root = window->DockId;
            ImGuiID upper = 0;
            const ImGuiID lower = ImGui::DockBuilderSplitNode(
                root, ImGuiDir_Down, ratio, nullptr, &upper);
            ImGui::DockBuilderDockWindow(target.c_str(), upper);
            ImGui::DockBuilderDockWindow(name.c_str(), lower);
            ImGui::DockBuilderFinish(root);
            return true;
        },
        py::arg("name"), py::arg("target"), py::arg("ratio") = 0.28f,
        "Dock a window below a docked target within its area. Call once; returns false until target exists.");
    imgui.def(
        "begin_child",
        [](const std::string& id, float width, float height, bool border,
           int flags) {
            return hasImGuiFrame() &&
                   ImGui::BeginChild(id.c_str(), ImVec2(width, height), border,
                                     static_cast<ImGuiWindowFlags>(flags));
        },
        py::arg("id"), py::arg("width") = 0.0f, py::arg("height") = 0.0f,
        py::arg("border") = false, py::arg("flags") = 0);
    imgui.def("end_child", []() {
        if (hasImGuiFrame())
            ImGui::EndChild();
    });
    imgui.def("text", [](const std::string& text) {
        if (hasImGuiFrame())
            ImGui::TextUnformatted(text.c_str());
    });
    imgui.def("text_wrapped", [](const std::string& text) {
        if (!hasImGuiFrame())
            return;
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(text.c_str());
        ImGui::PopTextWrapPos();
    }, py::arg("text"));
    imgui.def("text_disabled", [](const std::string& text) {
        if (hasImGuiFrame())
            ImGui::TextDisabled("%s", text.c_str());
    });
    imgui.def("text_heading", [](const std::string& text, float scale) {
        if (!(scale > 0.0f) || !std::isfinite(scale))
            throw py::value_error("Heading scale must be positive and finite");
        if (!hasImGuiFrame())
            return;
        EditorWidgets::heading(text.c_str(), scale);
    }, py::arg("text"), py::arg("scale") = EditorTheme::headingScale,
       "Draw a wrapped heading at a relative font size; restore the window font scale afterward.");
    imgui.def("separator", []() {
        if (hasImGuiFrame())
            ImGui::Separator();
    });
    imgui.def("same_line", []() {
        if (hasImGuiFrame())
            ImGui::SameLine();
    });
    imgui.def("_same_line_if_fits", [](const char* label, float extraWidth, bool checkbox) {
        if (hasImGuiFrame()) {
            const float width = checkbox ? EditorWidgets::checkboxWidth(label)
                                         : EditorWidgets::buttonWidth(label);
            EditorWidgets::sameLineIfFits(width + extraWidth);
        }
    }, py::arg("label"), py::arg("extra_width") = 0.0f, py::kw_only(),
       py::arg("checkbox") = false);
    imgui.def("cursor_screen_pos", []() {
        const ImVec2 pos =
            hasImGuiFrame() ? ImGui::GetCursorScreenPos() : ImVec2();
        return py::make_tuple(pos.x, pos.y);
    });
    imgui.def(
        "set_cursor_screen_pos",
        [](float x, float y) {
            if (hasImGuiFrame())
                ImGui::SetCursorScreenPos(ImVec2(x, y));
        },
        py::arg("x"), py::arg("y"));
    imgui.def(
        "calc_text_size",
        [](const std::string& text) {
            const ImVec2 size =
                hasImGuiFrame() ? ImGui::CalcTextSize(text.c_str()) : ImVec2();
            return py::make_tuple(size.x, size.y);
        },
        py::arg("text"));
    imgui.def(
        "image",
        [](Backend::Texture* texture, float width, float height, float opacity,
           const std::array<float, 2>& uv0, const std::array<float, 2>& uv1,
           float rounding) {
            if (!texture || !hasImGuiFrame())
                return;
            const ImTextureID textureId =
                ImGuiRhiRenderer::current().textureId(texture);
            if (rounding > 0.0f) {
                const ImVec2 pos = ImGui::GetCursorScreenPos();
                ImGui::Dummy(ImVec2(width, height));
                ImGui::GetWindowDrawList()->AddImageRounded(
                    textureId, pos, ImVec2(pos.x + width, pos.y + height),
                    ImVec2(uv0[0], uv0[1]), ImVec2(uv1[0], uv1[1]),
                    ImGui::ColorConvertFloat4ToU32(ImVec4(
                        1.0f, 1.0f, 1.0f, std::clamp(opacity, 0.0f, 1.0f))),
                    rounding);
                return;
            }
            ImGui::Image(
                textureId, ImVec2(width, height), ImVec2(uv0[0], uv0[1]),
                ImVec2(uv1[0], uv1[1]),
                ImVec4(1.0f, 1.0f, 1.0f, std::clamp(opacity, 0.0f, 1.0f)),
                ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        },
        py::arg("texture"), py::arg("width"), py::arg("height"),
        py::arg("opacity") = 1.0f,
        py::arg("uv0") = std::array<float, 2>{0.0f, 1.0f},
        py::arg("uv1") = std::array<float, 2>{1.0f, 0.0f},
        py::arg("rounding") = 0.0f);
    imgui.def(
        "draw_circle_filled",
        [](float x, float y, float radius, const glm::vec4& color) {
            if (!hasImGuiFrame())
                return;
            ImGui::GetWindowDrawList()->AddCircleFilled(
                ImVec2(x, y), radius,
                ImGui::ColorConvertFloat4ToU32(
                    ImVec4(color.r, color.g, color.b, color.a)));
        },
        py::arg("x"), py::arg("y"), py::arg("radius"), py::arg("color"));
    imgui.def(
        "draw_rect_filled",
        [](float x1, float y1, float x2, float y2, const glm::vec4& color,
           float rounding) {
            if (!hasImGuiFrame())
                return;
            ImGui::GetWindowDrawList()->AddRectFilled(
                ImVec2(x1, y1), ImVec2(x2, y2),
                ImGui::ColorConvertFloat4ToU32(
                    ImVec4(color.r, color.g, color.b, color.a)),
                rounding);
        },
        py::arg("x1"), py::arg("y1"), py::arg("x2"), py::arg("y2"),
        py::arg("color"), py::arg("rounding") = 0.0f);
    imgui.def(
        "draw_convex_polygon_filled",
        [](const py::sequence& points, const glm::vec4& color) {
            if (!hasImGuiFrame())
                return;
            std::vector<ImVec2> vertices;
            vertices.reserve(points.size());
            for (const py::handle item : points) {
                const auto point = py::reinterpret_borrow<py::sequence>(item);
                if (point.size() != 2)
                    throw py::value_error(
                        "Each polygon point must contain x and y.");
                vertices.emplace_back(point[0].cast<float>(),
                                      point[1].cast<float>());
            }
            if (vertices.size() >= 3) {
                ImGui::GetWindowDrawList()->AddConvexPolyFilled(
                    vertices.data(), static_cast<int>(vertices.size()),
                    ImGui::ColorConvertFloat4ToU32(
                        ImVec4(color.r, color.g, color.b, color.a)));
            }
        },
        py::arg("points"), py::arg("color"));
    imgui.def(
        "draw_line",
        [](float x1, float y1, float x2, float y2, const glm::vec4& color,
           float thickness) {
            if (!hasImGuiFrame())
                return;
            ImGui::GetWindowDrawList()->AddLine(
                ImVec2(x1, y1), ImVec2(x2, y2),
                ImGui::ColorConvertFloat4ToU32(
                    ImVec4(color.r, color.g, color.b, color.a)),
                thickness);
        },
        py::arg("x1"), py::arg("y1"), py::arg("x2"), py::arg("y2"),
        py::arg("color"), py::arg("thickness") = 1.0f);
    imgui.def("main_viewport_work_rect", []() {
        if (!hasImGuiFrame())
            return py::make_tuple(0.0f, 0.0f, 0.0f, 0.0f);
        const ImGuiViewport* viewport = ImGui::GetMainViewport();
        return py::make_tuple(viewport->WorkPos.x, viewport->WorkPos.y,
                              viewport->WorkSize.x, viewport->WorkSize.y);
    });
    imgui.def(
        "interval_track",
        [](const std::string& label, int currentFrame, int frameMin, int frameMax,
           const std::vector<std::array<int, 2>>& intervals,
           const std::vector<glm::vec4>& colors, float width, float height) {
            if (frameMax < frameMin || height <= 0.0f)
                throw py::value_error("Invalid track frame range or height");
            if (intervals.size() != colors.size())
                throw py::value_error("Each interval requires one color");
            if (!hasImGuiFrame())
                return py::make_tuple(false, currentFrame, false);
            const float trackWidth = width > 0.0f
                ? width : std::max(1.0f, ImGui::GetContentRegionAvail().x);
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            ImGui::InvisibleButton(label.c_str(), ImVec2(trackWidth, height));
            const bool active = ImGui::IsItemActive();
            const bool pressed = ImGui::IsItemActivated();
            const double count = double(frameMax) - double(frameMin) + 1.0;
            const UI::FrameTrack row{origin.x, origin.y, height, trackWidth / count, frameMin};
            const int hovered = static_cast<int>(std::clamp(
                row.frameAt(ImGui::GetMousePos().x), double(frameMin), double(frameMax)));
            const int frame = active ? hovered : std::clamp(currentFrame, frameMin, frameMax);
            ImDrawList* draw = ImGui::GetWindowDrawList();
            draw->AddRectFilled(origin, ImVec2(origin.x + trackWidth, origin.y + height),
                                ImGui::GetColorU32(ImGuiCol_FrameBg), ImGui::GetStyle().FrameRounding);
            for (size_t idx = 0; idx < intervals.size(); ++idx) {
                const auto& [start, end] = intervals[idx];
                const auto& color = colors[idx];
                row.drawInterval(draw, std::max(start, frameMin), std::min(end, frameMax),
                    ImGui::ColorConvertFloat4ToU32(ImVec4(color.r, color.g, color.b, color.a)));
            }
            const float cursor = row.xAt(frame + 0.5);
            draw->AddLine(ImVec2(cursor, origin.y), ImVec2(cursor, origin.y + height),
                          ImGui::GetColorU32(ImGuiCol_Text), 2.0f);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Frame %d | click to seek, drag to select", hovered);
            }
            return py::make_tuple(active, frame, pressed);
        },
        py::arg("label"), py::arg("current_frame"), py::arg("frame_min"), py::arg("frame_max"),
        py::arg("intervals"), py::arg("colors"), py::arg("width") = 0.0f, py::arg("height") = 22.0f,
        "Draw inclusive colored frame intervals and a playhead. Returns (active, frame, pressed). "
        "Later intervals overlay earlier ones; dragging outside clamps to the frame range.");
    imgui.def(
        "set_next_window_pos",
        [](float x, float y) {
            if (hasImGuiFrame())
                ImGui::SetNextWindowPos(ImVec2(x, y), ImGuiCond_Always);
        },
        py::arg("x"), py::arg("y"));
    imgui.def(
        "set_next_window_size",
        [](float width, float height) {
            if (hasImGuiFrame())
                ImGui::SetNextWindowSize(ImVec2(width, height),
                                         ImGuiCond_Always);
        },
        py::arg("width"), py::arg("height"));
    imgui.def("button", [](const std::string& label) {
        return hasImGuiFrame() && ImGui::Button(label.c_str());
    });
    imgui.def("_begin_key_menu", [](bool open, const char* name, bool anchored) {
        if (!hasImGuiFrame())
            return false;
        if (open)
            ImGui::OpenPopup(name);
        if (anchored && ImGui::IsPopupOpen(name)) {
            // Leave room for the whole tool row even if its first frame has
            // only a short label. Grow upward from a footer button.
            const auto* viewport = ImGui::GetWindowViewport();
            const auto start = ImGui::GetItemRectMin();
            const float gap = ImGui::GetStyle().ItemSpacing.y;
            const float width = std::min(BrandStyle::toolWidth * panelScale(), viewport->WorkSize.x);
            const float x = std::min(start.x, viewport->WorkPos.x + viewport->WorkSize.x - width);
            const bool above = start.y > viewport->WorkPos.y + viewport->WorkSize.y * .5f;
            const float y = above ? start.y - gap : ImGui::GetItemRectMax().y + gap;
            ImGui::SetNextWindowPos({x, y}, ImGuiCond_Always, {0, above ? 1.f : 0.f});
            ImGui::SetNextWindowSize({width, 0});
        }
        return ImGui::BeginPopup(name);
    }, py::arg("open"), py::arg("name"), py::arg("anchored") = false);
    imgui.def("_end_key_menu", [] {
        if (hasImGuiFrame() && (ImGui::GetCurrentWindow()->Flags & ImGuiWindowFlags_Popup))
            ImGui::EndPopup();
    });
    imgui.def("_menu_item", [](const char* label, bool enabled, const char* shortcut) {
        return ImGui::MenuItem(label, shortcut, false, enabled);
    }, py::arg("label"), py::arg("enabled"), py::arg("shortcut") = nullptr);
    imgui.def("_project_title", [](const char* name, const char* path, bool dirty) {
        if (!hasImGuiFrame())
            return;
        // Reserve space for the transport controls even with a long file name.
        const auto start = ImGui::GetCursorScreenPos();
        const float spacing = ImGui::GetStyle().ItemSpacing.x;
        const float height = ImGui::GetFrameHeight();
        const float widthLimit = ImGui::GetWindowWidth() * 0.5f - 2 * height - 3 * spacing;
        // KE also needs space for the compact workspace selector.
        const float limit = editorTheme().brand
            ? std::min(widthLimit, ImGui::GetWindowWidth() * .25f) : widthLimit;
        const float marker = dirty ? ImGui::CalcTextSize(" *").x : 0.f;
        const float width = std::clamp(limit - ImGui::GetCursorPosX() - marker,
                                       0.f, ImGui::CalcTextSize(name).x);
        if (width < ImGui::GetFontSize()) {
            if (dirty)
                ImGui::TextUnformatted("*");
            return;
        }
        auto* draw = ImGui::GetWindowDrawList();
        const float right = start.x + width;
        const float top = start.y + ImGui::GetStyle().FramePadding.y;
        ImGui::Dummy({width + marker, height});
        ImGui::RenderTextEllipsis(draw, {start.x, top}, {right, start.y + height},
                                  right, right, name, nullptr, nullptr);
        if (dirty)
            draw->AddText({right, top}, ImGui::GetColorU32(ImGuiCol_Text), " *");
        ImGui::SetItemTooltip("%s", path);
    });
    imgui.def("_editor_dialog", [](const char* title, const std::function<bool()>& draw) {
        if (!hasImGuiFrame())
            return false;
        if (!ImGui::IsPopupOpen(title))
            ImGui::OpenPopup(title);
        const float width = std::min(26.f * ImGui::GetFontSize(), ImGui::GetIO().DisplaySize.x);
        ImGui::SetNextWindowSize({width, 0.f});
        if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize |
                                                    ImGuiWindowFlags_NoSavedSettings))
            return false;
        bool close;
        try {
            close = draw() || ImGui::IsKeyReleased(ImGuiKey_Escape);
        } catch (...) {
            ImGui::EndPopup();
            throw;
        }
        if (close)
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        return close;
    });
    imgui.def("_project_prompt", [](const char* message, const std::vector<std::string>& actions) {
        const char* title = "Project";
        std::string choice;
        if (!ImGui::IsPopupOpen(title))
            ImGui::OpenPopup(title);
        if (ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::PushTextWrapPos(ImGui::GetFontSize() * 32);
            ImGui::TextUnformatted(message);
            ImGui::PopTextWrapPos();
            ImGui::Spacing();
            for (const auto& action : actions) {
                if (ImGui::Button(action.c_str()))
                    choice = action;
                ImGui::SameLine();
            }
            if (ImGui::Button("Cancel") || ImGui::IsKeyReleased(ImGuiKey_Escape))
                choice = "Cancel";
            if (!choice.empty())
                ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
        }
        return choice;
    });
    imgui.def(
        "colored_button",
        [](const std::string& label, const glm::vec4& color) {
            if (!hasImGuiFrame())
                return false;
            const ImVec4 normal(color.r, color.g, color.b, color.a);
            const ImVec4 hovered(std::min(color.r + 0.10f, 1.0f),
                                 std::min(color.g + 0.10f, 1.0f),
                                 std::min(color.b + 0.10f, 1.0f), color.a);
            const ImVec4 active(color.r * 0.82f, color.g * 0.82f,
                                color.b * 0.82f, color.a);
            ImGui::PushStyleColor(ImGuiCol_Button, normal);
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, hovered);
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, active);
            const bool pressed = ImGui::Button(label.c_str());
            ImGui::PopStyleColor(3);
            return pressed;
        },
        py::arg("label"), py::arg("color"));
    imgui.def(
        "open_file_dialog",
        [](const std::string& key, const std::string& title,
           const std::string& filters, const std::string& path) {
            FileDialogService::instance().openFile(key, title, filters, path);
        },
        py::arg("key"), py::arg("title"), py::arg("filters"),
        py::arg("path") = ".");
    imgui.def(
        "open_save_dialog",
        [](const std::string& key, const std::string& title,
           const std::string& filters, const std::string& path,
           const std::string& fileName) {
            FileDialogService::instance().openSave(key, title, filters, path,
                                                   fileName);
        },
        py::arg("key"), py::arg("title"), py::arg("filters"),
        py::arg("path") = ".", py::arg("file_name") = "");
    imgui.def("_open_folder", [](const std::string& uri) {
        return hasImGuiFrame() && uri.rfind("file://", 0) == 0 &&
               RendererWidgets::openFolder(uri.c_str());
    });
    imgui.def(
        "open_directory_dialog",
        [](const std::string& key, const std::string& title,
           const std::string& path) {
            FileDialogService::instance().openDirectory(key, title, path);
        },
        py::arg("key"), py::arg("title"), py::arg("path") = ".");
    imgui.def(
        "display_file_dialog",
        [](const std::string& key) {
            if (!hasImGuiFrame())
                return py::make_tuple(false, py::none());
            const FileDialogResult result =
                FileDialogService::instance().display(key);
            return py::make_tuple(result.finished, result.path
                                                       ? py::cast(*result.path)
                                                       : py::none());
        },
        py::arg("key"),
        "Render one open dialog and return (finished, selected_path). The "
        "path is None while pending or after cancellation.");
    imgui.def("close_file_dialog",
              []() { FileDialogService::instance().close(); });
    imgui.def(
        "set_next_item_width",
        [](float width) {
            if (hasImGuiFrame())
                ImGui::SetNextItemWidth(width);
        }, py::arg("width"),
        "Set the width of the next ImGui input widget.");
    imgui.def("_set_width_before_button", [](const char* label) {
        if (!hasImGuiFrame())
            return;
        const auto& style = ImGui::GetStyle();
        const float reserved = EditorWidgets::buttonWidth(label) + style.ItemSpacing.x;
        const float room = ImGui::GetContentRegionAvail().x - reserved;
        ImGui::SetNextItemWidth(room >= 4 * ImGui::GetFontSize() ? -reserved : -1.f);
    });
    imgui.def(
        "selectable",
        [](const std::string& label, bool selected) {
            return hasImGuiFrame() && ImGui::Selectable(label.c_str(), selected);
        },
        py::arg("label"), py::arg("selected") = false);
    imgui.def(
        "input_text",
        [](const std::string& label, const std::string& value,
           size_t capacity) {
            if (!hasImGuiFrame())
                return py::make_tuple(false, value);
            capacity = std::max(capacity, value.size() + 1);
            std::vector<char> buffer(capacity, '\0');
            std::memcpy(buffer.data(), value.data(), value.size());
            const bool changed =
                ImGui::InputText(label.c_str(), buffer.data(), buffer.size());
            return py::make_tuple(changed, std::string(buffer.data()));
        },
        py::arg("label"), py::arg("value"), py::arg("capacity") = 4096,
        "Edit one UTF-8 text value and return (changed, value).");
    imgui.def(
        "checkbox",
        [](const std::string& label, bool value) {
            const bool changed =
                hasImGuiFrame() && EditorWidgets::checkbox(label.c_str(), &value);
            return py::make_tuple(changed, value);
        },
        py::arg("label"), py::arg("value"));
    imgui.def(
        "slider_int",
        [](const std::string& label, int value, int min, int max) {
            if (min > max)
                throw py::value_error("Slider minimum must not exceed maximum");
            if (!hasImGuiFrame())
                return py::make_tuple(false, value);
            int v = value;
            bool changed = ImGui::SliderInt(label.c_str(), &v, min, max, "%d",
                                           ImGuiSliderFlags_AlwaysClamp);
            const std::string popupLabel = "Edit value##slider_int_" + label;
            if (ImGui::IsItemHovered() &&
                ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                v = value;
                changed = false;
                ImGui::OpenPopup(popupLabel.c_str());
            }
            if (ImGui::BeginPopup(popupLabel.c_str())) {
                if (ImGui::IsWindowAppearing())
                    ImGui::SetKeyboardFocusHere();
                ImGui::SetNextItemWidth(160.0f);
                if (ImGui::InputInt("##slider_int_value", &v, 0, 0,
                                   ImGuiInputTextFlags_EnterReturnsTrue)) {
                    v = std::clamp(v, min, max);
                    changed = true;
                    ImGui::CloseCurrentPopup();
                }
                ImGui::EndPopup();
            }
            return py::make_tuple(changed, v);
        },
        py::arg("label"), py::arg("value"), py::arg("min"), py::arg("max"),
        "Drag integer steps or double-click to enter an integer; returns (changed, value).");
    imgui.def(
        "slider_float",
        [](const std::string& label, float value, float min, float max,
           bool logarithmic) {
            if (!hasImGuiFrame())
                return py::make_tuple(false, value);
            float v = value;
            bool changed = ImGui::SliderFloat(
                label.c_str(), &v, min, max, logarithmic ? "%.4g" : "%.3f",
                logarithmic ? ImGuiSliderFlags_Logarithmic : ImGuiSliderFlags_None);
            const std::string popupLabel = "Edit value##slider_float_" + label;
            if (ImGui::IsItemHovered() &&
                ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                // A double click should enter the original value rather than
                // retain the value produced by the slider click itself.
                v = value;
                changed = false;
                ImGui::OpenPopup(popupLabel.c_str());
            }
            if (ImGui::BeginPopup(popupLabel.c_str())) {
                if (ImGui::IsWindowAppearing())
                    ImGui::SetKeyboardFocusHere();
                ImGui::SetNextItemWidth(160.0f);
                if (ImGui::InputFloat("##slider_float_value", &v, 0.0f, 0.0f,
                                      "%.6g",
                                      ImGuiInputTextFlags_EnterReturnsTrue)) {
                    v = std::clamp(v, min, max);
                    changed = true;
                    ImGui::CloseCurrentPopup();
                }
                ImGui::EndPopup();
            }
            return py::make_tuple(changed, v);
        },
        py::arg("label"), py::arg("value"), py::arg("min"), py::arg("max"),
        py::arg("logarithmic") = false,
        "Drag to adjust, or double-click to enter an exact value.");
    imgui.def(
        "progress_bar",
        [](float fraction, float width, float height,
           const std::string& overlay) {
            if (!hasImGuiFrame())
                return;
            ImGui::ProgressBar(fraction, ImVec2(width, height),
                               overlay.empty() ? nullptr : overlay.c_str());
        },
        py::arg("fraction"), py::arg("width") = -1.0f, py::arg("height") = 0.0f,
        py::arg("overlay") = "");
    // TODO: Share frame clamping and the UI::sequencer call with motion_sequencer_resizable.
    imgui.def(
        "motion_sequencer",
        [](const std::string& label, int currentFrame, int frameMin,
           int frameMax, int firstFrame, bool expanded, int selectedEntry,
           const std::string& itemLabel, bool fitToContent) {
            if (!hasImGuiFrame())
                return py::make_tuple(false, currentFrame, firstFrame, expanded,
                                      selectedEntry);
            if (frameMax < frameMin)
                frameMax = frameMin;
            currentFrame = std::clamp(currentFrame, frameMin, frameMax);
            firstFrame = std::clamp(firstFrame, frameMin, frameMax);

            SingleMotionSequence sequence(frameMin, frameMax, itemLabel);
            int current = currentFrame;
            int first = firstFrame;
            int selected = selectedEntry;
            bool isExpanded = expanded;

            ImGui::PushID(label.c_str());
            UI::SequencerConfig config;
            config.fitToContent = fitToContent;
            bool changed =
                UI::sequencer(&sequence, &current, &isExpanded, &selected,
                              &first, UI::SequencerChangeFrame, config);
            ImGui::PopID();

            current = std::clamp(current, frameMin, frameMax);
            first = std::clamp(first, frameMin, frameMax);
            return py::make_tuple(changed || current != currentFrame, current,
                                  first, isExpanded, selected);
        },
        py::arg("label"), py::arg("current_frame"), py::arg("frame_min"),
        py::arg("frame_max"), py::arg("first_frame") = 0,
        py::arg("expanded") = true, py::arg("selected_entry") = -1,
        py::arg("item_label") = "Motion", py::arg("fit_to_content") = false);
    // TODO: Use the same helper as motion_sequencer and keep legend_width in the six-value result.
    imgui.def(
        "motion_sequencer_resizable",
        [](const std::string& label, int currentFrame, int frameMin,
           int frameMax, int firstFrame, bool expanded, int selectedEntry,
           const std::string& itemLabel, bool fitToContent, float legendWidth) {
            if (!hasImGuiFrame())
                return py::make_tuple(false, currentFrame, firstFrame, expanded,
                                      selectedEntry, legendWidth);
            if (frameMax < frameMin)
                frameMax = frameMin;
            currentFrame = std::clamp(currentFrame, frameMin, frameMax);
            firstFrame = std::clamp(firstFrame, frameMin, frameMax);

            SingleMotionSequence sequence(frameMin, frameMax, itemLabel);
            int current = currentFrame;
            int first = firstFrame;
            int selected = selectedEntry;
            bool isExpanded = expanded;
            float liveLegendWidth = legendWidth;

            ImGui::PushID(label.c_str());
            UI::SequencerConfig config;
            config.fitToContent = fitToContent;
            config.legendWidth = static_cast<int>(liveLegendWidth);
            config.legendWidthValue = &liveLegendWidth;
            config.minLegendWidth = 96.0f;
            config.maxLegendWidth = 420.0f;
            config.legendResizeHandleWidth = 10.0f;
            bool changed =
                UI::sequencer(&sequence, &current, &isExpanded, &selected,
                              &first, UI::SequencerChangeFrame, config);
            ImGui::PopID();

            current = std::clamp(current, frameMin, frameMax);
            first = std::clamp(first, frameMin, frameMax);
            return py::make_tuple(changed || current != currentFrame, current,
                                  first, isExpanded, selected, liveLegendWidth);
        },
        py::arg("label"), py::arg("current_frame"), py::arg("frame_min"),
        py::arg("frame_max"), py::arg("first_frame") = 0,
        py::arg("expanded") = true, py::arg("selected_entry") = -1,
        py::arg("item_label") = "Motion", py::arg("fit_to_content") = false,
        py::arg("legend_width") = 200.0f);
}

void bind_keys(py::module& m) {
    py::module keys = m.def_submodule("keys", "GLFW keyboard key constants");

    keys.attr("SPACE") = GLFW_KEY_SPACE;
    keys.attr("APOSTROPHE") = GLFW_KEY_APOSTROPHE;
    keys.attr("COMMA") = GLFW_KEY_COMMA;
    keys.attr("MINUS") = GLFW_KEY_MINUS;
    keys.attr("PERIOD") = GLFW_KEY_PERIOD;
    keys.attr("SLASH") = GLFW_KEY_SLASH;
    keys.attr("SEMICOLON") = GLFW_KEY_SEMICOLON;
    keys.attr("EQUAL") = GLFW_KEY_EQUAL;
    keys.attr("LEFT_BRACKET") = GLFW_KEY_LEFT_BRACKET;
    keys.attr("BACKSLASH") = GLFW_KEY_BACKSLASH;
    keys.attr("RIGHT_BRACKET") = GLFW_KEY_RIGHT_BRACKET;
    keys.attr("GRAVE_ACCENT") = GLFW_KEY_GRAVE_ACCENT;
    keys.attr("WORLD_1") = GLFW_KEY_WORLD_1;
    keys.attr("WORLD_2") = GLFW_KEY_WORLD_2;

    keys.attr("NUM_0") = GLFW_KEY_0;
    keys.attr("NUM_1") = GLFW_KEY_1;
    keys.attr("NUM_2") = GLFW_KEY_2;
    keys.attr("NUM_3") = GLFW_KEY_3;
    keys.attr("NUM_4") = GLFW_KEY_4;
    keys.attr("NUM_5") = GLFW_KEY_5;
    keys.attr("NUM_6") = GLFW_KEY_6;
    keys.attr("NUM_7") = GLFW_KEY_7;
    keys.attr("NUM_8") = GLFW_KEY_8;
    keys.attr("NUM_9") = GLFW_KEY_9;

    for (char c = 'A'; c <= 'Z'; ++c) {
        keys.attr(std::string(1, c).c_str()) = GLFW_KEY_A + (c - 'A');
    }

    keys.attr("ESCAPE") = GLFW_KEY_ESCAPE;
    keys.attr("ENTER") = GLFW_KEY_ENTER;
    keys.attr("TAB") = GLFW_KEY_TAB;
    keys.attr("BACKSPACE") = GLFW_KEY_BACKSPACE;
    keys.attr("INSERT") = GLFW_KEY_INSERT;
    keys.attr("DELETE") = GLFW_KEY_DELETE;
    keys.attr("RIGHT") = GLFW_KEY_RIGHT;
    keys.attr("LEFT") = GLFW_KEY_LEFT;
    keys.attr("DOWN") = GLFW_KEY_DOWN;
    keys.attr("UP") = GLFW_KEY_UP;
    keys.attr("PAGE_UP") = GLFW_KEY_PAGE_UP;
    keys.attr("PAGE_DOWN") = GLFW_KEY_PAGE_DOWN;
    keys.attr("HOME") = GLFW_KEY_HOME;
    keys.attr("END") = GLFW_KEY_END;
    keys.attr("CAPS_LOCK") = GLFW_KEY_CAPS_LOCK;
    keys.attr("SCROLL_LOCK") = GLFW_KEY_SCROLL_LOCK;
    keys.attr("NUM_LOCK") = GLFW_KEY_NUM_LOCK;
    keys.attr("PRINT_SCREEN") = GLFW_KEY_PRINT_SCREEN;
    keys.attr("PAUSE") = GLFW_KEY_PAUSE;

    for (int i = 1; i <= 25; ++i) {
        keys.attr(("F" + std::to_string(i)).c_str()) = GLFW_KEY_F1 + (i - 1);
    }

    keys.attr("KP_0") = GLFW_KEY_KP_0;
    keys.attr("KP_1") = GLFW_KEY_KP_1;
    keys.attr("KP_2") = GLFW_KEY_KP_2;
    keys.attr("KP_3") = GLFW_KEY_KP_3;
    keys.attr("KP_4") = GLFW_KEY_KP_4;
    keys.attr("KP_5") = GLFW_KEY_KP_5;
    keys.attr("KP_6") = GLFW_KEY_KP_6;
    keys.attr("KP_7") = GLFW_KEY_KP_7;
    keys.attr("KP_8") = GLFW_KEY_KP_8;
    keys.attr("KP_9") = GLFW_KEY_KP_9;
    keys.attr("KP_DECIMAL") = GLFW_KEY_KP_DECIMAL;
    keys.attr("KP_DIVIDE") = GLFW_KEY_KP_DIVIDE;
    keys.attr("KP_MULTIPLY") = GLFW_KEY_KP_MULTIPLY;
    keys.attr("KP_SUBTRACT") = GLFW_KEY_KP_SUBTRACT;
    keys.attr("KP_ADD") = GLFW_KEY_KP_ADD;
    keys.attr("KP_ENTER") = GLFW_KEY_KP_ENTER;
    keys.attr("KP_EQUAL") = GLFW_KEY_KP_EQUAL;

    keys.attr("LEFT_SHIFT") = GLFW_KEY_LEFT_SHIFT;
    keys.attr("LEFT_CONTROL") = GLFW_KEY_LEFT_CONTROL;
    keys.attr("LEFT_ALT") = GLFW_KEY_LEFT_ALT;
    keys.attr("LEFT_SUPER") = GLFW_KEY_LEFT_SUPER;
    keys.attr("RIGHT_SHIFT") = GLFW_KEY_RIGHT_SHIFT;
    keys.attr("RIGHT_CONTROL") = GLFW_KEY_RIGHT_CONTROL;
    keys.attr("RIGHT_ALT") = GLFW_KEY_RIGHT_ALT;
    keys.attr("RIGHT_SUPER") = GLFW_KEY_RIGHT_SUPER;
    keys.attr("MENU") = GLFW_KEY_MENU;
}

static CameraViewPanel* cameraPanel(App& app) {
    return dynamic_cast<CameraViewPanel*>(
        app.panelLayout().findPanel(PanelLayout::PANEL_CAMERA_VIEW));
}

namespace {
// History must outlive selection changes without keeping a scene or Prim alive.
using ColliderSize = std::array<float, 3>;

// Only regenerate a centered primitive that still matches its source arrays.
// Imported visuals, compound bodies and customized geometry stay independent.
bool matchesCollider(Scene::Prim& prim) {
    const auto* body = prim.getRigidBody();
    const auto mesh = prim.getMeshData();
    if (!mesh || !body || body->collisionGeoms.size() != 1)
        return false;
    const auto& shape = body->collisionGeoms.front();
    if (!shape.pos.isZero() || !shape.quat.isApprox(Eigen::Quaternionf::Identity()))
        return false;
    using Type = Asset::CollisionGeomDesc::Type;
    const auto& s = shape.size;
    Scene::MeshData original;
    if (shape.type == Type::Box && std::holds_alternative<Scene::BoxSource>(mesh->source)) {
        original = Geometry::createBox(2 * s[0], 2 * s[1], 2 * s[2]);
    } else if (shape.type == Type::Sphere && std::holds_alternative<Scene::SphereSource>(mesh->source)) {
        const auto& sphere = std::get<Scene::SphereSource>(mesh->source);
        original = Geometry::createSphere(s[0], sphere.longitudes, sphere.latitudes);
    } else {
        return false;
    }
    return mesh->vertices == original.vertices && mesh->indices == original.indices &&
           mesh->normals == original.normals && mesh->uvs == original.uvs &&
           mesh->colors == original.colors && mesh->tangents == original.tangents;
}

struct EditorPrimState {
    // A track owns its sampled local pose. History only restores authored ops.
    std::optional<Scene::TransformComponent::LocalOps> ops;
    glm::mat4 local;
    Scene::ManipulationPolicy policy;
    std::optional<glm::vec4> tint;
    bool active;
    bool visible;
    std::optional<std::pair<glm::vec3, glm::vec3>> initialVelocity;
    std::vector<ColliderSize> colliders;
    std::shared_ptr<Scene::MeshData> bodyMesh;
    using Track = Scene::SceneTimeline::Track;
    Scene::SceneTimeline::SharedTrack track;
    // Preserve the Inspector's signed axes until the edit becomes a key.
    std::optional<Scene::TransformKey> authored;
#ifdef KANGENGINE_USE_USD
    Scene::USDSceneIO::Opinions usd;
    // Vertical FOV in degrees and clipping distances in stage units.
    std::optional<glm::vec3> lens;
    std::optional<glm::vec4> emission;
#endif

    glm::mat4 localAt(int frame) const {
        return track ? Scene::SceneTimeline::sample(*track, frame).matrix() : local;
    }

    bool sameNative(const EditorPrimState& other) const {
#ifdef KANGENGINE_USE_USD
        if (lens != other.lens || emission != other.emission)
            return false;
#endif
        return colliders == other.colliders && bodyMesh == other.bodyMesh &&
               initialVelocity == other.initialVelocity &&
               active == other.active && visible == other.visible &&
               policy == other.policy && tint == other.tint && ops == other.ops &&
               (track == other.track || (track && other.track && *track == *other.track));
    }

    bool operator==(const EditorPrimState& other) const {
#ifdef KANGENGINE_USE_USD
        if (usd.visible != other.usd.visible ||
            usd.translation != other.usd.translation ||
            usd.transform != other.usd.transform ||
            usd.focalLength != other.usd.focalLength ||
            usd.clippingRange != other.usd.clippingRange ||
            usd.color != other.usd.color || usd.intensity != other.usd.intensity)
            return false;
#endif
        return sameNative(other);
    }
};

App::PreparedScene prepareUsdScene(const std::string& path,
                                   const std::optional<std::string>& edits,
                                   const std::optional<py::dict>& viewport) {
    std::optional<Scene::SceneViewport> view;
    if (viewport) {
        const auto point = [&](const char* key) {
            auto v = (*viewport)[key].cast<std::array<float, 3>>();
            return glm::vec3(v[0], v[1], v[2]);
        };
        const auto farPlane = (*viewport)["farPlane"].cast<float>();
        view = Scene::SceneViewport{
            point("position"), point("target"), farPlane / 100.f,
            (*viewport)["verticalFovDegrees"].cast<float>(),
            (*viewport)["nearPlane"].cast<float>(), farPlane};
    }
    py::gil_scoped_release release;
    return App::prepareUsdScene(path, edits, view);
}

} // namespace

void bind_viewer(py::module& m) {
    m.def("_scene_role", &SceneWidgets::sceneRole);
    py::class_<App::EditorSubtree, std::shared_ptr<App::EditorSubtree>>(m, "_EditorSubtree");
    py::class_<EditorPrimState>(m, "_EditorPrimState")
        .def(py::self == py::self)
        .def("same_native", &EditorPrimState::sameNative)
        .def("local_at", &EditorPrimState::localAt)
        .def_property_readonly("keyed", [](const EditorPrimState& state) {
            return bool(state.track);
        })
        .def("__sizeof__", [](const EditorPrimState& state) {
            return sizeof(state);
        })
        .def("shares_track", [](const EditorPrimState& state, const EditorPrimState& other) {
            return state.track == other.track;
        })
        .def_property_readonly("track_bytes", [](const EditorPrimState& state) {
            // Include the map node links and alignment in the history estimate.
            return state.track ? state.track->size() *
                (sizeof(EditorPrimState::Track::value_type) + 4 * sizeof(void*)) : 0;
        })
        .def("with_key", [](EditorPrimState state, int frame, bool edited) {
            Scene::TransformKey pose;
            if (state.track && !edited) {
                // Split the existing interpolation without changing signed scale.
                pose = Scene::SceneTimeline::sample(*state.track, frame);
            } else if (state.authored) {
                pose = *state.authored;
                if (glm::any(glm::equal(pose.scale, glm::vec3(0))))
                    throw std::invalid_argument("Transform keys require nonzero scale and no shear.");
            } else {
                if (!pose.decompose(state.local))
                    throw std::invalid_argument("Transform keys require nonzero scale and no shear.");
                if (state.track) {
                    // A reflection has several equivalent TRS representations.
                    // Keep the sampled signs so a translation cannot flip the
                    // interpolated rotation or collapse two axes between keys.
                    const auto ref = Scene::SceneTimeline::sample(*state.track, frame);
                    const auto signs = glm::sign(ref.scale) * glm::sign(pose.scale);
                    if (signs.x * signs.y * signs.z == 1 && signs != glm::vec3(1)) {
                        auto basis = glm::mat3_cast(pose.rotation);
                        for (int axis = 0; axis < 3; ++axis)
                            basis[axis] *= signs[axis];
                        pose.rotation = glm::quat_cast(basis);
                        pose.scale *= signs;
                    }
                }
                pose.rotation = glm::normalize(pose.rotation);
            }
            if (state.track) {
                const auto it = state.track->find(frame);
                if (it != state.track->end() && it->second == pose)
                    return state;
            }
            auto keys = std::make_shared<EditorPrimState::Track>();
            if (state.track)
                *keys = *state.track;
            keys->insert_or_assign(frame, pose);
            state.ops.reset();
            state.authored.reset();
            state.track = std::move(keys);
            return state;
        })
        .def("edit_keys", [](EditorPrimState state, const std::vector<int>& frames,
                              std::optional<int> delta, int currentFrame, int endFrame) {
            if (!state.track || frames.empty())
                throw std::invalid_argument("Select transform keys first.");
            auto keys = std::make_shared<EditorPrimState::Track>(*state.track);
            for (int frame : frames) {
                if (!keys->erase(frame))
                    throw std::invalid_argument("Transform key no longer exists.");
            }
            if (delta) {
                for (int frame : frames) {
                    if (*delta < -frame || *delta > endFrame - frame)
                        throw std::invalid_argument("Key outside scene range.");
                    if (!keys->emplace(frame + *delta, state.track->at(frame)).second)
                        throw std::invalid_argument("A key already exists at that frame.");
                }
            }
            if (keys->empty()) {
                // Deleting the last key leaves the displayed pose as a static transform.
                state.local = state.localAt(currentFrame);
                state.authored.reset();
                state.track.reset();
                Scene::TransformComponent::setMatrixOp(state.ops.emplace(), state.local);
            } else {
                state.track = std::move(keys);
            }
            return state;
        })
        .def_readonly("local", &EditorPrimState::local)
        .def_readonly("visible", &EditorPrimState::visible)
        .def_readonly("active", &EditorPrimState::active)
        .def_readonly("policy", &EditorPrimState::policy)
        .def_readonly("tint", &EditorPrimState::tint)
        .def_readonly("initial_velocity", &EditorPrimState::initialVelocity)
        .def_readonly("colliders", &EditorPrimState::colliders)
#ifdef KANGENGINE_USE_USD
        .def_readonly("lens", &EditorPrimState::lens)
        .def_readonly("emission", &EditorPrimState::emission)
#endif
        .def("with_state", [](EditorPrimState state, bool active, bool visible) {
            state.active = active;
            state.visible = visible;
            return state;
        })
        .def("with_matrix", [](EditorPrimState state,
                               py::array_t<float, py::array::c_style> columns) {
            if (columns.ndim() != 2 || columns.shape(0) != 4 || columns.shape(1) != 4)
                throw std::invalid_argument("Expected a 4x4 transform");
            glm::mat4 local;
            std::memcpy(&local[0][0], columns.data(), 16 * sizeof(float));
            if (local != state.local) {
                state.local = local;
                state.authored.reset();
                Scene::TransformComponent::setMatrixOp(state.ops.value(), local);
            }
            return state;
        });

    // The runtime caches these actor-local segments until a shape refresh.
    m.def("_collider_lines", [](ColliderLines::Type type,
                                const std::array<float, 3>& size, bool simple) {
        const auto& edges = ColliderLines::unitLines(type, simple);
        py::array_t<float> lines({int(edges.size()), 2, 3});
        auto out = lines.mutable_unchecked<3>();
        for (size_t i = 0; i < edges.size(); ++i) {
            for (int j = 0; j < 2; ++j) {
                const auto p = ColliderLines::scale(
                    edges[i][j], type, {size[0], size[1], size[2]});
                for (int k = 0; k < 3; ++k)
                    out(i, j, k) = p[k];
            }
        }
        return lines;
    });

    py::class_<Scene::BodyMotion>(m, "_BodyMotion")
        .def(py::init([](float mass, std::array<float, 3> linear,
                         std::array<float, 3> angular) {
            return Scene::BodyMotion{mass, {linear[0], linear[1], linear[2]},
                                     {angular[0], angular[1], angular[2]}};
        }));
    py::class_<Scene::InspectedBody, std::shared_ptr<Scene::InspectedBody>>(
        m, "_InspectedBody")
        .def(py::init([](const py::dict& info) {
            auto body = std::make_shared<Scene::InspectedBody>();
            auto id = [&](const char* key) {
                return info.contains(key) && !info[key].is_none()
                           ? info[key].cast<int>() : -1;
            };
            body->kind = info["kind"].cast<std::string>();
            body->available = info["available"].cast<bool>();
            body->envId = id("env_id");
            body->objId = id("obj_id");
            body->bodyId = id("body_id");
            body->instanceIdx = id("instance_index");
            body->pickedShapeIdx = id("picked_shape_idx");
            if (!body->available)
                return body;
            for (auto value : info["shapes"]) {
                const auto shape = value.cast<py::dict>();
                auto& row = body->shapes.emplace_back();
                row.idx = shape["shape_idx"].cast<int>();
                row.type = shape["type"].cast<std::string>();
                const auto pose = shape["local_pose"].cast<std::array<float, 7>>();
                row.localPosition = {pose[0], pose[1], pose[2]};
                row.localRotation = {pose[6], pose[3], pose[4], pose[5]};
                if (shape.contains("half_extents")) {
                    const auto h = shape["half_extents"].cast<std::array<float, 3>>();
                    row.size = 2.f * glm::vec3(h[0], h[1], h[2]);
                }
                if (shape.contains("radius"))
                    row.size.x = shape["radius"].cast<float>();
                if (shape.contains("half_height"))
                    row.size.y = 2.f * shape["half_height"].cast<float>();
                if (shape.contains("vertices")) {
                    row.vertices = py::len(shape["vertices"]);
                    row.triangles = py::len(shape["triangles"]);
                }
                if (shape.contains("mesh_scale")) {
                    const auto s = shape["mesh_scale"].cast<std::array<float, 3>>();
                    row.meshScale = {s[0], s[1], s[2]};
                }
            }
            return body;
        }));

    using Options = PhysicsDisplayOptions;
    py::class_<Options>(m, "_PhysicsDisplayOptions")
        .def(py::init<>())
        .def_readwrite("static_visible", &Options::showStatic)
        .def_readwrite("dynamic_visible", &Options::showDynamic)
        .def_readwrite("simple_static", &Options::simpleStatic)
        .def_readwrite("simple_dynamic", &Options::simpleDynamic)
        .def_readwrite("contacts_visible", &Options::contacts)
        .def_readwrite("body_com_visible", &Options::bodyCOM)
        .def_readwrite("articulation_com_visible", &Options::robotCOM)
        .def_readwrite("body_frames_visible", &Options::bodyAxes)
        .def_readwrite("joint_frames_visible", &Options::jointAxes)
        .def_readwrite("collider_picking", &Options::pick)
        .def_readwrite("normal", &Options::normal)
        .def_readwrite("force", &Options::force)
        .def_readwrite("mode", &Options::mode)
        .def_readwrite("scale", &Options::scale)
        .def_readwrite("force_scale", &Options::forceScale)
        .def_readwrite("thickness", &Options::thickness)
        .def_readwrite("has_dynamic", &Options::hasDynamic)
        .def_readwrite("has_contacts", &Options::hasContacts)
        .def_readwrite("has_force", &Options::hasForce)
        .def_readwrite("has_com", &Options::hasCOM)
        .def_readwrite("has_frames", &Options::hasFrames)
        .def_readwrite("contact_count", &Options::contactCount)
        .def_readwrite("sleeping_count", &Options::sleepingCount)
        .def("draw", &RendererWidgets::physicsInspector);

    py::enum_<InteractionMode>(m, "InteractionMode")
        .value("INSPECT", InteractionMode::Inspect)
        .value("EDIT", InteractionMode::Edit)
        .value("FORCE", InteractionMode::Force);

    py::enum_<UILayoutMode>(m, "UILayoutMode")
        .value("VIEWER", UILayoutMode::Viewer)
        .value("EDITOR", UILayoutMode::Editor)
        .value("OVERLAY", UILayoutMode::Overlay);

    py::enum_<GizmoOperation>(m, "GizmoOperation")
        .value("TRANSLATE", GizmoOperation::Translate)
        .value("ROTATE", GizmoOperation::Rotate)
        .value("SCALE", GizmoOperation::Scale)
        .value("TRANSLATE_ROTATE", GizmoOperation::TranslateRotate)
        .value("UNIVERSAL", GizmoOperation::Universal);

    py::enum_<GizmoSpace>(m, "GizmoSpace")
        .value("LOCAL", GizmoSpace::Local)
        .value("WORLD", GizmoSpace::World);

    py::class_<RayPickResult>(m, "RayPickResult")
        .def_readonly("hit", &RayPickResult::hit)
        .def_readonly("handle", &RayPickResult::handle)
        .def_readonly("instance_index", &RayPickResult::instanceIndex)
        .def_readonly("transform_source", &RayPickResult::transformSource)
        .def_readonly("prim", &RayPickResult::prim,
                      py::return_value_policy::reference)
        .def_readonly("distance", &RayPickResult::distance)
        .def_readonly("position", &RayPickResult::position);

    using KeyTrackInput = std::tuple<std::string, std::optional<glm::vec4>,
                                     std::vector<std::array<int, 2>>>;
    using CurveSamples = py::array_t<float, py::array::forcecast>;
    using OverlayInput = std::tuple<std::string, CurveSamples, std::string, int, float, bool, std::vector<int>>;
    const auto readSamples = [](const CurveSamples& values) {
        if (values.ndim() != 1)
            throw std::invalid_argument("Expected a one-dimensional curve");
        if (values.flags() & py::array::c_style)
            return std::vector<float>(values.data(), values.data() + values.size());
        // XYZ column slices can be copied straight into the panel's owned storage.
        const auto view = values.unchecked<1>();
        std::vector<float> samples;
        samples.reserve(values.size());
        for (py::ssize_t i = 0; i < values.size(); ++i)
            samples.push_back(view(i));
        return samples;
    };
    py::class_<MotionSequencerPanel>(m, "MotionSequencerPanel")
        .def(py::init<>())
        .def("_set_contact_rows", &MotionSequencerPanel::setContactRows)
        .def("_contact_row", &MotionSequencerPanel::contactRow)
        .def("_set_key_tracks", [](MotionSequencerPanel& panel,
                                   std::vector<KeyTrackInput> inputs,
                                   const std::unordered_set<std::string>& locked) {
            std::vector<UI::KeyTrack> tracks;
            tracks.reserve(inputs.size());
            for (auto& [label, color, intervals] : inputs) {
                std::optional<ImU32> rgba;
                if (color)
                    rgba = ImGui::ColorConvertFloat4ToU32(
                        ImVec4(color->r, color->g, color->b, color->a));
                const bool readOnly = locked.count(label) != 0;
                tracks.push_back({std::move(label), rgba, std::move(intervals), {}, readOnly});
            }
            panel.setKeyTracks(std::move(tracks));
        }, py::arg("tracks"), py::arg("locked") = std::unordered_set<std::string>{})
        .def("_build_timeline", [](MotionSequencerPanel& panel) { return panel.buildTimeline(); })
        .def("_build_motion_timeline", [](MotionSequencerPanel& panel, int selected) {
            panel.buildTimeline(&selected);
            return selected;
        })
        .def("_set_key_selection", &MotionSequencerPanel::setKeySelection)
        .def("_set_curve", [readSamples](MotionSequencerPanel& panel, CurveSamples values,
                                         std::string unit, int axis, float minSpan,
                                         MotionSequencerPanel::CurveBounds bounds,
                                         std::vector<OverlayInput> overlays, bool normalized,
                                         std::vector<std::array<std::optional<float>, 2>> tangents,
                                         bool linkedTangents) {
            UI::TimelineCurve curve;
            curve.samples = readSamples(values);
            curve.unit = std::move(unit);
            curve.axis = axis;
            curve.minSpan = minSpan;
            curve.normalized = normalized;
            curve.tangents = std::move(tangents);
            curve.linkedTangents = linkedTangents;
            curve.overlays.reserve(overlays.size());
            for (auto& [label, data, units, component, span, reference, markers] : overlays) {
                auto& line = curve.overlays.emplace_back();
                line.label = std::move(label);
                line.samples = readSamples(data);
                line.unit = std::move(units);
                line.axis = component;
                line.minSpan = span;
                line.reference = reference;
                line.markers = std::move(markers);
            }
            panel.setCurve(std::move(curve), bounds);
        })
        .def("_curve_bounds", &MotionSequencerPanel::curveBounds)
        .def("_set_curve_preview", [readSamples](MotionSequencerPanel& panel,
                                                CurveSamples values, int overlay) {
            panel.setCurvePreview(readSamples(values), overlay);
        })
        .def("_set_edit_range", &MotionSequencerPanel::setEditRange)
        .def("_frame_range", &MotionSequencerPanel::frameRange)
        .def("_set_key_preview", &MotionSequencerPanel::setKeyPreview)
        .def("_key_input", [](const MotionSequencerPanel& panel, bool canRemove, bool editing) -> py::tuple {
            if (!hasImGuiFrame())
                return py::make_tuple(false, false, false, "", -1, 0.f, py::none(), -1, -1, 0.f);
            const auto& io = ImGui::GetIO();
            const char* action = "";
            if ((canRemove || editing) && !(ImGui::GetCurrentContext()->CurrentItemFlags & ImGuiItemFlags_Disabled) &&
                !io.WantTextInput && !ImGui::IsAnyItemActive() &&
                !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup)) {
                // The maximized graph's channel tree, plot and inspector share focus.
                constexpr auto route = ImGuiInputFlags_RouteFromRootWindow;
                if (canRemove && ImGui::Shortcut(ImGuiKey_Delete, route))
                    action = "delete";
                if (editing) {
                    static constexpr std::pair<ImGuiKeyChord, const char*> shortcuts[] = {
                        {ImGuiMod_Ctrl | ImGuiKey_A, "all"},
                        {ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_A, "clear"},
                        {ImGuiMod_Ctrl | ImGuiKey_C, "copy"},
                        {ImGuiMod_Ctrl | ImGuiKey_V, "paste"},
                        {ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_V, "flip"},
                        {ImGuiMod_Ctrl | ImGuiKey_D, "duplicate"},
                        {ImGuiMod_Ctrl | ImGuiKey_M, "mirror"},
                        {ImGuiMod_Ctrl | ImGuiKey_G, "snap"},
                    };
                    for (const auto& [chord, name] : shortcuts)
                        if (ImGui::Shortcut(chord, route))
                            action = name;
                }
            }
            const auto& input = panel.keyInput();
            return py::make_tuple(input.context, io.KeyCtrl || io.KeySuper,
                                  ImGui::IsMouseReleased(ImGuiMouseButton_Left), action,
                                  input.hitStart, input.valueDelta, input.box, input.overlay,
                                  input.tangentSide, input.slope);
        })
        .def("_view", &MotionSequencerPanel::view)
        .def("_set_view", &MotionSequencerPanel::setView)
        .def("set_motion", &MotionSequencerPanel::setMotion,
             py::arg("motion_name"), py::arg("num_frames"), py::arg("fps"))
        .def("set_motions", &MotionSequencerPanel::setMotions,
             py::arg("motion_names"), py::arg("num_frames"), py::arg("fps"),
             "Display multiple motion tracks on one shared time axis.")
        .def("_replace_motion_tracks", &MotionSequencerPanel::replaceMotionTracks,
             py::arg("names"), py::arg("frames"), py::arg("rates"), py::kw_only(),
             py::arg("hidden_duration") = 0.0)
        .def("clear_motions", &MotionSequencerPanel::clearMotions,
             "Remove every motion track and reset playback state.")
        .def("set_current_time", &MotionSequencerPanel::setCurrentTime)
        .def("current_time", &MotionSequencerPanel::currentTime)
        .def("set_current_frame", &MotionSequencerPanel::setCurrentFrame,
             py::arg("frame"), "Pause and seek to a clamped, zero-based frame.")
        .def("current_frame", &MotionSequencerPanel::currentFrame,
             "Return the displayed zero-based frame index.")
        .def("handle_playback_shortcuts", &MotionSequencerPanel::handlePlaybackShortcuts,
             "Handle Left/Right steps, Home/End jumps, and Space playback for custom timelines. "
             "Call instead of build_panel; ignores active widgets and popups. "
             "App-registered panels leave Space to the shared playback controller.")
        .def("duration", &MotionSequencerPanel::duration)
        .def("_frame_spec", &MotionSequencerPanel::frameSpec)
        .def("_set_motion_name", &MotionSequencerPanel::setMotionName)
        .def("_set_motion_color_index", &MotionSequencerPanel::setMotionColorIndex)
        .def("_set_result_track", &MotionSequencerPanel::setResultTrack)
        .def("_source_frame", &MotionSequencerPanel::sourceFrame)
        .def_static("_frame_at_time", &MotionSequencerPanel::frameAtTime)
        .def("_advance", &MotionSequencerPanel::advance,
             py::arg("dt"), py::arg("bounds") = py::none())
        .def("_seek_source_frame", &MotionSequencerPanel::seekSourceFrame)
        .def_property_readonly("_motion_id", &MotionSequencerPanel::motionId)
        .def("set_playing", &MotionSequencerPanel::setPlaying)
        .def("set_playing_changed_callback", &MotionSequencerPanel::setPlayingChangedCallback,
             py::arg("callback"), "Notify a playback owner when the panel changes play/pause state.")
        .def("_set_playback_managed", &MotionSequencerPanel::setPlaybackManaged)
        .def("is_playing", &MotionSequencerPanel::isPlaying)
        .def("set_loop", &MotionSequencerPanel::setLoop)
        .def("loop", &MotionSequencerPanel::loop)
        .def("set_loop_range", &MotionSequencerPanel::setLoopRange,
             py::arg("start_frame"), py::arg("end_frame"),
             "Set inclusive zero-based loop bounds; requires Loop enabled during playback.")
        .def("clear_loop_range", &MotionSequencerPanel::clearLoopRange,
             "Restore whole-motion looping.")
        .def("loop_range", &MotionSequencerPanel::loopRange,
             "Return inclusive frame bounds, or None for the whole motion.")
        .def("_loop_range_seconds", &MotionSequencerPanel::loopRangeTimes)
        .def("set_time_scale", &MotionSequencerPanel::setTimeScale)
        .def("time_scale", &MotionSequencerPanel::timeScale)
        .def("set_transparent", &MotionSequencerPanel::setTransparent)
        .def("set_overlay", &MotionSequencerPanel::setOverlay)
        .def("set_overlay_width_ratio",
             &MotionSequencerPanel::setOverlayWidthRatio)
        .def("set_legend_width", &MotionSequencerPanel::setLegendWidth)
        .def("legend_width", &MotionSequencerPanel::legendWidth)
        .def("set_ui_scale", &MotionSequencerPanel::setUiScale)
        .def("ui_scale", &MotionSequencerPanel::uiScale)
        .def("set_folded", &MotionSequencerPanel::setFolded)
        .def("set_show_progress_bar", &MotionSequencerPanel::setShowProgressBar)
        .def("build_panel", &MotionSequencerPanel::buildPanel);

    py::class_<PanelLayout>(m, "_PanelLayout")
        .def("add_tool_panel", &PanelLayout::addToolPanel)
        .def("add_workspace", &PanelLayout::addWorkspace, py::arg("name"),
             py::arg("left") = py::tuple(), py::arg("bottom") = "",
             py::arg("preview") = py::tuple(), py::arg("hidden") = py::tuple(),
             py::arg("right") = py::tuple(), py::arg("inspector") = py::tuple())
        .def("select_workspace", &PanelLayout::selectWorkspace)
        .def_property_readonly("workspace", &PanelLayout::workspace)
        .def("has_panel", [](const PanelLayout& layout, const char* name) {
            return layout.findPanel(name) != nullptr;
        })
        .def("_set_retarget_review", [](PanelLayout& layout, const std::string& target) {
            layout.setRetargetReview(!target.empty());
            if (!target.empty()) {
                if (auto* tree = dynamic_cast<ScenePanel*>(layout.findPanel(PanelLayout::PANEL_SCENE)))
                    tree->revealGroup(target);
            }
        })
        .def("is_panel_open", &PanelLayout::isPanelOpen)
        .def("set_panel_open", &PanelLayout::setPanelOpen);

    py::class_<App::PreparedScene>(m, "_PreparedScene");

    // App class with trampoline for Python overrides
    py::class_<App, PyApp>(
        m, "App",
        "Native application shell with a window, scene, renderer, and input.")
        .def(py::init<>(), "Create an uninitialized application.")
        .def("load_scene", &App::loadScene, py::arg("path"),
             "Open an editable scene between frames.")
        .def("save_scene", &App::saveScene, py::arg("path"),
             "Save the authored scene.")
        .def("_capture_scene", &App::captureScene, py::arg("directory"))
        .def_static("_prepare_scene", &App::prepareScene, py::arg("text"),
                    py::arg("directory"),
                    py::call_guard<py::gil_scoped_release>())
        .def("_advance_scene", [](App& app, App::PreparedScene& scene,
                                  BackgroundTasks& tasks) -> py::object {
            auto p = app.advanceScene(scene, tasks);
            if (!p)
                return py::none();
            return py::make_tuple(p->stage, p->completed, p->total);
        })
        .def("_install_scene", &App::installScene, py::arg("candidate"))
        .def_static("_prepare_usd_scene", &prepareUsdScene, py::arg("path"),
                    py::arg("edits") = py::none(), py::arg("viewport") = py::none())
        .def_property_readonly("_has_linked_stage", &App::hasLinkedStage)
        .def("_can_edit_scene_prim", &App::canEditScenePrim)
        .def_property("_scene_auto_key", &App::sceneAutoKey, &App::setSceneAutoKey)
        .def("_scene_timeline", [](const App& app) {
            const auto* timeline = app.sceneTimeline();
            return py::make_tuple(Scene::SceneTimeline::fps, timeline ? timeline->loop : true,
                                  timeline ? timeline->speed : 1.f);
        })
        .def("_scene_key_frames", [](const App& app) {
            std::map<std::string, std::vector<int>> rows;
            if (const auto* timeline = app.sceneTimeline()) {
                for (const auto& [path, track] : timeline->tracks) {
                    auto& frames = rows[path];
                    frames.reserve(track->size());
                    for (const auto& key : *track)
                        frames.push_back(key.first);
                }
            }
            return rows;
        })
        .def("_export_scene", &App::exportScene)
        .def("_request_project_step", &App::requestProjectStep)
        .def("_track_scene_edits", &App::trackSceneEdits)
        .def("_take_scene_edits", &App::takeSceneEdits)
        .def("_accept_scene_edit", &App::acceptSceneEdit)
#ifdef KANGENGINE_USE_USD
        .def("_capture_usd", [](App& app) {
            const auto [path, edits, view] = app.captureUsd();
            const auto point = [](glm::vec3 v) {
                return py::make_tuple(v.x, v.y, v.z);
            };
            py::dict viewport;
            viewport["position"] = point(view.position);
            viewport["target"] = point(view.target);
            viewport["verticalFovDegrees"] = view.verticalFovDegrees;
            viewport["nearPlane"] = view.nearPlane;
            viewport["farPlane"] = view.farPlane;
            return py::make_tuple(path, edits, viewport);
        })
        .def("_export_usd_layer", &App::exportUsdLayer)
        .def("_prepare_usd_edit", [](App& app, const std::string& path,
                                      const EditorPrimState& old, EditorPrimState next) {
            if (old.active != next.active || old.policy != next.policy ||
                old.tint != next.tint)
                throw std::invalid_argument("Unsupported linked USD edit");
            next.usd = old.usd;
            if (old.lens != next.lens && old.lens && next.lens) {
                const auto& lens = *next.lens;
                if (old.lens->x != lens.x) {
                    const auto camera = app.editablePrim(path).getCameraComponent();
                    next.usd.focalLength = 0.5f * camera->filmAperture().y /
                                           std::tan(glm::radians(0.5f * lens.x));
                }
                if (old.lens->y != lens.y || old.lens->z != lens.z)
                    next.usd.clippingRange = glm::vec2(lens.y, lens.z);
            }
            if (old.emission != next.emission && old.emission && next.emission) {
                const auto rgb = glm::vec3(*next.emission);
                if (glm::vec3(*old.emission) != rgb)
                    next.usd.color = rgb;
                if (old.emission->w != next.emission->w)
                    next.usd.intensity = next.emission->w /
                        Scene::USDSceneIO::intensityScale(app.linkedStage(), path);
            }
            if (old.visible != next.visible)
                next.usd.visible = next.visible;
            if (old.ops && old.local != next.local)
                next.usd = Scene::USDSceneIO::editTransform(
                    app.linkedStage(), path, next.local, next.usd);
            else
                next.ops = old.ops;
            return next;
        })
        .def("_apply_usd_edits", [](App& app, const std::vector<std::tuple<
                                      std::string, EditorPrimState, EditorPrimState>>& patch) {
            std::vector<Scene::USDSceneIO::Change> changes;
            for (const auto& [path, before, after] : patch)
                changes.push_back({path, before.usd, after.usd});
            Scene::USDSceneIO::apply(app.linkedStage(), changes);
        })
#endif
        .def_property_readonly("_scene_path", &App::scenePath)
        .def("_bake_motion", &App::bakeMotion, py::arg("path"),
             py::arg("motion"), py::arg("parts"), py::arg("config"),
             py::arg("duration"), py::arg("loop"))
        .def_property_readonly("scene_frame", &App::sceneFrame)
        .def_property_readonly("scene_end_frame", &App::sceneEndFrame)
        .def("set_scene_frame", &App::setSceneFrame, py::arg("frame"),
             "Sample local transforms and skinning at 60 fps.")
        .def("_add_scene_prim", &MenuBarPanel::addScenePrim, py::arg("kind"))
        .def("_maximize_on_start", [](App& app) { app._window.maximizeOnStart(); })
        .def_static("_default_graphics_backend", &Backend::GraphicsFactory::getDefaultBackend)
        .def(
            "initialize",
            [](App& self, int width, int height, bool hideUI, UpAxis upAxis,
               Backend::BackendType graphicsBackend,
               Scene::BackendType sceneBackend, bool headless) {
                self.initialize(width, height, hideUI, upAxis, graphicsBackend,
                                sceneBackend, headless);
            },
            py::arg("width"), py::arg("height"), py::arg("hide_ui") = false,
            py::arg("up_axis") = UpAxis::Y,
            py::arg("graphics_backend_type") = Backend::GraphicsFactory::getDefaultBackend(),
            py::arg("scene_backend_type") = Scene::BackendType::Native,
            py::arg("headless") = false,
            "Initialize the window, renderer, input, and scene backend.")
        .def(
            "_initialize_scene_renderer",
            [](App& self, int width, int height, UpAxis upAxis,
               Scene::BackendType sceneBackend, py::object factory,
               bool hideUI, bool headless, bool gpuOutput, bool sceneOutput) {
                if (sceneOutput && (!headless || !hideUI))
                    throw std::invalid_argument("Scene streaming requires headless App without panels");
                self.initialize(width, height, hideUI, upAxis,
                                Backend::BackendType::OpenGL, sceneBackend,
                                headless,
                                makePythonRenderBackend(std::move(factory),
                                                        gpuOutput, sceneOutput));
            },
            py::arg("width"), py::arg("height"), py::arg("up_axis"),
            py::arg("scene_backend_type"), py::arg("factory"),
            py::arg("hide_ui") = true, py::arg("headless") = true,
            py::arg("gpu_output") = false, py::arg("scene_output") = false)
        .def("set_render_hz", &App::setRenderHz, py::arg("render_hz"),
             "Set the target render/update frequency in Hz.")
        .def(
            "_create_texture_file",
            [](App& self, const std::string& path, bool srgb, bool flip) {
                return self.createSceneTexture({path, srgb, flip, {}});
            },
            py::arg("path"), py::arg("srgb"), py::arg("flip"))
        .def(
            "_create_texture_image",
            [](App& self, const py::array& pixels, bool srgb, bool flip) {
                return self.createSceneTexture(
                    textureSourceFromArray(pixels, srgb, flip));
            },
            py::arg("pixels").noconvert(), py::arg("srgb"), py::arg("flip"))
        .def("set_vsync", &App::setVSync, py::arg("enabled"),
             "Enable or disable vertical synchronization.")
        .def("get_vsync", &App::getVSync)
        .def("get_delta_time", &App::getDeltaTime,
             "Return elapsed seconds between recent frames.")
        .def("get_render_hz", &App::getRenderHz,
             "Return the target render/update frequency in Hz.")
        .def("set_frame_capture_active", &App::setFrameCaptureActive,
             py::arg("active"))
        .def("get_frame_capture_active", &App::getFrameCaptureActive)
        .def("_request_automation_frame", &App::requestAutomationFrame,
             "Thread-safe signal for pending owner-thread automation work.")
        .def_property_readonly("is_initialized", &App::isInitialized)
        .def_property_readonly("closed", &App::isClosed)
        .def_property_readonly("in_frame", &App::isInFrame)
        .def_property_readonly(
            "frame_index", &App::getFrameIndex,
            "Zero-based frame index; advances after presentation.")
        .def("consume_video_recording_toggle_requested",
             &App::consumeVideoRecordingToggleRequested)
        .def("set_fixed_update_hz", &App::setFixedUpdateHz,
             py::arg("update_hz"),
             "Enable fixed updates at the requested wall-clock frequency.")
        .def("get_fixed_update_hz", &App::getFixedUpdateHz)
        .def("set_max_catch_up_steps", &App::setMaxCatchUpSteps,
             py::arg("count"))
        .def("get_max_catch_up_steps", &App::getMaxCatchUpSteps)
        .def("set_max_frame_delta", &App::setMaxFrameDelta, py::arg("seconds"))
        .def("get_max_frame_delta", &App::getMaxFrameDelta)
        .def("set_simulation_paused", &App::setSimulationPaused,
             py::arg("paused"))
        .def("is_simulation_paused", &App::isSimulationPaused)
        .def("request_simulation_step", &App::requestSimulationStep)
        .def("consume_simulation_step", &App::consumeSimulationStep,
             "Consume one paused step request for an externally stepped loop.")
        .def("set_simulation_hotkeys_enabled",
             &App::setSimulationHotkeysEnabled, py::arg("enabled"),
             "Enable Enter play/pause and Space pause/single-step shortcuts.")
        .def("get_simulation_hotkeys_enabled",
             &App::getSimulationHotkeysEnabled)
        .def("_set_playback_toggle_callback", &App::setPlaybackToggleCallback)
        .def("_enable_scene_authoring", &App::enableSceneAuthoring,
             py::arg("default_light") = true)
        .def("_scene_viewport_info", &App::sceneViewportInfo)
        .def("_scene_bounds", [](const App& app, bool selection) -> py::object {
            const auto bounds = app.sceneBounds(selection);
            if (!bounds.isValid())
                return py::none();
            return py::make_tuple(bounds.min, bounds.max);
        }, py::arg("selection") = false)
        .def("_set_viewport_lighting", &App::setViewportLighting,
             py::arg("automatic"), py::arg("key"), py::arg("points"))
        .def("_set_viewport_pose", [](App& app, const glm::vec3& position,
                                       const glm::vec3& target) {
            auto& camera = app.getCamera();
            camera.init(position, target, camera.getUpAxis());
            camera.updateProjMatrix(app.getRenderWidth(), app.getRenderHeight());
        })
        .def("_viewport_cameras", [](App& app) {
            std::vector<std::string> paths;
            if (auto* scene = app.getScene()) {
                scene->getRootPrim()->traverse([&](Scene::Prim* prim) {
                    if (prim->hasCameraComponent() && !app.isPreviewPrim(prim))
                        paths.push_back(prim->getPath());
                });
            }
            std::sort(paths.begin(), paths.end());
            return paths;
        })
        .def("_view_scene_camera", &App::viewSceneCamera, py::arg("path"))
        .def("_set_editor_action", &App::setEditorAction,
             py::arg("callback"), py::arg("reparent") = nullptr)
        .def("_reparent_prim", [](App& app, const std::string& path, const std::string& parent,
                                  std::optional<size_t> index, const EditorPrimState* restore) {
            auto& prim = app.editablePrim(path);
            const auto previous = app.reparentScenePrim(path, parent, index);
            if (restore && restore->ops)
                prim.getTransformComponent()->restoreLocalOps(*restore->ops);
            app.acceptSceneEdit(prim.getPath());
            return py::make_tuple(prim.getPath(), previous);
        }, py::arg("path"), py::arg("parent"), py::arg("index") = py::none(),
           py::arg("restore") = nullptr)
        .def("_editor_subtree", &App::editorSubtree)
        .def("_set_subtree_present", &PyApp::setEditorSubtree,
             py::arg("tree").none(false), py::arg("present"))
        .def("_mesh_matches_collider", [](App& app, const std::string& path) {
            return matchesCollider(app.editablePrim(path));
        })
        .def("_resize_colliders", [](App& app, const std::string& path, EditorPrimState state,
                                     const std::vector<ColliderSize>& sizes, bool resizeMesh) {
            if (state.colliders.empty() || sizes.size() != state.colliders.size())
                throw std::invalid_argument("Collider count changed");
            if (resizeMesh && sizes != state.colliders) {
                auto& prim = app.editablePrim(path);
                if (prim.getMeshData() != state.bodyMesh || !matchesCollider(prim))
                    throw std::invalid_argument("Mesh no longer matches the collider");
                const auto& s = sizes.front();
                const auto* sphere = std::get_if<Scene::SphereSource>(&state.bodyMesh->source);
                state.bodyMesh = std::make_shared<Scene::MeshData>(
                    sphere ? Geometry::createSphere(s[0], sphere->longitudes, sphere->latitudes)
                           : Geometry::createBox(2 * s[0], 2 * s[1], 2 * s[2]));
            }
            state.colliders = sizes;
            return state;
        })
        .def("_editor_prim", [](App& app, const std::string& path) {
            auto& prim = app.editablePrim(path);
            EditorPrimState state{std::nullopt, prim.computeLocalMatrix(), prim.getManipulationPolicy(),
                                  prim.getDisplayColorAlpha(), prim.isActive(), prim.isVisible()};
            state.authored = Scene::TransformKey::authored(prim);
            if (const auto* timeline = app.sceneTimeline())
                state.track = timeline->findTrack(path);
            if (!state.track)
                state.ops = prim.getTransformComponent()->localOps();
            if (const auto body = prim.getRigidBodyComponent()) {
                if (body->isDynamic())
                    state.initialVelocity.emplace(body->linearVelocity(), body->angularVelocity());
                for (const auto& shape : body->data().collisionGeoms)
                    state.colliders.push_back({shape.size[0], shape.size[1], shape.size[2]});
                state.bodyMesh = prim.getMeshData();
            }
#ifdef KANGENGINE_USE_USD
            if (app.hasLinkedStage()) {
                state.usd = Scene::USDSceneIO::opinions(app.linkedStage(), path);
                if (const auto camera = prim.getCameraComponent())
                    state.lens = glm::vec3(camera->verticalFovDegrees(),
                                           camera->nearPlane(), camera->farPlane());
                if (const auto light = prim.getLightComponent())
                    state.emission = light->colorIntensity();
            }
#endif
            return state;
        })
        .def("_apply_scene_key", [](App& app, const std::string& path, const EditorPrimState& state) {
            app.restoreSceneTrack(app.editablePrim(path), state.track);
        })
        .def("_restore_editor_prim", [](App& app, const std::string& path,
                                        const EditorPrimState& state) {
            auto& prim = app.editablePrim(path);
            auto transform = prim.getTransformComponent();
            if (!app.hasLinkedStage() && (state.track || app.hasSceneTransformKeys(path)))
                app.restoreSceneTrack(prim, state.track);
            if (state.ops && transform->localOps() != *state.ops)
                transform->restoreLocalOps(*state.ops);
            prim.setManipulationPolicy(state.policy);
            prim.setActive(state.active);
            prim.setVisible(state.visible);
            if (!state.colliders.empty()) {
                auto body = prim.getRigidBodyComponent();
                if (!body || body->data().collisionGeoms.size() != state.colliders.size())
                    throw std::invalid_argument(path + ": collider count changed");
                auto desc = body->data();
                bool changed = false;
                for (size_t i = 0; i < state.colliders.size(); ++i) {
                    const auto& size = state.colliders[i];
                    auto& current = desc.collisionGeoms[i].size;
                    changed |= !std::equal(size.begin(), size.end(), current);
                    std::copy(size.begin(), size.end(), current);
                }
                if (changed)
                    body->setData(desc, body->isDynamic());
                if (state.bodyMesh && prim.getMeshData() != state.bodyMesh) {
                    auto& resources = app.getSceneResourceManager();
                    auto mesh = prim.getMeshComponent();
                    const auto handle = resources.registerMesh(
                        prim.getName(), state.bodyMesh, "scene://mesh" + path);
                    mesh->setMeshData(state.bodyMesh);
                    mesh->setResourceHandle(handle);
                    resources.invalidateUsageCache();
                    if (app.isPrimSelected(&prim))
                        app.selectPrim(&prim);
                }
            }
            if (state.initialVelocity) {
                const auto body = prim.getRigidBodyComponent();
                if (!body || !body->isDynamic())
                    throw std::invalid_argument(path + ": missing dynamic rigid body");
                const auto& [linear, angular] = *state.initialVelocity;
                if (linear != body->linearVelocity() || angular != body->angularVelocity())
                    body->setInitialVelocity(linear, angular);
            }
#ifdef KANGENGINE_USE_USD
            if (state.lens) {
                const auto camera = prim.getCameraComponent();
                if (!camera)
                    throw std::invalid_argument(path + ": missing camera");
                const auto& lens = *state.lens;
                if (camera->verticalFovDegrees() != lens.x ||
                    camera->nearPlane() != lens.y || camera->farPlane() != lens.z)
                    camera->setPerspective(lens.x, lens.y, lens.z);
            }
            if (state.emission) {
                const auto light = prim.getLightComponent();
                if (!light)
                    throw std::invalid_argument(path + ": missing light");
                light->setColorIntensity(*state.emission);
            }
#endif
            if (auto render = prim.getRenderComponent()) {
                if (state.tint)
                    render->setDisplayColor(*state.tint);
                else
                    render->clearDisplayColor();
            }
        })
        .def("_set_editor_background", [](App& app) {
            app.getRenderer().setBackgroundColor(ViewportPanel::defaultBackground);
        })
        .def("_set_editor_controls", [](App& app, std::function<void()> fileTools,
                                        std::function<bool(Scene::Prim*)> inspect,
                                        std::function<std::string(const RayPickResult&)> describeHover,
                                        std::function<bool()> toolOwnsInput,
                                        std::function<void()> header, std::function<void()> overlay) {
            auto& layout = app.panelLayout();
            auto* menu = dynamic_cast<MenuBarPanel*>(layout.findPanel("Menu Bar"));
            auto* inspector = dynamic_cast<InspectorPanel*>(
                layout.findPanel(PanelLayout::PANEL_INSPECTOR));
            auto* viewport = dynamic_cast<ViewportPanel*>(
                layout.findPanel(PanelLayout::PANEL_VIEWPORT));
            if (!menu || !inspector || !viewport)
                throw std::runtime_error("Initialize the editor UI before setting controls");
            menu->drawFileTools = std::move(fileTools);
            inspector->drawPreviewInspector = std::move(inspect);
            viewport->describeHover = std::move(describeHover);
            viewport->toolOwnsInput = std::move(toolOwnsInput);
            viewport->drawHeader = std::move(header);
            viewport->drawOverlay = std::move(overlay);
        })
        .def("_remember_editor_file", [](App& app, const std::string& path) {
            app.preferences().rememberFile(path);
        })
        .def("_editor_welcome", [](App& app) {
            auto* menu = dynamic_cast<MenuBarPanel*>(app.panelLayout().findPanel("Menu Bar"));
            if (!menu || !hasImGuiFrame())
                throw std::runtime_error("Welcome requires an active editor UI frame");
            return menu->welcome();
        })
        .def("_draw_render_settings", [](App& app) {
            if (hasImGuiFrame())
                RendererWidgets::renderSettings(app.getRenderer());
        })
        .def("_configure_camera_output", [](App& app, int width, int height, bool debug) {
            auto* panel = cameraPanel(app);
            if (!panel || !app.getRasterizer())
                return false;
            panel->configureOutput(width, height, debug);
            return true;
        })
        .def("_unlock_output_camera", [](App& app) {
            if (auto* panel = cameraPanel(app))
                panel->unlock();
        })
        .def("_result_texture", [](App& app, const py::array& pixels) {
            // The result tab owns this transient UI image, outside the authored scene.
            auto* device = app.getGraphicsDevice();
            if (!device)
                throw std::runtime_error("Render Result requires a UI graphics device");
            return device->createTexture(textureViewFromArray(pixels), Backend::SamplerDesc{});
        })
        .def("_update_result_texture", [](App& app, Backend::Texture& texture, const py::array& pixels) {
            auto* device = app.getGraphicsDevice();
            if (!device)
                throw std::runtime_error("Updating a preview requires a UI graphics device");
            const auto image = textureViewFromArray(pixels);
            if (image.channels != 4)
                throw py::value_error("Preview updates require RGBA pixels");
            device->uploadTextureRows(&texture, image, 0, image.height);
        }, py::arg("texture"), py::arg("pixels").noconvert())
        .def("_capture_camera_output", [](App& app, const std::string& pngPath,
                                          bool transparent) -> py::object {
            auto* panel = cameraPanel(app);
            if (!panel)
                throw std::runtime_error("Camera output requires the native renderer");
            auto image = panel->captureOutput(transparent);
            if (pngPath.empty())
                return imageArray(std::move(image));
            if (!App::writeImagePNG(image, pngPath))
                throw std::runtime_error("Cannot write " + pngPath);
            return py::none();
        }, py::arg("png_path") = "", py::arg("transparent") = false)
        .def_property_readonly("_editor_addons", [](App& app) {
            return app.preferences().editorAddons();
        })
        .def_property_readonly("_editor_addon_folders", [](App& app) {
            return app.preferences().editorAddonFolders();
        })
        .def("_save_editor_addons", [](App& app, const std::vector<std::string>& ids,
                                       const std::optional<std::vector<std::string>>& folders) {
            auto& prefs = app.preferences();
            return prefs.saveEditorAddons(ids, folders ? *folders : prefs.editorAddonFolders());
        }, py::arg("ids"), py::arg("folders") = py::none())
        .def_property_readonly("_panel_layout", &App::panelLayout,
                               py::return_value_policy::reference_internal)
        .def_property_readonly("_physics_preview_active", &App::physicsPreviewActive)
        .def("_motion_preview_root", &App::motionPreviewRoot)
        .def("_draw_physics_inspector", &App::drawPhysicsInspector)
        .def("_set_physics_preview_factory", [](App& app, py::object factory) {
            if (factory.is_none()) {
                app.setPhysicsPreviewFactory({});
                return;
            }
            app.setPhysicsPreviewFactory(
                [&app, factory = std::move(factory)](
                    Scene::Prim& root, UpAxis axis, double dt) {
                    py::gil_scoped_acquire gil;
                    auto runtime = factory(
                        py::cast(&root, py::return_value_policy::reference),
                        axis, dt);
                    auto session = std::make_unique<PyPhysicsPreview>(
                        app, std::move(runtime));
                    session->start();
                    return session;
                });
        })
        .def("_set_physics_inspector_callback", &App::setPhysicsInspectorCallback)
        .def("_set_physics_inspector_sync_callback",
             &App::setPhysicsInspectorSyncCallback)
        .def("_set_physics_inspector_pick_callback", &App::setPhysicsInspectorPickCallback)
        .def("get_dropped_wall_time", &App::getDroppedWallTime)
        .def(
            "get_ui_scale",
            [](const App& self) { return self.getUiScale().value(); },
            "Return the current UI scale factor.")
        .def("set_camera_move_speed", &App::setCameraMoveSpeed,
             py::arg("speed"), "Set interactive camera movement speed.")
        .def("get_camera_move_speed", &App::getCameraMoveSpeed,
             "Return interactive camera movement speed.")
        .def(
            "_set_camera_input_callback",
            [](App& app,
               std::function<bool(const char*, float, float)> callback) {
                app.inputController().cameraInput = std::move(callback);
            },
            py::arg("callback"))
        .def_property(
            "camera_keyboard_enabled", &App::getCameraKeyboardEnabled,
            &App::setCameraKeyboardEnabled,
            "Enable WASD camera movement; mouse navigation is unaffected.")
        .def_property_readonly("keyboard_input_captured",
                               &App::isKeyboardInputCaptured,
                               "Whether UI currently owns keyboard input.")
        .def("set_skybox",
             py::overload_cast<const std::string&>(&App::setSkybox),
             py::arg("cross_image_path"),
             "Set a skybox from one cross-layout cubemap image.")
        .def(
            "set_skybox",
            py::overload_cast<const std::vector<std::string>&>(&App::setSkybox),
            py::arg("face_paths"),
            "Set a skybox from six cubemap face image paths.")
        .def(
            "start", [](App& self) { self.start(false); },
            py::call_guard<py::gil_scoped_release>(),
            "Enter the application loop; close after Python-owned cleanup.")
        .def("close", &App::close,
             "Release the application and graphics context on its creating "
             "thread.")
        .def("update_and_draw", &App::updateAndDraw,
             py::call_guard<py::gil_scoped_release>(),
             "Process events, run pre_update and due fixed_update callbacks, "
             "then draw and present one frame.")
        .def("process_events", &App::processEvents,
             py::call_guard<py::gil_scoped_release>(),
             "Poll window events and handle input without running update "
             "callbacks.")
        .def("draw_frame", &App::drawFrame,
             py::call_guard<py::gil_scoped_release>(),
             "Run pre_render/render/post_render, capture and present the "
             "current "
             "state without polling events or scheduling updates.")
        .def(
            "_render_views",
            [](App& self, const std::vector<std::string>& paths, const py::object& out,
               const std::optional<std::vector<int>>& envIds, bool shadows,
               const py::object& depth, const py::object& normals, const py::object& segmentation,
               bool tiled, const std::optional<py::array_t<float, py::array::c_style>>& opticalPoses,
               bool msaa, bool postprocess) {
                static const std::vector<int> emptyIds;
                if (opticalPoses && (opticalPoses->ndim() != 2 || opticalPoses->shape(1) != 7 ||
                                     size_t(opticalPoses->shape(0)) != paths.size()))
                    throw std::invalid_argument("optical_poses must have shape [views, 7]");
                const float* poses = opticalPoses ? opticalPoses->data() : nullptr;
                if (envIds && envIds->empty())
                    throw std::invalid_argument("env_ids must not be empty");
                CameraOutputs outputs{paths.size()};
                auto* pixels = outputs.get<uint8_t>(out, "out", "uint8", 4);
                CameraSurfaces surfaces;
                surfaces.depth = outputs.get<float>(depth, "depth", "float32", 1);
                surfaces.normals = outputs.get<float>(normals, "normals", "float32", 3);
                surfaces.segmentation = outputs.get<int32_t>(segmentation, "segmentation", "int32", 1);
                surfaces.pixelCount = paths.size() * outputs.height * outputs.width;
                const size_t bytes = pixels ? surfaces.pixelCount * (outputs.withAlpha ? 4 : 3) : 0;
                py::gil_scoped_release release;
                self.renderViews(paths, outputs.width, outputs.height, pixels, bytes,
                                 envIds ? *envIds : emptyIds, shadows, outputs.withAlpha,
                                 surfaces, outputs.cuda, tiled, poses, msaa, postprocess);
            },
            py::arg("camera_paths"), py::arg("out").noconvert(),
            py::arg("env_ids") = py::none(), py::arg("shadows") = true,
            py::arg("depth").noconvert() = py::none(),
            py::arg("normals").noconvert() = py::none(),
            py::arg("segmentation").noconvert() = py::none(), py::arg("tiled") = false,
            py::arg("optical_poses").noconvert() = py::none(),
            py::arg("msaa") = true, py::arg("postprocess") = true)
        .def(
            "read_rgb_pixels",
            [](App& self, bool flipY) {
                return imageArray(self.readImage(flipY));
            },
            py::arg("flip_y") = true,
            "Read the current framebuffer as a uint8 RGB numpy array.")
        .def(
            "read_rgb_pixels_resized",
            [](App& self, int width, int height, bool flipY) {
                return imageArray({width, height,
                                   self.readRgbPixelsResized(width, height, flipY)});
            },
            py::arg("width"), py::arg("height"), py::arg("flip_y") = true,
            "Resize the completed frame and return uint8 RGB.")
        .def("write_pixels_png", &App::writePixelsPNG, py::arg("path"),
             py::arg("flip_y") = true,
             "Write the current framebuffer to a PNG file.")
        .def("should_close", &App::shouldClose,
             "Return true when the application window should close.")
        .def("request_close", &App::requestClose,
             "Request a clean exit from the application loop.")
        .def("setup", &App::setup,
             "User override called once after initialization.")
        .def("pre_update", &App::preUpdate,
             "User override called once before fixed updates each frame.")
        .def("fixed_update", &App::fixedUpdate, py::arg("fixed_dt"),
             "User override called zero or more times at a fixed timestep.")
        .def("pre_render", &App::preRender,
             "User override called before each frame is rendered.")
        .def("render", &App::render,
             "User override called during each frame render.")
        .def("post_render", &App::postRender,
             "User override called after each frame is rendered.")
        .def("on_ray_picked", &App::onRayPicked, py::arg("result"),
             "User override called when ray picking selects an object.")
        .def("on_ray_pick_hover", &App::onRayPickHover, py::arg("result"),
             "User override called when ray picking hovers an object.")
        .def("on_force_drag_begin", &App::onForceDragBegin, py::arg("result"),
             py::arg("target"),
             "User override called when force dragging begins.")
        .def("on_force_drag_update", &App::onForceDragUpdate, py::arg("result"),
             py::arg("target"),
             "User override called while force dragging updates.")
        .def("on_force_drag_end", &App::onForceDragEnd,
             "User override called when force dragging ends.")
        .def("get_interaction_mode", &App::getInteractionMode,
             "Return the active viewport interaction mode.")
        .def("set_interaction_mode", &App::setInteractionMode, py::arg("mode"),
             "Set the active viewport interaction mode.")
        .def("get_ui_layout_mode", &App::getUILayoutMode,
             "Return the active UI layout mode.")
        .def("set_ui_layout_mode", &App::setUILayoutMode, py::arg("mode"),
             "Switch between viewer, editor, and overlay UI layouts.")
        .def("get_gizmo_operation", &App::getGizmoOperation,
             "Return the active transform gizmo operation.")
        .def("set_gizmo_operation", &App::setGizmoOperation,
             py::arg("operation"),
             "Set the transform gizmo to translate, rotate, scale, or all.")
        .def("get_gizmo_space", &App::getGizmoSpace,
             "Return whether the transform gizmo uses local or world axes.")
        .def("set_gizmo_space", &App::setGizmoSpace, py::arg("space"),
             "Set the transform gizmo axis space.")
        .def("select_prim", &App::selectPrim, py::arg("prim"),
             "Select a scene prim for viewport editing.")
        .def("set_external_force_drag_enabled",
             &App::setExternalForceDragEnabled, py::arg("enabled"),
             "Opt an ExternalBuffer simulation adapter into force-drag "
             "callbacks. Disabled by default.")
        .def("get_external_force_drag_enabled",
             &App::getExternalForceDragEnabled,
             "Return whether ExternalBuffer force-drag callbacks are enabled.")
        .def("has_selection", &App::hasSelection,
             "Return true when a scene object is selected.")
        .def("get_selection", &App::getSelection, py::return_value_policy::copy,
             "Return the current selection; its prim is non-owning.")
        .def("clear_selection", &App::clearSelection,
             "Clear the current scene selection.")
        .def(
            "raycast",
            [](const App& self, const glm::vec3& origin,
               const glm::vec3& direction) {
                return self.raycast(Geometry::Ray(origin, direction));
            },
            py::arg("origin"), py::arg("direction"),
            "Query the nearest mesh surface along a world-space ray without "
            "changing selection. Uses the last frame's CPU transforms; skips "
            "skinned/deformed meshes and GPU-only transforms. Tests both "
            "triangle sides without material alpha tests.")
        .def("get_graphics_device", &App::getGraphicsDevice,
             py::return_value_policy::reference,
             "Return the window/UI graphics device, or None without a window.")
        .def(
            "get_renderer", [](App& self) { return &self.getRenderer(); },
            py::return_value_policy::reference,
            "Return the application's renderer.")
        .def(
            "get_scene_render_system",
            [](App& self) { return &self.getSceneRenderSystem(); },
            py::return_value_policy::reference_internal,
            "Return the scene-to-renderer component registry.")
        .def(
            "get_scene_resource_manager",
            [](App& self) { return &self.getSceneResourceManager(); },
            py::return_value_policy::reference_internal,
            "Return the scene-scoped resource manager used by Resource prim "
            "mirrors.")
        .def(
            "add_skinned_renderable",
            [](App* self, Material* material, Scene::Prim* prim,
               std::shared_ptr<Scene::SkinnedMeshData> skinnedMesh,
               TransformSource transformSource) {
                if (!skinnedMesh)
                    throw py::value_error("skinned_mesh_data is None");
                return self->addSkinnedRenderable(material, prim, *skinnedMesh,
                                                  transformSource);
            },
            py::arg("material"), py::arg("prim"), py::arg("skinned_mesh_data"),
            py::arg("transform_source") = TransformSource::SceneGraph,
            "Compatibility/low-level path: create a skinned renderable using "
            "a material and return its internal renderer handle.")
        .def(
            "_add_scene_renderable",
            [](App& self, Material* material, Scene::Prim& prim,
               TransformSource transformSource) {
                auto component = self.getSceneRenderSystem().addRenderable(
                    prim, material, transformSource);
                self.getSceneResourceManager().invalidateUsageCache();
                return component;
            },
            py::arg("material"), py::arg("prim"),
            py::arg("transform_source") = TransformSource::SceneGraph)
        .def(
            "add_renderable",
            [](App* self, Material* material, Scene::Prim* prim,
               TransformSource transformSource) {
                return self->addRenderable(material, prim, transformSource);
            },
            py::arg("material"), py::arg("prim"),
            py::arg("transform_source") = TransformSource::SceneGraph,
            "Compatibility/low-level path: create a renderable for a scene "
            "prim using a material and return its internal renderer handle. "
            "Prefer app.scene.add_renderable(...) for authored scene objects.")
        .def(
            "remove_prim",
            [](App* self, const std::string& path) {
                return self->removePrim(path);
            },
            py::arg("path"),
            "Remove a scene prim subtree and detach its renderable instances.")
        .def(
            "remove_prim",
            [](App* self, Scene::Prim* prim) { return self->removePrim(prim); },
            py::arg("prim"),
            "Remove a scene prim subtree and detach its renderable instances.")
        .def(
            "update_renderable_transforms",
            [](App* self, uint32_t handle, const FloatArray& transforms,
               py::object colors) {
                auto t = mat4ArrayView(transforms, "transforms");
                const float* colorData = nullptr;
                size_t colorCount = 0;
                if (!colors.is_none()) {
                    auto colorArray = colors.cast<FloatArray>();
                    auto c = vec4ArrayView(colorArray, "colors");
                    if (c.count != 1 && c.count != t.count) {
                        throw py::value_error(
                            "colors must have length 1 or match transforms");
                    }
                    colorData = c.data;
                    colorCount = c.count;
                }
                self->updateRenderableTransforms(handle, t.data, colorData,
                                                 t.count, colorCount);
            },
            py::arg("handle"), py::arg("transforms"),
            py::arg("colors") = py::none(),
            "Low-level handle path: replace instance transforms, optionally "
            "with per-instance colors. Prefer RenderablePrimView or "
            "SimVisualBatch helpers when available.")
        .def(
            "set_renderable_colors",
            [](App* self, uint32_t handle, const FloatArray& colors) {
                auto c = vec4ArrayView(colors, "colors");
                self->setRenderableColors(handle, c.data, c.count);
            },
            py::arg("handle"), py::arg("colors"),
            "Low-level handle path: set per-instance colors for a renderable.")
        .def(
            "set_renderable_double_sided",
            [](App* self, uint32_t handle, bool doubleSided) {
                self->setRenderableDoubleSided(handle, doubleSided);
            },
            py::arg("handle"), py::arg("enabled") = true,
            "Low-level handle path: enable or disable double-sided rendering. "
            "Prefer RenderablePrimView.set_double_sided() for scene objects.")
        .def(
            "set_renderable_casts_shadow",
            [](App* self, uint32_t handle, bool castsShadow) {
                self->setRenderableCastsShadow(handle, castsShadow);
            },
            py::arg("handle"), py::arg("enabled") = true,
            "Low-level handle path: enable or disable shadow casting. Prefer "
            "RenderablePrimView.set_casts_shadow() for scene objects.")
        .def(
            "set_renderable_alpha_mode",
            [](App* self, uint32_t handle, AlphaMode mode, float cutoff) {
                self->setRenderableAlphaMode(handle, mode, cutoff);
            },
            py::arg("handle"), py::arg("mode"), py::arg("cutoff") = 0.5f,
            "Low-level handle path: select opaque, alpha-mask, or alpha-blend "
            "rendering. Prefer RenderablePrimView.set_alpha_mode().")
        .def(
            "set_renderable_texture",
            [](App* self, uint32_t handle, Backend::Texture* texture,
               TextureRole role) {
                self->setRenderableTexture(handle, texture, role);
            },
            py::arg("handle"), py::arg("texture"), py::arg("role"),
            "Low-level handle path: attach a texture using a material texture "
            "role. Prefer RenderablePrimView.set_texture().")
        .def(
            "set_renderable_texture",
            [](App* self, uint32_t handle, Backend::Texture* texture,
               int slot) { self->setRenderableTexture(handle, texture, slot); },
            py::arg("handle"), py::arg("texture"), py::arg("slot") = 0,
            "Low-level handle path: attach a texture using a raw texture slot.")
        .def(
            "update_renderable_geometry",
            [](App* self, uint32_t handle, const FloatArray& positions,
               py::object normals) {
                auto p = vec3ArrayView(positions, "positions");
                const float* normalData = nullptr;
                size_t normalCount = 0;
                if (!normals.is_none()) {
                    auto normalArray = normals.cast<FloatArray>();
                    auto n = vec3ArrayView(normalArray, "normals");
                    if (n.count != p.count) {
                        throw py::value_error(
                            "normals must match positions length");
                    }
                    normalData = n.data;
                    normalCount = n.count;
                }
                self->updateRenderableGeometry(handle, p.data, normalData,
                                               p.count, normalCount);
            },
            py::arg("handle"), py::arg("positions"),
            py::arg("normals") = py::none(),
            "Low-level handle path: update dynamic vertex positions and "
            "optional normals.")
        .def(
            "update_renderable_skinning_matrices",
            [](App* self, uint32_t handle, const FloatArray& matrices) {
                auto m = mat4ArrayView(matrices, "bone_matrices");
                self->updateRenderableSkinningMatrices(handle, m.data, m.count);
            },
            py::arg("handle"), py::arg("bone_matrices"),
            "Low-level handle path: update bone matrices for a skinned "
            "renderable.")
        .def(
            "log_debug_lines",
            [](App* self, const std::string& path, const FloatArray& starts,
               const FloatArray& ends, py::object colors, float width,
               bool hidden, bool overlay) {
                auto s = vec3Array(starts, "starts");
                auto e = vec3Array(ends, "ends");
                if (s.size() != e.size()) {
                    throw py::value_error(
                        "starts and ends must have the same length");
                }
                std::vector<glm::vec4> c;
                if (!colors.is_none()) {
                    auto colorArray = colors.cast<FloatArray>();
                    c = vec4Array(colorArray, "colors");
                    if (!c.empty() && c.size() != 1 && c.size() != s.size()) {
                        throw py::value_error(
                            "colors must be empty, length 1, or match lines");
                    }
                }
                self->logDebugLines(path, s, e, c, width, hidden, overlay);
            },
            py::arg("path"), py::arg("starts"), py::arg("ends"),
            py::arg("colors") = py::none(), py::arg("width") = 1.0f,
            py::arg("hidden") = false, py::arg("overlay") = false,
            "Draw persistent debug line segments, optionally over scene depth.")
        .def(
            "log_debug_axes",
            [](App* self, const std::string& path, const FloatArray& transform,
               float length, float width, bool hidden, bool overlay) {
                auto t = mat4ArrayView(transform, "transform");
                if (t.count != 1) {
                    throw py::value_error(
                        "transform must be a single matrix with shape [16] "
                        "or [4, 4]");
                }

                const float* p = t.data;
                glm::mat4 m(1.0f);
                for (int row = 0; row < 4; ++row) {
                    for (int col = 0; col < 4; ++col)
                        m[col][row] = p[row * 4 + col];
                }
                self->logDebugAxes(path, m, length, width, hidden, overlay);
            },
            py::arg("path"), py::arg("transform"), py::arg("length") = 1.0f,
            py::arg("width") = 1.0f, py::arg("hidden") = false,
            py::arg("overlay") = false,
            "Draw XYZ debug axes from a transform matrix, optionally over "
            "scene depth.")
        .def("clear_debug_lines", &App::clearDebugLines, py::arg("path"),
             "Clear debug lines stored at a debug path.")
        .def(
            "log_debug_points",
            [](App* self, const std::string& path, const FloatArray& points,
               py::object colors, float size, bool hidden, bool overlay) {
                auto p = vec3Array(points, "points");
                std::vector<glm::vec4> c;
                if (!colors.is_none()) {
                    auto colorArray = colors.cast<FloatArray>();
                    c = vec4Array(colorArray, "colors");
                    if (!c.empty() && c.size() != 1 && c.size() != p.size()) {
                        throw py::value_error(
                            "colors must be empty, length 1, or match points");
                    }
                }
                self->logDebugPoints(path, p, c, size, hidden, overlay);
            },
            py::arg("path"), py::arg("points"), py::arg("colors") = py::none(),
            py::arg("size") = 6.0f, py::arg("hidden") = false,
            py::arg("overlay") = false,
            "Draw persistent debug points, optionally over scene depth.")
        .def("clear_debug_points", &App::clearDebugPoints, py::arg("path"),
             "Clear debug points stored at a debug path.")
        .def("set_debug_visible", &App::setDebugVisible, py::arg("path"),
             py::arg("visible"),
             "Show or hide existing line and point batches at an exact path.")
        .def("remove_debug", &App::removeDebug, py::arg("path"),
             "Remove line and point batches and release their buffers at an "
             "exact path.")
        .def("remove_all_debug", &App::removeAllDebug,
             "Remove all debug line and point batches and release their "
             "buffers.")
        .def(
            "set_world_text",
            [](App& self, const std::string& path, const std::string& text,
               const glm::vec3& position, const glm::vec4& color,
               float pixelSize, TextAlignment alignment,
               TextDepthMode depthMode, bool hidden) {
                WorldTextDesc desc;
                desc.text = text;
                desc.position = position;
                desc.color = color;
                desc.pixelSize = pixelSize;
                desc.alignment = alignment;
                desc.depthMode = depthMode;
                desc.hidden = hidden;
                self.setWorldText(path, desc);
            },
            py::arg("path"), py::arg("text"), py::arg("position"),
            py::arg("color") = glm::vec4(1.0f), py::arg("pixel_size") = 18.0f,
            py::arg("alignment") = TextAlignment::Center,
            py::arg("depth_mode") = TextDepthMode::DepthTested,
            py::arg("hidden") = false,
            "Create or replace screen-aligned text at a world position.")
        .def("set_world_text_string", &App::setWorldTextString, py::arg("path"),
             py::arg("text"),
             "Update the string of an existing world-text entry.")
        .def("set_world_text_position", &App::setWorldTextPosition,
             py::arg("path"), py::arg("position"),
             "Update the position of an existing world-text entry.")
        .def("set_world_text_hidden", &App::setWorldTextHidden, py::arg("path"),
             py::arg("hidden"), "Show or hide an existing world-text entry.")
        .def("remove_world_text", &App::removeWorldText, py::arg("path"),
             "Remove one world-text entry.")
        .def("clear_world_text", &App::clearWorldText,
             "Remove every world-text entry.")
        .def(
            "set_screen_text",
            [](App& self, const std::string& path, const std::string& text,
               const glm::vec2& position, const glm::vec4& color,
               float pixelSize, TextAlignment alignment, ScreenAnchor anchor,
               bool hidden) {
                ScreenTextDesc desc;
                desc.text = text;
                desc.position = position;
                desc.color = color;
                desc.pixelSize = pixelSize;
                desc.alignment = alignment;
                desc.anchor = anchor;
                desc.hidden = hidden;
                self.setScreenText(path, desc);
            },
            py::arg("path"), py::arg("text"), py::arg("position"),
            py::arg("color") = glm::vec4(1.0f), py::arg("pixel_size") = 18.0f,
            py::arg("alignment") = TextAlignment::Left,
            py::arg("anchor") = ScreenAnchor::TopLeft,
            py::arg("hidden") = false,
            "Create or replace text anchored in viewport pixel coordinates.")
        .def("set_screen_text_string", &App::setScreenTextString,
             py::arg("path"), py::arg("text"),
             "Update the string of an existing screen-text entry.")
        .def("set_screen_text_position", &App::setScreenTextPosition,
             py::arg("path"), py::arg("position"),
             "Update the pixel offset of an existing screen-text entry.")
        .def("set_screen_text_hidden", &App::setScreenTextHidden,
             py::arg("path"), py::arg("hidden"),
             "Show or hide an existing screen-text entry.")
        .def("remove_screen_text", &App::removeScreenText, py::arg("path"),
             "Remove one screen-text entry.")
        .def("clear_screen_text", &App::clearScreenText,
             "Remove every screen-text entry.")
        .def("set_light_direction", &App::setLightDirection,
             py::arg("direction"),
             "Set the main light's local emitted-ray direction.")
        .def("set_light_color", &App::setLightColor, py::arg("color"),
             "Set the main light color.")
        .def("set_light_intensity", &App::setLightIntensity,
             py::arg("intensity"), "Set the main light intensity.")
        .def("set_light_ambient", &App::setLightAmbient, py::arg("ambient"),
             "Set ambient light intensity.")
        .def(
            "set_background_color",
            [](App& self, const glm::vec4& color) {
                self.getRenderer().setBackgroundColor(color);
            },
            py::arg("color"), "Set the renderer clear/background color.")
        .def(
            "set_ground_style",
            [](App& self, const glm::vec4& checkerA, const glm::vec4& checkerB,
               const glm::vec4& gridColor, bool showGrid, bool usePbr,
               float metallic, float roughness, float gridScale,
               float lineWidth, float gridEmission) {
                auto background = self.getRenderer().settings().background;
                background.checkerColor1 = checkerA;
                background.checkerColor2 = checkerB;
                background.gridColor = gridColor;
                background.showGrid = showGrid;
                background.groundShadingModel = usePbr
                                                    ? GroundShadingModel::Pbr
                                                    : GroundShadingModel::Phong;
                background.groundMetallic = std::clamp(metallic, 0.0f, 1.0f);
                background.groundRoughness = std::clamp(roughness, 0.04f, 1.0f);
                background.gridScale = std::max(gridScale, 0.0001f);
                background.gridLineWidth =
                    std::clamp(lineWidth, 0.0001f, 0.49f);
                background.gridEmission = std::max(gridEmission, 0.0f);
                self.getRenderer().setGroundStyle(background);
            },
            py::arg("checker_a"), py::arg("checker_b"), py::arg("grid_color"),
            py::arg("show_grid") = true, py::arg("use_pbr") = false,
            py::arg("metallic") = 0.0f, py::arg("roughness") = 0.8f,
            py::arg("grid_scale") = 1.0f, py::arg("line_width") = 0.005f,
            py::arg("grid_emission") = 0.0f,
            "Configure the standard ground shading and procedural grid.")
        .def("set_exposure",
             [](App& self, float exposure) {
                 self.getRenderer().setExposure(exposure);
             },
             py::arg("exposure"),
             "Set a linear brightness multiplier before tone mapping; "
             "1 is unchanged.")
        .def(
            "set_gamma",
            [](App& self, float gamma) {
                self.getRenderer().native();
                self.getRenderer().settings().gamma = std::max(0.001f, gamma);
            },
            py::arg("gamma"), "Set display gamma used by post processing.")
        .def(
            "set_tone_map",
            [](App& self, ToneMapMode mode, float exposure) {
                self.getRenderer().native();
                RendererSettings& settings = self.getRenderer().settings();
                settings.toneMapMode = mode;
                settings.toneMapExposure = std::max(0.0f, exposure);
            },
            py::arg("mode"), py::arg("exposure") = 1.0f,
            "Configure tone mapping mode and exposure.")
        .def(
            "set_bloom",
            [](App& self, bool enabled, float threshold, float intensity,
               int iterations, int downsample) {
                self.getRenderer().native();
                BloomConfig& bloom = self.getRenderer().settings().bloom;
                bloom.enabled = enabled;
                bloom.threshold = std::max(0.0f, threshold);
                bloom.intensity = std::max(0.0f, intensity);
                bloom.iterations = std::clamp(iterations, 0, 32);
                bloom.downsample = std::clamp(downsample, 1, 16);
            },
            py::arg("enabled"), py::arg("threshold") = 1.0f,
            py::arg("intensity") = 0.08f, py::arg("iterations") = 6,
            py::arg("downsample") = 2, "Configure bloom post processing.")
        .def("check_error", &App::checkError,
             "Check and report backend graphics errors.")
        .def(
            "is_key_pressed", &App::isKeyPressed,
            py::arg("key"), "Return true while a keyboard key is pressed.")
        .def(
            "_is_gamepad_connected",
            [](App& self, int index) {
                if (!self.getWindow() || index < 0 ||
                    index > GLFW_JOYSTICK_LAST)
                    return false;
                int mappedIndex = 0;
                for (int joystick = GLFW_JOYSTICK_1;
                     joystick <= GLFW_JOYSTICK_LAST; ++joystick) {
                    if (glfwJoystickIsGamepad(joystick) != GLFW_TRUE)
                        continue;
                    int axisCount = 0;
                    const float* axes =
                        glfwGetJoystickAxes(joystick, &axisCount);
                    if (axisCount >= 4 && axes[0] <= -0.999f &&
                        axes[1] <= -0.999f && axes[2] <= -0.999f &&
                        axes[3] <= -0.999f)
                        continue;
                    if (mappedIndex++ == index)
                        return true;
                }
                return false;
            },
            py::arg("index") = 0,
            "Return whether a GLFW-mapped gamepad is connected.")
        .def(
            "_list_joysticks",
            [](App& self) {
                py::list result;
                if (!self.getWindow())
                    return result;
                for (int joystick = GLFW_JOYSTICK_1;
                     joystick <= GLFW_JOYSTICK_LAST; ++joystick) {
                    if (glfwJoystickPresent(joystick) != GLFW_TRUE)
                        continue;
                    py::dict info;
                    const char* name = glfwGetJoystickName(joystick);
                    const char* guid = glfwGetJoystickGUID(joystick);
                    info["index"] = joystick - GLFW_JOYSTICK_1;
                    info["name"] = name ? name : "";
                    info["guid"] = guid ? guid : "";
                    info["mapped"] =
                        glfwJoystickIsGamepad(joystick) == GLFW_TRUE;
                    int axisCount = 0;
                    const float* axes =
                        glfwGetJoystickAxes(joystick, &axisCount);
                    py::list axisValues;
                    for (int axis = 0; axis < axisCount; ++axis)
                        axisValues.append(axes[axis]);
                    info["axes"] = std::move(axisValues);

                    int buttonCount = 0;
                    const unsigned char* buttons =
                        glfwGetJoystickButtons(joystick, &buttonCount);
                    py::list buttonValues;
                    for (int button = 0; button < buttonCount; ++button)
                        buttonValues.append(buttons[button] == GLFW_PRESS);
                    info["buttons"] = std::move(buttonValues);
                    result.append(std::move(info));
                }
                return result;
            },
            "List raw GLFW joysticks and whether each has a gamepad mapping.")
        .def(
            "_get_gamepad_state",
            [](App& self, int index) -> py::dict {
                py::dict result;
                result["connected"] = false;
                result["name"] = "";
                if (!self.getWindow() || index < 0 ||
                    index > GLFW_JOYSTICK_LAST)
                    return result;
                int joystick = -1;
                int mappedIndex = 0;
                for (int candidate = GLFW_JOYSTICK_1;
                     candidate <= GLFW_JOYSTICK_LAST; ++candidate) {
                    if (glfwJoystickIsGamepad(candidate) != GLFW_TRUE)
                        continue;
                    int axisCount = 0;
                    const float* axes =
                        glfwGetJoystickAxes(candidate, &axisCount);
                    if (axisCount >= 4 && axes[0] <= -0.999f &&
                        axes[1] <= -0.999f && axes[2] <= -0.999f &&
                        axes[3] <= -0.999f)
                        continue;
                    if (mappedIndex++ == index) {
                        joystick = candidate;
                        break;
                    }
                }
                if (joystick < 0)
                    return result;
                GLFWgamepadstate state{};
                if (glfwGetGamepadState(joystick, &state) != GLFW_TRUE)
                    return result;

                const char* name = glfwGetGamepadName(joystick);
                result["connected"] = true;
                result["name"] = name ? name : "";
                result["a"] =
                    state.buttons[GLFW_GAMEPAD_BUTTON_A] == GLFW_PRESS;
                result["b"] =
                    state.buttons[GLFW_GAMEPAD_BUTTON_B] == GLFW_PRESS;
                result["x"] =
                    state.buttons[GLFW_GAMEPAD_BUTTON_X] == GLFW_PRESS;
                result["y"] =
                    state.buttons[GLFW_GAMEPAD_BUTTON_Y] == GLFW_PRESS;
                result["left_bumper"] =
                    state.buttons[GLFW_GAMEPAD_BUTTON_LEFT_BUMPER] ==
                    GLFW_PRESS;
                result["right_bumper"] =
                    state.buttons[GLFW_GAMEPAD_BUTTON_RIGHT_BUMPER] ==
                    GLFW_PRESS;
                result["back"] =
                    state.buttons[GLFW_GAMEPAD_BUTTON_BACK] == GLFW_PRESS;
                result["start"] =
                    state.buttons[GLFW_GAMEPAD_BUTTON_START] == GLFW_PRESS;
                result["guide"] =
                    state.buttons[GLFW_GAMEPAD_BUTTON_GUIDE] == GLFW_PRESS;
                result["left_thumb"] =
                    state.buttons[GLFW_GAMEPAD_BUTTON_LEFT_THUMB] == GLFW_PRESS;
                result["right_thumb"] =
                    state.buttons[GLFW_GAMEPAD_BUTTON_RIGHT_THUMB] ==
                    GLFW_PRESS;
                result["dpad_up"] =
                    state.buttons[GLFW_GAMEPAD_BUTTON_DPAD_UP] == GLFW_PRESS;
                result["dpad_right"] =
                    state.buttons[GLFW_GAMEPAD_BUTTON_DPAD_RIGHT] == GLFW_PRESS;
                result["dpad_down"] =
                    state.buttons[GLFW_GAMEPAD_BUTTON_DPAD_DOWN] == GLFW_PRESS;
                result["dpad_left"] =
                    state.buttons[GLFW_GAMEPAD_BUTTON_DPAD_LEFT] == GLFW_PRESS;
                result["left_x"] = state.axes[GLFW_GAMEPAD_AXIS_LEFT_X];
                result["left_y"] = state.axes[GLFW_GAMEPAD_AXIS_LEFT_Y];
                result["right_x"] = state.axes[GLFW_GAMEPAD_AXIS_RIGHT_X];
                result["right_y"] = state.axes[GLFW_GAMEPAD_AXIS_RIGHT_Y];
                result["left_trigger"] =
                    state.axes[GLFW_GAMEPAD_AXIS_LEFT_TRIGGER];
                result["right_trigger"] =
                    state.axes[GLFW_GAMEPAD_AXIS_RIGHT_TRIGGER];
                return result;
            },
            py::arg("index") = 0,
            "Poll one GLFW-mapped gamepad and return its current state.")
        .def("get_camera", &App::getCamera, py::return_value_policy::reference,
             "Return the application camera.")
        .def("set_active_scene_camera", &App::setActiveSceneCamera,
             py::arg("prim"),
             "Use a Camera Prim's CameraComponent as the viewport render "
             "camera.")
        .def("clear_active_scene_camera", &App::clearActiveSceneCamera,
             "Return viewport rendering to the editor navigation camera.")
        .def("has_active_scene_camera", &App::hasActiveSceneCamera,
             "Return whether a scene Camera Prim is active.")
        .def("active_scene_camera_path", &App::activeSceneCameraPath,
             "Return the active scene Camera Prim path, or an empty string.")
        .def("get_view_matrix", &App::getViewMatrix,
             "Return the current camera view matrix.")
        .def("get_projection_matrix", &App::getProjectionMatrix,
             "Return the current camera projection matrix.")
        .def("resize_headless", &App::resizeHeadless,
             py::arg("width"), py::arg("height"),
             py::call_guard<py::gil_scoped_release>(),
             "Resize a windowless App between frames; update camera aspect.")
        .def("_capture_ui_frame", [](App& app) {
            return imageArray(app.captureUIFrame());
        })
        .def("request_ui_image", &App::requestUIImage,
             py::call_guard<py::gil_scoped_release>(),
             "Capture a completed windowless UI frame, including panels. "
             "Return a request ID or None when the queue is full; App thread only.")
        .def("poll_ui_image", [](App& app) {
            std::optional<RenderImageCapture> capture;
            {
                py::gil_scoped_release release;
                capture = app.pollUIImage();
            }
            return captureArray(std::move(capture));
        }, "Return (request_id, owned top-down RGB uint8 [H, W, 3]) or None. "
           "Windowless UI only; use between frames on the App thread.")
        .def("send_pointer_event", &App::sendPointerEvent,
             py::arg("x"), py::arg("y"), py::arg("buttons"),
             py::arg("wheel_x") = 0.0, py::arg("wheel_y") = 0.0,
             "Send windowless UI pointer input on the App thread. Coordinates "
             "are top-left pixels; button bits are left=1, right=2, middle=4; "
             "wheel values are scroll steps. Use reset_remote_input on disconnect.")
        .def("send_key_event", &App::sendKeyEvent,
             py::arg("key"), py::arg("down"),
             "Queue a ke.keys key press/release for windowless UI. App thread only.")
        .def("send_text_input", &App::sendTextInput, py::arg("text"),
             "Queue UTF-8 characters for the focused windowless UI field. App thread only.")
        .def("reset_remote_input", &App::resetRemoteInput,
             "Cancel windowless UI gestures, held keys, and pending input on focus "
             "loss or disconnect. App thread only.")
        .def("get_width", &App::getWidth,
             "Return the window framebuffer width in pixels.")
        .def("get_height", &App::getHeight,
             "Return the window framebuffer height in pixels.")
        .def("get_render_width", &App::getRenderWidth,
             "Return the scene render width in pixels, excluding UI.")
        .def("get_render_height", &App::getRenderHeight,
             "Return the scene render height in pixels, excluding UI.")
        .def("get_scene", &App::getScene, py::return_value_policy::reference,
             "Return the active scene backend.");

    m.attr("App").attr("ray_pick") = m.attr("App").attr("raycast");

    py::class_<Bridge::SkinVisualBridge,
               std::unique_ptr<Bridge::SkinVisualBridge>>(
        m, "SkinVisual",
        "Skinned-character visual bridge created from an FBX asset.")
        .def_static(
            "from_fbx",
            [](App* app, Material* material, const std::string& fbxPath,
               const std::optional<std::string>& bindFbxPath,
               const std::string& primBasePath, int clipIndex, float fps,
               std::optional<float> scale, bool useMaterials,
               std::shared_ptr<Animation::SkeletonTree> skeletonTree,
               std::optional<UpAxis> upAxis) {
                if (skeletonTree &&
                    (bindFbxPath || clipIndex != -1 || fps != -1.0f))
                    throw py::value_error(
                        "skeleton_tree uses fbx_path as the skin source; do "
                        "not supply bind_fbx_path, clip_index or fps");
                const std::string& resolvedBindPath =
                    bindFbxPath.has_value() ? bindFbxPath.value() : fbxPath;
                return std::make_unique<Bridge::SkinVisualBridge>(
                    Bridge::SkinVisualBridge::fromFBXWithBind(
                        app, material, fbxPath, resolvedBindPath, primBasePath,
                        clipIndex, fps, scale, useMaterials,
                        std::move(skeletonTree), upAxis));
            },
            py::arg("app"), py::arg("material"), py::arg("fbx_path"),
            py::arg("bind_fbx_path") = py::none(),
            py::arg("path") = "/fbx_character", py::arg("clip_index") = -1,
            py::arg("fps") = -1.0f, py::arg("scale") = py::none(),
            py::arg("use_materials") = true, py::kw_only(),
            py::arg("skeleton_tree") = nullptr, py::arg("up_axis") = UpAxis::Y,
            "Load an FBX skin and clip, or connect only its skin to "
            "skeleton_tree by bone name. "
            "External skeletons use apply_state/apply_pose, not "
            "motion/apply_time; no retargeting is performed.")
        .def("apply_state", &Bridge::SkinVisualBridge::applyState,
             py::arg("state"))
        .def("apply_time", &Bridge::SkinVisualBridge::applyTime,
             py::arg("time"), py::arg("loop") = true)
        .def(
            "apply_pose",
            [](Bridge::SkinVisualBridge& self,
               py::array_t<float, py::array::c_style | py::array::forcecast>
                   rootTranslation,
               py::array_t<float, py::array::c_style | py::array::forcecast>
                   localRotationsWxyz) {
                py::buffer_info rootInfo = rootTranslation.request();
                if (rootInfo.size != 3) {
                    throw py::value_error(
                        "root_translation expected shape [3]");
                }
                const float* root = static_cast<const float*>(rootInfo.ptr);

                py::buffer_info rotInfo = localRotationsWxyz.request();
                const int joints = self.motion().numJoints();
                if (!((rotInfo.ndim == 2 && rotInfo.shape[0] == joints &&
                       rotInfo.shape[1] == 4) ||
                      (rotInfo.ndim == 1 && rotInfo.shape[0] == joints * 4))) {
                    throw py::value_error(
                        "local_rotations_wxyz expected shape [num_joints, 4] "
                        "or flat [num_joints * 4]");
                }
                const float* q = static_cast<const float*>(rotInfo.ptr);
                std::vector<Eigen::Quaternionf> rotations;
                rotations.reserve(static_cast<size_t>(joints));
                for (int i = 0; i < joints; ++i) {
                    const float* p = q + i * 4;
                    rotations.emplace_back(p[0], p[1], p[2], p[3]);
                }

                return self.applyPose(
                    Eigen::Vector3f(root[0], root[1], root[2]), rotations);
            },
            py::arg("root_translation"), py::arg("local_rotations_wxyz"))
        .def("set_visible", &Bridge::SkinVisualBridge::setVisible,
             py::arg("visible"))
        .def("set_pickable", &Bridge::SkinVisualBridge::setPickable,
             py::arg("pickable"),
             "Choose whether ray picking can hit the skinned meshes.")
        .def("_set_preview_opacity", &Bridge::SkinVisualBridge::setPreviewOpacity)
        .def("set_color", &Bridge::SkinVisualBridge::setColor, py::arg("color"))
        .def("set_casts_shadow", &Bridge::SkinVisualBridge::setCastsShadow,
             py::arg("enabled") = true)
        .def("remove", &Bridge::SkinVisualBridge::remove,
             "Remove all authored skin visual scene objects.")
        .def("motion", &Bridge::SkinVisualBridge::motion,
             py::return_value_policy::reference_internal)
        .def("num_meshes", [](const Bridge::SkinVisualBridge& self) {
            return self.meshes().size();
        });
}
