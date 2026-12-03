#include "engine/graphics/renderer/shader_library.hpp"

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

struct Fixture {
    std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("kang_shader_library_" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()));
    Fixture() { std::filesystem::create_directory(path); }
    ~Fixture() { std::filesystem::remove_all(path); }
    void write(const char* name, const char* text) {
        std::ofstream file(path / name);
        file << text;
        if (!file)
            throw std::runtime_error("Cannot write shader fixture");
    }
    std::string file(const char* name) const { return (path / name).string(); }
};
} // namespace

int main() {
    try {
        using KE::Backend::BackendType;
        Fixture fixture;
        fixture.write("shared.glsl", "const float value = 1.0;\n");
        fixture.write("shared.wgsl", "const value = 1.0;\n");
        for (const char* name : {"test.vs", "test.fs"})
            fixture.write(name, "#version 410 core\n#import \"shared.glsl\"\n"
                                "#ifdef KE_TEST\nvoid main() {}\n#endif\n");
        fixture.write("test.wgsl",
                      "#import \"shared.wgsl\"\n#define LOCAL\n"
                      "#ifdef KE_TEST\n#ifdef LOCAL\nselected\n"
                      "#else\nwrong_local\n#endif\n#else\nfallback\n#endif\n"
                      "#ifndef KE_TEST\nno_test\n#endif\n");
        KE::ShaderLibrary library;
        const auto load = [&](BackendType backend,
                              const std::vector<std::string>& flags) {
            return library.loadGraphics(backend, fixture.file("test.vs"),
                                        fixture.file("test.fs"),
                                        fixture.file("test.wgsl"), flags);
        };
        auto gl = load(BackendType::OpenGL, {"KE_TEST"});
        require(gl.stages[0].source.rfind(
                    "#version 410 core\n#define KE_TEST\n", 0) == 0,
                "GL variant must keep #version first");
        auto gpu = load(BackendType::WebGPU, {"KE_TEST"});
        require(gpu.stages[0].source == gpu.stages[1].source,
                "Both WGSL entry points must use the same module source");
        require(gpu.stages[0].entryPoint == "vs" &&
                    gpu.stages[1].entryPoint == "fs",
                "WGSL stage entry points");
        for (const auto& stage : gpu.stages) {
            require(stage.source.find("selected") != std::string::npos,
                    "WGSL variant flag must reach both stages");
            require(stage.source.find('#') == std::string::npos &&
                        stage.source.find("wrong_local") == std::string::npos &&
                        stage.source.find("fallback") == std::string::npos &&
                        stage.source.find("no_test") == std::string::npos,
                    "WGSL must remove inactive branches and directives");
        }
        auto plain = load(BackendType::WebGPU, {});
        require(plain.stages[0].source.find("fallback") != std::string::npos &&
                    plain.stages[0].source.find("no_test") != std::string::npos,
                "Variant flags must not leak between cached loads");
        require(library.size() == 3 && !library.reloadChanged(),
                "Cache must contain two GL stages and one WGSL module");
        KE::ShaderLibrary gpuOnly;
        gpuOnly.loadGraphics(BackendType::WebGPU, fixture.file("missing.vs"),
                             fixture.file("missing.fs"),
                             fixture.file("test.wgsl"));
        require(gpuOnly.size() == 1,
                "WGSL loading must not require GL stages or wrapper files");

        const auto generation = library.generation();
        for (const char* name : {"shared.glsl", "shared.wgsl"}) {
            const auto oldTime =
                std::filesystem::last_write_time(fixture.path / name);
            fixture.write(name, "// dependency changed\n");
            std::filesystem::last_write_time(fixture.path / name,
                                             oldTime + std::chrono::seconds(2));
        }
        require(library.reloadChanged() &&
                    library.generation() == generation + 1,
                "Imported edits must advance shared generation");
        for (auto backend : {BackendType::OpenGL, BackendType::WebGPU}) {
            const auto shader = load(backend, {"KE_TEST"});
            require(shader.stages[0].source.find("dependency changed") !=
                            std::string::npos &&
                        shader.stages[1].source.find("dependency changed") !=
                            std::string::npos,
                    "Both stage roots must refresh imported dependencies");
        }
        fixture.write("broken.wgsl", "#ifdef BROKEN\n");
        bool rejected = false;
        try {
            library.loadGraphics(BackendType::WebGPU, fixture.file("test.vs"),
                                 fixture.file("test.fs"),
                                 fixture.file("broken.wgsl"));
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected,
                "Unterminated conditional must report a source error");
        std::cout << "shader_library_smoke: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "shader_library_smoke: " << error.what() << '\n';
        return 1;
    }
}
