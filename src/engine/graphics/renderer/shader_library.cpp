#include "engine/graphics/renderer/shader_library.hpp"
#include "engine/graphics/backend/base/shader_preprocessor.hpp"

#include <stdexcept>
#include <sstream>
#include <unordered_set>

namespace KE {

namespace {
// WGSL has no preprocessor. Renderer variants need only named flags, with
// imports already expanded by the shared dependency-tracking loader.
std::string specializeWGSL(const std::string& source,
                           const std::vector<std::string>& defines) {
    std::unordered_set<std::string> flags(defines.begin(), defines.end());
    struct Branch {
        bool parent;
        bool condition;
        bool hasElse;
    };
    std::vector<Branch> branches;
    bool active = true;
    std::istringstream input(source);
    std::ostringstream output;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream tokens(line);
        std::string directive, name;
        tokens >> directive >> name;
        if (directive == "#ifdef" || directive == "#ifndef") {
            if (name.empty())
                throw std::runtime_error("Shader conditional requires a flag");
            const bool condition =
                (flags.count(name) != 0) == (directive == "#ifdef");
            branches.push_back({active, condition, false});
            active = active && condition;
        } else if (directive == "#else") {
            if (branches.empty() || branches.back().hasElse)
                throw std::runtime_error("Unmatched shader #else");
            auto& branch = branches.back();
            branch.hasElse = true;
            active = branch.parent && !branch.condition;
        } else if (directive == "#endif") {
            if (branches.empty())
                throw std::runtime_error("Unmatched shader #endif");
            active = branches.back().parent;
            branches.pop_back();
        } else if (directive == "#define") {
            if (active) {
                std::string value;
                if (name.empty() || (tokens >> value))
                    throw std::runtime_error(
                        "WGSL variants support flag definitions only");
                flags.insert(name);
            }
        } else if (active) {
            if (!directive.empty() && directive.front() == '#')
                throw std::runtime_error("Unsupported WGSL directive: " +
                                         directive);
            output << line << '\n';
        }
    }
    if (!branches.empty())
        throw std::runtime_error("Unterminated shader conditional");
    return output.str();
}
} // namespace

Backend::ShaderDesc ShaderLibrary::loadGraphics(
    Backend::BackendType backend, const std::string& glVertexPath,
    const std::string& glFragmentPath, const std::string& wgslPath,
    const std::vector<std::string>& defines) {
    Backend::ShaderDesc shader;
    if (backend == Backend::BackendType::WebGPU) {
        const std::string source = specializeWGSL(load(wgslPath), defines);
        shader.name = std::filesystem::path(wgslPath).stem().string();
        shader.stages = {{source, Backend::ShaderType::Vertex, "vs"},
                         {source, Backend::ShaderType::Fragment, "fs"}};
        return shader;
    }
    if (backend != Backend::BackendType::OpenGL)
        throw std::invalid_argument(
            "ShaderLibrary graphics backend is unsupported");
    shader.name = std::filesystem::path(glFragmentPath).stem().string();
    shader.stages = {
        {load(glVertexPath), Backend::ShaderType::Vertex, "main"},
        {load(glFragmentPath), Backend::ShaderType::Fragment, "main"}};
    for (auto& stage : shader.stages) {
        if (!defines.empty()) {
            std::string prefix;
            for (const auto& flag : defines)
                prefix += "#define " + flag + "\n";
            const auto version = stage.source.find("#version");
            const auto end = version == std::string::npos
                                 ? std::string::npos
                                 : stage.source.find('\n', version);
            stage.source.insert(end == std::string::npos ? 0 : end + 1, prefix);
        }
    }
    return shader;
}

std::string ShaderLibrary::canonicalKey(const std::string& path) {
    if (path.empty())
        throw std::invalid_argument("ShaderLibrary requires a shader path");
    return std::filesystem::weakly_canonical(path).string();
}

ShaderLibrary::Entry ShaderLibrary::loadEntry(const std::string& path) {
    Backend::ShaderSourceLoadResult loaded =
        Backend::loadShaderSourceWithDependencies(path);
    Entry entry;
    entry.source = std::move(loaded.source);
    entry.dependencies = std::move(loaded.dependencies);
    entry.writeTimes.reserve(entry.dependencies.size());
    for (const std::string& dependency : entry.dependencies)
        entry.writeTimes.push_back(
            std::filesystem::last_write_time(dependency));
    return entry;
}

bool ShaderLibrary::changed(const Entry& entry) {
    if (entry.dependencies.size() != entry.writeTimes.size())
        return true;
    for (size_t i = 0; i < entry.dependencies.size(); ++i) {
        std::error_code error;
        const auto writeTime =
            std::filesystem::last_write_time(entry.dependencies[i], error);
        if (error || writeTime != entry.writeTimes[i])
            return true;
    }
    return false;
}

const std::string& ShaderLibrary::load(const std::string& path) {
    const std::string key = canonicalKey(path);
    std::lock_guard<std::mutex> lock(_mutex);
    const auto found = _entries.find(key);
    if (found != _entries.end())
        return found->second.source;
    const auto [it, inserted] = _entries.emplace(key, loadEntry(key));
    (void)inserted;
    return it->second.source;
}

bool ShaderLibrary::reloadChanged() {
    std::lock_guard<std::mutex> lock(_mutex);
    bool reloaded = false;
    for (auto& [path, entry] : _entries) {
        if (!changed(entry))
            continue;
        entry = loadEntry(path);
        reloaded = true;
    }
    if (reloaded)
        ++_generation;
    return reloaded;
}

void ShaderLibrary::invalidate() {
    std::lock_guard<std::mutex> lock(_mutex);
    _entries.clear();
    ++_generation;
}

uint64_t ShaderLibrary::generation() const {
    std::lock_guard<std::mutex> lock(_mutex);
    return _generation;
}

size_t ShaderLibrary::size() const {
    std::lock_guard<std::mutex> lock(_mutex);
    return _entries.size();
}

} // namespace KE
