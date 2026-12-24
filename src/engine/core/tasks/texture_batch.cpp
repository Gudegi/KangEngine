#include "texture_batch.hpp"

#include "background_tasks.hpp"
#include "engine/core/app/app.hpp"
#include "engine/graphics/backend/base/base_utils.hpp"
#include <stb_image.h>

#include <algorithm>
#include <deque>
#include <filesystem>
#include <set>

namespace KE {
namespace {
struct Image {
    Backend::TextureDesc desc;
    std::vector<uint8_t> rgba;
    std::unique_ptr<void, decltype(&stbi_image_free)> pixels{nullptr,
                                                             stbi_image_free};
};

struct Request {
    TextureBatch::Key key;
    Scene::ResourceHandle handle = Scene::InvalidResourceHandle;
    std::shared_ptr<const Scene::TextureSourceResource> source;
};

Image decode(const Request& request) {
    const auto& [path, flip, srgb] = request.key;
    Image image;
    if (request.source)
        request.source->validate();
    if (request.source && path.empty()) {
        // Both backends accept four channels for color strip uploads.
        const auto& src = *request.source;
        image.rgba = src.copyPixelsForUpload(true);
        image.desc = {src.width,         src.height,    4,
                      image.rgba.data(), "scene_image", srgb};
        return image;
    }
    image.desc = Backend::loadImage(path, flip, srgb);
    image.pixels.reset(const_cast<void*>(image.desc.data));
    if (!image.pixels)
        throw std::runtime_error("Failed to decode texture: " + path);
    return image;
}
} // namespace

struct TextureBatch::State {
    App& app;
    BackgroundTasks& tasks;
    size_t budget;
    TaskPriority priority;
    std::set<Key> requested;
    std::deque<Request> pending;
    struct Job {
        Request request;
        std::unique_ptr<BackgroundTask<Image>> task;
    };
    std::deque<Job> jobs;
    Textures staged;
    Scene::SceneDocument* candidate = nullptr;
    std::map<Scene::ResourceHandle, std::unique_ptr<Backend::Texture>>
        sceneTextures;
    std::optional<Image> current;
    Backend::Texture* target = nullptr;
    int row = 0;
    TaskProgress progress{"queued"};
    std::optional<uint64_t> lastFrame;

    void fill() {
        // The active upload also counts toward the decoded-image limit.
        const size_t limit = candidate ? 3 : 2;
        while (!pending.empty() && jobs.size() + current.has_value() < limit) {
            const auto& request = pending.front();
            auto task = tasks.trySubmit(
                [request](TaskContext&) { return decode(request); },
                {priority, {}});
            if (!task)
                break;
            jobs.push_back({std::move(pending.front()), std::move(task)});
            pending.pop_front();
        }
    }

    bool pump(size_t* remainingBytes) {
        fill();
        if (!current) {
            progress.stage = "decoding";
            if (jobs.empty())
                return pending.empty();
            auto next =
                std::find_if(jobs.begin(), jobs.end(),
                             [](const Job& job) { return job.task->done(); });
            if (next == jobs.end())
                return false;
            if (remainingBytes && !*remainingBytes)
                return false;
            current = next->task->result();
            if (!current)
                throw std::runtime_error("Texture decode was cancelled");
            // Allocate storage only. The last strip completes the mip chain.
            auto storage = current->desc;
            storage.data = nullptr;
            const auto& request = next->request;
            const auto sampler = request.source ? request.source->sampler
                                                : Backend::SamplerDesc{};
            auto texture =
                app.getRenderer().device()->createTexture(storage, sampler);
            if (!texture)
                throw std::runtime_error("Cannot allocate texture " +
                                         storage.name);
            target = texture.get();
            if (request.source)
                sceneTextures.emplace(request.handle, std::move(texture));
            else
                staged.emplace(request.key, std::move(texture));
            jobs.erase(next);
            row = 0;
        }

        progress.stage = "uploading";
        const auto& image = current->desc;
        const auto stride = size_t(image.width) * image.channels;
        // A second request cannot round the last few bytes up to a row.
        const auto available = remainingBytes ? *remainingBytes : budget;
        if (remainingBytes && available < stride && available < budget)
            return false;
        const int rows = static_cast<int>(std::min<size_t>(
            image.height - row, std::max<size_t>(1, available / stride)));
        app.getRenderer().device()->uploadTextureRows(target, image, row, rows);
        if (remainingBytes)
            *remainingBytes -= std::min(available, stride * rows);
        row += rows;
        if (row < image.height)
            return false;
        target = nullptr;
        current.reset();
        ++progress.completed;
        fill();
        return jobs.empty() && pending.empty();
    }
};

TextureBatch::TextureBatch(App& app, BackgroundTasks& tasks,
                           size_t bytesPerFrame, TaskPriority priority)
    : _state(new State{app, tasks, bytesPerFrame, priority}) {
    app.requireOwnerThread();
    if (!bytesPerFrame)
        throw std::invalid_argument("Texture byte budget must be positive");
    if (!app.isInitialized() || !app.getRenderer().rasterizer() ||
        !app.getRenderer().device())
        throw std::runtime_error("TextureBatch requires a native graphics App");
}

TextureBatch::~TextureBatch() = default;

void TextureBatch::add(const std::string& path, bool flip, bool srgb) {
    auto& s = *_state;
    s.app.requireOwnerThread();
    if (s.progress.stage != "queued")
        throw std::logic_error("Add textures before advancing the batch");
    Key key{std::filesystem::absolute(path).lexically_normal().string(), flip,
            srgb};
    if (!s.requested.insert(key).second)
        return;
    ++s.progress.total;
    s.pending.push_back({std::move(key)});
}

bool TextureBatch::advanceTo(Textures& destination, size_t* remainingBytes) {
    auto& s = *_state;
    s.app.requireOwnerThread();
    if (s.candidate)
        throw std::logic_error(
            "Cannot publish scene textures to the file cache");
    if (!s.lastFrame) {
        auto& queue = s.pending;
        queue.erase(std::remove_if(queue.begin(), queue.end(),
                                   [&](const Request& item) {
                                       return destination.count(item.key);
                                   }),
                    queue.end());
        s.progress.total = queue.size();
    }
    if (!advanceFrame(remainingBytes))
        return false;
    destination.merge(s.staged);
    s.staged.clear();
    return true;
}

bool TextureBatch::advanceScene(
    Scene::SceneDocument& scene,
    std::vector<std::unique_ptr<Backend::Texture>>& textures) {
    auto& s = *_state;
    s.app.requireOwnerThread();
    if (!s.candidate) {
        if (!s.requested.empty() || s.lastFrame || !textures.empty())
            throw std::logic_error("Expected a fresh scene texture batch");
        s.candidate = &scene;
        // Resource handles preserve distinct samplers for the same file.
        std::set<Scene::ResourceHandle> seen;
        for (const auto& material : scene.materials) {
            for (const auto& [slot, handle] : material->textureResources) {
                if (!seen.insert(handle).second)
                    continue;
                auto source = scene.resources.textureSource(handle);
                if (!source)
                    throw std::runtime_error("Missing texture source for " +
                                             slot);
                s.pending.push_back({{source->path, source->flip, source->srgb},
                                     handle,
                                     std::move(source)});
            }
        }
        s.progress.total = s.pending.size();
    }
    if (s.candidate != &scene)
        throw std::logic_error("Scene changed during texture upload");
    if (!advanceFrame(nullptr))
        return false;
    textures.reserve(s.sceneTextures.size());
    for (auto& [handle, texture] : s.sceneTextures) {
        textures.push_back(std::move(texture));
        scene.resources.bindTexture(handle, textures.back().get());
    }
    s.sceneTextures.clear();
    return true;
}

bool TextureBatch::advanceFrame(size_t* remainingBytes) {
    auto& s = *_state;
    if (!s.app.isInitialized())
        throw std::runtime_error("TextureBatch App has closed");
    if (s.progress.stage == "ready")
        return true;
    if (s.progress.stage == "cancelled" || s.progress.stage == "failed")
        throw std::logic_error("Texture batch has stopped");
    if (s.lastFrame == s.app.getFrameIndex())
        return false;
    s.lastFrame = s.app.getFrameIndex();
    s.app._window.makeContextCurrent();
    try {
        if (!s.pump(remainingBytes))
            return false;
        s.progress.stage = "ready";
        return true;
    } catch (...) {
        cancel();
        s.progress.stage = "failed";
        throw;
    }
}

bool TextureBatch::advance(size_t* remainingBytes) {
    auto& s = *_state;
    if (!advanceTo(s.app._textures, remainingBytes))
        return false;
    for (const auto& [path, flip, srgb] : s.requested)
        s.app.loadTexture(path, flip, srgb);
    s.requested.clear();
    return true;
}

void TextureBatch::cancel() {
    auto& s = *_state;
    s.app.requireOwnerThread();
    if (s.progress.stage == "ready" || s.progress.stage == "failed")
        return;
    s.jobs.clear();
    s.current.reset();
    s.target = nullptr;
    if (s.app.isInitialized())
        s.app._window.makeContextCurrent();
    s.staged.clear();
    s.sceneTextures.clear();
    s.pending.clear();
    s.progress.stage = "cancelled";
}

TaskProgress TextureBatch::progress() const { return _state->progress; }
} // namespace KE
