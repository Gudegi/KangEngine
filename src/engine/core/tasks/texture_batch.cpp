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
    std::unique_ptr<void, decltype(&stbi_image_free)> pixels{nullptr,
                                                             stbi_image_free};
};

Image decode(const TextureBatch::Key& key) {
    const auto& [path, flip, srgb] = key;
    Image image;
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
    std::deque<Key> pending;
    struct Job {
        Key key;
        std::unique_ptr<BackgroundTask<Image>> task;
    };
    std::deque<Job> jobs;
    Textures staged;
    std::optional<Image> current;
    Backend::Texture* target = nullptr;
    int row = 0;
    TaskProgress progress{"queued"};
    std::optional<uint64_t> lastFrame;

    void fill() {
        // The active upload also counts toward the decoded-image limit.
        while (!pending.empty() && jobs.size() + current.has_value() < 2) {
            auto key = pending.front();
            auto task = tasks.trySubmit(
                [key](TaskContext&) { return decode(key); }, {priority, {}});
            if (!task)
                break;
            jobs.push_back({std::move(key), std::move(task)});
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
            auto texture =
                app.getRenderer().device()->createTexture(storage, {});
            target = texture.get();
            staged.emplace(next->key, std::move(texture));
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
    s.pending.push_back(std::move(key));
}

bool TextureBatch::advanceTo(Textures& destination, size_t* remainingBytes) {
    auto& s = *_state;
    s.app.requireOwnerThread();
    if (!s.app.isInitialized())
        throw std::runtime_error("TextureBatch App has closed");
    if (s.progress.stage == "ready")
        return true;
    if (s.progress.stage == "cancelled" || s.progress.stage == "failed")
        throw std::logic_error("Texture batch has stopped");
    if (s.lastFrame == s.app.getFrameIndex())
        return false;
    if (!s.lastFrame) {
        auto& queue = s.pending;
        queue.erase(std::remove_if(
                        queue.begin(), queue.end(),
                        [&](const Key& key) { return destination.count(key); }),
                    queue.end());
        s.progress.total = queue.size();
    }
    s.lastFrame = s.app.getFrameIndex();
    s.app._window.makeContextCurrent();
    try {
        if (!s.pump(remainingBytes))
            return false;
        destination.merge(s.staged);
        s.staged.clear();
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
    s.pending.clear();
    s.progress.stage = "cancelled";
}

TaskProgress TextureBatch::progress() const { return _state->progress; }
} // namespace KE
