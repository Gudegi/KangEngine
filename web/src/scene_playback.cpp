#include "scene_playback.hpp"
#include "scene_reader.hpp"
#include "animation/skeleton_math.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace KE::Web {
namespace {
constexpr uint32_t clipMagic = 0x504c434b;
constexpr size_t clipHeaderBytes = 16;
constexpr size_t maxClipBytes = 512 * 1024 * 1024;

uint32_t word(const uint8_t* data) {
    return uint32_t(data[0]) | uint32_t(data[1]) << 8 |
           uint32_t(data[2]) << 16 | uint32_t(data[3]) << 24;
}
} // namespace

void ScenePlayback::load(const uint8_t* data, size_t size) {
    if (!data || size < clipHeaderBytes || size > maxClipBytes ||
        word(data) != clipMagic || word(data + 4) != 1)
        throw std::invalid_argument("Unsupported scene clip header or size");
    const uint32_t bits = word(data + 8), count = word(data + 12);
    float fps;
    std::memcpy(&fps, &bits, 4);
    if (!std::isfinite(fps) || fps < 1 || fps > 240 || !count ||
        count > (size - clipHeaderBytes) / (sizeof(uint32_t) + minPacketBytes))
        throw std::invalid_argument("Invalid scene clip timing or frame count");

    // Store the nearest full packet for each frame to bound random seeks.
    std::vector<Frame> frames;
    size_t offset = clipHeaderBytes, key = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (size - offset < 4)
            throw std::invalid_argument("Truncated scene clip index");
        const auto bytes = word(data + offset);
        offset += 4;
        if (bytes < minPacketBytes || bytes > maxPacketBytes ||
            bytes > size - offset)
            throw std::invalid_argument("Invalid scene clip frame size");
        Reader reader(data + offset, bytes);
        const auto header = readPacketHeader(reader);
        if ((!i && !header.full) || header.sequence != i + 1 ||
            header.baseline != (header.full ? 0 : i))
            throw std::invalid_argument("Scene clip frame sequence is invalid");
        if (header.full)
            key = i;
        frames.push_back({offset, bytes, key});
        offset += bytes;
    }
    if (offset != size)
        throw std::invalid_argument("Trailing scene clip bytes");
    // Validate and load frame zero before replacing a previously loaded clip.
    _scene.apply(_renderer, _backend, data + frames[0].offset, frames[0].size);
    _scene.resetEdits();
    clear();
    _data.assign(data, data + size);
    _frames = std::move(frames);
    _fps = fps;
    _frame = 0;
    _time = 0;
    playing = false;
}

void ScenePlayback::loadMotion(Animation::SkeletonMotion motion) {
    clear();
    _motion = std::move(motion);
    _fps = _motion.fps();
    _frame = count();
    seek(0);
}

void ScenePlayback::clear() {
    speed = 1;
    _motion = {};
    playing = false;
    _frame = 0;
    _time = 0;
    _frames = {};
    std::vector<uint8_t>().swap(_data);
}

void ScenePlayback::seek(size_t frame) {
    if (frame >= count())
        throw std::out_of_range("Scene clip frame is out of range");
    if (frame == _frame)
        return;
    if (isFbx()) {
        _motion.frame(int(frame)).computeGlobalTransformsInto(_transforms);
        _globals.resize(_transforms.size());
        for (size_t i = 0; i < _transforms.size(); ++i)
            _globals[i] = Animation::transformToMat4(_transforms[i]);
        _scene.updatePose(_backend, _globals);
        _frame = frame;
        _time = double(frame) / _fps;
        return;
    }

    // Reuse the current baseline only for forward seeks in the same keyframe
    // span.
    const size_t first = frame > _frame && _frames[frame].key <= _frame
                             ? _frame + 1
                             : _frames[frame].key;
    // Clip keyframes retain the same wire identity domain, unlike reconnects.
    const auto selected = _scene.selected();
    for (size_t i = first; i <= frame; ++i) {
        const auto& packet = _frames[i];
        _scene.apply(_renderer, _backend, _data.data() + packet.offset,
                     packet.size);
        _frame = i;
    }
    _scene.select(selected);
    _time = double(frame) / _fps;
}

void ScenePlayback::tick(double delta) {
    if (!playing || !loaded() || delta < 0 || delta > 0.25)
        return;
    double time = _time + delta * speed;
    const double duration = double(count()) / _fps;
    if (time >= duration) {
        if (loop)
            time = std::fmod(time, duration);
        else {
            time = double(count() - 1) / _fps;
            playing = false;
        }
    }
    const size_t next = std::min(count() - 1, size_t(time * _fps));
    seek(next);
    _time = time;
}

} // namespace KE::Web
