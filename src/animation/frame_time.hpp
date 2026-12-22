#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>

namespace KE::Animation {

// Snap accumulated double error at sample boundaries without moving a
// genuine subframe across a loop endpoint.
inline double snapFrame(double frame) {
    const double nearest = std::round(frame);
    return std::abs(frame - nearest) <= std::min(1e-7, 1e-12 * std::abs(nearest))
               ? nearest
               : frame;
}

inline double framePosition(double time, double fps) {
    const double raw = time * fps;
    if (!std::isfinite(raw))
        throw std::invalid_argument("Playback frame must be finite");
    // Recognize a float(frame / fps) input without quantizing nearby subframes.
    if (time == static_cast<float>(time)) {
        const double nearest = std::round(raw);
        if (time == static_cast<float>(nearest / fps))
            return nearest;
    }
    return snapFrame(raw);
}

// Subtracting rounded seconds can change a one-frame period on every lap.
inline double wrapFrame(double frame, double start, double end) {
    if (frame >= start && frame < end)
        return frame;
    const double offset = std::fmod(frame - start, end - start);
    const double wrapped = snapFrame((offset < 0 ? end : start) + offset);
    return wrapped >= end ? start : wrapped;
}

inline double playbackFrame(double time, double fps, std::size_t count, bool loop,
                            std::optional<std::pair<double, double>> bounds = {}) {
    const double frame = framePosition(std::max(0.0, time), fps);
    if (!loop)
        return std::min(frame, count - 1.0);
    const double start = bounds ? framePosition(bounds->first, fps) : 0.0;
    const double end = bounds ? framePosition(bounds->second, fps) : count;
    if (!(end > start) || start < 0.0)
        throw std::invalid_argument("Expected a nonnegative loop start before the end");
    return wrapFrame(std::max(frame, start), start, end);
}

inline double lastSampleTime(std::size_t count, double fps) {
    return (count - 1.0) / fps;
}

// The float duration exposed by SkeletonMotion can round in either direction.
inline double checkedClipTime(double time, double fps, std::size_t count) {
    const double end = lastSampleTime(count, fps);
    const double rounded = static_cast<float>(end);
    if (!count || !std::isfinite(fps) || fps <= 0 || !std::isfinite(time) ||
        time < 0 || time > std::max(end + 1e-7, rounded))
        throw std::invalid_argument("current_time is outside the sampled clip interval");
    return time == rounded ? end : std::min(time, end);
}

// Only continuation search uses nearest-frame ties. Reference tracks retain subframes.
inline double matchingFrame(double time, double fps, std::size_t count, bool nearest) {
    const double frame = playbackFrame(checkedClipTime(time, fps, count), fps, count, false);
    return nearest ? std::floor(frame + 0.5 + 1e-7) : frame;
}

inline double playbackTime(double time, double fps, int count, bool loop,
                           std::optional<std::pair<double, double>> bounds = {}) {
    const double frame = playbackFrame(time, fps, count, loop, bounds);
    // Preserve arbitrary subframe times on round trips through the editor.
    if (frame == time * fps && time >= 0.0 && frame != std::trunc(frame))
        return time;
    return frame / fps;
}

struct FrameInterval {
    int first;
    int second;
    float alpha;
};

inline FrameInterval frameInterval(double time, double fps, int count, bool loop = false) {
    // Sampling wraps negative times. Timeline seeks clamp them to zero.
    const double frame = loop && time < 0.0
                             ? wrapFrame(framePosition(time, fps), 0.0, count)
                             : playbackFrame(time, fps, count, loop);
    const int first = static_cast<int>(frame);
    const int second = std::min(first + 1, count - 1);
    return {first, second, first == second ? 0.0f : static_cast<float>(frame - first)};
}

} // namespace KE::Animation
