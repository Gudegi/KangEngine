#pragma once

namespace KE::detail {

// Keep the display cadence through short dispatch delays. After a stall,
// start a new interval instead of submitting catch-up frames.
constexpr double nextDisplayStart(double scheduled, double now,
                                  double interval) {
    if (interval <= 0.0)
        return 0.0;
    const bool missed = scheduled == 0.0 || now - scheduled >= interval * 0.5;
    return (missed ? now : scheduled) + interval;
}

} // namespace KE::detail
