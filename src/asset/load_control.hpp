#pragma once

#include <cstddef>
#include <functional>

namespace KE::Asset::detail {

struct LoadCancelled {};

// Parsers also run synchronously in the browser without the task runtime.
// The callbacks borrow the submitting job's context for this load only.
struct LoadControl {
    std::function<bool()> shouldCancel;
    std::function<void(const char*, size_t, size_t)> report;

    void check() const {
        if (shouldCancel && shouldCancel())
            throw LoadCancelled{};
    }

    void progress(const char* stage, size_t completed = 0,
                  size_t total = 0) const {
        check();
        if (report)
            report(stage, completed, total);
    }

    void step(const char* stage, size_t index, size_t count) const {
        if (index % 256 == 0 || index == count)
            progress(stage, index, count);
        else
            check();
    }
};

} // namespace KE::Asset::detail
