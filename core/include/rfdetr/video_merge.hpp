#pragma once

#include <cstddef>
#include <vector>

namespace rfdetr {

struct MergeItem { std::size_t source, index; };

// Orders the frames of several recordings (the shards of one camera) by time. Each recording is read sequentially,
// so only the head of each file competes: a file's own order is never changed.
inline std::vector<MergeItem> merge_order(const std::vector<std::vector<double>>& times) {
    std::vector<std::size_t> head(times.size(), 0);
    std::vector<MergeItem> order;
    for (;;) {
        std::size_t best = times.size();
        for (std::size_t s = 0; s < times.size(); ++s)
            if (head[s] < times[s].size() && (best == times.size() || times[s][head[s]] < times[best][head[best]])) best = s;
        if (best == times.size()) return order;
        order.push_back({best, head[best]++});
    }
}

}  // namespace rfdetr
