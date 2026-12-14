// pf_ring_plan.hpp — Multi-card prefill reduce-scatter + all-gather ring schedule.
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

struct PfRingOp {
    enum Kind { PACK, ADD, SEND, PASS, SIGNAL, WAIT, OUT };
    Kind k;
    int part = -1, hop = -1, step = -1;
    bool fin = false;
};

constexpr int pf_ring_steps(int n) { return n <= 1 ? 0 : (2 * n - 2 > 4 ? 2 * n - 2 : 4); }

inline std::vector<PfRingOp> pf_ring_plan(int n, int g) {
    if (n == 1 && g == 0) return {};
    if (n < 2 || g < 0 || g >= n)
        throw std::invalid_argument("pf_ring_plan: invalid card " + std::to_string(g) + " of " + std::to_string(n));
    using K = PfRingOp;
    auto mod = [n](int v) { return ((v % n) + n) % n; };
    std::vector<PfRingOp> ops;
    ops.push_back({K::PACK, g});
    ops.push_back({K::SEND, g, 0});
    ops.push_back({K::SIGNAL, -1, -1, 0});
    for (int s = 1; s < n - 1; ++s) {
        ops.push_back({K::WAIT, -1, -1, s - 1});
        ops.push_back({K::ADD, mod(g - s), s - 1});
        ops.push_back({K::SEND, mod(g - s), s});
        ops.push_back({K::SIGNAL, -1, -1, s});
    }
    {
        const int c = mod(g + 1);
        ops.push_back({K::WAIT, -1, -1, n - 2});
        PfRingOp add{K::ADD, c, n - 2};
        add.fin = true;
        ops.push_back(add);
        ops.push_back({K::PASS, c});
        ops.push_back({K::SIGNAL, -1, -1, n - 1});
    }
    for (int f = 1; f < n - 1; ++f) {
        ops.push_back({K::WAIT, -1, -1, n - 2 + f});
        ops.push_back({K::PASS, mod(g - f + 1)});
        ops.push_back({K::SIGNAL, -1, -1, n - 1 + f});
    }
    ops.push_back({K::WAIT, -1, -1, 2 * n - 3});
    ops.push_back({K::OUT});
    return ops;
}

}  // namespace ink
