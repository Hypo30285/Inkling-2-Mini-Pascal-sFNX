// sampler.hpp — Unified Top-K/Top-P/Min-P/Temperature/Penalty sampler & exact Leviathan/Chen
// speculative rejection sampling shared by InklingEngine, DSpark, main_server, and unit_tests.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ink {

constexpr int INK_TOPK_N         = 128;   // Per-card GPU Top-K candidates returned per row
constexpr int INK_TOPK_CAP       = 256;   // Shared-memory candidate buffer (power of 2 >= INK_TOPK_N)
constexpr int INK_PEN_MAX_UNIQUE = 4096;  // Max unique penalized tokens uploaded per row

// Inkling-2-Mini GGUF-verified control token IDs
constexpr int TOK_MESSAGE_MODEL   = 200001;  // <|message_model|>
constexpr int TOK_CONTENT_TEXT    = 200004;  // <|content_text|>
constexpr int TOK_EOS             = 200006;  // <|content_model_end_sampling|>
constexpr int TOK_CONTENT_THINK   = 200008;  // <|content_thinking|>
constexpr int TOK_END_MESSAGE     = 200010;  // <|end_message|>
constexpr int TOK_INVOKE_TOOL_JS  = 200049;  // <|content_invoke_tool_json|>

struct SamplingParams {
    float temp = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;                 // 0 = disabled (uses full GPU Top-128)
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    int penalty_last_n = 64;
    uint64_t seed = 0;
};

struct Cand {
    float val;
    int id;
};

struct PenaltyRow {
    std::vector<int> tokens;
    std::vector<int> counts;
    float repeat = 1.0f;
    float freq = 0.0f;
    float present = 0.0f;
};

struct Dist {
    std::vector<int> ids;
    std::vector<double> probs;

    double prob(int id) const {
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == id) return probs[i];
        }
        return 0.0;
    }
};

inline uint64_t xorshift64(uint64_t& s) {
    if (s == 0) s = 0x9e3779b97f4a7c15ULL;
    uint64_t x = s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

inline double rand_uniform01(uint64_t& s) {
    return (double) (xorshift64(s) >> 11) * (1.0 / 9007199254740992.0);
}

inline bool has_penalties(const SamplingParams& sp) {
    return sp.penalty_last_n > 0 &&
           (sp.repeat_penalty != 1.0f || sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f);
}

// Build deduplicated sparse penalty row from the tail `sp.penalty_last_n` of `history`.
// Never penalizes Inkling-2 control tokens (>= 200000) so structural tags (<|end_message|>,
// <|message_model|>, <|content_text|>, EOS) are never suppressed by presence/repeat penalties.
inline PenaltyRow build_penalty_row(const std::vector<int>& history, const SamplingParams& sp,
                                    int n_vocab_unpad = 200058, int extra_tok_count = 0,
                                    const int* extra_toks = nullptr) {
    PenaltyRow row;
    row.repeat = sp.repeat_penalty;
    row.freq = sp.frequency_penalty;
    row.present = sp.presence_penalty;
    if (!has_penalties(sp)) return row;

    const size_t total = history.size() + (size_t) std::max(0, extra_tok_count);
    if (total == 0) return row;
    const size_t win = (size_t) sp.penalty_last_n;
    const size_t start = (total > win) ? (total - win) : 0;

    std::unordered_map<int, int> counts;
    counts.reserve(std::min<size_t>(total - start, (size_t) INK_PEN_MAX_UNIQUE));

    auto add_tok = [&](int tok) {
        // Protect Inkling-2 special/control tokens (>= 200000) from penalties!
        if (tok >= 0 && tok < n_vocab_unpad && tok < 200000) {
            auto it = counts.find(tok);
            if (it != counts.end()) {
                it->second += 1;
            } else if ((int) counts.size() < INK_PEN_MAX_UNIQUE) {
                counts.emplace(tok, 1);
            }
        }
    };

    // Walk backwards from most recent so if > INK_PEN_MAX_UNIQUE unique tokens exist, newest win.
    for (size_t idx = total; idx-- > start;) {
        const int tok = (idx < history.size()) ? history[idx] : extra_toks[idx - history.size()];
        add_tok(tok);
    }

    row.tokens.reserve(counts.size());
    row.counts.reserve(counts.size());
    for (const auto& kv : counts) {
        row.tokens.push_back(kv.first);
        row.counts.push_back(kv.second);
    }
    return row;
}

// Convert sorted (logit desc, id asc) candidates into a normalized sampling distribution.
// Order: top_k -> temperature softmax (double) -> min_p -> top_p -> renormalize.
inline Dist make_dist(const std::vector<Cand>& sorted_cands, const SamplingParams& sp) {
    Dist d;
    if (sorted_cands.empty()) return d;
    if (sp.temp <= 0.0f) {
        d.ids.push_back(sorted_cands[0].id);
        d.probs.push_back(1.0);
        return d;
    }

    const int n_all = (int) sorted_cands.size();
    const int k = (sp.top_k > 0 && sp.top_k < n_all) ? sp.top_k : n_all;

    const double inv_t = 1.0 / (double) sp.temp;
    const double max_l = (double) sorted_cands[0].val;
    std::vector<double> probs((size_t) k);
    double sum_p = 0.0;
    for (int i = 0; i < k; ++i) {
        probs[(size_t) i] = std::exp(((double) sorted_cands[(size_t) i].val - max_l) * inv_t);
        sum_p += probs[(size_t) i];
    }
    if (sum_p <= 0.0 || !std::isfinite(sum_p)) {
        d.ids.push_back(sorted_cands[0].id);
        d.probs.push_back(1.0);
        return d;
    }
    for (int i = 0; i < k; ++i) probs[(size_t) i] /= sum_p;

    int keep = k;
    if (sp.min_p > 0.0f) {
        const double thresh = probs[0] * (double) sp.min_p;
        keep = 1;
        while (keep < k && probs[(size_t) keep] >= thresh) ++keep;
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        int tp_n = 0;
        while (tp_n < keep) {
            cum += probs[(size_t) tp_n];
            ++tp_n;
            if (cum >= (double) sp.top_p) break;
        }
        keep = std::max(1, tp_n);
    }

    double norm = 0.0;
    for (int i = 0; i < keep; ++i) norm += probs[(size_t) i];
    d.ids.resize((size_t) keep);
    d.probs.resize((size_t) keep);
    for (int i = 0; i < keep; ++i) {
        d.ids[(size_t) i] = sorted_cands[(size_t) i].id;
        d.probs[(size_t) i] = probs[(size_t) i] / norm;
    }
    return d;
}

inline int draw_dist(const Dist& d, uint64_t& rng) {
    if (d.ids.empty()) return 0;
    if (d.ids.size() == 1) return d.ids[0];
    const double u = rand_uniform01(rng);
    double acc = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        acc += d.probs[i];
        if (acc >= u) return d.ids[i];
    }
    return d.ids.back();
}

// Exact Leviathan / Chen speculative sampling verification step.
// Accepts draft_tok with probability min(1, p(draft_tok) / q(draft_tok));
// otherwise rejects and draws from norm(max(0, p - q)).
// When q is empty (fixed/greedy draft), q is treated as a Dirac delta on draft_tok.
struct SpecResult {
    bool accepted = false;
    int token = 0;
};

inline SpecResult spec_accept_or_resample(const Dist& p, const Dist& q, int draft_tok, uint64_t& rng) {
    SpecResult res;
    const bool fixed_q = q.ids.empty();
    const double pd = p.prob(draft_tok);
    const double qd = fixed_q ? 1.0 : q.prob(draft_tok);
    if (pd > 0.0 && (qd <= 0.0 || rand_uniform01(rng) * qd < pd)) {
        res.accepted = true;
        res.token = draft_tok;
        return res;
    }

    Dist residual;
    residual.ids = p.ids;
    residual.probs.resize(p.ids.size());
    double rest = 0.0;
    for (size_t i = 0; i < p.ids.size(); ++i) {
        const double qi = fixed_q ? (p.ids[i] == draft_tok ? 1.0 : 0.0) : q.prob(p.ids[i]);
        const double diff = std::max(0.0, p.probs[i] - qi);
        residual.probs[i] = diff;
        rest += diff;
    }
    if (rest > 1e-12) {
        for (double& v : residual.probs) v /= rest;
        res.token = draw_dist(residual, rng);
    } else {
        res.token = draw_dist(p, rng);
    }
    res.accepted = false;
    return res;
}

}  // namespace ink
