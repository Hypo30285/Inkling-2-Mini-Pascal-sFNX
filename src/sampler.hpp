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
    float dyntemp_range = 0.0f;    // >0: entropy-adapted T in [max(0, temp-range), temp+range]
    float dyntemp_exp = 1.0f;      // exponent on normalized Shannon entropy u = clamp(H / ln(min(k,64)), 0, 1)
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

// Entropy-driven dynamic temperature (DynTemp / EDT) over sorted Top-K candidates.
// Uses base-1.0 double softmax Shannon entropy H normalized against H_ref = ln(min(k, 64))
// so both Target (Top-128) and DSpark (Top-64) share the exact same entropy scale.
// Returns sp.temp unchanged when sp.temp <= 0 or sp.dyntemp_range <= 0.
inline float compute_dyntemp(const std::vector<Cand>& sorted_cands, const SamplingParams& sp,
                             int k, double* out_entropy = nullptr) {
    if (out_entropy) *out_entropy = 0.0;
    if (sp.temp <= 0.0f || sp.dyntemp_range <= 0.0f || k <= 1) return sp.temp;

    const double min_t = std::max(0.0, (double) sp.temp - (double) sp.dyntemp_range);
    const double max_t = (double) sp.temp + (double) sp.dyntemp_range;
    const double max_l = (double) sorted_cands[0].val;

    std::vector<double> p0((size_t) k);
    double sum0 = 0.0;
    for (int i = 0; i < k; ++i) {
        p0[(size_t) i] = std::exp((double) sorted_cands[(size_t) i].val - max_l);
        sum0 += p0[(size_t) i];
    }
    if (sum0 <= 0.0 || !std::isfinite(sum0)) return (float) min_t;

    double H = 0.0;
    const double inv_sum0 = 1.0 / sum0;
    for (int i = 0; i < k; ++i) {
        const double pi = p0[(size_t) i] * inv_sum0;
        if (pi > 1e-18) H -= pi * std::log(pi);
    }
    if (out_entropy) *out_entropy = H;

    const int ref_k = std::min(k, 64);
    const double h_ref = std::log((double) ref_k);
    double u = (h_ref > 0.0) ? (H / h_ref) : 0.0;
    if (u < 0.0) u = 0.0;
    if (u > 1.0) u = 1.0;
    const double gamma = (sp.dyntemp_exp > 0.0f) ? (double) sp.dyntemp_exp : 1.0;
    const double t_eff = min_t + (max_t - min_t) * std::pow(u, gamma);
    return (float) t_eff;
}

// Convert sorted (logit desc, id asc) candidates into a normalized sampling distribution.
// Order: top_k -> optional entropy DynTemp -> temperature softmax (double) -> min_p -> top_p -> renormalize.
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

    const float eff_temp = compute_dyntemp(sorted_cands, sp, k);
    if (eff_temp <= 1e-5f) {
        d.ids.push_back(sorted_cands[0].id);
        d.probs.push_back(1.0);
        return d;
    }

    const double inv_t = 1.0 / (double) eff_temp;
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

// Rolling N-gram reasoning-loop detector & temporary temperature burst controller for <|content_thinking|>.
// Zero effect on clean traces (temp_boost() == 0.0f). When a non-overlapping N-gram (default 12 tokens)
// repeats >= min_repeats (default 3) times inside the recent window (default 256 tokens), temporarily
// boosts thinking temperature by +boost_delta (capped at max_temp) for burst_tokens (default 32), then
// auto-cools back to baseline. After max_bursts (default 3) consecutive unescaped bursts, flags
// should_force_close() so the model cleanly closes thinking and salvages its answer.
struct ThinkLoopGuard {
    int ngram_n = 12;
    int window = 256;
    int min_repeats = 3;
    float boost_delta = 0.25f;
    float max_temp = 0.95f;
    int burst_tokens = 32;
    int max_bursts = 3;

    std::vector<int> think_hist;
    std::vector<uint64_t> hashes;
    int burst_rem = 0;
    int consec_bursts = 0;
    int total_bursts = 0;
    int clean_since_burst = 0;
    bool force_close = false;

    void reset() {
        think_hist.clear();
        hashes.clear();
        burst_rem = 0;
        consec_bursts = 0;
        total_bursts = 0;
        clean_since_burst = 0;
        force_close = false;
    }

    bool enabled() const {
        return boost_delta > 0.0f && ngram_n >= 4 && min_repeats >= 2 && burst_tokens > 0;
    }

    float temp_boost() const { return (burst_rem > 0) ? boost_delta : 0.0f; }

    float apply_temp(float base_think_temp) const {
        if (burst_rem <= 0 || boost_delta <= 0.0f) return base_think_temp;
        return std::min(max_temp, base_think_temp + boost_delta);
    }

    bool should_force_close() const { return force_close; }

    void observe(int tok, bool in_think) {
        if (!in_think) {
            burst_rem = 0;
            consec_bursts = 0;
            clean_since_burst = 0;
            return;
        }
        if (!enabled() || tok < 0 || tok >= 200000) return;

        if (burst_rem > 0) {
            --burst_rem;
            if (burst_rem == 0) clean_since_burst = 0;
        } else if (consec_bursts > 0) {
            ++clean_since_burst;
            if (clean_since_burst >= burst_tokens) {
                consec_bursts = 0;
                clean_since_burst = 0;
            }
        }

        think_hist.push_back(tok);
        const int sz = (int) think_hist.size();
        if (sz < ngram_n) return;

        uint64_t h = 0xcbf29ce484222325ULL;
        for (int i = sz - ngram_n; i < sz; ++i) {
            h ^= (uint64_t) (uint32_t) think_hist[(size_t) i] + 0x9e3779b97f4a7c15ULL;
            h *= 0x100000001b3ULL;
        }
        hashes.push_back(h);

        if (burst_rem > 0) return;

        const int n_h = (int) hashes.size();
        const int scan_start = std::max(0, n_h - window);
        int hits = 1;
        int last_hit = n_h - 1;
        const int off_cur = sz - ngram_n;
        for (int j = n_h - 1 - ngram_n; j >= scan_start; --j) {
            if (hashes[(size_t) j] == h && (last_hit - j) >= ngram_n) {
                bool eq = true;
                for (int k = 0; k < ngram_n; ++k) {
                    if (think_hist[(size_t) (j + k)] != think_hist[(size_t) (off_cur + k)]) {
                        eq = false;
                        break;
                    }
                }
                if (eq) {
                    ++hits;
                    last_hit = j;
                    if (hits >= min_repeats) break;
                }
            }
        }

        if (hits >= min_repeats) {
            ++consec_bursts;
            ++total_bursts;
            clean_since_burst = 0;
            if (max_bursts > 0 && consec_bursts > max_bursts) {
                force_close = true;
            } else {
                burst_rem = burst_tokens;
            }
        }
    }
};

}  // namespace ink
