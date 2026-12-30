// sampler.hpp — Unified Top-K/Top-P/Min-P/Temperature/Penalty sampler & exact Leviathan/Chen
// speculative rejection sampling shared by InklingEngine, DSpark, main_server, and unit_tests.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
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

// O(1) full-trace N-gram long-cycle detector + rolling 4-gram novelty-collapse guard for <|content_thinking|>.
// Zero effect on clean/productive traces (temp_boost() == 0.0f).
// 1) Long-cycle verbatim guard: indexes 12-gram FNV-1a hashes across up to `window` (default 8192,
//    0 = unbounded) think tokens in O(1). When a non-overlapping N-gram repeats >= min_repeats (3)
//    times, temporarily boosts T_think by +boost_delta (capped at max_temp) for burst_tokens (32),
//    auto-cooling on escape and triggering force_close_think() after max_bursts (3) unescaped bursts.
// 2) Rolling 4-gram novelty-collapse guard: after `novelty_grace_tokens` (1024), measures the ratio
//    of never-before-seen 4-grams every `novelty_block_tokens` (512). Productive deep derivations stay
//    high (~0.55-0.85); paraphrased overthinking spirals collapse below `novelty_min_ratio` (0.28)
//    for `novelty_consec_blocks` (2) blocks -> fires an escape burst, and immediately sets
//    should_force_close() if the following block fails to recover novelty.
struct ThinkLoopGuard {
    int ngram_n = 12;
    int window = 8192;
    int min_repeats = 3;
    float boost_delta = 0.25f;
    float max_temp = 0.95f;
    int burst_tokens = 32;
    int max_bursts = 3;

    int novelty_block_tokens = 512;
    int novelty_grace_tokens = 1024;
    float novelty_min_ratio = 0.28f;
    int novelty_consec_blocks = 2;

    std::vector<int> think_hist;
    std::unordered_map<uint64_t, std::vector<int>> ngram_pos;
    std::unordered_set<uint64_t> seen_4grams;
    int block_new_4g = 0;
    int block_tot_4g = 0;
    int low_novelty_streak = 0;
    int novelty_bursts = 0;
    float last_novelty_ratio = 1.0f;

    int burst_rem = 0;
    int consec_bursts = 0;
    int total_bursts = 0;
    int clean_since_burst = 0;
    bool force_close = false;
    bool long_loop_closed = false;

    void reset() {
        think_hist.clear();
        ngram_pos.clear();
        seen_4grams.clear();
        block_new_4g = 0;
        block_tot_4g = 0;
        low_novelty_streak = 0;
        novelty_bursts = 0;
        last_novelty_ratio = 1.0f;
        burst_rem = 0;
        consec_bursts = 0;
        total_bursts = 0;
        clean_since_burst = 0;
        force_close = false;
        long_loop_closed = false;
    }

    bool ngram_enabled() const {
        return boost_delta > 0.0f && ngram_n >= 4 && min_repeats >= 2 && burst_tokens > 0;
    }

    bool novelty_enabled() const {
        return novelty_min_ratio > 0.0f && novelty_block_tokens >= 64 && novelty_consec_blocks >= 1;
    }

    bool enabled() const { return ngram_enabled() || novelty_enabled(); }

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
            low_novelty_streak = 0;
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

        // 1. Rolling 4-gram novelty-collapse guard (catches paraphrased long spirals)
        if (novelty_enabled() && sz >= 4) {
            uint64_t h4 = 0xcbf29ce484222325ULL;
            for (int i = sz - 4; i < sz; ++i) {
                h4 ^= (uint64_t) (uint32_t) think_hist[(size_t) i] + 0x9e3779b97f4a7c15ULL;
                h4 *= 0x100000001b3ULL;
            }
            h4 ^= h4 >> 33;
            h4 *= 0xff51afd7ed558ccdULL;
            h4 ^= h4 >> 33;
            if (seen_4grams.insert(h4).second) ++block_new_4g;
            ++block_tot_4g;

            if (block_tot_4g >= novelty_block_tokens) {
                last_novelty_ratio = (float) block_new_4g / (float) block_tot_4g;
                block_new_4g = 0;
                block_tot_4g = 0;
                if (sz >= novelty_grace_tokens) {
                    if (last_novelty_ratio < novelty_min_ratio) {
                        ++low_novelty_streak;
                        if (low_novelty_streak == novelty_consec_blocks) {
                            ++novelty_bursts;
                            ++total_bursts;
                            if (boost_delta > 0.0f && burst_tokens > 0) {
                                burst_rem = std::max(burst_rem, burst_tokens);
                            } else {
                                force_close = true;
                                long_loop_closed = true;
                            }
                        } else if (low_novelty_streak > novelty_consec_blocks) {
                            force_close = true;
                            long_loop_closed = true;
                        }
                    } else {
                        low_novelty_streak = 0;
                    }
                }
            }
        }

        // 2. O(1) full-trace N-gram long-cycle verbatim detector (up to `window` tokens)
        if (!ngram_enabled() || sz < ngram_n) return;

        const int off_cur = sz - ngram_n;
        uint64_t h = 0xcbf29ce484222325ULL;
        for (int i = off_cur; i < sz; ++i) {
            h ^= (uint64_t) (uint32_t) think_hist[(size_t) i] + 0x9e3779b97f4a7c15ULL;
            h *= 0x100000001b3ULL;
        }
        auto& vec = ngram_pos[h];

        if (burst_rem == 0 && !vec.empty()) {
            const int min_off = (window > 0) ? std::max(0, off_cur - window) : 0;
            int hits = 1;
            int last_hit = off_cur;
            for (int idx = (int) vec.size() - 1; idx >= 0; --idx) {
                const int j = vec[(size_t) idx];
                if (j < min_off) break;
                if ((last_hit - j) < ngram_n) continue;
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

            if (hits >= min_repeats) {
                ++consec_bursts;
                ++total_bursts;
                clean_since_burst = 0;
                if (max_bursts > 0 && consec_bursts > max_bursts) {
                    force_close = true;
                    long_loop_closed = true;
                } else {
                    burst_rem = burst_tokens;
                }
            }
        }
        vec.push_back(off_cur);
    }
};

}  // namespace ink
