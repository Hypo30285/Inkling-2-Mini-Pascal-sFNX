// suffix_ngram.hpp — Zero-cost 4-gram Suffix N-Gram speculative lookup cascade & EMA adaptive horizon.
// Runs in < 2 us on CPU ahead of DSpark GPU drafting (~2.5 ms/round) to draft repeated code/math/prompt
// continuations directly from token history. Uses empty Dist{} (Dirac delta) in spec_accept_or_resample()
// so speculative verification remains 100% distribution-lossless at both T=0 and T_think=0.6.
#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace ink {

class SuffixNgramIndex {
public:
    static constexpr int NGRAM = 4;

    void clear() {
        tokens_.clear();
        table_.clear();
    }

    void reserve(size_t cap) {
        tokens_.reserve(cap);
        table_.reserve(cap);
    }

    size_t size() const { return tokens_.size(); }

    void push(int tok) {
        const uint32_t idx = (uint32_t) tokens_.size();
        tokens_.push_back(tok);
        if (tokens_.size() >= (size_t) NGRAM) {
            const uint64_t h = hash4(tokens_[idx - 3], tokens_[idx - 2], tokens_[idx - 1], tokens_[idx]);
            auto& slot = table_[h];
            if (!slot.has_latest) {
                slot.latest = idx;
                slot.has_latest = true;
            } else {
                slot.prev = slot.latest;
                slot.has_prev = true;
                slot.latest = idx;
            }
        }
    }

    void ingest(const std::vector<int>& toks) {
        tokens_.reserve(tokens_.size() + toks.size());
        for (int t : toks) push(t);
    }

    // Look up up to `max_draft` continuation tokens matching the trailing 4-gram of tokens_.
    // Prefers the most recent prior occurrence with exact 4-token equality (zero hash-collision risk)
    // and rejects degenerate all-equal 4-grams (A,A,A,A) to avoid amplifying repetition loops.
    int lookup(int max_draft, std::vector<int>& out_drafts, int min_draft = 2, int vocab_limit = 200058) const {
        out_drafts.clear();
        const size_t n = tokens_.size();
        if (max_draft <= 0 || n < (size_t) (NGRAM + 1)) return 0;

        const int q0 = tokens_[n - 4];
        const int q1 = tokens_[n - 3];
        const int q2 = tokens_[n - 2];
        const int q3 = tokens_[n - 1];
        if (q0 == q1 && q1 == q2 && q2 == q3) return 0;

        const auto it = table_.find(hash4(q0, q1, q2, q3));
        if (it == table_.end()) return 0;

        const uint32_t cur_end = (uint32_t) (n - 1);
        auto try_candidate = [&](uint32_t m_idx) -> bool {
            if (m_idx < 3u || m_idx >= cur_end) return false;
            if ((size_t) m_idx + 1 >= n) return false;
            return tokens_[m_idx - 3] == q0 && tokens_[m_idx - 2] == q1 &&
                   tokens_[m_idx - 1] == q2 && tokens_[m_idx] == q3;
        };

        uint32_t match_idx = 0;
        bool found = false;
        if (it->second.has_latest && try_candidate(it->second.latest)) {
            match_idx = it->second.latest;
            found = true;
        } else if (it->second.has_prev && try_candidate(it->second.prev)) {
            match_idx = it->second.prev;
            found = true;
        }
        if (!found) return 0;

        const size_t avail = std::min<size_t>((size_t) max_draft, n - 1 - (size_t) match_idx);
        const size_t req = (size_t) std::min(min_draft, max_draft);
        if (avail < req) return 0;

        out_drafts.reserve(avail);
        for (size_t k = 1; k <= avail; ++k) {
            const int cand = tokens_[(size_t) match_idx + k];
            if (cand < 0 || cand >= vocab_limit) break;
            out_drafts.push_back(cand);
        }
        if (out_drafts.size() < req) {
            out_drafts.clear();
            return 0;
        }
        return (int) out_drafts.size();
    }

private:
    struct Slot {
        uint32_t latest = 0;
        uint32_t prev = 0;
        bool has_latest = false;
        bool has_prev = false;
    };

    static uint64_t hash4(int a, int b, int c, int d) {
        uint64_t h = (uint64_t) (uint32_t) a * 0x9e3779b97f4a7c15ULL;
        h ^= ((uint64_t) (uint32_t) b + 0xbf58476d1ce4e5b9ULL) + (h << 6) + (h >> 2);
        h ^= ((uint64_t) (uint32_t) c + 0x94d049bb133111ebULL) + (h << 6) + (h >> 2);
        h ^= ((uint64_t) (uint32_t) d + 0x517cc1b727220a95ULL) + (h << 6) + (h >> 2);
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        return h;
    }

    std::vector<int> tokens_;
    std::unordered_map<uint64_t, Slot> table_;
};

// EMA-adaptive speculative block horizon for DSpark: shrinks block_size smoothly during
// high-entropy reasoning spans where acceptance drops, and expands back to full block_size
// on structured code/math spans.
class AdaptiveDraftHorizon {
public:
    explicit AdaptiveDraftHorizon(bool enabled = true, double init_ema = 0.75, double alpha = 0.25)
        : enabled_(enabled), ema_(init_ema), alpha_(alpha) {}

    int choose_block(int max_blk) const {
        if (!enabled_ || max_blk <= 3) return max_blk;
        if (ema_ < 0.22) return std::max(3, max_blk - 3);
        if (ema_ < 0.40) return std::max(4, max_blk - 2);
        if (ema_ < 0.55) return std::max(5, max_blk - 1);
        return max_blk;
    }

    void observe(int proposed, int accepted) {
        if (proposed <= 0) return;
        const double rate = std::max(0.0, std::min(1.0, (double) accepted / (double) proposed));
        ema_ = (1.0 - alpha_) * ema_ + alpha_ * rate;
    }

    double ema() const { return ema_; }
    bool enabled() const { return enabled_; }

private:
    bool enabled_ = true;
    double ema_ = 0.75;
    double alpha_ = 0.25;
};

}  // namespace ink
