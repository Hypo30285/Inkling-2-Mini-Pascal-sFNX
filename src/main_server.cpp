// main_server.cpp — Native C++17 stdin/stdout JSON-line IPC engine worker for front/server.py.
// Zero external dependencies; drives InklingEngine + optional DSpark with full sampling controls.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "dspark.hpp"
#include "engine.hpp"
#include "model.hpp"
#include "suffix_ngram.hpp"

namespace {

// Minimal zero-dependency JSON field extractors for well-formed front/server.py IPC lines
bool json_has(const std::string& line, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    size_t p = line.find(pat);
    if (p == std::string::npos) return false;
    p = line.find(':', p + pat.size());
    return p != std::string::npos;
}

std::string json_str(const std::string& line, const std::string& key, const std::string& def = "") {
    const std::string pat = "\"" + key + "\"";
    size_t p = line.find(pat);
    if (p == std::string::npos) return def;
    p = line.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    while (++p < line.size() && (line[p] == ' ' || line[p] == '\t')) {}
    if (p >= line.size() || line[p] != '"') return def;
    std::string out;
    for (++p; p < line.size() && line[p] != '"'; ++p) {
        if (line[p] == '\\' && p + 1 < line.size()) {
            ++p;
            if (line[p] == 'n') out.push_back('\n');
            else if (line[p] == 't') out.push_back('\t');
            else out.push_back(line[p]);
        } else {
            out.push_back(line[p]);
        }
    }
    return out;
}

double json_num(const std::string& line, const std::string& key, double def = 0.0) {
    const std::string pat = "\"" + key + "\"";
    size_t p = line.find(pat);
    if (p == std::string::npos) return def;
    p = line.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    while (++p < line.size() && (line[p] == ' ' || line[p] == '\t')) {}
    if (p >= line.size()) return def;
    char* end = nullptr;
    const double v = std::strtod(line.c_str() + p, &end);
    return (end && end != line.c_str() + p) ? v : def;
}

bool json_bool(const std::string& line, const std::string& key, bool def = false) {
    const std::string pat = "\"" + key + "\"";
    size_t p = line.find(pat);
    if (p == std::string::npos) return def;
    p = line.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    while (++p < line.size() && (line[p] == ' ' || line[p] == '\t')) {}
    if (line.compare(p, 4, "true") == 0) return true;
    if (line.compare(p, 5, "false") == 0) return false;
    return def;
}

std::vector<int> json_int_array(const std::string& line, const std::string& key) {
    std::vector<int> out;
    const std::string pat = "\"" + key + "\"";
    size_t p = line.find(pat);
    if (p == std::string::npos) return out;
    p = line.find('[', p + pat.size());
    if (p == std::string::npos) return out;
    size_t q = line.find(']', p + 1);
    if (q == std::string::npos) return out;
    const char* cur = line.c_str() + p + 1;
    const char* end = line.c_str() + q;
    while (cur < end) {
        while (cur < end && (*cur == ' ' || *cur == ',' || *cur == '\t')) ++cur;
        if (cur >= end) break;
        char* nxt = nullptr;
        long v = std::strtol(cur, &nxt, 10);
        if (!nxt || nxt == cur) break;
        out.push_back((int) v);
        cur = nxt;
    }
    return out;
}

std::string json_esc(const std::string& s) {
    std::string r;
    r.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') { r.push_back('\\'); r.push_back(c); }
        else if (c == '\n') r += "\\n";
        else if (c == '\r') r += "\\r";
        else if (c == '\t') r += "\\t";
        else if ((unsigned char) c >= 0x20) r.push_back(c);
    }
    return r;
}

void emit_line(const std::string& s) {
    std::fwrite(s.data(), 1, s.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

const char* transport_name(ink::RingTransport t) {
    switch (t) {
        case ink::RingTransport::NONE: return "SINGLE_GPU";
        case ink::RingTransport::BAR1_P2P: return "BAR1_P2P";
        case ink::RingTransport::HOST_UVA: return "HOST_UVA";
    }
    return "UNKNOWN";
}

}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::unique_ptr<ink::InklingModel> model;
    std::unique_ptr<ink::InklingEngine> engine;
    std::unique_ptr<ink::DSpark> dspark;
    const size_t prefix_slots_cap = (size_t) std::max<int64_t>(1, std::min<int64_t>(8, ink::env_int("INK_PREFIX_SLOTS", 4)));
    ink::PrefixLruPool prefix_pool(prefix_slots_cap);
    int dspark_block = 8;

    // Async stdin reader thread so {"cmd":"cancel","req_id":N} aborts active GPU generation
    // immediately (< 15 ms) without waiting for the current generate turn to finish.
    std::mutex cmd_mu;
    std::condition_variable cmd_cv;
    std::deque<std::string> cmd_q;
    bool stdin_eof = false;
    std::atomic<int> active_req_id{-1};
    std::atomic<int> cancel_req_id{-1};
    std::atomic<bool> shutdown_flag{false};

    std::thread stdin_thread([&]() {
        std::string raw;
        while (std::getline(std::cin, raw)) {
            if (raw.empty()) continue;
            const std::string c = json_str(raw, "cmd");
            if (c == "cancel") {
                const int cid = (int) json_num(raw, "req_id", -1);
                if (cid >= 0) cancel_req_id.store(cid, std::memory_order_release);
                continue;
            }
            if (c == "shutdown") {
                shutdown_flag.store(true, std::memory_order_release);
                const int act = active_req_id.load(std::memory_order_acquire);
                if (act >= 0) cancel_req_id.store(act, std::memory_order_release);
            }
            {
                std::lock_guard<std::mutex> lk(cmd_mu);
                cmd_q.push_back(std::move(raw));
            }
            cmd_cv.notify_one();
            if (c == "shutdown") break;
        }
        {
            std::lock_guard<std::mutex> lk(cmd_mu);
            stdin_eof = true;
        }
        cmd_cv.notify_one();
    });

    std::string line;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(cmd_mu);
            cmd_cv.wait(lk, [&]() { return !cmd_q.empty() || stdin_eof; });
            if (cmd_q.empty()) break;
            line = std::move(cmd_q.front());
            cmd_q.pop_front();
        }
        if (line.empty()) continue;
        const std::string cmd = json_str(line, "cmd");
        try {
            if (cmd == "shutdown") {
                emit_line("{\"ok\":true,\"event\":\"shutdown\"}");
                break;
            }
            if (cmd == "init") {
                const std::string model_path = json_str(line, "model");
                const std::string dspark_path = json_str(line, "dspark");
                ink::ModelOpts mopts;
                mopts.p2p_mode = json_str(line, "p2p_mode", "auto");
                mopts.gpu_reserve_mib = (int) json_num(line, "gpu_reserve_mib", 1024);
                mopts.gpu1_reserve_mib = (int) json_num(line, "gpu1_reserve_mib", 1536);
                mopts.expert_ram_gib = json_num(line, "expert_ram_gib", -1.0);
                mopts.route_profile_path = json_str(line, "route_profile", "");
                mopts.devs = json_int_array(line, "devs");
                if (json_has(line, "loop_passes")) {
                    mopts.loop_passes_override = (int) json_num(line, "loop_passes", 0);
                }

                ink::EngineOpts eopts;
                eopts.max_ctx = (int) json_num(line, "max_ctx", 32768);
                eopts.kv8 = json_bool(line, "kv8", false);
                eopts.ring_f32 = json_bool(line, "ring_f32", false);
                eopts.cuda_graphs = json_bool(line, "cuda_graphs", true);
                eopts.phase_trace = json_bool(line, "phase_trace", false);
                eopts.prefill_chunk = (int) json_num(line, "prefill_chunk", 128);
                dspark_block = std::max(2, std::min(8, (int) json_num(line, "dspark_block", 8)));

                ink::DSparkOpts dsopts = ink::dspark_opts_from_env();
                dsopts.gpu_reserve_mib = mopts.gpu_reserve_mib;
                dsopts.gpu1_reserve_mib = mopts.gpu1_reserve_mib;
                if (json_has(line, "dspark_p_min")) {
                    dsopts.stop.p_min = (float) json_num(line, "dspark_p_min", dsopts.stop.p_min);
                }
                if (json_has(line, "dspark_p_cum")) {
                    dsopts.stop.p_cum_min = (float) json_num(line, "dspark_p_cum", dsopts.stop.p_cum_min);
                }
                if (json_has(line, "dspark_min_drafts")) {
                    dsopts.stop.min_drafts = std::max(0, (int) json_num(line, "dspark_min_drafts", dsopts.stop.min_drafts));
                }
                if (json_has(line, "dspark_w1_vram")) {
                    const std::string s = json_str(line, "dspark_w1_vram", "");
                    if (!s.empty()) {
                        dsopts.w1_vram_mode = ink::parse_w1_vram_mode(s);
                    } else if (json_bool(line, "dspark_w1_vram", false)) {
                        dsopts.w1_vram_mode = 1;
                    } else {
                        const double v = json_num(line, "dspark_w1_vram", -999.0);
                        if (v != -999.0) {
                            dsopts.w1_vram_mode = (v < 0.0) ? -1 : ((v == 0.0) ? 0 : 1);
                        } else {
                            dsopts.w1_vram_mode = 0;  // explicit JSON false
                        }
                    }
                }
                if (json_has(line, "dspark_graphs")) {
                    dsopts.cuda_graphs = json_bool(line, "dspark_graphs", dsopts.cuda_graphs);
                }
                if (json_has(line, "fasthead")) {
                    dsopts.fasthead_k = std::max(0, (int) json_num(line, "fasthead", dsopts.fasthead_k));
                } else if (json_has(line, "dspark_fasthead")) {
                    dsopts.fasthead_k = std::max(0, (int) json_num(line, "dspark_fasthead", dsopts.fasthead_k));
                }
                if (json_has(line, "vhead_6p2")) {
                    mopts.vhead_6p2 = json_bool(line, "vhead_6p2", true) ? 1 : 0;
                }
                if (dsopts.fasthead_k > 0) {
                    mopts.vhead_clusters = true;
                }

                engine.reset();
                dspark.reset();
                model.reset();
                prefix_pool.clear();

                model = std::make_unique<ink::InklingModel>(model_path, mopts);
                engine = std::make_unique<ink::InklingEngine>(*model, eopts);
                if (!dspark_path.empty()) {
                    dspark = std::make_unique<ink::DSpark>(*model, dspark_path, dsopts);
                    engine->dspark_attach(*dspark);
                }
                if (eopts.cuda_graphs) engine->warm_graphs();

                const auto used = engine->used_vram_mib();
                const auto freem = engine->free_vram_mib();
                std::ostringstream oss;
                oss << "{\"ok\":true,\"n_vocab\":" << ink::N_VOCAB_UNPAD
                    << ",\"loop_passes\":" << model->hp().loop_passes
                    << ",\"n_virt\":" << model->hp().n_virt()
                    << ",\"ncard\":" << ink::NCARD
                    << ",\"max_ctx\":" << eopts.max_ctx
                    << ",\"kv8\":" << (eopts.kv8 ? "true" : "false")
                    << ",\"dspark\":" << (dspark ? "true" : "false")
                    << ",\"transport\":\"" << transport_name(model->transport()) << "\""
                    << ",\"driver\":\"" << json_esc(model->driver_info()) << "\""
                    << ",\"vram_used_mib\":[";
                for (size_t i = 0; i < used.size(); ++i) oss << (i ? "," : "") << used[i];
                oss << "],\"vram_free_mib\":[";
                for (size_t i = 0; i < freem.size(); ++i) oss << (i ? "," : "") << freem[i];
                oss << "]}";
                emit_line(oss.str());
                continue;
            }
            if (cmd == "health") {
                if (!engine) {
                    emit_line("{\"ok\":false,\"error\":\"not initialized\"}");
                    continue;
                }
                const auto used = engine->used_vram_mib();
                const auto freem = engine->free_vram_mib();
                std::ostringstream oss;
                oss << "{\"ok\":true,\"pos\":" << engine->pos()
                    << ",\"max_ctx\":" << engine->max_ctx()
                    << ",\"ncard\":" << ink::NCARD
                    << ",\"transport\":\"" << transport_name(model->transport()) << "\""
                    << ",\"vram_used_mib\":[";
                for (size_t i = 0; i < used.size(); ++i) oss << (i ? "," : "") << used[i];
                oss << "],\"vram_free_mib\":[";
                for (size_t i = 0; i < freem.size(); ++i) oss << (i ? "," : "") << freem[i];
                oss << "]}";
                emit_line(oss.str());
                continue;
            }
            if (cmd == "generate") {
                if (!engine) {
                    emit_line("{\"ok\":false,\"error\":\"not initialized\"}");
                    continue;
                }
                const int req_id = (int) json_num(line, "req_id", 1);
                const std::string session_id = json_str(line, "session_id", "");
                active_req_id.store(req_id, std::memory_order_release);
                auto is_cancelled = [&]() {
                    return shutdown_flag.load(std::memory_order_acquire) ||
                           cancel_req_id.load(std::memory_order_acquire) == req_id;
                };
                const auto prompt = json_int_array(line, "tokens");
                const int max_tokens = std::max(1, (int) json_num(line, "max_tokens", 512));
                const bool use_dspark = json_bool(line, "use_dspark", dspark != nullptr) && (dspark != nullptr);
                const bool use_suffix = json_bool(line, "suffix_spec", ink::env_flag("INK_SUFFIX_SPEC", true));
                const bool use_adapt_blk = json_bool(line, "adaptive_blk", ink::env_flag("INK_ADAPTIVE_BLK", true));
                const bool use_prefix_cache = json_bool(line, "prefix_cache", ink::env_flag("INK_PREFIX_CACHE", true));
                const int blk = std::max(2, std::min(8, (int) json_num(line, "dspark_block", dspark_block)));
                auto stops = json_int_array(line, "stop_tokens");
                if (stops.empty()) stops.push_back(model->hp().eos_token_id);

                ink::SamplingParams base_sp;
                base_sp.temp             = (float) json_num(line, "temp", 0.0);
                const float think_temp   = (float) json_num(line, "think_temp", base_sp.temp);
                const float ans_temp     = (float) json_num(line, "ans_temp", base_sp.temp);
                const float dyntemp_range = std::max(0.0f, (float) json_num(
                    line, "dyntemp_range", ink::env_double("INK_DYNTEMP_RANGE", 0.0)));
                const float dyntemp_exp   = std::max(0.05f, (float) json_num(
                    line, "dyntemp_exp", ink::env_double("INK_DYNTEMP_EXP", 1.0)));
                base_sp.dyntemp_range    = dyntemp_range;
                base_sp.dyntemp_exp      = dyntemp_exp;
                base_sp.top_p            = (float) json_num(line, "top_p", 0.95);
                base_sp.top_k            = (int)   json_num(line, "top_k", 0);
                base_sp.min_p            = (float) json_num(line, "min_p", 0.0);
                base_sp.repeat_penalty   = (float) json_num(line, "repeat_penalty", 1.0);
                base_sp.presence_penalty = (float) json_num(line, "presence_penalty", 0.0);
                base_sp.frequency_penalty= (float) json_num(line, "frequency_penalty", 0.0);
                base_sp.penalty_last_n   = (int)   json_num(line, "penalty_last_n", 64);
                base_sp.seed             = (uint64_t) json_num(line, "seed", 0);
                uint64_t rng = base_sp.seed ? base_sp.seed : 0x9e3779b97f4a7c15ULL;

                ink::ThinkLoopGuard loop_guard;
                loop_guard.boost_delta = std::max(0.0f, (float) json_num(
                    line, "think_loop_boost", ink::env_double("INK_THINK_LOOP_BOOST", 0.25)));
                loop_guard.window = std::max(0, (int) json_num(
                    line, "think_loop_window", (double) ink::env_int("INK_THINK_LOOP_WINDOW", 8192)));
                loop_guard.burst_tokens = std::max(1, (int) json_num(
                    line, "think_loop_burst_tokens", (double) ink::env_int("INK_THINK_LOOP_BURST", 32)));
                loop_guard.max_bursts = std::max(0, (int) json_num(
                    line, "think_loop_max_bursts", (double) ink::env_int("INK_THINK_LOOP_MAX_BURSTS", 3)));
                loop_guard.ngram_n = std::max(4, std::min(32, (int) json_num(
                    line, "think_loop_ngram", (double) ink::env_int("INK_THINK_LOOP_NGRAM", 12))));
                loop_guard.novelty_min_ratio = std::max(0.0f, std::min(0.95f, (float) json_num(
                    line, "think_novelty_min", ink::env_double("INK_THINK_NOVELTY_MIN", 0.28))));
                loop_guard.novelty_block_tokens = std::max(64, (int) json_num(
                    line, "think_novelty_block", (double) ink::env_int("INK_THINK_NOVELTY_BLOCK", 512)));
                loop_guard.novelty_grace_tokens = std::max(0, (int) json_num(
                    line, "think_novelty_grace", (double) ink::env_int("INK_THINK_NOVELTY_GRACE", 1024)));
                loop_guard.novelty_consec_blocks = std::max(1, (int) json_num(
                    line, "think_novelty_blocks", (double) ink::env_int("INK_THINK_NOVELTY_BLOCKS", 2)));
                int think_loop_bursts_total = 0;
                int think_novelty_bursts_total = 0;
                bool think_long_loop_closed = false;

                int thinking_budget = (int) json_num(line, "thinking_budget_tokens", 0);
                if (thinking_budget <= 0) {
                    thinking_budget = (int) json_num(line, "reasoning_budget_tokens", 0);
                }
                const int default_reserve = (max_tokens >= 4096) ? std::min(4096, max_tokens / 4) : 0;
                const int answer_reserve  = std::max(0, (int) json_num(line, "answer_reserve_tokens", default_reserve));
                const int repeat_stop     = std::max(0, (int) json_num(line, "repeat_stop_tokens", 256));
                const bool close_retry    = json_bool(line, "reasoning_close_retry", true);
                const bool penalize       = ink::has_penalties(base_sp);

                auto is_stop = [&](int tok) {
                    return std::find(stops.begin(), stops.end(), tok) != stops.end();
                };

                // Phase state: track Inkling-2 <|content_thinking|> (200008) vs <|content_text|> (200004)
                bool in_think = false;
                bool saw_text_channel = false;
                bool closed_once = false;
                int think_tokens = 0;
                int rep_tok = -1;
                int rep_run = 0;
                for (size_t i = prompt.size(); i-- > 0;) {
                    if (prompt[i] == ink::TOK_CONTENT_THINK) { in_think = true; break; }
                    if (prompt[i] == ink::TOK_CONTENT_TEXT)  { saw_text_channel = true; break; }
                    if (prompt[i] == ink::TOK_END_MESSAGE)   { break; }
                }

                auto active_sp = [&](bool th) {
                    ink::SamplingParams r = base_sp;
                    r.temp = th ? loop_guard.apply_temp(think_temp) : ans_temp;
                    r.dyntemp_range = (r.temp > 0.0f) ? dyntemp_range : 0.0f;
                    r.dyntemp_exp   = dyntemp_exp;
                    return r;
                };

                auto update_phase = [&](int tok) {
                    if (tok == ink::TOK_CONTENT_THINK) {
                        in_think = true;
                    } else if (tok == ink::TOK_END_MESSAGE) {
                        in_think = false;
                    } else if (tok == ink::TOK_CONTENT_TEXT) {
                        in_think = false;
                        saw_text_channel = true;
                    } else if (in_think) {
                        ++think_tokens;
                    }
                    loop_guard.observe(tok, in_think);
                    if (tok == rep_tok) ++rep_run;
                    else { rep_tok = tok; rep_run = 1; }
                };

                const auto t_pp0 = std::chrono::steady_clock::now();
                int prefix_reused = 0;
                if (use_prefix_cache && prompt.size() > 16) {
                    int best_m = 0;
                    const ink::PrefixCheckpoint* chosen = prefix_pool.find_best(
                        prompt, engine->max_written_pos(), use_dspark, session_id, &best_m, 16);
                    if (chosen && engine->restore_prefix_checkpoint(*chosen)) {
                        prefix_reused = best_m;
                    }
                }
                // Invalidate any cached checkpoints past the KV position we are about to overwrite
                prefix_pool.invalidate_after(prefix_reused);
                if (prefix_reused == 0) {
                    engine->reset();
                }

                std::vector<int> history = prompt;
                int last_tok = prompt.empty() ? 0 : prompt.back();
                if ((int) prompt.size() > prefix_reused + 1 && !is_cancelled()) {
                    std::vector<int> pre(prompt.begin() + prefix_reused, prompt.end() - 1);
                    engine->prefill(pre);
                }
                int tok0 = model->hp().eos_token_id;
                if (!is_cancelled()) {
                    const int first_pos = engine->pos();
                    const auto first_sp = active_sp(in_think);
                    const bool first_skip_head = (first_sp.temp > 0.0f) || ink::has_penalties(first_sp);
                    engine->verify({last_tok}, first_skip_head);
                    tok0 = engine->sample_row(0, first_sp, history, rng);
                    engine->commit(1);
                    if (use_dspark) engine->dspark_inject(1, first_pos);
                    if (use_prefix_cache && !prompt.empty() && engine->pos() == (int) prompt.size()) {
                        prefix_pool.put(session_id, engine->save_prefix_checkpoint(prompt));
                    }
                }
                const auto t_pp1 = std::chrono::steady_clock::now();
                const double pp_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();

                int gen_count = 0;
                long long draft_proposed = 0, draft_accepted = 0, rounds = 0;
                long long suffix_rounds = 0, suffix_proposed = 0, suffix_accepted = 0;
                ink::SuffixNgramIndex suffix_idx;
                if (use_suffix) {
                    suffix_idx.reserve(prompt.size() + (size_t) std::min(max_tokens, 8192));
                    suffix_idx.ingest(prompt);
                }
                ink::AdaptiveDraftHorizon horizon(use_adapt_blk);
                const auto t_tg0 = std::chrono::steady_clock::now();

                auto emit_tok = [&](int tok, bool drafted) {
                    ++gen_count;
                    history.push_back(tok);
                    if (use_suffix) suffix_idx.push(tok);
                    update_phase(tok);
                    const double elapsed = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_tg0).count();
                    std::ostringstream oss;
                    oss << "{\"event\":\"tok\",\"req_id\":" << req_id << ",\"token\":" << tok
                        << ",\"is_draft\":" << (drafted ? "true" : "false")
                        << ",\"t_ms\":" << elapsed << "}";
                    emit_line(oss.str());
                };

                auto should_close_think = [&]() {
                    if (!in_think || closed_once) return false;
                    if (engine->pos() + 8 >= engine->max_ctx()) return false;
                    if (gen_count + 4 >= max_tokens) return false;
                    if (thinking_budget > 0 && think_tokens >= thinking_budget) return true;
                    if (answer_reserve > 0 && (max_tokens - gen_count) <= answer_reserve) return true;
                    if (repeat_stop > 0 && rep_run >= repeat_stop) return true;
                    if (loop_guard.should_force_close()) return true;
                    return false;
                };

                // Gracefully close <|content_thinking|> -> <|end_message|><|message_model|><|content_text|>
                int cur_tok = tok0;
                auto force_close_think = [&](bool cur_tok_committed) {
                    const int p_now = engine->pos();
                    std::vector<int> close_win;
                    if (!cur_tok_committed) close_win.push_back(cur_tok);
                    close_win.push_back(ink::TOK_END_MESSAGE);
                    close_win.push_back(ink::TOK_MESSAGE_MODEL);
                    engine->verify(close_win, /*skip_head=*/true);
                    engine->commit((int) close_win.size());
                    if (use_dspark) engine->dspark_inject((int) close_win.size(), p_now);

                    emit_tok(ink::TOK_END_MESSAGE, false);
                    emit_tok(ink::TOK_MESSAGE_MODEL, false);
                    emit_tok(ink::TOK_CONTENT_TEXT, false);
                    cur_tok = ink::TOK_CONTENT_TEXT;
                    in_think = false;
                    saw_text_channel = true;
                    closed_once = true;
                    rep_run = 0;
                    think_loop_bursts_total += loop_guard.total_bursts;
                    think_novelty_bursts_total += loop_guard.novelty_bursts;
                    if (loop_guard.long_loop_closed) think_long_loop_closed = true;
                    loop_guard.reset();
                };

                if (!is_cancelled()) {
                    emit_tok(cur_tok, false);
                }

                while (!is_cancelled() && gen_count < max_tokens && !is_stop(cur_tok) &&
                       engine->pos() + 2 < engine->max_ctx()) {
                    if (should_close_think()) {
                        force_close_think(/*cur_tok_committed=*/false);
                        continue;
                    }

                    const auto cur_sp = active_sp(in_think);
                    const int p0 = engine->pos();
                    const int max_blk = std::min(blk, std::min(8, engine->max_ctx() - p0 - 1));

                    // Cascade Stage 0: zero-cost 4-gram Suffix N-Gram lookup (< 2 us CPU, 100% lossless Dirac Q)
                    std::vector<int> drafts;
                    std::vector<ink::Dist> q_dists;
                    bool used_suffix = false;
                    if (use_suffix && max_blk >= 2) {
                        if (suffix_idx.lookup(max_blk - 1, drafts, /*min_draft=*/2, ink::N_VOCAB_UNPAD) > 0) {
                            used_suffix = true;
                            q_dists.assign(drafts.size(), ink::Dist{});
                        }
                    }

                    if (!used_suffix && (!use_dspark || max_blk < 2)) {
                        const bool skip_h = (cur_sp.temp > 0.0f) || ink::has_penalties(cur_sp);
                        engine->verify({cur_tok}, skip_h);
                        const int nxt = engine->sample_row(0, cur_sp, history, rng);
                        engine->commit(1);
                        if (use_dspark) engine->dspark_inject(1, p0);
                        if (nxt == ink::TOK_EOS && in_think && !saw_text_channel && !closed_once &&
                            close_retry && gen_count + 32 < max_tokens && engine->pos() + 8 < engine->max_ctx()) {
                            force_close_think(/*cur_tok_committed=*/true);
                            continue;
                        }
                        cur_tok = nxt;
                        emit_tok(cur_tok, false);
                    } else {
                        ++rounds;
                        if (used_suffix) {
                            ++suffix_rounds;
                            suffix_proposed += (long long) drafts.size();
                        } else {
                            // Cascade Stage 1: DSpark block-diffusion drafter with EMA-adaptive block horizon
                            const int eff_blk = horizon.choose_block(max_blk);
                            ink::PenaltyRow draft_pen;
                            const ink::PenaltyRow* draft_pen_ptr = nullptr;
                            if (penalize) {
                                draft_pen = ink::build_penalty_row(history, cur_sp, ink::N_VOCAB_UNPAD);
                                draft_pen_ptr = &draft_pen;
                            }
                            engine->dspark_draft_dist(p0, cur_tok, eff_blk, cur_sp, draft_pen_ptr,
                                                      drafts, q_dists, &rng);
                        }

                        std::vector<int> win;
                        win.reserve(1 + drafts.size());
                        win.push_back(cur_tok);
                        for (int d : drafts) win.push_back(d);
                        draft_proposed += (long long) drafts.size();

                        // Determine BEFORE verify() if top_tokens() is definitely needed (e.g. T_think=0.6 or loop burst or penalties)
                        // so 6+2 LM head runs ONCE per round (skip_head=true -> vhead_top_tokens_6p2 only), not twice!
                        const float eff_think_temp = loop_guard.apply_temp(think_temp);
                        bool draft_has_think = false;
                        if (!in_think && ans_temp <= 0.0f && !penalize && eff_think_temp > 0.0f) {
                            for (int tok : drafts) {
                                if (tok == ink::TOK_CONTENT_THINK) { draft_has_think = true; break; }
                            }
                        }
                        const bool known_need_topk = penalize
                            || (in_think ? (eff_think_temp > 0.0f || ans_temp > 0.0f)
                                         : (ans_temp > 0.0f || draft_has_think));

                        const auto greedy = engine->verify(win, known_need_topk);
                        const int T = (int) win.size();

                        bool flip_to_stoch_think = draft_has_think;
                        if (!known_need_topk && !in_think && ans_temp <= 0.0f && !penalize && eff_think_temp > 0.0f) {
                            for (int tok : greedy) {
                                if (tok == ink::TOK_CONTENT_THINK) { flip_to_stoch_think = true; break; }
                            }
                        }
                        const bool need_topk = known_need_topk || flip_to_stoch_think;
                        std::vector<std::vector<ink::Cand>> top_cands;
                        if (need_topk) {
                            std::vector<ink::PenaltyRow> pens;
                            if (penalize) {
                                pens.reserve((size_t) T);
                                for (int r = 0; r < T; ++r) {
                                    pens.push_back(ink::build_penalty_row(
                                        history, base_sp, ink::N_VOCAB_UNPAD,
                                        r, (r > 0) ? drafts.data() : nullptr));
                                }
                            }
                            top_cands = engine->top_tokens(T, pens);
                        }

                        int accepted = 0;
                        int bonus_tok = -1;
                        bool premature_eos = false;
                        bool broke_early_for_close = false;

                        for (size_t i = 0; i < drafts.size(); ++i) {
                            bool acc_i = false;
                            int tok_i = -1;
                            if (!need_topk) {
                                tok_i = greedy[i];
                                acc_i = (tok_i == drafts[i]);
                            } else {
                                const auto row_sp = active_sp(in_think);
                                const ink::Dist p = ink::make_dist(top_cands[i], row_sp);
                                const auto sr = ink::spec_accept_or_resample(p, q_dists[i], drafts[i], rng);
                                acc_i = sr.accepted;
                                tok_i = sr.token;
                            }

                            if (acc_i) {
                                if (tok_i == ink::TOK_EOS && in_think && !saw_text_channel && !closed_once &&
                                    close_retry && gen_count + 32 < max_tokens && engine->pos() + 8 < engine->max_ctx()) {
                                    premature_eos = true;
                                    break;
                                }
                                ++accepted;
                                ++draft_accepted;
                                cur_tok = tok_i;
                                emit_tok(cur_tok, true);
                                if (gen_count >= max_tokens || is_stop(cur_tok)) break;
                                if (should_close_think()) {
                                    broke_early_for_close = true;
                                    break;
                                }
                            } else {
                                bonus_tok = tok_i;
                                break;
                            }
                        }

                        if (used_suffix) {
                            suffix_accepted += accepted;
                        } else {
                            horizon.observe((int) drafts.size(), accepted);
                        }

                        if (!premature_eos && !broke_early_for_close && bonus_tok < 0 &&
                            gen_count < max_tokens && !is_stop(cur_tok)) {
                            if (!need_topk) {
                                bonus_tok = greedy[drafts.size()];
                            } else {
                                const auto row_sp = active_sp(in_think);
                                const ink::Dist p = ink::make_dist(top_cands[drafts.size()], row_sp);
                                bonus_tok = ink::draw_dist(p, rng);
                            }
                        }

                        const int keep = accepted + 1;
                        engine->commit(keep);
                        if (use_dspark) engine->dspark_inject(keep, p0);

                        if (premature_eos) {
                            force_close_think(/*cur_tok_committed=*/true);
                        } else if (broke_early_for_close) {
                            force_close_think(/*cur_tok_committed=*/true);
                        } else if (bonus_tok >= 0 && gen_count < max_tokens && !is_stop(cur_tok)) {
                            if (bonus_tok == ink::TOK_EOS && in_think && !saw_text_channel && !closed_once &&
                                close_retry && gen_count + 32 < max_tokens && engine->pos() + 8 < engine->max_ctx()) {
                                force_close_think(/*cur_tok_committed=*/true);
                            } else {
                                cur_tok = bonus_tok;
                                emit_tok(cur_tok, false);
                            }
                        }
                    }
                }

                const bool was_cancelled = is_cancelled();
                active_req_id.store(-1, std::memory_order_release);
                if (cancel_req_id.load(std::memory_order_acquire) == req_id) {
                    cancel_req_id.store(-1, std::memory_order_release);
                }

                if (use_prefix_cache && !was_cancelled && engine->pos() > (int) prompt.size() &&
                    engine->pos() <= (int) history.size()) {
                    std::vector<int> comm(history.begin(), history.begin() + engine->pos());
                    prefix_pool.put(session_id, engine->save_prefix_checkpoint(comm));
                } else if (!use_prefix_cache) {
                    prefix_pool.clear();
                }

                const double tg_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_tg0).count();
                const double acc = draft_proposed > 0 ? (double) draft_accepted / (double) draft_proposed : 0.0;
                const double tpr = rounds > 0 ? (double) gen_count / (double) rounds : 1.0;
                std::ostringstream oss;
                oss << "{\"event\":\"done\",\"req_id\":" << req_id
                    << ",\"cancelled\":" << (was_cancelled ? "true" : "false")
                    << ",\"pp_tok\":" << prompt.size() << ",\"pp_ms\":" << pp_ms
                    << ",\"prefix_reused\":" << prefix_reused
                    << ",\"prefix_slots\":" << prefix_pool.size()
                    << ",\"tg_tok\":" << gen_count << ",\"tg_ms\":" << tg_ms
                    << ",\"dspark_acc\":" << acc << ",\"dspark_tok_per_rd\":" << tpr
                    << ",\"suffix_rounds\":" << suffix_rounds
                    << ",\"suffix_proposed\":" << suffix_proposed
                    << ",\"suffix_accepted\":" << suffix_accepted
                    << ",\"think_loop_bursts\":" << (think_loop_bursts_total + loop_guard.total_bursts)
                    << ",\"think_novelty_bursts\":" << (think_novelty_bursts_total + loop_guard.novelty_bursts)
                    << ",\"long_loop_closed\":" << ((think_long_loop_closed || loop_guard.long_loop_closed) ? "true" : "false")
                    << ",\"dyntemp_range\":" << dyntemp_range
                    << ",\"dyntemp_exp\":" << dyntemp_exp << "}";
                emit_line(oss.str());
                continue;
            }
            emit_line("{\"ok\":false,\"error\":\"unknown cmd\"}");
        } catch (const std::exception& e) {
            active_req_id.store(-1, std::memory_order_release);
            emit_line(std::string("{\"ok\":false,\"error\":\"") + json_esc(e.what()) + "\"}");
        }
    }
    if (stdin_thread.joinable()) stdin_thread.detach();
    return 0;
}
