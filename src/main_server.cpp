// main_server.cpp — Native C++17 stdin/stdout JSON-line IPC engine worker for front/server.py.
// Zero external dependencies; drives InklingEngine + optional DSpark with full sampling controls.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "dspark.hpp"
#include "engine.hpp"
#include "model.hpp"

namespace {

// Minimal zero-dependency JSON field extractors for well-formed front/server.py IPC lines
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
    int dspark_block = 8;

    std::string line;
    while (std::getline(std::cin, line)) {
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

                ink::EngineOpts eopts;
                eopts.max_ctx = (int) json_num(line, "max_ctx", 32768);
                eopts.kv8 = json_bool(line, "kv8", false);
                eopts.ring_f32 = json_bool(line, "ring_f32", false);
                eopts.cuda_graphs = json_bool(line, "cuda_graphs", true);
                eopts.phase_trace = json_bool(line, "phase_trace", false);
                eopts.prefill_chunk = (int) json_num(line, "prefill_chunk", 128);
                dspark_block = std::max(2, std::min(8, (int) json_num(line, "dspark_block", 8)));

                engine.reset();
                dspark.reset();
                model.reset();

                model = std::make_unique<ink::InklingModel>(model_path, mopts);
                engine = std::make_unique<ink::InklingEngine>(*model, eopts);
                if (!dspark_path.empty()) {
                    dspark = std::make_unique<ink::DSpark>(*model, dspark_path);
                    engine->dspark_attach(*dspark);
                }
                if (eopts.cuda_graphs) engine->warm_graphs();

                const auto used = engine->used_vram_mib();
                const auto freem = engine->free_vram_mib();
                std::ostringstream oss;
                oss << "{\"ok\":true,\"n_vocab\":" << ink::N_VOCAB_UNPAD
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
                const auto prompt = json_int_array(line, "tokens");
                const int max_tokens = std::max(1, (int) json_num(line, "max_tokens", 512));
                const bool use_dspark = json_bool(line, "use_dspark", dspark != nullptr) && (dspark != nullptr);
                const int blk = std::max(2, std::min(8, (int) json_num(line, "dspark_block", dspark_block)));
                auto stops = json_int_array(line, "stop_tokens");
                if (stops.empty()) stops.push_back(model->hp().eos_token_id);

                ink::SamplingParams sp;
                sp.temp             = (float) json_num(line, "temp", 0.0);
                sp.top_p            = (float) json_num(line, "top_p", 0.95);
                sp.top_k            = (int)   json_num(line, "top_k", 50);
                sp.min_p            = (float) json_num(line, "min_p", 0.0);
                sp.repeat_penalty   = (float) json_num(line, "repeat_penalty", 1.0);
                sp.presence_penalty = (float) json_num(line, "presence_penalty", 0.0);
                sp.frequency_penalty= (float) json_num(line, "frequency_penalty", 0.0);
                sp.penalty_last_n   = (int)   json_num(line, "penalty_last_n", 64);
                sp.seed             = (uint64_t) json_num(line, "seed", 0);
                uint64_t rng = sp.seed ? sp.seed : 0x9e3779b97f4a7c15ULL;

                auto is_stop = [&](int tok) {
                    return std::find(stops.begin(), stops.end(), tok) != stops.end();
                };

                engine->reset();
                const auto t_pp0 = std::chrono::steady_clock::now();
                std::vector<int> history = prompt;
                int last_tok = prompt.empty() ? 0 : prompt.back();
                if (prompt.size() > 1) {
                    std::vector<int> pre(prompt.begin(), prompt.end() - 1);
                    engine->prefill(pre);
                }
                const int first_pos = engine->pos();
                engine->verify({last_tok});
                const int tok0 = engine->sample_row(0, sp, history, rng);
                engine->commit(1);
                if (use_dspark) engine->dspark_inject(1, first_pos);
                const auto t_pp1 = std::chrono::steady_clock::now();
                const double pp_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();

                int gen_count = 0;
                long long draft_proposed = 0, draft_accepted = 0, rounds = 0;
                const auto t_tg0 = std::chrono::steady_clock::now();

                auto emit_tok = [&](int tok, bool drafted) {
                    ++gen_count;
                    history.push_back(tok);
                    const double elapsed = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_tg0).count();
                    std::ostringstream oss;
                    oss << "{\"event\":\"tok\",\"req_id\":" << req_id << ",\"token\":" << tok
                        << ",\"is_draft\":" << (drafted ? "true" : "false")
                        << ",\"t_ms\":" << elapsed << "}";
                    emit_line(oss.str());
                };

                int cur_tok = tok0;
                emit_tok(cur_tok, false);

                while (gen_count < max_tokens && !is_stop(cur_tok) && engine->pos() + 2 < engine->max_ctx()) {
                    if (!use_dspark) {
                        engine->verify({cur_tok});
                        const int nxt = engine->sample_row(0, sp, history, rng);
                        engine->commit(1);
                        cur_tok = nxt;
                        emit_tok(cur_tok, false);
                    } else {
                        ++rounds;
                        std::vector<int> drafts;
                        const int p0 = engine->pos();
                        const int max_blk = std::min(blk, std::min(8, engine->max_ctx() - p0 - 1));
                        if (max_blk < 2) {
                            engine->verify({cur_tok});
                            const int nxt = engine->sample_row(0, sp, history, rng);
                            engine->commit(1);
                            cur_tok = nxt;
                            emit_tok(cur_tok, false);
                            continue;
                        }
                        engine->dspark_draft(p0, cur_tok, max_blk, drafts, sp.temp, &rng);
                        std::vector<int> win;
                        win.reserve(1 + drafts.size());
                        win.push_back(cur_tok);
                        for (int d : drafts) win.push_back(d);
                        draft_proposed += (long long) drafts.size();

                        const auto greedy = engine->verify(win);
                        int accepted = 0;
                        int bonus_tok = -1;
                        for (size_t i = 0; i < drafts.size(); ++i) {
                            const int target_tok = (sp.temp <= 0.0f && sp.repeat_penalty == 1.0f &&
                                                    sp.presence_penalty == 0.0f && sp.frequency_penalty == 0.0f)
                                                   ? greedy[i]
                                                   : engine->sample_row((int) i, sp, history, rng);
                            if (target_tok == drafts[i]) {
                                ++accepted;
                                ++draft_accepted;
                                cur_tok = target_tok;
                                emit_tok(cur_tok, true);
                                if (gen_count >= max_tokens || is_stop(cur_tok)) break;
                            } else {
                                bonus_tok = target_tok;
                                break;
                            }
                        }
                        if (bonus_tok < 0 && gen_count < max_tokens && !is_stop(cur_tok)) {
                            // All drafts accepted -> also take bonus token from final row!
                            bonus_tok = (sp.temp <= 0.0f && sp.repeat_penalty == 1.0f &&
                                         sp.presence_penalty == 0.0f && sp.frequency_penalty == 0.0f)
                                        ? greedy[drafts.size()]
                                        : engine->sample_row((int) drafts.size(), sp, history, rng);
                        }
                        const int keep = accepted + 1;
                        engine->commit(keep);
                        engine->dspark_inject(keep, p0);
                        if (bonus_tok >= 0 && gen_count < max_tokens && !is_stop(cur_tok)) {
                            cur_tok = bonus_tok;
                            emit_tok(cur_tok, false);
                        }
                    }
                }

                const double tg_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_tg0).count();
                const double acc = draft_proposed > 0 ? (double) draft_accepted / (double) draft_proposed : 0.0;
                const double tpr = rounds > 0 ? (double) gen_count / (double) rounds : 1.0;
                std::ostringstream oss;
                oss << "{\"event\":\"done\",\"req_id\":" << req_id
                    << ",\"pp_tok\":" << prompt.size() << ",\"pp_ms\":" << pp_ms
                    << ",\"tg_tok\":" << gen_count << ",\"tg_ms\":" << tg_ms
                    << ",\"dspark_acc\":" << acc << ",\"dspark_tok_per_rd\":" << tpr << "}";
                emit_line(oss.str());
                continue;
            }
            emit_line("{\"ok\":false,\"error\":\"unknown cmd\"}");
        } catch (const std::exception& e) {
            emit_line(std::string("{\"ok\":false,\"error\":\"") + json_esc(e.what()) + "\"}");
        }
    }
    return 0;
}
