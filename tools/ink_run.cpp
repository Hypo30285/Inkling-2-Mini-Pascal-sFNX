// ink_run.cpp — Standalone CLI runner, parity dumper, route profiler, and benchmark harness
// for sfnx-inkling2-pascal (Pure Pascal sm_61).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "dspark.hpp"
#include "engine.hpp"
#include "model.hpp"

namespace {

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

void usage() {
    std::fprintf(stderr,
        "Usage: ink_run --model <path.gguf> [options]\n"
        "  --dspark <path.gguf>       Attach DSpark speculative drafter\n"
        "  --tokens <id,id,...>       Input token IDs (default: 1,2,3,4)\n"
        "  --gen <N>                  Generate N tokens (default: 64)\n"
        "  --max-ctx <N>              Context length (default: 32768)\n"
        "  --kv8                      Enable INT8 per-head KV cache\n"
        "  --p2p <auto|bar1|host>     Ring transport mode (default: auto)\n"
        "  --ring-f32                 Use exact FP32 AllReduce wire\n"
        "  --no-graphs                Disable CUDA Graph capture\n"
        "  --phase-trace              Print per-phase GPU timings\n"
        "  --dspark-block <2..8>      DSpark block size (default: 8)\n"
        "  --p-min <F>                DSpark per-step min probability early-stop (default: 0=off)\n"
        "  --p-cum <F>                DSpark cumulative probability early-stop (default: 0=off)\n"
        "  --min-drafts <N>           DSpark min drafts before early-stop (default: 2)\n"
        "  --dspark-w1-vram <auto|0|1> DSpark markov_w1 VRAM mode (default: auto)\n"
        "  --no-dspark-graphs         Disable DSpark CUDA Graph capture\n"
        "  --fasthead <K>             DSpark clustered FASTHEAD top-K clusters (default: 0=off)\n"
        "  --no-vhead-6p2             Disable lossless 6+2 LM head (use Q8S fallback)\n"
        "  --expert-ram-gib <F>       Force ExpertCache host RAM offload (GiB)\n"
        "  --gpu-reserve <MiB>        VRAM headroom reserve per GPU (default: 1024)\n"
        "  --loop-passes <1..6>       Override runtime looped-core passes (default: GGUF count=3)\n"
        "  --route-out <file.bin>     Save [24][128] uint32 expert route counts\n"
        "  --dump-logits <file.bin>   Dump final-row F32 logits [200058] after prompt\n"
        "  --dump-tokens <file.txt>   Dump generated token IDs (CSV) for parity check\n"
        "  --bench-pp <N>             Benchmark synthetic N-token prefill + --gen decode\n"
        "  --runs <R>                 Repeat benchmark R times and report median\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, dspark_path, route_out, dump_logits, dump_tokens, route_in;
    std::vector<int> tokens = {100, 200, 300, 400};
    int n_gen = 64, bench_pp = 0, runs = 1, dspark_block = 8;
    ink::ModelOpts mopts;
    ink::EngineOpts eopts;
    ink::DSparkOpts dsopts = ink::dspark_opts_from_env();

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--model") model_path = need();
        else if (a == "--dspark") dspark_path = need();
        else if (a == "--tokens") tokens = parse_csv_ints(need());
        else if (a == "--gen") n_gen = std::stoi(need());
        else if (a == "--max-ctx") eopts.max_ctx = std::stoi(need());
        else if (a == "--kv8") eopts.kv8 = true;
        else if (a == "--p2p") mopts.p2p_mode = need();
        else if (a == "--ring-f32") eopts.ring_f32 = true;
        else if (a == "--no-graphs") eopts.cuda_graphs = false;
        else if (a == "--phase-trace") eopts.phase_trace = true;
        else if (a == "--dspark-block") dspark_block = std::stoi(need());
        else if (a == "--p-min") dsopts.stop.p_min = std::stof(need());
        else if (a == "--p-cum") dsopts.stop.p_cum_min = std::stof(need());
        else if (a == "--min-drafts") dsopts.stop.min_drafts = std::max(0, std::stoi(need()));
        else if (a == "--dspark-w1-vram") dsopts.w1_vram_mode = ink::parse_w1_vram_mode(need());
        else if (a == "--no-dspark-graphs") dsopts.cuda_graphs = false;
        else if (a == "--fasthead") dsopts.fasthead_k = std::max(0, std::stoi(need()));
        else if (a == "--no-vhead-6p2") mopts.vhead_6p2 = 0;
        else if (a == "--expert-ram-gib") mopts.expert_ram_gib = std::stod(need());
        else if (a == "--gpu-reserve") mopts.gpu_reserve_mib = std::stoi(need());
        else if (a == "--loop-passes") mopts.loop_passes_override = std::stoi(need());
        else if (a == "--route-in") route_in = need();
        else if (a == "--route-out") { route_out = need(); eopts.route_count = true; }
        else if (a == "--dump-logits") dump_logits = need();
        else if (a == "--dump-tokens") dump_tokens = need();
        else if (a == "--bench-pp") bench_pp = std::stoi(need());
        else if (a == "--runs") runs = std::max(1, std::stoi(need()));
        else if (a == "--devs") mopts.devs = parse_csv_ints(need());
        else { std::fprintf(stderr, "unknown option: %s\n", a.c_str()); usage(); return 2; }
    }
    if (model_path.empty()) { usage(); return 2; }
    mopts.route_profile_path = route_in;

    try {
        const auto t_ld0 = std::chrono::steady_clock::now();
        dsopts.gpu_reserve_mib = mopts.gpu_reserve_mib;
        dsopts.gpu1_reserve_mib = mopts.gpu1_reserve_mib;
        if (dsopts.fasthead_k > 0) mopts.vhead_clusters = true;
        ink::InklingModel model(model_path, mopts);
        ink::InklingEngine engine(model, eopts);
        std::unique_ptr<ink::DSpark> ds;
        if (!dspark_path.empty()) {
            ds = std::make_unique<ink::DSpark>(model, dspark_path, dsopts);
            engine.dspark_attach(*ds);
        }
        if (eopts.cuda_graphs) engine.warm_graphs();
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ld0).count();
        const auto used = engine.used_vram_mib();
        const auto freem = engine.free_vram_mib();
        std::fprintf(stderr, "ink_run: loaded in %.2f s | NCARD=%d | VRAM used:", load_s, ink::NCARD);
        for (size_t i = 0; i < used.size(); ++i) std::fprintf(stderr, " %ld/%ld MiB", used[i], used[i] + freem[i]);
        std::fprintf(stderr, "\n");

        if (bench_pp > 0) {
            tokens.clear();
            tokens.reserve((size_t) bench_pp);
            for (int i = 0; i < bench_pp; ++i) tokens.push_back(100 + (i * 37) % 50000);
        }

        std::vector<double> pp_tps_runs, tg_tps_runs, acc_runs;
        std::vector<int> final_gen;

        for (int r = 0; r < runs; ++r) {
            engine.reset();
            const auto t_pp0 = std::chrono::steady_clock::now();
            if (tokens.size() > 1) {
                std::vector<int> pre(tokens.begin(), tokens.end() - 1);
                engine.prefill(pre);
            }
            const int p_last = engine.pos();
            auto g0 = engine.verify({tokens.back()});
            if (r == 0 && !dump_logits.empty()) {
                const auto logits = engine.last_logits(1);
                std::ofstream lf(dump_logits, std::ios::binary);
                lf.write(reinterpret_cast<const char*>(logits.data()),
                         (std::streamsize) (logits.size() * sizeof(float)));
            }
            engine.commit(1);
            if (ds) engine.dspark_inject(1, p_last);
            const auto t_pp1 = std::chrono::steady_clock::now();
            const double pp_s = std::chrono::duration<double>(t_pp1 - t_pp0).count();
            const double pp_tps = (double) tokens.size() / std::max(1e-9, pp_s);

            std::vector<int> gen;
            gen.reserve((size_t) n_gen);
            int cur_tok = g0[0];
            gen.push_back(cur_tok);

            long long prop = 0, acc = 0, rounds = 0, sum_T = 0;
            double sum_ds_ms = 0.0, sum_ver_ms = 0.0;
            const auto t_tg0 = std::chrono::steady_clock::now();
            while ((int) gen.size() < n_gen) {
                if (!ds) {
                    auto nxt = engine.window({cur_tok});
                    cur_tok = nxt[0];
                    gen.push_back(cur_tok);
                } else {
                    ++rounds;
                    const int p0 = engine.pos();
                    std::vector<int> drafts;
                    engine.dspark_draft(p0, cur_tok, dspark_block, drafts);
                    sum_ds_ms += engine.last_dspark_ms;
                    std::vector<int> win;
                    win.push_back(cur_tok);
                    for (int d : drafts) win.push_back(d);
                    sum_T += (long long) win.size();
                    prop += (long long) drafts.size();
                    auto greedy = engine.verify(win);
                    sum_ver_ms += engine.last_window_ms;
                    int n_acc = 0;
                    int bonus = -1;
                    for (size_t i = 0; i < drafts.size(); ++i) {
                        if (greedy[i] == drafts[i]) {
                            ++n_acc; ++acc;
                            cur_tok = drafts[i];
                            gen.push_back(cur_tok);
                            if ((int) gen.size() >= n_gen) break;
                        } else {
                            bonus = greedy[i];
                            break;
                        }
                    }
                    if (bonus < 0 && (int) gen.size() < n_gen) bonus = greedy[drafts.size()];
                    const int keep = n_acc + 1;
                    engine.commit(keep);
                    engine.dspark_inject(keep, p0);
                    if (bonus >= 0 && (int) gen.size() < n_gen) {
                        cur_tok = bonus;
                        gen.push_back(cur_tok);
                    }
                }
            }
            const double tg_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_tg0).count();
            const double tg_tps = (double) (gen.size() - 1) / std::max(1e-9, tg_s);
            const double acc_rate = prop > 0 ? (double) acc / (double) prop : 0.0;
            pp_tps_runs.push_back(pp_tps);
            tg_tps_runs.push_back(tg_tps);
            acc_runs.push_back(acc_rate);
            final_gen = gen;
            if (rounds > 0) {
                std::printf("run %d/%d: pp=%zu tok (%.2f tok/s) | tg=%zu tok (%.2f tok/s) | dspark_acc=%.2f%% (rounds=%lld, avg_T=%.2f, ds=%.1fms/rd, ver=%.1fms/rd)\n",
                            r + 1, runs, tokens.size(), pp_tps, gen.size(), tg_tps, acc_rate * 100.0, rounds,
                            (double) sum_T / (double) rounds,
                            sum_ds_ms / (double) rounds, sum_ver_ms / (double) rounds);
            } else {
                std::printf("run %d/%d: pp=%zu tok (%.2f tok/s) | tg=%zu tok (%.2f tok/s) | dspark_acc=0.00%% (rounds=0)\n",
                            r + 1, runs, tokens.size(), pp_tps, gen.size(), tg_tps);
            }
        }

        std::sort(pp_tps_runs.begin(), pp_tps_runs.end());
        std::sort(tg_tps_runs.begin(), tg_tps_runs.end());
        std::sort(acc_runs.begin(), acc_runs.end());
        std::printf("MEDIAN (%d runs): pp=%.2f tok/s | tg=%.2f tok/s | dspark_acc=%.2f%%\n",
                    runs, pp_tps_runs[runs / 2], tg_tps_runs[runs / 2], acc_runs[runs / 2] * 100.0);

        if (!dump_tokens.empty()) {
            std::ofstream tf(dump_tokens);
            for (size_t i = 0; i < final_gen.size(); ++i) tf << (i ? "," : "") << final_gen[i];
            tf << "\n";
        }
        if (!route_out.empty()) {
            const auto rc = engine.route_counts();
            std::ofstream rf(route_out, std::ios::binary);
            rf.write(reinterpret_cast<const char*>(rc.data()),
                     (std::streamsize) (rc.size() * sizeof(uint32_t)));
        }
        if (eopts.phase_trace) {
            const auto& ps = engine.phase_stats();
            std::printf("PHASE TRACE (%d steps): attn_res=%.2fms loop_ctrl=%.2fms attn_proj=%.2fms conv=%.2fms "
                        "attn=%.2fms router=%.2fms moe_gu=%.2fms moe_dn=%.2fms ring=%.2fms lm_head=%.2fms\n",
                        ps.steps, ps.attn_res_ms, ps.loop_ctrl_ms, ps.attn_proj_ms, ps.short_conv_ms,
                        ps.attn_core_ms, ps.moe_route_ms, ps.moe_gu_ms, ps.moe_dn_ms, ps.ring_sync_ms, ps.lm_head_ms);
        }
        if (engine.dspark_trace_enabled() && engine.dspark_trace().rounds > 0) {
            const auto& dt = engine.dspark_trace();
            std::printf("DSPARK TRACE (%d rounds, %d markov_steps): body=%.2fms (%.2fms/rd) "
                        "markov=%.2fms (%.2fms/rd, %.2fms/step)\n",
                        dt.rounds, dt.markov_steps,
                        dt.body_ms, dt.body_ms / (double) dt.rounds,
                        dt.markov_ms, dt.markov_ms / (double) dt.rounds,
                        dt.markov_steps > 0 ? (dt.markov_ms / (double) dt.markov_steps) : 0.0);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ink_run error: %s\n", e.what());
        return 1;
    }
    return 0;
}
