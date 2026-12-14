// gguf.hpp — Pure-Pascal Inkling-2 GGUF v3 mmap reader (POSIX + Win32 via platform.hpp).
// Strictly validates Pascal-clean tensor types (F32, Q8_0, Q6_K, Q4_K, Q4_0, Q4_1).
#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "platform.hpp"

namespace ink {

enum GgmlType : uint32_t {
    T_F32  = 0,
    T_F16  = 1,
    T_Q4_0 = 2,
    T_Q4_1 = 3,
    T_Q5_0 = 6,
    T_Q5_1 = 7,
    T_Q8_0 = 8,
    T_Q8_1 = 9,
    T_Q2_K = 10,
    T_Q3_K = 11,
    T_Q4_K = 12,
    T_Q5_K = 13,
    T_Q6_K = 14,
    T_Q8_K = 15,
    T_BF16 = 30,
};

struct TypeInfo {
    int block;
    int bytes;
    const char* name;
};

TypeInfo type_info(uint32_t t);
bool is_pascal_clean_type(uint32_t t);

struct Tensor {
    std::string name;
    uint32_t type = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    int n_dims = 0;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    int shard = -1;
    uint64_t offset = 0;

    size_t row_bytes() const;
    int64_t nrows() const { return ne[1] * ne[2] * ne[3]; }
};

class Gguf {
public:
    explicit Gguf(const std::string& first_shard);
    ~Gguf() = default;
    Gguf(const Gguf&) = delete;
    Gguf& operator=(const Gguf&) = delete;

    const Tensor& t(const std::string& name) const;
    const Tensor* find(const std::string& name) const;

    bool has(const std::string& key) const;
    bool has_key(const std::string& key) const { return keys_.count(key) != 0; }
    int64_t i(const std::string& key) const;
    double f(const std::string& key) const;
    const std::string& s(const std::string& key) const;
    double num(const std::string& key) const { return ints_.count(key) ? (double) i(key) : f(key); }
    std::vector<int64_t> ia(const std::string& key) const;
    std::vector<bool> ba(const std::string& key) const;
    const std::vector<std::string>& sa(const std::string& key) const;
    const std::vector<std::string>& tokens() const { return sa("tokenizer.ggml.tokens"); }

    const std::map<std::string, Tensor>& tensors() const { return tensors_; }
    int shards() const { return (int) maps_.size(); }
    const std::string& shard_path(int idx) const { return maps_[(size_t) idx].path; }

private:
    std::vector<MappedFile> maps_;
    std::map<std::string, Tensor> tensors_;
    std::map<std::string, int64_t> ints_;
    std::map<std::string, double> floats_;
    std::map<std::string, std::string> strs_;
    std::map<std::string, std::vector<int64_t>> int_arrays_;
    std::map<std::string, std::vector<bool>> bool_arrays_;
    std::map<std::string, std::vector<std::string>> str_arrays_;
    std::set<std::string> keys_;

    void load_shard(const std::string& path, bool read_meta);
};

}  // namespace ink
