// gguf.cpp — Pure-Pascal Inkling-2 GGUF v3 mmap reader implementation.
#include "gguf.hpp"

#include <algorithm>
#include <cstring>
#include <regex>
#include <stdexcept>

namespace ink {

TypeInfo type_info(uint32_t t) {
    switch (t) {
        case T_F32:  return {1,   4,   "F32"};
        case T_F16:  return {1,   2,   "F16"};
        case T_Q4_0: return {32,  18,  "Q4_0"};
        case T_Q4_1: return {32,  20,  "Q4_1"};
        case T_Q5_0: return {32,  22,  "Q5_0"};
        case T_Q5_1: return {32,  24,  "Q5_1"};
        case T_Q8_0: return {32,  34,  "Q8_0"};
        case T_Q8_1: return {32,  36,  "Q8_1"};
        case T_Q2_K: return {256, 84,  "Q2_K"};
        case T_Q3_K: return {256, 110, "Q3_K"};
        case T_Q4_K: return {256, 144, "Q4_K"};
        case T_Q5_K: return {256, 176, "Q5_K"};
        case T_Q6_K: return {256, 210, "Q6_K"};
        case T_Q8_K: return {256, 292, "Q8_K"};
        case T_BF16: return {1,   2,   "BF16"};
    }
    throw std::runtime_error("gguf: unknown ggml type " + std::to_string(t));
}

bool is_pascal_clean_type(uint32_t t) {
    return t == T_F32 || t == T_Q8_0 || t == T_Q6_K || t == T_Q4_K || t == T_Q4_0 || t == T_Q4_1;
}

size_t Tensor::row_bytes() const {
    const TypeInfo ti = type_info(type);
    if (ne[0] % ti.block != 0)
        throw std::runtime_error("gguf: tensor '" + name + "' ne[0]=" + std::to_string(ne[0]) +
                                 " not divisible by block " + std::to_string(ti.block));
    return (size_t) (ne[0] / ti.block) * (size_t) ti.bytes;
}

namespace {

struct Cur {
    const uint8_t* p;
    const uint8_t* end;
    template <typename T>
    T get() {
        if (p + sizeof(T) > end) throw std::runtime_error("gguf: truncated file");
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (p + n > end) throw std::runtime_error("gguf: truncated string");
        std::string s(reinterpret_cast<const char*>(p), (size_t) n);
        p += n;
        return s;
    }
};

void skip_val(Cur& c, uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: c.get<uint8_t>(); return;
        case 2: case 3: c.get<uint16_t>(); return;
        case 4: case 5: case 6: c.get<uint32_t>(); return;
        case 10: case 11: case 12: c.get<uint64_t>(); return;
        case 8: (void) c.str(); return;
        case 9: {
            const uint32_t et = c.get<uint32_t>();
            const uint64_t ln = c.get<uint64_t>();
            for (uint64_t i = 0; i < ln; ++i) skip_val(c, et);
            return;
        }
    }
    throw std::runtime_error("gguf: unsupported kv value type " + std::to_string(vt));
}

int64_t read_int(Cur& c, uint32_t vt) {
    switch (vt) {
        case 0: return (int64_t) c.get<uint8_t>();
        case 1: return (int64_t) c.get<int8_t>();
        case 2: return (int64_t) c.get<uint16_t>();
        case 3: return (int64_t) c.get<int16_t>();
        case 4: return (int64_t) c.get<uint32_t>();
        case 5: return (int64_t) c.get<int32_t>();
        case 7: return (int64_t) c.get<uint8_t>();
        case 10: return (int64_t) c.get<uint64_t>();
        case 11: return c.get<int64_t>();
    }
    throw std::runtime_error("gguf: non-integer kv type " + std::to_string(vt));
}

}  // namespace

Gguf::Gguf(const std::string& first_shard) {
    // Support both single-file GGUFs and multi-shard "-00001-of-0000N.gguf" sets
    std::smatch m;
    const std::regex re("^(.*)-([0-9]{5})-of-([0-9]{5})\\.gguf$");
    if (std::regex_match(first_shard, m, re)) {
        const std::string prefix = m[1].str();
        const int total = std::stoi(m[3].str());
        for (int idx = 1; idx <= total; ++idx) {
            char buf[32];
            std::snprintf(buf, sizeof buf, "-%05d-of-%05d.gguf", idx, total);
            load_shard(prefix + buf, idx == 1);
        }
    } else {
        load_shard(first_shard, true);
    }
}

void Gguf::load_shard(const std::string& path, bool read_meta) {
    MappedFile mf;
    mf.open_ro(path);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(mf.base);
    Cur c{base, base + mf.size};

    if (mf.size < 24 || std::memcmp(base, "GGUF", 4) != 0)
        throw std::runtime_error("gguf: '" + path + "' is not a valid GGUF file");
    c.p += 4;
    const uint32_t ver = c.get<uint32_t>();
    if (ver < 2 || ver > 3)
        throw std::runtime_error("gguf: unsupported version " + std::to_string(ver));
    const uint64_t n_tensors = c.get<uint64_t>();
    const uint64_t n_kv = c.get<uint64_t>();

    uint64_t alignment = 32;
    for (uint64_t k = 0; k < n_kv; ++k) {
        const std::string key = c.str();
        const uint32_t vt = c.get<uint32_t>();
        if (!read_meta) {
            if (key == "general.alignment") alignment = (uint64_t) read_int(c, vt);
            else skip_val(c, vt);
            continue;
        }
        keys_.insert(key);
        if (vt == 0 || vt == 1 || vt == 2 || vt == 3 || vt == 4 || vt == 5 || vt == 7 || vt == 10 || vt == 11) {
            const int64_t v = read_int(c, vt);
            ints_[key] = v;
            if (key == "general.alignment" && v > 0) alignment = (uint64_t) v;
        } else if (vt == 6) {
            floats_[key] = (double) c.get<float>();
        } else if (vt == 12) {
            floats_[key] = c.get<double>();
        } else if (vt == 8) {
            strs_[key] = c.str();
        } else if (vt == 9) {
            const uint32_t et = c.get<uint32_t>();
            const uint64_t ln = c.get<uint64_t>();
            if (et == 7) {
                std::vector<bool> arr;
                arr.reserve((size_t) ln);
                for (uint64_t i = 0; i < ln; ++i) arr.push_back(c.get<uint8_t>() != 0);
                bool_arrays_[key] = std::move(arr);
            } else if (et == 0 || et == 1 || et == 2 || et == 3 || et == 4 || et == 5 || et == 10 || et == 11) {
                std::vector<int64_t> arr;
                arr.reserve((size_t) ln);
                for (uint64_t i = 0; i < ln; ++i) arr.push_back(read_int(c, et));
                int_arrays_[key] = std::move(arr);
            } else if (et == 8 && (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges")) {
                std::vector<std::string> arr;
                arr.reserve((size_t) ln);
                for (uint64_t i = 0; i < ln; ++i) arr.push_back(c.str());
                str_arrays_[key] = std::move(arr);
            } else {
                for (uint64_t i = 0; i < ln; ++i) skip_val(c, et);
            }
        } else {
            skip_val(c, vt);
        }
    }

    const int shard_idx = (int) maps_.size();
    std::vector<Tensor> shard_tensors;
    shard_tensors.reserve((size_t) n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        Tensor t;
        t.name = c.str();
        t.n_dims = (int) c.get<uint32_t>();
        if (t.n_dims < 1 || t.n_dims > 4)
            throw std::runtime_error("gguf: invalid n_dims on '" + t.name + "'");
        for (int d = 0; d < t.n_dims; ++d) t.ne[d] = (int64_t) c.get<uint64_t>();
        t.type = c.get<uint32_t>();
        t.offset = c.get<uint64_t>();
        t.shard = shard_idx;
        if (!is_pascal_clean_type(t.type)) {
            const TypeInfo ti = type_info(t.type);
            throw std::runtime_error(
                "gguf: tensor '" + t.name + "' uses unsupported/banned type " + ti.name +
                " for pure Pascal sm_61 (allowed: F32, Q8_0, Q6_K, Q4_K, Q4_0, Q4_1). "
                "Re-quantize with tools/quantize_pascal.sh.");
        }
        t.nbytes = t.row_bytes() * (size_t) t.nrows();
        shard_tensors.push_back(std::move(t));
    }

    const size_t hdr_bytes = (size_t) (c.p - base);
    const size_t data_off = (hdr_bytes + (size_t) alignment - 1) & ~((size_t) alignment - 1);
    for (auto& t : shard_tensors) {
        const size_t off = data_off + (size_t) t.offset;
        if (off + t.nbytes > mf.size)
            throw std::runtime_error("gguf: tensor '" + t.name + "' extends past EOF");
        t.data = base + off;
        tensors_[t.name] = t;
    }
    maps_.push_back(std::move(mf));
}

const Tensor& Gguf::t(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("gguf: missing tensor '" + name + "'");
    return it->second;
}

const Tensor* Gguf::find(const std::string& name) const {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

bool Gguf::has(const std::string& key) const {
    return ints_.count(key) || floats_.count(key) || strs_.count(key) ||
           int_arrays_.count(key) || bool_arrays_.count(key) || str_arrays_.count(key);
}

int64_t Gguf::i(const std::string& key) const {
    const auto it = ints_.find(key);
    if (it == ints_.end()) throw std::runtime_error("gguf: missing int key '" + key + "'");
    return it->second;
}

double Gguf::f(const std::string& key) const {
    const auto it = floats_.find(key);
    if (it == floats_.end()) throw std::runtime_error("gguf: missing float key '" + key + "'");
    return it->second;
}

const std::string& Gguf::s(const std::string& key) const {
    const auto it = strs_.find(key);
    if (it == strs_.end()) throw std::runtime_error("gguf: missing string key '" + key + "'");
    return it->second;
}

std::vector<int64_t> Gguf::ia(const std::string& key) const {
    const auto it = int_arrays_.find(key);
    if (it == int_arrays_.end()) throw std::runtime_error("gguf: missing int array key '" + key + "'");
    return it->second;
}

std::vector<bool> Gguf::ba(const std::string& key) const {
    const auto it = bool_arrays_.find(key);
    if (it == bool_arrays_.end()) throw std::runtime_error("gguf: missing bool array key '" + key + "'");
    return it->second;
}

const std::vector<std::string>& Gguf::sa(const std::string& key) const {
    const auto it = str_arrays_.find(key);
    if (it == str_arrays_.end()) throw std::runtime_error("gguf: missing string array key '" + key + "'");
    return it->second;
}

}  // namespace ink
