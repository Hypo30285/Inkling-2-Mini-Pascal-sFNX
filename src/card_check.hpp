// card_check.hpp — Pascal GP104 / GP102 (sm_61) device validation & driver guidance.
// Accepts all Pascal sm_61 dies (GTX 1070, Quadro P4000, GTX 1080, Quadro P5000,
// GTX 1080 Ti, Titan Xp, Quadro P6000, Tesla P40 — SM counts 14..30).
// Does NOT abort on 256 MiB BAR1; relies on early <4 MiB ring allocation + live probe_peer_stores().
#pragma once

#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace ink {

inline bool is_geforce_pascal_name(const std::string& name) {
    return name.find("GeForce") != std::string::npos ||
           name.find("GTX") != std::string::npos ||
           name.find("TITAN") != std::string::npos ||
           name.find("Titan") != std::string::npos;
}

inline bool is_quadro_or_tesla_name(const std::string& name) {
    return name.find("Quadro") != std::string::npos ||
           name.find("Tesla") != std::string::npos;
}

inline void require_pascal_sm61(int dev, const std::string& name, int major, int minor, int sm_count) {
    const int cc = major * 10 + minor;
    if (cc != 61) {
        throw std::runtime_error(
            "card " + std::to_string(dev) + " (" + name + ") is compute capability " +
            std::to_string(major) + "." + std::to_string(minor) +
            "; sfnx-inkling2-pascal is strictly pure Pascal sm_61 (GP104/GP102: GTX 1070, P4000, "
            "GTX 1080, P5000, GTX 1080 Ti, Titan Xp, P6000, P40).");
    }
    if (sm_count < 1) {
        throw std::runtime_error("card " + std::to_string(dev) + " (" + name + "): invalid SM count");
    }
}

inline std::string pascal_driver_hint(bool multi_gpu, const std::string& card_name) {
    std::ostringstream oss;
    oss << "Pascal Driver Requirement: Current NVIDIA drivers (590+/R595+) DO NOT support Pascal (sm_61). ";
    if (multi_gpu && is_geforce_pascal_name(card_name)) {
        oss << "Multi-GPU GeForce GTX/Titan cards (" << card_name
            << ") MUST use nvdriver (https://github.com/nvdriver/nvdriver on Linux, or "
               "https://github.com/nvdriver/nvdriver-windows on Windows) to enable direct BAR1 P2P. "
               "Factory NVIDIA 580 LTS drivers only support multi-GPU BAR1 P2P on Quadro/Tesla cards.";
    } else {
        oss << "Use nvdriver (https://github.com/nvdriver/nvdriver) for multi-GPU GTX/Titan or Quadro, "
               "or Factory NVIDIA 580 LTS drivers with Quadro/Tesla cards (CUDA 12.8/12.9, < 13.0).";
    }
    return oss.str();
}

// Best-effort Linux driver check (reports nvdriver vs NVIDIA 580 vs unsupported 590+).
inline std::string detect_linux_driver_summary() {
#ifdef _WIN32
    return "windows-cuda";
#else
    std::ifstream f("/proc/driver/nvidia/version");
    if (!f) {
        std::ifstream mod("/proc/modules");
        std::string line;
        while (std::getline(mod, line)) {
            if (line.rfind("nvidia_rs ", 0) == 0) return "nvdriver (nvidia_rs.ko)";
        }
        return "unknown";
    }
    std::string line;
    std::getline(f, line);
    if (line.find("nvdriver") != std::string::npos || line.find("nvidia_rs") != std::string::npos) {
        return "nvdriver (" + line + ")";
    }
    return line;
#endif
}

}  // namespace ink
