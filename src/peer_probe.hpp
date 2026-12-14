// peer_probe.hpp — Live verification of BAR1 P2P or Pinned-Host UVA ring buffers on Pascal sm_61.
#pragma once

#include <string>
#include <vector>

#include "peer_ring.cuh"

namespace ink {

struct PeerProbeResult {
    bool ok = false;
    double median_us = 0.0;
    double gbps = 0.0;
    std::string detail;
};

// Probes directed volatile 64-bit stores across actual early-allocated ring buffers.
// Never hangs (hard 1.0 s timeout per hop); verifies both BAR1 P2P and Pinned-Host UVA transports.
PeerProbeResult probe_ring_buffers(const std::vector<int>& devs,
                                   const std::vector<RingBuf>& rings,
                                   RingTransport transport);

}  // namespace ink
