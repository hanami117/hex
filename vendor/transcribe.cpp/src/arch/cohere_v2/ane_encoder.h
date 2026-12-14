// arch/cohere_v2/ane_encoder.h - Core ML Apple Neural Engine (ANE) Conformer
// encoder for Cohere Transcribe 2 on Apple Silicon.
//
// Builds a CoreML8 MIL mlprogram directly from the loaded ggml weights (zero
// external dependencies), compiles & caches the .mlmodelc, and runs up to
// 4 in-flight Conformer chunks on MLComputeUnitsCPUAndNeuralEngine in parallel
// with the Metal GPU encoder.

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace transcribe::cohere_v2 {

struct HParams;
struct Weights;

class AneEncoder {
public:
    // 30 s file pieces need at most 376 encoder frames including mel
    // padding. Keep the wider shape for 35 s long-form windows.
    static constexpr int kFileT = 384;
    static constexpr int kMaxT  = 448;

    ~AneEncoder();

    // Builds/loads the cached CoreML ANE Conformer encoder from the loaded
    // model weights. Returns nullptr if unsupported or if compilation fails.
    static std::unique_ptr<AneEncoder> create(const HParams & hp, const Weights & w, int frames);

    // Waits only for the Core ML load, which owns no ggml weights.
    bool wait_for_load(int milliseconds) const;
    bool loaded() const;

    // Runs N pre-encoded chunks ([T_i, enc_d_model] FP16 row-major) through
    // the 24-layer Conformer + final_norm + enc_dec_proj on ANE (pipelined
    // depth 4), writing [Tv_i, dec_d_model] FP16 row-major outputs into dst[i].
    bool encode_batch(const std::vector<const uint16_t *> & inputs_f16,
                      const std::vector<int> &              T_encs,
                      const std::vector<int> &              T_valids,
                      const std::vector<uint16_t *> &       outputs_f16) const;

    // Streaming async batch API: submit each chunk to ANE the instant its
    // pre-encode finishes, overlapping pre-encode + ANE + Metal GPU!
    struct StreamState;
    struct StreamDeleter { void operator()(StreamState * p) const; };
    using StreamHandle = std::unique_ptr<StreamState, StreamDeleter>;
    StreamHandle begin_stream() const;
    bool submit_chunk(StreamState & st, int chunk_id, const uint16_t * in_f16, int T_enc, int T_valid, uint16_t * out_f16) const;
    // Flushes any buffered partial batch (< batch_k) into ANE immediately.
    bool flush_stream(StreamState & st) const;
    // Non-blocking poll: moves any newly completed chunk_ids into `out_ids`.
    void poll_ready(StreamState & st, std::vector<int> & out_ids) const;
    bool finish_stream(StreamState & st) const;

    // Optional diagnostic: prints Apple MLComputePlan ANE/GPU/CPU op counts.
    void log_compute_plan() const;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
    AneEncoder();
};

}  // namespace transcribe::cohere_v2
