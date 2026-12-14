// arch/cohere_v2/metal_engine.h - Dedicated fused Metal inference engine for
// Cohere Transcribe 2 on Apple Silicon.
//
// Reads ggml's mmap'd Metal weight buffers zero-copy, runs the entire 24-layer
// Conformer encoder + Cross-KV in one command buffer using 8x8-blocked
// simdgroup MMA + fused Conformer kernels, and runs the 4-layer GQA decoder
// with batched speculative prefix verification + GPU-autonomous multi-step
// command buffers (zero CPU sync between tokens).

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

struct ggml_backend;
typedef struct ggml_backend * ggml_backend_t;

namespace transcribe::cohere_v2 {

struct HParams;
struct Weights;

struct MetalPieceInput {
    const float * mel_data = nullptr;
    int           T_mel    = 0;
    int           L_valid  = 0;
};

using MetalMelProvider = std::function<bool(int idx, std::vector<float> & mel_out, int & T_mel_out)>;

struct MetalRunResult {
    std::vector<int32_t> generated;
    bool                 eos       = false;
    bool                 truncated = false;
    bool                 aborted   = false;
    int64_t              enc_us    = 0;
    int64_t              dec_us    = 0;
    std::vector<float>   lang_scores;
};

class MetalEngine {
public:
    ~MetalEngine();

    // Returns nullptr if Metal fast path does not support this model/weights.
    static std::unique_ptr<MetalEngine> create(ggml_backend_t backend, const HParams & hp, const Weights & w);

    // Runs encoder + cross-KV + decoder (with optional speculative prefix draft
    // tokens and optional language-slot logit extraction).
    // Returns false if a runtime fallback to ggml is needed.
    bool run(const float *                 mel_data,
             int                           n_mels,
             int                           T_mel,
             int                           L_valid,
             const std::vector<int32_t> &  prompt,
             int                           cap,
             bool                          want_lang_scores,
             bool                          probe_only,
             const std::vector<int32_t> *  draft_tokens,
             const std::function<bool()> & poll_abort,
             MetalRunResult &              out);

    // Encodes up to 32 pieces (pipelined GPU encode + overlapped CPU mel) and
    // decodes all of them simultaneously on GPU (reading decoder weights once
    // per step across all pieces -> ~12x faster long-form decoding with
    // bit-identical greedy tokens).
    bool run_batch_pieces(const std::vector<MetalPieceInput> & pieces,
                          int                                  n_mels,
                          const std::vector<int32_t> &         prompt,
                          int                                  cap,
                          const MetalMelProvider &             mel_provider,
                          const std::function<bool()> &        poll_abort,
                          std::vector<MetalRunResult> &        outs);

    // Atomically runs encoder + probe prefill, invokes pick_prompt(lang_scores)
    // to obtain the chosen prompt under the engine lock, and decodes using the
    // cached cross-KV (prevents cross-session races on shared cross-KV buffers).
    bool run_with_lang_picker(const float *                                              mel_data,
                              int                                                        n_mels,
                              int                                                        T_mel,
                              int                                                        L_valid,
                              const std::vector<int32_t> &                               probe_prompt,
                              int                                                        cap,
                              const std::vector<int32_t> *                               draft_tokens,
                              const std::function<std::vector<int32_t>(const std::vector<float> &)> & pick_prompt,
                              const std::function<bool()> &                              poll_abort,
                              MetalRunResult &                                           out);

    // Re-runs ONLY the decoder (reusing the cached cross-KV from a language
    // probe on the same audio piece).
    bool decode_cached(const std::vector<int32_t> &  prompt,
                       int                           cap,
                       bool                          want_lang_scores,
                       const std::vector<int32_t> *  draft_tokens,
                       const std::function<bool()> & poll_abort,
                       MetalRunResult &              out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    MetalEngine();
};

}  // namespace transcribe::cohere_v2
