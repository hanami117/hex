/*
 * include/transcribe/parakeet.h - Parakeet-family public extension surface.
 *
 * Includes transcribe.h; safe to include in C or C++ TUs. Holds the
 * streaming extension structs (cache-aware and chunked-attention
 * variants) and their kind constants and init functions.
 *
 * Acceptance is per-loaded-model-variant: nemotron-speech-streaming-en-0.6b
 * (cache-aware) accepts TRANSCRIBE_EXT_KIND_PARAKEET_STREAM and rejects
 * TRANSCRIBE_EXT_KIND_PARAKEET_BUFFERED_STREAM; parakeet-unified-en-0.6b
 * (chunked_limited_with_rc) does the opposite. Probe via
 * transcribe_model_accepts_ext_kind before pointing
 * transcribe_stream_params::family at one of these structs.
 *
 * FourCC kinds are reserved in docs/extension-kinds.md.
 */

#ifndef TRANSCRIBE_PARAKEET_H
#define TRANSCRIBE_PARAKEET_H

#include "transcribe.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 'PKST' little-endian = 0x54534B50 */
#define TRANSCRIBE_EXT_KIND_PARAKEET_STREAM          0x54534B50u
/* 'PKBS' little-endian = 0x53424B50 */
#define TRANSCRIBE_EXT_KIND_PARAKEET_BUFFERED_STREAM 0x53424B50u

/*
 * Cache-aware streaming knob (nemotron-speech-streaming-en-0.6b).
 *
 *   att_context_right
 *
 *     Right-context (lookahead) selector in encoder frames. The cache-
 *     aware streaming variants are trained on a menu of (left, right)
 *     pairs simultaneously - the user picks one at inference time to
 *     trade latency for accuracy. nemotron's published menu is
 *     right ∈ {13, 6, 1, 0}, corresponding to lookahead of
 *     {1040, 480, 80, 0} ms at the 80ms encoder frame rate.
 *
 *     -1 (default): use the model's default setting (first entry of
 *                   att_context_size_choices = max-accuracy /
 *                   max-latency).
 *     < -1:         caller bug; transcribe_stream_begin returns
 *                   TRANSCRIBE_ERR_INVALID_ARG.
 *     >= 0:         select the corresponding (left, att_context_right)
 *                   entry from the model's training menu. 0 is
 *                   legitimate when 0-frame lookahead is in the menu.
 *                   transcribe_stream_begin returns
 *                   TRANSCRIBE_ERR_INVALID_ARG if the requested right
 *                   is not in the menu.
 *
 *     The published menu and the lookahead (in milliseconds) each
 *     entry corresponds to are documented in the model's family doc
 *     (docs/models/nemotron-speech-streaming-en-0.6b.md); -1 selects
 *     the model's default (max-accuracy / max-latency) entry.
 */
struct transcribe_parakeet_stream_ext {
    struct transcribe_ext ext;
    int32_t               att_context_right;
};

/* Fills ext.size/kind and att_context_right = -1 (model default). */
TRANSCRIBE_API void transcribe_parakeet_stream_ext_init(struct transcribe_parakeet_stream_ext * ext);

/*
 * Chunked-attention (buffered) streaming knob (parakeet-unified-en-0.6b,
 * nemotron-labs-unified-asr-0.6b).
 *
 * The unified models are trained with chunked_limited_with_rc
 * attention over a menu of (left, chunk, right) context tuples
 * expressed in 80ms encoder frames. The user picks the active tuple at
 * stream_begin time; the encoder re-runs over each new
 * [left | chunk | right] PCM window. Each field is in MILLISECONDS;
 * the runtime converts to encoder frames at the model's frame rate.
 *
 * Per-field sentinels (each field independently):
 *
 *   -1     "use the model default for this field." Unified-en-0.6b's
 *          best-accuracy default is L=5600 ms / C=1040 ms / R=1040 ms,
 *          which the published WER numbers correspond to.
 *   < -1   caller bug; transcribe_stream_begin returns
 *          TRANSCRIBE_ERR_INVALID_ARG.
 *   0      a legitimate requested value for left and right; the chunk
 *          must be at least one encoder frame.
 *   > 0    must be an exact positive multiple of the encoder frame size
 *          (80 ms for every shipped FastConformer streaming variant).
 *          A value that does not divide the frame returns
 *          TRANSCRIBE_ERR_INVALID_ARG; the runtime never silently floors.
 *
 * Any resolved tuple with left >= 0, chunk >= 1 and right >= 0 frames
 * is accepted (chunk = 0 returns TRANSCRIBE_ERR_INVALID_ARG), up to a
 * window cap: every chunk re-encodes the whole left + chunk + right
 * window with full attention, so a window longer than 120 s of audio
 * (the offline full-attention limit) returns TRANSCRIBE_ERR_INVALID_ARG. The
 * model's training menu
 * (stt.parakeet.encoder.att_chunk_{left,chunk,right}_choices) only
 * supplies the defaults; a tuple outside it runs as requested and is
 * reported with an INFO log line, matching NeMo's buffered loop, which
 * takes any context and whose model cards recommend off-menu rows
 * (e.g. 70/2/5 frames for 0.56 s latency).
 */
struct transcribe_parakeet_buffered_stream_ext {
    struct transcribe_ext ext;
    int32_t               left_ms;
    int32_t               chunk_ms;
    int32_t               right_ms;
};

/* Fills ext.size/kind and left/chunk/right_ms = -1 (model default). */
TRANSCRIBE_API void transcribe_parakeet_buffered_stream_ext_init(struct transcribe_parakeet_buffered_stream_ext * ext);

/* 'PKVB' little-endian = 0x42564B50 */
#define TRANSCRIBE_EXT_KIND_PARAKEET_VOCABULARY 0x42564B50u

/*
 * Vocabulary biasing knobs (run slot; RNN-T and TDT heads). Applies to
 * transcribe_run, transcribe_run_batch, and transcribe_stream_begin, which
 * copies it.
 *
 * Parakeet honors transcribe_run_params::vocabulary (TRANSCRIBE_FEATURE_
 * VOCABULARY). An offline RNN-T run follows its greedy decode and, where
 * the audio could also spell a term, decodes the term alongside it; the
 * term replaces the greedy words when it outscores them with `boost` per
 * piece (0.6 x `boost` when the words do not sound like it). TDT heads and
 * streams rescore after the greedy decode: a word span that sounds like a
 * term is rescored against the term over the same encoder frames, and the
 * term replaces it when its alignment log-probability plus `boost` for
 * each of its pieces is at least the span's. Without this extension the
 * family default boost applies.
 *
 * An exact sounds_like spelling is a declared mishearing, so it needs no
 * acoustic comparison. A word span that exactly matches one of a term's
 * sounds_like spellings is replaced by that term without scoring, after
 * the RNN-T tree decode and alongside TDT/stream rescoring. This also
 * applies when the term's own spelling scores too poorly for the acoustic
 * paths to choose it. A spelling is still a sound match to those paths:
 * the RNN-T tree gives it the full vocabulary boost rather than the 0.6x
 * tree ratio, but only the exact replacement is unconditional. The usual
 * span rules still apply: already-written terms, case-only differences,
 * inflections, and address/path text are left alone.
 *
 *   boost        Nats added to a term's score per SentencePiece piece of
 *                the term. < 0 selects the family default; 0 turns
 *                biasing off.
 *   sounds_like  Optional spellings a transcript may show instead of a
 *                term; sounds_like_term[i] is the index of the
 *                vocabulary entry that sounds_like[i] belongs to. A
 *                spelling must be at least two Unicode code points;
 *                shorter spellings are ignored, since one letter is too
 *                little to tell a declared mishearing from an ordinary
 *                word.
 *   contextual_terms
 *                Optional indices into vocabulary for terms corroborated
 *                by active foreground context (such as words visible on
 *                screen). Terms of 3-4 letters are fuzzy-matched by sound
 *                only when listed in contextual_terms or accompanied by a
 *                usable sounds_like spelling; uncorroborated short terms
 *                match only exact sounds_like spellings.
 */
struct transcribe_parakeet_vocabulary_ext {
    struct transcribe_ext ext;
    float                 boost;
    const char * const *  sounds_like;
    const int32_t *       sounds_like_term;
    int32_t               n_sounds_like;
    const int32_t *       contextual_terms;
    int32_t               n_contextual_terms;
};

/* Fills ext.size/kind, boost = -1 (family default), and no spellings. */
TRANSCRIBE_API void transcribe_parakeet_vocabulary_ext_init(struct transcribe_parakeet_vocabulary_ext * ext);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TRANSCRIBE_PARAKEET_H */
