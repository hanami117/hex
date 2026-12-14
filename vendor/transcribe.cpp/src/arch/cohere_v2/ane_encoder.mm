// arch/cohere_v2/ane_encoder.mm - Core ML Apple Neural Engine (ANE) Conformer
// encoder for Cohere Transcribe 2 on Apple Silicon.

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "ane_encoder.h"
#include "weights.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "transcribe-env.h"
#include "transcribe-log.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace transcribe::cohere_v2 {

namespace {

constexpr const char * kAneTag = "cohere_v2_ane";
constexpr int kAneVersion      = 3;

// ---------------------------------------------------------------------------
// Minimal zero-dependency Protobuf + CoreML8 MIL serializer
// ---------------------------------------------------------------------------

inline void append_varint(std::string & out, uint64_t v) {
    while (true) {
        uint8_t b = static_cast<uint8_t>(v & 0x7Fu);
        v >>= 7;
        if (v) {
            out.push_back(static_cast<char>(b | 0x80u));
        } else {
            out.push_back(static_cast<char>(b));
            break;
        }
    }
}

inline std::string pb_varint(uint32_t fn, uint64_t v) {
    std::string s;
    append_varint(s, (static_cast<uint64_t>(fn) << 3) | 0u);
    append_varint(s, v);
    return s;
}

inline std::string pb_bytes(uint32_t fn, const std::string & b) {
    std::string s;
    s.reserve(b.size() + 12);
    append_varint(s, (static_cast<uint64_t>(fn) << 3) | 2u);
    append_varint(s, b.size());
    s.append(b);
    return s;
}

inline std::string pb_str(uint32_t fn, const char * str) {
    return pb_bytes(fn, std::string(str));
}

constexpr uint32_t kDtBool  = 1;
constexpr uint32_t kDtStr   = 2;
constexpr uint32_t kDtFp16  = 10;
constexpr uint32_t kDtInt32 = 23;

std::string mil_tensor_type(uint32_t dtype, const std::vector<int> & shape) {
    std::string dims;
    for (int d : shape) {
        dims += pb_bytes(3, pb_bytes(1, pb_varint(1, static_cast<uint64_t>(d))));
    }
    return pb_bytes(1, pb_varint(1, dtype) + pb_varint(2, shape.size()) + dims);
}

std::string named_val_type(const std::string & name, uint32_t dtype, const std::vector<int> & shape) {
    return pb_bytes(1, name) + pb_bytes(2, mil_tensor_type(dtype, shape));
}

std::string imm_val(uint32_t dtype, const std::vector<int> & shape, uint32_t tv_field, const std::string & payload) {
    return pb_bytes(2, mil_tensor_type(dtype, shape)) +
           pb_bytes(3, pb_bytes(1, pb_bytes(tv_field, payload)));
}

std::string str_val(const std::string & s) {
    return imm_val(kDtStr, {}, 4, pb_bytes(1, s));
}

std::string bool_val(bool b) {
    return imm_val(kDtBool, {}, 3, pb_varint(1, b ? 1u : 0u));
}

std::string i32_scalar_val(int32_t v) {
    return imm_val(kDtInt32, {}, 2, pb_varint(1, static_cast<uint64_t>(static_cast<uint32_t>(v))));
}

std::string i32_arr_val(const std::vector<int32_t> & vals) {
    std::string p;
    for (int32_t v : vals) {
        p += pb_varint(1, static_cast<uint64_t>(static_cast<uint32_t>(v)));
    }
    return imm_val(kDtInt32, { static_cast<int>(vals.size()) }, 2, p);
}

std::string fp16_blob_val(const std::vector<int> & shape, uint64_t offset) {
    return pb_bytes(2, mil_tensor_type(kDtFp16, shape)) +
           pb_bytes(5, pb_str(1, "@model_path/weights/weight.bin") + pb_varint(2, offset));
}

std::string op_entry(const char * key, const std::string & var_name) {
    return pb_str(1, key) + pb_bytes(2, pb_bytes(1, pb_bytes(1, var_name)));
}

std::string op_attr(const char * key, const std::string & val_msg) {
    return pb_str(1, key) + pb_bytes(2, val_msg);
}

struct OpOut {
    std::string      name;
    uint32_t         dtype;
    std::vector<int> shape;
};

std::string make_op(const char *                                            op_type,
                    const std::vector<std::pair<const char *, std::string>> & inputs,
                    const std::vector<OpOut> &                              outputs,
                    const std::vector<std::pair<const char *, std::string>> & attrs = {}) {
    std::string out = pb_str(1, op_type);
    for (const auto & kv : inputs) {
        out += pb_bytes(2, op_entry(kv.first, kv.second));
    }
    for (const auto & o : outputs) {
        out += pb_bytes(3, named_val_type(o.name, o.dtype, o.shape));
    }
    for (const auto & kv : attrs) {
        out += pb_bytes(5, op_attr(kv.first, kv.second));
    }
    return out;
}

// ---------------------------------------------------------------------------
// BLOBFILE v2 streaming writer (FP16 blobs, 64-byte aligned)
// ---------------------------------------------------------------------------

struct BlobWriter {
    std::ofstream        file;
    uint64_t             cur_off = 64;
    uint32_t             count   = 0;
    std::vector<uint64_t> offsets;

    bool open(const std::string & path) {
        file.open(path, std::ios::binary | std::ios::trunc);
        if (!file.is_open()) return false;
        uint8_t hdr[64] = {};
        file.write(reinterpret_cast<const char *>(hdr), 64);
        cur_off = 64;
        count   = 0;
        return file.good();
    }

    uint64_t write_fp16(const uint16_t * data, size_t n_elems) {
        const uint64_t chunk_off = cur_off;
        const uint64_t data_off  = chunk_off + 64;
        const uint64_t byte_len  = static_cast<uint64_t>(n_elems) * sizeof(uint16_t);
        uint8_t chdr[64] = {};
        uint32_t magic = 0xDEADBEEFu;
        uint32_t dtype = 1u;  // FLOAT16
        std::memcpy(chdr + 0,  &magic,    4);
        std::memcpy(chdr + 4,  &dtype,    4);
        std::memcpy(chdr + 8,  &byte_len, 8);
        std::memcpy(chdr + 16, &data_off, 8);
        file.write(reinterpret_cast<const char *>(chdr), 64);
        file.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(byte_len));
        cur_off = data_off + byte_len;
        const uint64_t rem = cur_off % 64;
        if (rem != 0) {
            uint8_t pad[64] = {};
            file.write(reinterpret_cast<const char *>(pad), static_cast<std::streamsize>(64 - rem));
            cur_off += 64 - rem;
        }
        ++count;
        return chunk_off;
    }

    bool finish() {
        if (!file.is_open()) return false;
        file.seekp(0);
        uint32_t hdr[2] = { count, 2u };
        file.write(reinterpret_cast<const char *>(hdr), 8);
        file.flush();
        const bool ok = file.good();
        file.close();
        return ok;
    }
};

// ---------------------------------------------------------------------------
// Tensor extraction helpers (Q8_0 / Q4_0 / F16 / F32 -> FP16)
// ---------------------------------------------------------------------------

inline uint16_t f32_to_f16_bits(float v) {
    __fp16 h = static_cast<__fp16>(v);
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

inline float f16_bits_to_f32(uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, 2);
    return static_cast<float>(h);
}

bool read_tensor_as_fp16(const ggml_tensor * t, std::vector<uint16_t> & out) {
    if (t == nullptr) return false;
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    out.resize(n);
    const size_t nb = ggml_nbytes(t);
    std::vector<uint8_t> raw(nb);
    ggml_backend_tensor_get(t, raw.data(), 0, nb);

    if (t->type == GGML_TYPE_F32) {
        const float * src = reinterpret_cast<const float *>(raw.data());
        for (size_t i = 0; i < n; ++i) {
            out[i] = f32_to_f16_bits(src[i]);
        }
        return true;
    }
    if (t->type == GGML_TYPE_F16) {
        std::memcpy(out.data(), raw.data(), n * sizeof(uint16_t));
        return true;
    }
    if (t->type == GGML_TYPE_Q8_0) {
        // block_q8_0: 2-byte fp16 scale + 32 int8_t qs = 34 bytes per 32 elements.
        constexpr size_t kBlkBytes = 34;
        const size_t n_blocks = n / 32;
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t * blk = raw.data() + b * kBlkBytes;
            uint16_t d_bits;
            std::memcpy(&d_bits, blk, 2);
            const float d = f16_bits_to_f32(d_bits);
            const int8_t * qs = reinterpret_cast<const int8_t *>(blk + 2);
            uint16_t * dst = out.data() + b * 32;
            for (int j = 0; j < 32; ++j) {
                dst[j] = f32_to_f16_bits(static_cast<float>(qs[j]) * d);
            }
        }
        return true;
    }
    if (t->type == GGML_TYPE_Q4_0) {
        // block_q4_0: 2-byte fp16 scale + 16 uint8_t nibbles = 18 bytes per 32 elements.
        constexpr size_t kBlkBytes = 18;
        const size_t n_blocks = n / 32;
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t * blk = raw.data() + b * kBlkBytes;
            uint16_t d_bits;
            std::memcpy(&d_bits, blk, 2);
            const float d = f16_bits_to_f32(d_bits);
            const uint8_t * qs = blk + 2;
            uint16_t * dst = out.data() + b * 32;
            for (int j = 0; j < 16; ++j) {
                dst[j]      = f32_to_f16_bits(static_cast<float>(int(qs[j] & 0x0Fu) - 8) * d);
                dst[j + 16] = f32_to_f16_bits(static_cast<float>(int(qs[j] >> 4) - 8) * d);
            }
        }
        return true;
    }
    return false;
}

uint64_t fnv1a_bytes(uint64_t h, const void * p, size_t n) {
    const uint8_t * b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t compute_model_fingerprint(const HParams & hp, const Weights & w, int K, int T) {
    uint64_t h = 14695981039346656037ULL;
    const int32_t meta[] = {
        kAneVersion, T, hp.enc_n_layers, hp.enc_d_model,
        hp.enc_n_heads, hp.enc_head_dim, hp.enc_d_ff, hp.enc_conv_kernel, hp.dec_d_model
    };
    h = fnv1a_bytes(h, meta, sizeof(meta));
    if (K > 1) {
        const int32_t k_tag = K;
        h = fnv1a_bytes(h, &k_tag, sizeof(k_tag));
    }
    h = fnv1a_bytes(h, &hp.enc_rms_eps, sizeof(hp.enc_rms_eps));
    h = fnv1a_bytes(h, &hp.enc_rope_theta, sizeof(hp.enc_rope_theta));
    h = fnv1a_bytes(h, &hp.enc_ffn_scale, sizeof(hp.enc_ffn_scale));

    auto mix_tensor = [&](const ggml_tensor * t) {
        if (!t) return;
        const size_t nb = ggml_nbytes(t);
        const size_t sample = std::min<size_t>(nb, 256);
        uint8_t buf[256];
        ggml_backend_tensor_get(t, buf, 0, sample);
        h = fnv1a_bytes(h, &t->type, sizeof(t->type));
        h = fnv1a_bytes(h, &nb, sizeof(nb));
        h = fnv1a_bytes(h, buf, sample);
    };
    if (!w.blocks.empty()) {
        mix_tensor(w.blocks.front().ff1_gu_w ? w.blocks.front().ff1_gu_w : w.blocks.front().ff1_gate_w);
        mix_tensor(w.blocks.back().ff2_down_w);
    }
    mix_tensor(w.enc_dec_proj);
    return h;
}

bool build_mlpackage(const std::string & pkg_dir, const HParams & hp, const Weights & w, int K, int T) {
    const int d  = hp.enc_d_model;
    const int df = hp.enc_d_ff;
    const int nh = hp.enc_n_heads;
    const int hd = hp.enc_head_dim;
    const int D  = hp.dec_d_model;
    const int kc = hp.enc_conv_kernel;

    NSFileManager * fm = [NSFileManager defaultManager];
    NSString * pkg_ns  = [NSString stringWithUTF8String:pkg_dir.c_str()];
    NSString * wdir_ns = [pkg_ns stringByAppendingPathComponent:@"Data/com.apple.CoreML/weights"];
    [fm removeItemAtPath:pkg_ns error:nil];
    if (![fm createDirectoryAtPath:wdir_ns withIntermediateDirectories:YES attributes:nil error:nil]) {
        return false;
    }

    BlobWriter bw;
    if (!bw.open(pkg_dir + "/Data/com.apple.CoreML/weights/weight.bin")) {
        return false;
    }

    // Helper: write a ggml tensor (or concatenated pair/triple) directly as FP16 blob
    std::vector<uint16_t> tmp_f16, tmp_cat;
    auto blob_tensor = [&](const ggml_tensor * t) -> uint64_t {
        if (!read_tensor_as_fp16(t, tmp_f16)) return UINT64_MAX;
        return bw.write_fp16(tmp_f16.data(), tmp_f16.size());
    };
    auto blob_pair_or_packed = [&](const ggml_tensor * packed, const ggml_tensor * a, const ggml_tensor * b) -> uint64_t {
        if (packed != nullptr) return blob_tensor(packed);
        std::vector<uint16_t> va, vb;
        if (!read_tensor_as_fp16(a, va) || !read_tensor_as_fp16(b, vb)) return UINT64_MAX;
        tmp_cat.clear();
        tmp_cat.reserve(va.size() + vb.size());
        tmp_cat.insert(tmp_cat.end(), va.begin(), va.end());
        tmp_cat.insert(tmp_cat.end(), vb.begin(), vb.end());
        return bw.write_fp16(tmp_cat.data(), tmp_cat.size());
    };
    auto blob_qkv = [&](const EncBlock & eb) -> uint64_t {
        if (eb.attn_qkv_w != nullptr) return blob_tensor(eb.attn_qkv_w);
        std::vector<uint16_t> vq, vk, vv;
        if (!read_tensor_as_fp16(eb.attn_q_w, vq) || !read_tensor_as_fp16(eb.attn_k_w, vk) || !read_tensor_as_fp16(eb.attn_v_w, vv)) {
            return UINT64_MAX;
        }
        tmp_cat.clear();
        tmp_cat.reserve(vq.size() + vk.size() + vv.size());
        tmp_cat.insert(tmp_cat.end(), vq.begin(), vq.end());
        tmp_cat.insert(tmp_cat.end(), vk.begin(), vk.end());
        tmp_cat.insert(tmp_cat.end(), vv.begin(), vv.end());
        return bw.write_fp16(tmp_cat.data(), tmp_cat.size());
    };

    // Scalar constants (RMSNorm scaled by 0.5 to prevent FP16 square overflow up to |x|=512 with full mantissa precision!)
    const float rms_scale = 0.5f;
    const float rms_eps_s = hp.enc_rms_eps * (rms_scale * rms_scale);
    uint16_t s_eps   = f32_to_f16_bits(rms_eps_s);
    uint16_t s_scale = f32_to_f16_bits(rms_scale);
    uint16_t s_ffn   = f32_to_f16_bits(hp.enc_ffn_scale);
    uint64_t off_eps   = bw.write_fp16(&s_eps, 1);
    uint64_t off_scale = bw.write_fp16(&s_scale, 1);
    uint64_t off_ffn   = bw.write_fp16(&s_ffn, 1);

    // Precompute exact RoPE cos/sin [1, 1, hd/2, T]
    std::vector<uint16_t> cos_f16((hd / 2) * T), sin_f16((hd / 2) * T);
    for (int i = 0; i < hd / 2; ++i) {
        const double inv_freq = std::pow(static_cast<double>(hp.enc_rope_theta), -2.0 * i / hd);
        for (int t = 0; t < T; ++t) {
            const double ang = t * inv_freq;
            cos_f16[i * T + t] = f32_to_f16_bits(static_cast<float>(std::cos(ang)));
            sin_f16[i * T + t] = f32_to_f16_bits(static_cast<float>(std::sin(ang)));
        }
    }
    uint64_t off_cos = bw.write_fp16(cos_f16.data(), cos_f16.size());
    uint64_t off_sin = bw.write_fp16(sin_f16.data(), sin_f16.size());

    std::string ops;
    ops.reserve(4 * 1024 * 1024);
    auto add_op = [&](const std::string & op) { ops += pb_bytes(3, op); };

    auto c_str  = [&](const std::string & nm, const char * v) {
        add_op(make_op("const", {}, { { nm, kDtStr, {} } }, { { "val", str_val(v) }, { "name", str_val(nm) } }));
    };
    auto c_bool = [&](const std::string & nm, bool v) {
        add_op(make_op("const", {}, { { nm, kDtBool, {} } }, { { "val", bool_val(v) }, { "name", str_val(nm) } }));
    };
    auto c_i32s = [&](const std::string & nm, int32_t v) {
        add_op(make_op("const", {}, { { nm, kDtInt32, {} } }, { { "val", i32_scalar_val(v) }, { "name", str_val(nm) } }));
    };
    auto c_i32a = [&](const std::string & nm, const std::vector<int32_t> & v) {
        add_op(make_op("const", {}, { { nm, kDtInt32, { static_cast<int>(v.size()) } } },
                       { { "val", i32_arr_val(v) }, { "name", str_val(nm) } }));
    };
    auto c_blob = [&](const std::string & nm, const std::vector<int> & sh, uint64_t off) {
        add_op(make_op("const", {}, { { nm, kDtFp16, sh } },
                       { { "val", fp16_blob_val(sh, off) }, { "name", str_val(nm) } }));
    };

    c_str("c_valid", "valid");
    c_str("c_same", "same");
    c_bool("c_true", true);
    c_bool("c_false", false);
    c_i32a("c_s11", { 1, 1 });
    c_i32a("c_p0", { 0, 0, 0, 0 });
    c_i32s("c_g1", 1);
    c_i32s("c_gd", d);
    c_i32a("c_ax1", { 1 });
    c_i32a("c_ax2", { 2 });
    c_i32s("c_ax_2s", 2);
    c_i32a("c_beg0", { 0, 0, 0, 0 });
    c_i32a("c_sz_df", { K, df, 1, T });
    c_i32a("c_beg_df", { 0, df, 0, 0 });
    c_i32a("c_sz_d", { K, d, 1, T });
    c_i32a("c_beg_d", { 0, d, 0, 0 });
    c_i32a("c_beg_2d", { 0, 2 * d, 0, 0 });
    c_i32a("c_sh_qkv", { K, nh, hd, T });
    c_i32a("c_sh_d", { K, d, 1, T });
    c_i32a("c_beg_h0", { 0, 0, 0, 0 });
    c_i32a("c_beg_h1", { 0, 0, hd / 2, 0 });
    c_i32a("c_sz_h", { K, nh, hd / 2, T });
    c_i32a("c_perm_0132", { 0, 1, 3, 2 });
    c_i32a("c_perm_in",  { 0, 3, 1, 2 });  // [1, 1, T, d] -> [1, d, 1, T]
    c_i32a("c_perm_out", { 0, 2, 3, 1 });  // [1, D, 1, T] -> [1, 1, T, D]
    c_blob("c_eps", {}, off_eps);
    c_blob("c_sc",  {}, off_scale);
    c_blob("c_ffn", {}, off_ffn);
    c_blob("rope_cos", { 1, 1, hd / 2, T }, off_cos);
    c_blob("rope_sin", { 1, 1, hd / 2, T }, off_sin);

    auto rmsnorm = [&](const std::string & x, uint64_t w_off, const std::string & pfx,
                       const char * ax_nm, const std::vector<int> & sh, const std::vector<int> & w_sh) -> std::string {
        c_blob(pfx + "w", w_sh, w_off);
        add_op(make_op("mul", { { "x", x }, { "y", "c_sc" } }, { { pfx + "xs", kDtFp16, sh } }, { { "name", str_val(pfx + "xs") } }));
        add_op(make_op("mul", { { "x", pfx + "xs" }, { "y", pfx + "xs" } }, { { pfx + "sq", kDtFp16, sh } }, { { "name", str_val(pfx + "sq") } }));
        std::vector<int> rsh = sh;
        rsh[std::strcmp(ax_nm, "c_ax1") == 0 ? 1 : 2] = 1;
        add_op(make_op("reduce_mean", { { "x", pfx + "sq" }, { "axes", ax_nm }, { "keep_dims", "c_true" } },
                       { { pfx + "mn", kDtFp16, rsh } }, { { "name", str_val(pfx + "mn") } }));
        add_op(make_op("rsqrt", { { "x", pfx + "mn" }, { "epsilon", "c_eps" } },
                       { { pfx + "inv", kDtFp16, rsh } }, { { "name", str_val(pfx + "inv") } }));
        add_op(make_op("mul", { { "x", pfx + "xs" }, { "y", pfx + "inv" } }, { { pfx + "xn", kDtFp16, sh } }, { { "name", str_val(pfx + "xn") } }));
        add_op(make_op("mul", { { "x", pfx + "xn" }, { "y", pfx + "w" } }, { { pfx + "out", kDtFp16, sh } }, { { "name", str_val(pfx + "out") } }));
        return pfx + "out";
    };

    auto conv1x1 = [&](const std::string & x, const std::string & out_nm, int c_out, int c_in,
                       uint64_t w_off, uint64_t b_off) {
        const std::string wn = out_nm + "_w";
        c_blob(wn, { c_out, c_in, 1, 1 }, w_off);
        std::vector<std::pair<const char *, std::string>> inps = {
            { "x", x }, { "weight", wn }, { "strides", "c_s11" }, { "pad_type", "c_valid" },
            { "pad", "c_p0" }, { "dilations", "c_s11" }, { "groups", "c_g1" }
        };
        if (b_off != UINT64_MAX) {
            const std::string bn = out_nm + "_b";
            c_blob(bn, { c_out }, b_off);
            inps.push_back({ "bias", bn });
        }
        add_op(make_op("conv", inps, { { out_nm, kDtFp16, { K, c_out, 1, T } } }, { { "name", str_val(out_nm) } }));
    };

    auto apply_rope = [&](const std::string & x4, const std::string & pfx) -> std::string {
        const std::vector<int> shh = { K, nh, hd / 2, T };
        add_op(make_op("slice_by_size", { { "x", x4 }, { "begin", "c_beg_h0" }, { "size", "c_sz_h" } }, { { pfx + "0", kDtFp16, shh } }, { { "name", str_val(pfx + "0") } }));
        add_op(make_op("slice_by_size", { { "x", x4 }, { "begin", "c_beg_h1" }, { "size", "c_sz_h" } }, { { pfx + "1", kDtFp16, shh } }, { { "name", str_val(pfx + "1") } }));
        add_op(make_op("mul", { { "x", pfx + "0" }, { "y", "rope_cos" } }, { { pfx + "0c", kDtFp16, shh } }, { { "name", str_val(pfx + "0c") } }));
        add_op(make_op("mul", { { "x", pfx + "1" }, { "y", "rope_sin" } }, { { pfx + "1s", kDtFp16, shh } }, { { "name", str_val(pfx + "1s") } }));
        add_op(make_op("sub", { { "x", pfx + "0c" }, { "y", pfx + "1s" } }, { { pfx + "r0", kDtFp16, shh } }, { { "name", str_val(pfx + "r0") } }));
        add_op(make_op("mul", { { "x", pfx + "1" }, { "y", "rope_cos" } }, { { pfx + "1c", kDtFp16, shh } }, { { "name", str_val(pfx + "1c") } }));
        add_op(make_op("mul", { { "x", pfx + "0" }, { "y", "rope_sin" } }, { { pfx + "0s", kDtFp16, shh } }, { { "name", str_val(pfx + "0s") } }));
        add_op(make_op("add", { { "x", pfx + "1c" }, { "y", pfx + "0s" } }, { { pfx + "r1", kDtFp16, shh } }, { { "name", str_val(pfx + "r1") } }));
        std::string arg_vals = pb_bytes(1, pb_bytes(1, pfx + "r0")) + pb_bytes(1, pb_bytes(1, pfx + "r1"));
        std::string cat_op = pb_str(1, "concat");
        cat_op += pb_bytes(2, pb_str(1, "values") + pb_bytes(2, arg_vals));
        cat_op += pb_bytes(2, op_entry("axis", "c_ax_2s"));
        cat_op += pb_bytes(2, op_entry("interleave", "c_false"));
        cat_op += pb_bytes(3, named_val_type(pfx + "out", kDtFp16, { K, nh, hd, T }));
        cat_op += pb_bytes(5, op_attr("name", str_val(pfx + "out")));
        add_op(cat_op);
        return pfx + "out";
    };

    // Transpose row-major input [K, 1, T, d] -> ANE channel-first [K, d, 1, T]
    add_op(make_op("transpose", { { "x", "x_in" }, { "perm", "c_perm_in" } },
                   { { "x0", kDtFp16, { K, d, 1, T } } }, { { "name", str_val("x0") } }));
    std::string cur = "x0";

    for (int l = 0; l < hp.enc_n_layers; ++l) {
        const EncBlock & eb = w.blocks[l];
        const std::string p = "l" + std::to_string(l) + "_";

        // 1. FF1
        uint64_t o_n1    = blob_tensor(eb.norm_ff1_w);
        uint64_t o_f1gu  = blob_pair_or_packed(eb.ff1_gu_w, eb.ff1_gate_w, eb.ff1_up_w);
        uint64_t o_f1gub = (eb.ff1_gu_b || eb.ff1_gate_b) ? blob_pair_or_packed(eb.ff1_gu_b, eb.ff1_gate_b, eb.ff1_up_b) : UINT64_MAX;
        uint64_t o_f1dn  = blob_tensor(eb.ff1_down_w);
        uint64_t o_f1dnb = eb.ff1_down_b ? blob_tensor(eb.ff1_down_b) : UINT64_MAX;
        if (o_n1 == UINT64_MAX || o_f1gu == UINT64_MAX || o_f1dn == UINT64_MAX) return false;

        std::string h1 = rmsnorm(cur, o_n1, p + "n1_", "c_ax1", { K, d, 1, T }, { 1, d, 1, 1 });
        conv1x1(h1, p + "f1gu", 2 * df, d, o_f1gu, o_f1gub);
        add_op(make_op("slice_by_size", { { "x", p + "f1gu" }, { "begin", "c_beg0" }, { "size", "c_sz_df" } }, { { p + "f1g", kDtFp16, { K, df, 1, T } } }, { { "name", str_val(p + "f1g") } }));
        add_op(make_op("slice_by_size", { { "x", p + "f1gu" }, { "begin", "c_beg_df" }, { "size", "c_sz_df" } }, { { p + "f1u", kDtFp16, { K, df, 1, T } } }, { { "name", str_val(p + "f1u") } }));
        add_op(make_op("silu", { { "x", p + "f1g" } }, { { p + "f1gs", kDtFp16, { K, df, 1, T } } }, { { "name", str_val(p + "f1gs") } }));
        add_op(make_op("mul", { { "x", p + "f1gs" }, { "y", p + "f1u" } }, { { p + "f1sw", kDtFp16, { K, df, 1, T } } }, { { "name", str_val(p + "f1sw") } }));
        conv1x1(p + "f1sw", p + "f1dn", d, df, o_f1dn, o_f1dnb);
        add_op(make_op("mul", { { "x", p + "f1dn" }, { "y", "c_ffn" } }, { { p + "f1sc", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "f1sc") } }));
        add_op(make_op("add", { { "x", cur }, { "y", p + "f1sc" } }, { { p + "x1", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "x1") } }));

        // 2. MHSA
        uint64_t o_na   = blob_tensor(eb.norm_attn_w);
        uint64_t o_qkv  = blob_qkv(eb);
        uint64_t o_qn   = blob_tensor(eb.attn_q_norm);
        uint64_t o_kn   = blob_tensor(eb.attn_k_norm);
        uint64_t o_ao   = blob_tensor(eb.attn_out_w);
        uint64_t o_aob  = eb.attn_out_b ? blob_tensor(eb.attn_out_b) : UINT64_MAX;
        if (o_na == UINT64_MAX || o_qkv == UINT64_MAX || o_qn == UINT64_MAX || o_kn == UINT64_MAX || o_ao == UINT64_MAX) return false;

        std::string ha = rmsnorm(p + "x1", o_na, p + "na_", "c_ax1", { K, d, 1, T }, { 1, d, 1, 1 });
        conv1x1(ha, p + "qkv", 3 * d, d, o_qkv, UINT64_MAX);
        add_op(make_op("slice_by_size", { { "x", p + "qkv" }, { "begin", "c_beg0" }, { "size", "c_sz_d" } }, { { p + "qr", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "qr") } }));
        add_op(make_op("slice_by_size", { { "x", p + "qkv" }, { "begin", "c_beg_d" }, { "size", "c_sz_d" } }, { { p + "kr", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "kr") } }));
        add_op(make_op("slice_by_size", { { "x", p + "qkv" }, { "begin", "c_beg_2d" }, { "size", "c_sz_d" } }, { { p + "vr", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "vr") } }));
        add_op(make_op("reshape", { { "x", p + "qr" }, { "shape", "c_sh_qkv" } }, { { p + "q4", kDtFp16, { K, nh, hd, T } } }, { { "name", str_val(p + "q4") } }));
        add_op(make_op("reshape", { { "x", p + "kr" }, { "shape", "c_sh_qkv" } }, { { p + "k4", kDtFp16, { K, nh, hd, T } } }, { { "name", str_val(p + "k4") } }));
        add_op(make_op("reshape", { { "x", p + "vr" }, { "shape", "c_sh_qkv" } }, { { p + "v4", kDtFp16, { K, nh, hd, T } } }, { { "name", str_val(p + "v4") } }));
        std::string qn = rmsnorm(p + "q4", o_qn, p + "qn_", "c_ax2", { K, nh, hd, T }, { 1, 1, hd, 1 });
        std::string kn = rmsnorm(p + "k4", o_kn, p + "kn_", "c_ax2", { K, nh, hd, T }, { 1, 1, hd, 1 });
        std::string qr = apply_rope(qn, p + "qrp_");
        std::string kr = apply_rope(kn, p + "krp_");
        add_op(make_op("transpose", { { "x", qr }, { "perm", "c_perm_0132" } }, { { p + "qt", kDtFp16, { K, nh, T, hd } } }, { { "name", str_val(p + "qt") } }));
        add_op(make_op("transpose", { { "x", kr }, { "perm", "c_perm_0132" } }, { { p + "kt", kDtFp16, { K, nh, T, hd } } }, { { "name", str_val(p + "kt") } }));
        add_op(make_op("transpose", { { "x", p + "v4" }, { "perm", "c_perm_0132" } }, { { p + "vt", kDtFp16, { K, nh, T, hd } } }, { { "name", str_val(p + "vt") } }));
        add_op(make_op("scaled_dot_product_attention",
                       { { "query", p + "qt" }, { "key", p + "kt" }, { "value", p + "vt" }, { "attn_mask", "attn_mask" } },
                       { { p + "ct", kDtFp16, { K, nh, T, hd } } }, { { "name", str_val(p + "ct") } }));
        add_op(make_op("transpose", { { "x", p + "ct" }, { "perm", "c_perm_0132" } }, { { p + "c4", kDtFp16, { K, nh, hd, T } } }, { { "name", str_val(p + "c4") } }));
        add_op(make_op("reshape", { { "x", p + "c4" }, { "shape", "c_sh_d" } }, { { p + "ctx", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "ctx") } }));
        conv1x1(p + "ctx", p + "ao", d, d, o_ao, o_aob);
        add_op(make_op("add", { { "x", p + "x1" }, { "y", p + "ao" } }, { { p + "x2", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "x2") } }));

        // 3. Conformer Conv (with folded eval BatchNorm!)
        uint64_t o_nc    = blob_tensor(eb.norm_conv_w);
        uint64_t o_cpw1  = blob_tensor(eb.conv_pw1_w);
        uint64_t o_cpw1b = eb.conv_pw1_b ? blob_tensor(eb.conv_pw1_b) : UINT64_MAX;
        uint64_t o_cpw2  = blob_tensor(eb.conv_pw2_w);
        uint64_t o_cpw2b = eb.conv_pw2_b ? blob_tensor(eb.conv_pw2_b) : UINT64_MAX;
        if (o_nc == UINT64_MAX || o_cpw1 == UINT64_MAX || o_cpw2 == UINT64_MAX) return false;

        // Fold BatchNorm (alpha, beta) directly into conv_dw_w [d, 1, 1, kc] and conv_dw_b [d]
        std::vector<float> dw_w_f(d * kc), dw_b_f(d, 0.0f), bn_a(d, 1.0f), bn_b(d, 0.0f);
        ggml_backend_tensor_get(eb.conv_dw_w, dw_w_f.data(), 0, dw_w_f.size() * sizeof(float));
        if (eb.conv_dw_b) ggml_backend_tensor_get(eb.conv_dw_b, dw_b_f.data(), 0, dw_b_f.size() * sizeof(float));
        if (eb.conv_bn_alpha) ggml_backend_tensor_get(eb.conv_bn_alpha, bn_a.data(), 0, bn_a.size() * sizeof(float));
        if (eb.conv_bn_beta)  ggml_backend_tensor_get(eb.conv_bn_beta,  bn_b.data(), 0, bn_b.size() * sizeof(float));
        std::vector<uint16_t> dw_w_h(d * kc), dw_b_h(d);
        for (int c = 0; c < d; ++c) {
            for (int k = 0; k < kc; ++k) {
                dw_w_h[c * kc + k] = f32_to_f16_bits(dw_w_f[c * kc + k] * bn_a[c]);
            }
            dw_b_h[c] = f32_to_f16_bits(dw_b_f[c] * bn_a[c] + bn_b[c]);
        }
        uint64_t o_dww = bw.write_fp16(dw_w_h.data(), dw_w_h.size());
        uint64_t o_dwb = bw.write_fp16(dw_b_h.data(), dw_b_h.size());

        std::string hc = rmsnorm(p + "x2", o_nc, p + "nc_", "c_ax1", { K, d, 1, T }, { 1, d, 1, 1 });
        conv1x1(hc, p + "cpw1", 2 * d, d, o_cpw1, o_cpw1b);
        add_op(make_op("slice_by_size", { { "x", p + "cpw1" }, { "begin", "c_beg0" }, { "size", "c_sz_d" } }, { { p + "cg", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "cg") } }));
        add_op(make_op("slice_by_size", { { "x", p + "cpw1" }, { "begin", "c_beg_d" }, { "size", "c_sz_d" } }, { { p + "cu", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "cu") } }));
        add_op(make_op("sigmoid", { { "x", p + "cu" } }, { { p + "cus", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "cus") } }));
        add_op(make_op("mul", { { "x", p + "cg" }, { "y", p + "cus" } }, { { p + "cglu", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "cglu") } }));
        add_op(make_op("mul", { { "x", p + "cglu" }, { "y", "valid_mask" } }, { { p + "cglum", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "cglum") } }));
        c_blob(p + "dww", { d, 1, 1, kc }, o_dww);
        c_blob(p + "dwb", { d }, o_dwb);
        add_op(make_op("conv",
                       { { "x", p + "cglum" }, { "weight", p + "dww" }, { "bias", p + "dwb" },
                         { "strides", "c_s11" }, { "pad_type", "c_same" }, { "pad", "c_p0" },
                         { "dilations", "c_s11" }, { "groups", "c_gd" } },
                       { { p + "cdw", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "cdw") } }));
        add_op(make_op("silu", { { "x", p + "cdw" } }, { { p + "cdws", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "cdws") } }));
        conv1x1(p + "cdws", p + "cpw2", d, d, o_cpw2, o_cpw2b);
        add_op(make_op("add", { { "x", p + "x2" }, { "y", p + "cpw2" } }, { { p + "x3", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "x3") } }));

        // 4. FF2
        uint64_t o_n2    = blob_tensor(eb.norm_ff2_w);
        uint64_t o_f2gu  = blob_pair_or_packed(eb.ff2_gu_w, eb.ff2_gate_w, eb.ff2_up_w);
        uint64_t o_f2gub = (eb.ff2_gu_b || eb.ff2_gate_b) ? blob_pair_or_packed(eb.ff2_gu_b, eb.ff2_gate_b, eb.ff2_up_b) : UINT64_MAX;
        uint64_t o_f2dn  = blob_tensor(eb.ff2_down_w);
        uint64_t o_f2dnb = eb.ff2_down_b ? blob_tensor(eb.ff2_down_b) : UINT64_MAX;
        if (o_n2 == UINT64_MAX || o_f2gu == UINT64_MAX || o_f2dn == UINT64_MAX) return false;

        std::string h2 = rmsnorm(p + "x3", o_n2, p + "n2_", "c_ax1", { K, d, 1, T }, { 1, d, 1, 1 });
        conv1x1(h2, p + "f2gu", 2 * df, d, o_f2gu, o_f2gub);
        add_op(make_op("slice_by_size", { { "x", p + "f2gu" }, { "begin", "c_beg0" }, { "size", "c_sz_df" } }, { { p + "f2g", kDtFp16, { K, df, 1, T } } }, { { "name", str_val(p + "f2g") } }));
        add_op(make_op("slice_by_size", { { "x", p + "f2gu" }, { "begin", "c_beg_df" }, { "size", "c_sz_df" } }, { { p + "f2u", kDtFp16, { K, df, 1, T } } }, { { "name", str_val(p + "f2u") } }));
        add_op(make_op("silu", { { "x", p + "f2g" } }, { { p + "f2gs", kDtFp16, { K, df, 1, T } } }, { { "name", str_val(p + "f2gs") } }));
        add_op(make_op("mul", { { "x", p + "f2gs" }, { "y", p + "f2u" } }, { { p + "f2sw", kDtFp16, { K, df, 1, T } } }, { { "name", str_val(p + "f2sw") } }));
        conv1x1(p + "f2sw", p + "f2dn", d, df, o_f2dn, o_f2dnb);
        add_op(make_op("mul", { { "x", p + "f2dn" }, { "y", "c_ffn" } }, { { p + "f2sc", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "f2sc") } }));
        add_op(make_op("add", { { "x", p + "x3" }, { "y", p + "f2sc" } }, { { p + "x4", kDtFp16, { K, d, 1, T } } }, { { "name", str_val(p + "x4") } }));
        cur = p + "x4";
    }

    // Final norm + enc_dec_proj -> transpose back to packed row-major [K, 1, T, D]
    uint64_t o_fn   = blob_tensor(w.enc_final_norm);
    uint64_t o_proj = blob_tensor(w.enc_dec_proj);
    if (o_fn == UINT64_MAX || o_proj == UINT64_MAX) return false;

    std::string hf = rmsnorm(cur, o_fn, "fn_", "c_ax1", { K, d, 1, T }, { 1, d, 1, 1 });
    conv1x1(hf, "y_cf", D, d, o_proj, UINT64_MAX);
    add_op(make_op("transpose", { { "x", "y_cf" }, { "perm", "c_perm_out" } },
                   { { "y_out", kDtFp16, { K, 1, T, D } } }, { { "name", str_val("y_out") } }));

    if (!bw.finish()) return false;

    std::string blk = pb_str(2, "y_out") + ops;
    std::string fn_in =
        pb_bytes(1, named_val_type("x_in",       kDtFp16, { K, 1, T, d })) +
        pb_bytes(1, named_val_type("valid_mask", kDtFp16, { K, 1, 1, T })) +
        pb_bytes(1, named_val_type("attn_mask",  kDtFp16, { K, 1, 1, T }));
    std::string fn_msg = fn_in + pb_str(2, "CoreML8") +
                         pb_bytes(3, pb_str(1, "CoreML8") + pb_bytes(2, blk));
    std::string prog = pb_varint(1, 1) + pb_bytes(2, pb_str(1, "main") + pb_bytes(2, fn_msg));

    auto feat = [](const char * nm, const std::vector<int> & sh) {
        std::string sh_b;
        for (int x : sh) append_varint(sh_b, static_cast<uint64_t>(x));
        std::string aft = pb_bytes(1, sh_b) + pb_varint(2, 65552u);  // FLOAT16
        return pb_str(1, nm) + pb_bytes(3, pb_bytes(5, aft));
    };
    std::string desc =
        pb_bytes(1,  feat("x_in",       { K, 1, T, d })) +
        pb_bytes(1,  feat("valid_mask", { K, 1, 1, T })) +
        pb_bytes(1,  feat("attn_mask",  { K, 1, 1, T })) +
        pb_bytes(10, feat("y_out",      { K, 1, T, D }));
    std::string model_pb = pb_varint(1, 9) + pb_bytes(2, desc) + pb_bytes(502, prog);

    {
        std::ofstream mf(pkg_dir + "/Data/com.apple.CoreML/model.mlmodel", std::ios::binary | std::ios::trunc);
        mf.write(model_pb.data(), static_cast<std::streamsize>(model_pb.size()));
        if (!mf.good()) return false;
    }

    const char * manifest_json =
        "{\n"
        "  \"fileFormatVersion\": \"1.0.0\",\n"
        "  \"itemInfoEntries\": {\n"
        "    \"11111111-1111-1111-1111-111111111111\": {\n"
        "      \"author\": \"com.apple.CoreML\",\n"
        "      \"description\": \"CoreML Model Specification\",\n"
        "      \"name\": \"model.mlmodel\",\n"
        "      \"path\": \"com.apple.CoreML/model.mlmodel\"\n"
        "    },\n"
        "    \"22222222-2222-2222-2222-222222222222\": {\n"
        "      \"author\": \"com.apple.CoreML\",\n"
        "      \"description\": \"CoreML Model Weights\",\n"
        "      \"name\": \"weights\",\n"
        "      \"path\": \"com.apple.CoreML/weights\"\n"
        "    }\n"
        "  },\n"
        "  \"rootModelIdentifier\": \"11111111-1111-1111-1111-111111111111\"\n"
        "}\n";
    {
        std::ofstream jf(pkg_dir + "/Manifest.json", std::ios::trunc);
        jf << manifest_json;
        if (!jf.good()) return false;
    }
    return true;
}

}  // namespace

struct AneEncoder::Impl {
    dispatch_group_t       loading = dispatch_group_create();
    MLModel *              model   = nil;
    MLModelConfiguration * cfg     = nil;
    NSURL *                url     = nil;
    int                    d_enc   = 0;
    int                    d_dec   = 0;
    int                    batch_k = 1;
    int                    frames  = 0;
};

AneEncoder::AneEncoder() : impl_(std::make_shared<Impl>()) {}
AneEncoder::~AneEncoder() = default;

std::unique_ptr<AneEncoder> AneEncoder::create(const HParams & hp, const Weights & w, int frames) {
    if (frames != kFileT && frames != kMaxT) return nullptr;
    if (transcribe::env::flag("TRANSCRIBE_COHERE_NO_ANE")) {
        return nullptr;
    }
    if (hp.enc_n_layers <= 0 || hp.enc_d_model <= 0 || hp.enc_conv_kernel <= 0 || (hp.enc_conv_kernel % 2) == 0) {
        return nullptr;
    }

    @autoreleasepool {
        NSArray<NSString *> * caches = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
        NSString * cache_root = (caches.count > 0)
            ? [caches[0] stringByAppendingPathComponent:@"transcribe-cpp"]
            : [NSTemporaryDirectory() stringByAppendingPathComponent:@"transcribe-cpp"];
        NSFileManager * fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:cache_root withIntermediateDirectories:YES attributes:nil error:nil];

        int batch_k = 1;
        if (const char * ek = std::getenv("TRANSCRIBE_COHERE_ANE_K")) {
            const int v = std::atoi(ek);
            if (v == 1 || v == 2 || v == 4) batch_k = v;
        }
        const uint64_t fp = compute_model_fingerprint(hp, w, batch_k, frames);
        char name_buf[96];
        std::snprintf(name_buf, sizeof(name_buf), "cohere_v2_ane_%016llx.mlmodelc",
                      static_cast<unsigned long long>(fp));
        NSString * compiled_path = [cache_root stringByAppendingPathComponent:[NSString stringWithUTF8String:name_buf]];
        NSURL * compiled_url = [NSURL fileURLWithPath:compiled_path];

        if (![fm fileExistsAtPath:compiled_path]) {
            char pkg_buf[160];
            std::snprintf(pkg_buf, sizeof(pkg_buf), "cohere_v2_ane_%016llx.tmp.%ld.mlpackage",
                          static_cast<unsigned long long>(fp), static_cast<long>(getpid()));
            NSString * pkg_path = [cache_root stringByAppendingPathComponent:[NSString stringWithUTF8String:pkg_buf]];
            log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "%s: building Core ML ANE encoder cache (K=%d, %s)...",
                    kAneTag, batch_k, [compiled_path UTF8String]);
            if (!build_mlpackage([pkg_path UTF8String], hp, w, batch_k, frames)) {
                [fm removeItemAtPath:pkg_path error:nil];
                return nullptr;
            }
            NSError * err = nil;
            NSURL * tmp_compiled = [MLModel compileModelAtURL:[NSURL fileURLWithPath:pkg_path] error:&err];
            [fm removeItemAtPath:pkg_path error:nil];
            if (!tmp_compiled || err) {
                log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: Core ML compile failed: %s",
                        kAneTag, err ? [[err localizedDescription] UTF8String] : "unknown");
                return nullptr;
            }
            if (![fm moveItemAtURL:tmp_compiled toURL:compiled_url error:&err]) {
                [fm removeItemAtURL:tmp_compiled error:nil];
                if (![fm fileExistsAtPath:compiled_path]) {
                    return nullptr;
                }
            }
        }

        MLModelConfiguration * cfg = [MLModelConfiguration new];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        auto eng = std::unique_ptr<AneEncoder>(new AneEncoder());
        auto state = eng->impl_;
        state->cfg     = cfg;
        state->url     = compiled_url;
        state->d_enc   = hp.enc_d_model;
        state->d_dec   = hp.dec_d_model;
        state->batch_k = batch_k;
        state->frames  = frames;
        // A cold Core ML load can outlive a one-shot host. Retain only the
        // file URL, configuration and result, never the engine or its weights.
        dispatch_group_async(state->loading, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            @autoreleasepool {
                state->model = [MLModel modelWithContentsOfURL:state->url configuration:state->cfg error:nil];
            }
        });
        return eng;
    }
}

bool AneEncoder::wait_for_load(int milliseconds) const {
    return dispatch_group_wait(impl_->loading, dispatch_time(DISPATCH_TIME_NOW, milliseconds * NSEC_PER_MSEC)) == 0;
}

bool AneEncoder::loaded() const {
    return impl_->model != nil;
}

void AneEncoder::log_compute_plan() const {
    if (!impl_ || !impl_->url) return;
    @autoreleasepool {
        if (@available(macOS 14.4, iOS 17.4, *)) {
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [MLComputePlan loadContentsOfURL:impl_->url configuration:impl_->cfg
                           completionHandler:^(MLComputePlan * _Nullable plan, NSError * _Nullable err) {
                if (plan && !err) {
                    MLModelStructureProgramBlock * blk = plan.modelStructure.program.functions[@"main"].block;
                    int total = 0, ane = 0, gpu = 0, cpu = 0;
                    for (MLModelStructureProgramOperation * op in blk.operations) {
                        if ([op.operatorName isEqualToString:@"const"]) continue;
                        total++;
                        id<MLComputeDeviceProtocol> pref = [plan computeDeviceUsageForMLProgramOperation:op].preferredComputeDevice;
                        if ([pref isKindOfClass:[MLNeuralEngineComputeDevice class]]) ane++;
                        else if ([pref isKindOfClass:[MLGPUComputeDevice class]]) gpu++;
                        else cpu++;
                    }
                    fprintf(stderr, "[ANE_PLAN] non-const ops=%d | ANE=%d (%.1f%%) | GPU=%d | CPU=%d\n",
                            total, ane, total ? 100.0 * ane / total : 0.0, gpu, cpu);
                }
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        }
    }
}

struct PendingAneChunk {
    int              chunk_id;
    const uint16_t * in_f16;
    int              Te;
    int              Tv;
    uint16_t *       out_f16;
};

struct AneEncoder::StreamState {
    dispatch_queue_t     submit_q = nil;
    dispatch_semaphore_t inflight = nil;
    dispatch_group_t     grp      = nil;
    std::atomic<bool>    ok{ true };
    std::atomic<uint8_t> done[32];
    std::atomic<uint8_t> taken[32];
    int                  max_id = 0;
    std::vector<PendingAneChunk> pending;

    StreamState() {
        for (int i = 0; i < 32; ++i) {
            done[i].store(0, std::memory_order_relaxed);
            taken[i].store(0, std::memory_order_relaxed);
        }
    }
    ~StreamState() {
        if (grp != nil) {
            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
        }
    }
};

void AneEncoder::StreamDeleter::operator()(StreamState * p) const {
    delete p;
}

AneEncoder::StreamHandle AneEncoder::begin_stream() const {
    StreamHandle st(new StreamState());
    st->submit_q = dispatch_queue_create("transcribe.cohere_v2.ane_submit", DISPATCH_QUEUE_SERIAL);
    st->inflight = dispatch_semaphore_create(4);
    st->grp      = dispatch_group_create();
    return st;
}

bool AneEncoder::flush_stream(StreamState & st) const {
    if (st.pending.empty()) return st.ok.load(std::memory_order_relaxed);
    if (!impl_ || !impl_->model || !st.ok.load(std::memory_order_relaxed)) {
        st.pending.clear();
        return false;
    }
    std::vector<PendingAneChunk> batch;
    batch.swap(st.pending);
    const int K = impl_->batch_k;
    const int T = impl_->frames;
    const int n_real = static_cast<int>(batch.size());
    const int d = impl_->d_enc;
    const int D = impl_->d_dec;
    const uint16_t f16_zero   = 0x0000u;
    const uint16_t f16_one    = 0x3C00u;
    const uint16_t f16_negbig = f32_to_f16_bits(-10000.0f);

    @autoreleasepool {
        NSError * err = nil;
        MLMultiArray * x_in  = [[MLMultiArray alloc] initWithShape:@[@(K), @1, @(T), @(d)]
                                                          dataType:MLMultiArrayDataTypeFloat16 error:&err];
        MLMultiArray * vmask = [[MLMultiArray alloc] initWithShape:@[@(K), @1, @1, @(T)]
                                                          dataType:MLMultiArrayDataTypeFloat16 error:&err];
        MLMultiArray * amask = [[MLMultiArray alloc] initWithShape:@[@(K), @1, @1, @(T)]
                                                          dataType:MLMultiArrayDataTypeFloat16 error:&err];
        if (!x_in || !vmask || !amask || err) {
            st.ok.store(false);
            return false;
        }
        const NSInteger x_st_k = x_in.strides[0].integerValue;
        const NSInteger x_st_t = x_in.strides[2].integerValue;
        const NSInteger x_st_c = x_in.strides[3].integerValue;
        [x_in getMutableBytesWithHandler:^(void * mutableBytes, NSInteger, NSArray<NSNumber *> *) {
            uint16_t * xp_base = static_cast<uint16_t *>(mutableBytes);
            for (int k = 0; k < K; ++k) {
                uint16_t * xp = xp_base + k * x_st_k;
                if (k < n_real) {
                    const int Te = batch[k].Te;
                    const uint16_t * in_f16 = batch[k].in_f16;
                    if (x_st_t == d && x_st_c == 1) {
                        const size_t valid_elems = static_cast<size_t>(Te) * d;
                        std::memcpy(xp, in_f16, valid_elems * sizeof(uint16_t));
                        if (Te < T) {
                            std::memset(xp + valid_elems, 0, static_cast<size_t>(T - Te) * d * sizeof(uint16_t));
                        }
                    } else {
                        for (int t = 0; t < T; ++t) {
                            uint16_t * row_dst = xp + t * x_st_t;
                            if (t < Te) {
                                const uint16_t * row_src = in_f16 + static_cast<size_t>(t) * d;
                                if (x_st_c == 1) std::memcpy(row_dst, row_src, static_cast<size_t>(d) * sizeof(uint16_t));
                                else for (int c = 0; c < d; ++c) row_dst[c * x_st_c] = row_src[c];
                            } else {
                                if (x_st_c == 1) std::memset(row_dst, 0, static_cast<size_t>(d) * sizeof(uint16_t));
                                else for (int c = 0; c < d; ++c) row_dst[c * x_st_c] = 0;
                            }
                        }
                    }
                } else {
                    if (x_st_t == d && x_st_c == 1) {
                        std::memset(xp, 0, static_cast<size_t>(T) * d * sizeof(uint16_t));
                    } else {
                        for (int t = 0; t < T; ++t) {
                            uint16_t * row_dst = xp + t * x_st_t;
                            for (int c = 0; c < d; ++c) row_dst[c * x_st_c] = 0;
                        }
                    }
                }
            }
        }];
        const NSInteger v_st_k = vmask.strides[0].integerValue;
        const NSInteger v_st_t = vmask.strides[3].integerValue;
        [vmask getMutableBytesWithHandler:^(void * mutableBytes, NSInteger, NSArray<NSNumber *> *) {
            uint16_t * vp_base = static_cast<uint16_t *>(mutableBytes);
            for (int k = 0; k < K; ++k) {
                uint16_t * vp = vp_base + k * v_st_k;
                const int Tv = (k < n_real) ? batch[k].Tv : 1;
                for (int t = 0; t < T; ++t) vp[t * v_st_t] = (t < Tv) ? f16_one : f16_zero;
            }
        }];
        const NSInteger a_st_k = amask.strides[0].integerValue;
        const NSInteger a_st_t = amask.strides[3].integerValue;
        [amask getMutableBytesWithHandler:^(void * mutableBytes, NSInteger, NSArray<NSNumber *> *) {
            uint16_t * ap_base = static_cast<uint16_t *>(mutableBytes);
            for (int k = 0; k < K; ++k) {
                uint16_t * ap = ap_base + k * a_st_k;
                const int Tv = (k < n_real) ? batch[k].Tv : 1;
                for (int t = 0; t < T; ++t) ap[t * a_st_t] = (t < Tv) ? f16_zero : f16_negbig;
            }
        }];
        MLDictionaryFeatureProvider * feat = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
            @"x_in": x_in, @"valid_mask": vmask, @"attn_mask": amask
        } error:&err];
        if (!feat || err) {
            st.ok.store(false);
            return false;
        }

        std::atomic<bool> * ok_ptr = &st.ok;
        StreamState * st_ptr       = &st;
        dispatch_semaphore_t sem   = st.inflight;
        dispatch_group_t grp       = st.grp;
        MLModel * model            = impl_->model;
        auto batch_copy            = std::make_shared<std::vector<PendingAneChunk>>(std::move(batch));
        dispatch_group_enter(grp);
        dispatch_async(st.submit_q, ^{
            if (!ok_ptr->load(std::memory_order_relaxed)) {
                dispatch_group_leave(grp);
                return;
            }
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            auto handle_result = ^(id<MLFeatureProvider> _Nullable res, NSError * _Nullable perr) {
                if (!res || perr) {
                    ok_ptr->store(false);
                } else {
                    MLMultiArray * y = [res featureValueForName:@"y_out"].multiArrayValue;
                    if (!y) {
                        ok_ptr->store(false);
                    } else {
                        const NSInteger y_st_k = y.strides[0].integerValue;
                        const NSInteger y_st_t = y.strides[2].integerValue;
                        const NSInteger y_st_c = y.strides[3].integerValue;
                        [y getBytesWithHandler:^(const void * bytes, NSInteger) {
                            const uint16_t * yp_base = static_cast<const uint16_t *>(bytes);
                            for (size_t k = 0; k < batch_copy->size(); ++k) {
                                const PendingAneChunk & item = (*batch_copy)[k];
                                const uint16_t * yp = yp_base + static_cast<NSInteger>(k) * y_st_k;
                                if (y_st_t == D && y_st_c == 1) {
                                    std::memcpy(item.out_f16, yp, static_cast<size_t>(item.Tv) * D * sizeof(uint16_t));
                                } else {
                                    for (int t = 0; t < item.Tv; ++t) {
                                        const uint16_t * rsrc = yp + t * y_st_t;
                                        uint16_t * rdst = item.out_f16 + static_cast<size_t>(t) * D;
                                        if (y_st_c == 1) std::memcpy(rdst, rsrc, static_cast<size_t>(D) * sizeof(uint16_t));
                                        else for (int c = 0; c < D; ++c) rdst[c] = rsrc[c * y_st_c];
                                    }
                                }
                            }
                        }];
                        for (const PendingAneChunk & item : *batch_copy) {
                            st_ptr->done[item.chunk_id].store(1, std::memory_order_release);
                        }
                    }
                }
                dispatch_semaphore_signal(sem);
                dispatch_group_leave(grp);
            };
            if (@available(macOS 14.0, iOS 17.0, *)) {
                [model predictionFromFeatures:feat completionHandler:handle_result];
            } else {
                NSError * serr = nil;
                id<MLFeatureProvider> res = [model predictionFromFeatures:feat error:&serr];
                handle_result(res, serr);
            }
        });
        return true;
    }
}

bool AneEncoder::submit_chunk(StreamState & st, int chunk_id, const uint16_t * in_f16, int Te, int Tv, uint16_t * out_f16) const {
    if (!impl_ || !impl_->model || !st.ok.load(std::memory_order_relaxed)) return false;
    if (chunk_id < 0 || chunk_id >= 32 || Te <= 0 || Tv <= 0 || Te > impl_->frames || Tv > Te) {
        st.ok.store(false);
        return false;
    }
    if (chunk_id + 1 > st.max_id) st.max_id = chunk_id + 1;
    st.pending.push_back(PendingAneChunk{ chunk_id, in_f16, Te, Tv, out_f16 });
    if (static_cast<int>(st.pending.size()) >= impl_->batch_k) {
        return flush_stream(st);
    }
    return true;
}

void AneEncoder::poll_ready(StreamState & st, std::vector<int> & out_ids) const {
    out_ids.clear();
    for (int i = 0; i < st.max_id; ++i) {
        if (st.done[i].load(std::memory_order_acquire) != 0 &&
            st.taken[i].load(std::memory_order_relaxed) == 0) {
            st.taken[i].store(1, std::memory_order_relaxed);
            out_ids.push_back(i);
        }
    }
}

bool AneEncoder::finish_stream(StreamState & st) const {
    flush_stream(st);
    if (st.grp != nil) {
        dispatch_group_wait(st.grp, DISPATCH_TIME_FOREVER);
    }
    return st.ok.load();
}

bool AneEncoder::encode_batch(const std::vector<const uint16_t *> & inputs_f16,
                              const std::vector<int> &              T_encs,
                              const std::vector<int> &              T_valids,
                              const std::vector<uint16_t *> &       outputs_f16) const {
    auto st = begin_stream();
    for (size_t i = 0; i < inputs_f16.size(); ++i) {
        if (!submit_chunk(*st, static_cast<int>(i), inputs_f16[i], T_encs[i], T_valids[i], outputs_f16[i])) break;
    }
    return finish_stream(*st);
}

}  // namespace transcribe::cohere_v2
