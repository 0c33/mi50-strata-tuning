// expert_swizzle.cpp - host-only (no torch / numpy / GPU) EXPSWZ1 expert-weight repacker.
//
// Converts BF16/F32 expert tensors from a safetensors checkpoint into the gfx906-native,
// HBM-coalesced planar layout documented in
//   /root/gfx-build/portfolio/mi50-strata/engine/src/kernels/cuda/expert_swizzle_gfx906.hip.h
// The host-side approach is the one proven by .worktrees/hy4/tools/b6_repack.cpp: read the
// safetensors JSON header with a small in-tree parser, float32 encode, write one flat container,
// and verify every encoded block with the exact decoder the kernel uses.  This file mirrors the
// device header's two structs (static_asserts below pin them); nothing else is copied.
//
//   Build:  g++ -O3 -std=c++17 -pthread -o expert_swizzle expert_swizzle.cpp
//   Run:    expert_swizzle model.safetensors model.expsw [--only mlp.experts] [--threads 16]
//                          [--block 32] [--keep-fp32]
//
// OUTPUT LAYOUT (all little-endian, x86 host == gfx906):
//   [ESwFileHeader][count x ESwTensor][pad to 64 B][payload: quant planes, scale planes, F32 blobs]
//   Descriptor offsets are relative to ESwFileHeader::data_off (payload start, 64 B aligned).
//
//   For each quantized tensor with R = ne/K rows (K = last dimension, multiple of block and 16):
//     quant plane : R rows, q_stride bytes.  tile t of row r = bytes [16t,16t+16) = 16 int8 codes.
//                   q_stride = align16(K); if (q_stride % 128 == 0) q_stride += 16.
//     scale plane : R rows, s_stride bytes.  block b of row r = fp16 at byte 2*b, scale for 32 weights.
//                   s_stride = align16((K/block)*2); if (s_stride % 128 == 0) s_stride += 16.
//   The +16 B on 128 B-multiple strides de-aliases consecutive rows in HBM/L2; every tile stays
//   16 B aligned, and 8 lanes reading tiles 8i..8i+7 fetch one contiguous 128 B sector.
//   Scales live in their own plane: the kernel never gathers a scale out of the middle of a block.
//
//   Quantization is per 32-value block: s16 = f16(amax(|v|)/127), q = clamp(rint(v/s16), -127..127)
//   stored as int8.  sdot4 (v_dot4_i32_i8) multiplies signed int8 by signed int8; the activation
//   staging must use the same code space.  FP32 inputs are converted from BF16 exactly (bit shift).
//
// NO existing source, CMakeLists, or /root/strata-ab file is modified.  No build or GPU run here.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// -------------------------------------------------------------------------------------------
// Container structs - MIRROR of expert_swizzle_gfx906.hip.h.  Keep the two in sync.
// -------------------------------------------------------------------------------------------
namespace esw {

constexpr uint32_t kVersion = 1;
constexpr uint8_t kFmtI8 = 0, kFmtF32 = 101;
constexpr int kTileBytes = 16, kBlockDefault = 32;

struct ESwFileHeader {
    char magic[8];        // "EXPSWZ1\0"
    uint32_t version;
    uint32_t count;
    uint32_t flags;
    uint32_t reserved;
    uint64_t data_off;
};

struct ESwTensor {
    char name[128];
    uint8_t fmt, ndim;
    uint16_t flags;
    int64_t dims[4];
    uint64_t q_off, q_bytes;
    uint32_t q_stride, k;
    uint64_t s_off, s_bytes;
    uint32_t s_stride, block;
    uint64_t reserved[2];
};

}  // namespace esw

static_assert(sizeof(esw::ESwFileHeader) == 32, "header layout");
static_assert(offsetof(esw::ESwFileHeader, data_off) == 24, "header pin");
static_assert(sizeof(esw::ESwTensor) == 232, "must match the HIP header");
static_assert(offsetof(esw::ESwTensor, q_off) == 168, "descriptor pin");
static_assert(offsetof(esw::ESwTensor, s_off) == 192, "descriptor pin");
static_assert(offsetof(esw::ESwTensor, reserved) == 216, "descriptor pin");

namespace {

constexpr char kMagic[8] = {'E', 'X', 'P', 'S', 'W', 'Z', '1', '\0'};

uint32_t padded_stride(uint32_t width_bytes) {
    uint32_t s = (width_bytes + esw::kTileBytes - 1u) & ~(uint32_t)(esw::kTileBytes - 1u);
    if ((s & 127u) == 0u) s += esw::kTileBytes;   // the de-aliasing pad
    return s;
}
uint64_t align16(uint64_t x) { return (x + 15ull) & ~15ull; }
uint64_t align64(uint64_t x) { return (x + 63ull) & ~63ull; }

// -------------------------------------------------------------------------------------------
// Exact float conversions (round-to-nearest-even), copied verbatim from b6_repack.cpp.
// -------------------------------------------------------------------------------------------
uint16_t f32_to_f16_rn(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t m = x & 0x7FFFFFu;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u | (m ? 0x200u : 0u));
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        const uint32_t mm = m | 0x800000u;
        const int sh = 14 - e;
        uint32_t t = mm >> sh;
        const uint32_t rem = mm & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (t & 1u))) ++t;
        return (uint16_t)(sign | t);
    }
    uint32_t t = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (t & 1u))) ++t;
    return (uint16_t)(sign | (uint16_t) t);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x03FFu;
    if (e == 0) {
        float v = (float) m * (1.0f / 16777216.0f);   // m * 2^-24, exact
        return (h & 0x8000u) ? -v : v;
    }
    if (e == 31) {
        if (m) return std::numeric_limits<float>::quiet_NaN();
        return (h & 0x8000u) ? -std::numeric_limits<float>::infinity()
                             : std::numeric_limits<float>::infinity();
    }
    const uint32_t bits = sign | ((e + 127u - 15u) << 23) | (m << 13);
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t bits = (uint32_t) b << 16;
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

// -------------------------------------------------------------------------------------------
// Minimal JSON parser for a safetensors header: a flat object of
//   "tensor": {"dtype":"BF16","shape":[..],"data_offsets":[a,b]}
// Handles strings (incl. escapes), integers and arrays; that is all safetensors emits.
// -------------------------------------------------------------------------------------------
struct JVal {
    enum Kind { NUL, NUM, STR, ARR, OBJ } kind = NUL;
    int64_t i = 0;
    std::string s;
    std::vector<JVal> a;
    std::vector<std::pair<std::string, JVal>> o;
    const JVal* at(const char* key) const {
        if (kind != OBJ) return nullptr;
        for (const auto& kv : o)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

class JParser {
public:
    JParser(const char* p, size_t n) : p_(p), e_(p + n) {}
    JVal parse() {
        JVal v = value();
        ws();
        if (p_ != e_) throw std::runtime_error("trailing bytes in safetensors header");
        return v;
    }
private:
    const char *p_, *e_;
    void ws() { while (p_ < e_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_; }
    char peek() { if (p_ >= e_) throw std::runtime_error("unexpected end of JSON"); return *p_; }
    void expect(char c) { ws(); if (p_ >= e_ || *p_++ != c) throw std::runtime_error("bad JSON token"); }

    JVal value() {
        ws();
        const char c = peek();
        if (c == '"') return string();
        if (c == '{') return object();
        if (c == '[') return array();
        if (c == '-' || (c >= '0' && c <= '9')) return number();
        if (c == 't') { word("true"); JVal v; v.kind = JVal::NUM; v.i = 1; return v; }
        if (c == 'f') { word("false"); JVal v; v.kind = JVal::NUM; v.i = 0; return v; }
        if (c == 'n') { word("null"); return JVal(); }
        throw std::runtime_error("unsupported JSON value");
    }
    void word(const char* w) {
        size_t n = std::strlen(w);
        if ((size_t)(e_ - p_) < n || std::memcmp(p_, w, n)) throw std::runtime_error("bad JSON literal");
        p_ += n;
    }
    static void utf8(std::string& s, uint32_t cp) {
        if (cp < 0x80) s.push_back((char) cp);
        else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6))); s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }
    JVal string() {
        expect('"');
        JVal v; v.kind = JVal::STR;
        while (true) {
            if (p_ >= e_) throw std::runtime_error("unterminated JSON string");
            unsigned char c = (unsigned char) *p_++;
            if (c == '"') break;
            if (c != '\\') { v.s.push_back((char) c); continue; }
            if (p_ >= e_) throw std::runtime_error("bad JSON escape");
            char q = *p_++;
            switch (q) {
                case '"': v.s.push_back('"'); break;
                case '\\': v.s.push_back('\\'); break;
                case '/': v.s.push_back('/'); break;
                case 'b': v.s.push_back('\b'); break;
                case 'f': v.s.push_back('\f'); break;
                case 'n': v.s.push_back('\n'); break;
                case 'r': v.s.push_back('\r'); break;
                case 't': v.s.push_back('\t'); break;
                case 'u': {
                    if ((size_t)(e_ - p_) < 4) throw std::runtime_error("short \\u escape");
                    uint32_t cp = 0;
                    for (int j = 0; j < 4; ++j) {
                        char h = *p_++;
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (uint32_t)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (uint32_t)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (uint32_t)(h - 'A' + 10);
                        else throw std::runtime_error("bad \\u escape");
                    }
                    utf8(v.s, cp);
                    break;
                }
                default: throw std::runtime_error("unknown JSON escape");
            }
        }
        return v;
    }
    JVal number() {
        ws();
        const char* b = p_;
        if (p_ < e_ && *p_ == '-') ++p_;
        while (p_ < e_ && *p_ >= '0' && *p_ <= '9') ++p_;
        if (p_ == b || (p_ == b + 1 && *b == '-')) throw std::runtime_error("bad JSON number");
        // safetensors uses integers only; reject a float rather than silently truncating offsets.
        if (p_ < e_ && (*p_ == '.' || *p_ == 'e' || *p_ == 'E')) throw std::runtime_error("non-integer JSON number");
        JVal v; v.kind = JVal::NUM;
        v.i = std::strtoll(std::string(b, (size_t)(p_ - b)).c_str(), nullptr, 10);
        return v;
    }
    JVal array() {
        expect('[');
        JVal v; v.kind = JVal::ARR;
        ws();
        if (p_ < e_ && *p_ == ']') { ++p_; return v; }
        while (true) {
            v.a.push_back(value());
            ws();
            if (p_ >= e_) throw std::runtime_error("unterminated JSON array");
            if (*p_++ == ']') break;
            if (*(p_ - 1) != ',') throw std::runtime_error("bad JSON array separator");
        }
        return v;
    }
    JVal object() {
        expect('{');
        JVal v; v.kind = JVal::OBJ;
        ws();
        if (p_ < e_ && *p_ == '}') { ++p_; return v; }
        while (true) {
            ws();
            if (p_ >= e_ || *p_ != '"') throw std::runtime_error("expected JSON object key");
            JVal k = string();
            ws();
            if (p_ >= e_ || *p_++ != ':') throw std::runtime_error("expected ':' in JSON object");
            v.o.emplace_back(k.s, value());
            ws();
            if (p_ >= e_) throw std::runtime_error("unterminated JSON object");
            if (*p_++ == '}') break;
            if (*(p_ - 1) != ',') throw std::runtime_error("bad JSON object separator");
        }
        return v;
    }
};

// -------------------------------------------------------------------------------------------
// Work item.
// -------------------------------------------------------------------------------------------
struct Desc {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off = 0, ne = 0, raw = 0;
    int fmt = esw::kFmtI8;
    uint32_t k = 0, block = esw::kBlockDefault, r = 0;
    uint32_t q_stride = 0, s_stride = 0;
    uint64_t q_off = 0, q_bytes = 0, s_off = 0, s_bytes = 0;
};

void usage(const char* prog) {
    std::fprintf(stderr,
        "usage: %s IN.safetensors OUT.expsw [--only SUBSTR] [--threads N] [--block N] [--keep-fp32]\n"
        "  --only       select tensor names containing SUBSTR (e.g. 'mlp.experts')\n"
        "  --threads    1..32 encoder threads (default 8)\n"
        "  --block      values per fp16 scale; 32 (default) or a divisor-safe power of two\n"
        "  --keep-fp32  write 1-D / non-divisible tensors as F32 passthrough (default: on)\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    const char* in = nullptr;
    const char* outp = nullptr;
    std::string only;
    int nth = 8, block = esw::kBlockDefault;
    bool keep_f32 = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        if (a == "--only" && i + 1 < argc) only = argv[++i];
        else if (a == "--threads" && i + 1 < argc) nth = std::atoi(argv[++i]);
        else if (a == "--block" && i + 1 < argc) block = std::atoi(argv[++i]);
        else if (a == "--keep-fp32") keep_f32 = true;
        else if (a == "--no-keep-fp32") keep_f32 = false;
        else if (!in) in = argv[i];
        else if (!outp) outp = argv[i];
        else { usage(argv[0]); return 2; }
    }
    if (!in || !outp) { usage(argv[0]); return 2; }
    nth = std::max(1, std::min(32, nth));
    if (block < 16 || block > 256 || (block & (block - 1)) != 0) {
        std::fprintf(stderr, "--block must be a power of two in [16,256]\n");
        return 2;
    }

    // ---- parse the existing safetensors artifact --------------------------------------------
    FILE* f = std::fopen(in, "rb");
    if (!f) { std::perror(in); return 1; }
    uint64_t hlen = 0;
    if (std::fread(&hlen, 1, 8, f) != 8 || hlen == 0 || hlen > (1u << 26)) {
        std::fprintf(stderr, "bad safetensors header length\n");
        std::fclose(f);
        return 1;
    }
    std::vector<char> hb((size_t) hlen + 1, 0);
    if (std::fread(hb.data(), 1, (size_t) hlen, f) != hlen) {
        std::fprintf(stderr, "short safetensors header\n");
        std::fclose(f);
        return 1;
    }
    JVal hdr;
    try { hdr = JParser(hb.data(), (size_t) hlen).parse(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "safetensors JSON: %s\n", e.what());
        std::fclose(f);
        return 1;
    }

    std::vector<Desc> ds;
    for (const auto& kv : hdr.o) {
        if (kv.first == "__metadata__") continue;
        if (!only.empty() && kv.first.find(only) == std::string::npos) continue;
        const JVal* jt = kv.second.at("dtype");
        const JVal* js = kv.second.at("shape");
        const JVal* jo = kv.second.at("data_offsets");
        if (!jt || jt->kind != JVal::STR || !js || js->kind != JVal::ARR ||
            !jo || jo->kind != JVal::ARR || jo->a.size() != 2) {
            std::fprintf(stderr, "%s: malformed header entry\n", kv.first.c_str());
            std::fclose(f);
            return 1;
        }
        Desc t;
        t.name = kv.first;
        t.dtype = jt->s;
        if (t.dtype != "BF16" && t.dtype != "F32" && t.dtype != "F16" &&
            t.dtype != "I8" && t.dtype != "U8") {
            std::fprintf(stderr, "%s: unsupported dtype %s\n", t.name.c_str(), t.dtype.c_str());
            std::fclose(f);
            return 1;
        }
        for (const JVal& d : js->a) t.shape.push_back(d.i);
        if (t.shape.empty()) { std::fprintf(stderr, "%s: empty shape\n", t.name.c_str()); std::fclose(f); return 1; }
        t.ne = 1;
        for (int64_t x : t.shape) t.ne *= (uint64_t) x;
        t.off = (uint64_t) jo->a[0].i;
        const uint64_t end = (uint64_t) jo->a[1].i;
        if (end < t.off) { std::fprintf(stderr, "%s: bad data_offsets\n", t.name.c_str()); std::fclose(f); return 1; }
        t.raw = end - t.off;
        const uint64_t esz = (t.dtype == "F32") ? 4u : ((t.dtype == "I8" || t.dtype == "U8") ? 1u : 2u);
        if (t.raw != t.ne * esz) {
            std::fprintf(stderr, "%s: raw %llu != ne*%llu\n", t.name.c_str(),
                         (unsigned long long) t.raw, (unsigned long long)(t.ne * esz));
            std::fclose(f);
            return 1;
        }

        // 1-D norms/gates and tensors whose inner dim is not tile/block divisible go through as F32.
        // --no-keep-fp32 refuses them instead (useful to catch a pack that should have quantized).
        const uint64_t kk = (uint64_t) t.shape.back();
        const bool quantizable = t.shape.size() >= 2 &&
                                 (kk % (uint64_t) esw::kTileBytes == 0) &&
                                 (kk % (uint64_t) block == 0) && t.ne % kk == 0;
        if (!quantizable) {
            if (!keep_f32) {
                std::fprintf(stderr, "%s: K=%llu not divisible by %d/%d (use --keep-fp32)\n",
                             t.name.c_str(), (unsigned long long) kk, esw::kTileBytes, block);
                std::fclose(f);
                return 1;
            }
            t.fmt = esw::kFmtF32;
            // Passthrough is always 4 bytes/element: F32 stays, BF16/F16 widened, I8 widened to float.
            t.q_bytes = t.ne * 4u;
        } else {
            t.fmt = esw::kFmtI8;
            t.block = (uint32_t) block;
            t.k = (uint32_t) kk;
            t.r = (uint32_t)(t.ne / kk);
            t.q_stride = padded_stride(t.k);
            t.s_stride = padded_stride((uint32_t)((t.k / t.block) * 2u));
            t.q_bytes = (uint64_t) t.r * t.q_stride;
            t.s_bytes = (uint64_t) t.r * t.s_stride;
        }
        ds.push_back(std::move(t));
    }
    if (ds.empty()) {
        std::fprintf(stderr, "no tensors selected\n");
        std::fclose(f);
        return 1;
    }

    // ---- lay out the container --------------------------------------------------------------
    esw::ESwFileHeader fh;
    std::memset(&fh, 0, sizeof(fh));
    std::memcpy(fh.magic, kMagic, 8);
    fh.version = esw::kVersion;
    fh.count = (uint32_t) ds.size();
    const uint64_t table_bytes = (uint64_t) ds.size() * sizeof(esw::ESwTensor);
    const uint64_t data_off = align64(sizeof(fh) + table_bytes);
    fh.data_off = data_off;

    std::vector<esw::ESwTensor> tab(ds.size());
    uint64_t cur = 0, total_i8 = 0, total_f32 = 0;
    for (size_t i = 0; i < ds.size(); ++i) {
        Desc& t = ds[i];
        auto& st = tab[i];
        std::memset(&st, 0, sizeof(st));
        std::snprintf(st.name, sizeof(st.name), "%s", t.name.c_str());
        st.fmt = (uint8_t) t.fmt;
        st.ndim = (uint8_t) std::min<size_t>(4, t.shape.size());
        for (int j = 0; j < st.ndim; ++j) st.dims[j] = t.shape[j];
        st.k = t.k;
        st.block = t.block;
        st.q_stride = t.q_stride;
        st.s_stride = t.s_stride;
        st.q_off = cur = align16(cur);
        st.q_bytes = t.q_bytes;
        cur += t.q_bytes;
        if (t.fmt == esw::kFmtI8) {
            st.s_off = cur = align16(cur);
            st.s_bytes = t.s_bytes;
            cur += t.s_bytes;
            total_i8 += t.q_bytes + t.s_bytes;
        } else {
            total_f32 += t.q_bytes;
        }
        t.q_off = st.q_off;
        t.s_off = st.s_off;
    }
    const uint64_t file_bytes = data_off + cur;
    std::printf("[swizzle] %zu tensors (%zu I8+scale, %zu F32), %.2f MB I8 + %.2f MB F32\n",
                ds.size(), (size_t) std::count_if(ds.begin(), ds.end(),
                    [](const Desc& d) { return d.fmt == esw::kFmtI8; }),
                (size_t) std::count_if(ds.begin(), ds.end(),
                    [](const Desc& d) { return d.fmt == esw::kFmtF32; }),
                total_i8 / 1e6, total_f32 / 1e6);

    FILE* g = std::fopen(outp, "wb");
    if (!g) { std::perror(outp); std::fclose(f); return 1; }
    if (std::fwrite(&fh, sizeof(fh), 1, g) != 1) { std::perror("write header"); std::fclose(g); std::fclose(f); return 1; }
    if (std::fwrite(tab.data(), sizeof(esw::ESwTensor), tab.size(), g) != tab.size()) {
        std::perror("write table"); std::fclose(g); std::fclose(f); return 1;
    }
    const uint64_t pad = data_off - (sizeof(fh) + table_bytes);
    if (pad) {
        std::vector<uint8_t> z((size_t) pad, 0);
        std::fwrite(z.data(), 1, (size_t) pad, g);
    }

    // ---- encode tensor by tensor (threads over blocks, like b6_repack.cpp) -------------------
    std::vector<float> src;
    std::vector<uint16_t> half;
    std::vector<uint8_t> quant;
    for (size_t ti = 0; ti < ds.size(); ++ti) {
        Desc& t = ds[ti];
        if (std::fseek(f, (long)(8 + hlen + t.off), SEEK_SET)) {
            std::perror("fseek input"); std::fclose(g); std::fclose(f); return 1;
        }
        if (std::fseek(g, (long)(data_off + t.q_off), SEEK_SET)) {
            std::perror("fseek output"); std::fclose(g); std::fclose(f); return 1;
        }
        if (t.fmt == esw::kFmtF32) {
            if (t.dtype == "F32") {
                std::vector<uint8_t> raw((size_t) t.raw);
                if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) {
                    std::fprintf(stderr, "short F32 %s\n", t.name.c_str()); std::fclose(g); std::fclose(f); return 1;
                }
                if (std::fwrite(raw.data(), 1, raw.size(), g) != raw.size()) { std::perror("write F32"); std::fclose(g); std::fclose(f); return 1; }
            } else if (t.dtype == "I8" || t.dtype == "U8") {
                std::vector<uint8_t> raw((size_t) t.raw);
                if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) {
                    std::fprintf(stderr, "short I8/U8 %s\n", t.name.c_str()); std::fclose(g); std::fclose(f); return 1;
                }
                src.resize((size_t) t.ne);
                for (size_t j = 0; j < t.ne; ++j) src[j] = (float) (int) (int8_t) raw[j];
                if (std::fwrite(src.data(), 4, src.size(), g) != src.size()) { std::perror("write widened I8"); std::fclose(g); std::fclose(f); return 1; }
            } else {
                half.resize((size_t) t.ne);
                if (std::fread(half.data(), 2, half.size(), f) != half.size()) {
                    std::fprintf(stderr, "short BF16/F16 %s\n", t.name.c_str()); std::fclose(g); std::fclose(f); return 1;
                }
                src.resize((size_t) t.ne);
                for (size_t j = 0; j < half.size(); ++j)
                    src[j] = (t.dtype == "BF16") ? bf16_to_f32(half[j]) : f16_to_f32(half[j]);
                if (std::fwrite(src.data(), 4, src.size(), g) != src.size()) { std::perror("write widened F32"); std::fclose(g); std::fclose(f); return 1; }
            }
            std::printf("[swizzle] %-56s F32 passthrough %8.2f MB\n", t.name.c_str(), t.q_bytes / 1e6);
            continue;
        }

        // Load the source row-major float block.
        src.resize((size_t) t.ne);
        if (t.dtype == "F32") {
            if (std::fread(src.data(), 4, src.size(), f) != src.size()) {
                std::fprintf(stderr, "short F32 %s\n", t.name.c_str()); std::fclose(g); std::fclose(f); return 1;
            }
        } else if (t.dtype == "BF16" || t.dtype == "F16") {
            half.resize((size_t) t.ne);
            if (std::fread(half.data(), 2, half.size(), f) != half.size()) {
                std::fprintf(stderr, "short %s %s\n", t.dtype.c_str(), t.name.c_str()); std::fclose(g); std::fclose(f); return 1;
            }
            for (size_t j = 0; j < half.size(); ++j)
                src[j] = (t.dtype == "BF16") ? bf16_to_f32(half[j]) : f16_to_f32(half[j]);
        } else { // I8/U8: already int8 codes; re-encode with an exact f16 scale plane
            std::vector<uint8_t> raw((size_t) t.ne);
            if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) {
                std::fprintf(stderr, "short I8 %s\n", t.name.c_str()); std::fclose(g); std::fclose(f); return 1;
            }
            for (size_t j = 0; j < raw.size(); ++j) src[j] = (float) (int) (int8_t) raw[j];
        }

        const uint32_t nb = t.k / t.block;
        quant.assign((size_t) t.q_bytes, 0);
        std::vector<uint16_t> scales((size_t) t.s_bytes / 2, 0);
        std::vector<std::thread> ts;
        for (int th = 0; th < nth; ++th) {
            const uint64_t a = (uint64_t) t.r * th / nth, b = (uint64_t) t.r * (th + 1) / nth;
            ts.emplace_back([&, a, b] {
                for (uint64_t r = a; r < b; ++r) {
                    const float* row = src.data() + (size_t) r * t.k;
                    uint8_t* qrow = quant.data() + (size_t) r * t.q_stride;
                    uint16_t* srow = scales.data() + (size_t) r * (t.s_stride / 2);
                    for (uint32_t blk = 0; blk < nb; ++blk) {
                        float amax = 0.0f;
                        for (uint32_t j = 0; j < t.block; ++j) amax = std::max(amax, std::fabs(row[blk * t.block + j]));
                        const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
                        const uint16_t sh = f32_to_f16_rn(s);
                        const float se = f16_to_f32(sh);   // encode with the scale the kernel will see
                        srow[blk] = sh;
                        const float inv = se > 0.0f ? 1.0f / se : 0.0f;
                        uint8_t* q = qrow + (size_t) blk * t.block;
                        for (uint32_t j = 0; j < t.block; ++j) {
                            float x = row[blk * t.block + j] * inv;
                            x = std::nearbyint(x);
                            if (x > 127.0f) x = 127.0f;
                            if (x < -127.0f) x = -127.0f;
                            q[j] = (uint8_t)(int8_t)(int) x;
                        }
                    }
                }
            });
        }
        for (auto& th : th) th.join();
        if (std::fwrite(quant.data(), 1, quant.size(), g) != quant.size()) {
            std::perror("write quant plane"); std::fclose(g); std::fclose(f); return 1;
        }
        if (std::fseek(g, (long)(data_off + t.s_off), SEEK_SET)) {
            std::perror("fseek scale plane"); std::fclose(g); std::fclose(f); return 1;
        }
        if (std::fwrite(scales.data(), 2, scales.size(), g) != scales.size()) {
            std::perror("write scale plane"); std::fclose(g); std::fclose(f); return 1;
        }

        // Built-in round-trip gate: decode exactly as esw_scale + sdot4 accumulation would.
        double se2 = 0, sw2 = 0, mx = 0;
        const uint64_t stride = std::max<uint64_t>(1, (uint64_t) t.r / 256);
        for (uint64_t r = 0; r < t.r; r += stride) {
            const uint8_t* qrow = quant.data() + (size_t) r * t.q_stride;
            const uint16_t* srow = scales.data() + (size_t) r * (t.s_stride / 2);
            for (uint32_t blk = 0; blk < nb; ++blk) {
                const float s = f16_to_f32(srow[blk]);
                for (uint32_t j = 0; j < t.block; ++j) {
                    const size_t idx = (size_t) r * t.k + blk * t.block + j;
                    const float orig = src[idx];
                    const float err = (float)(int8_t) qrow[blk * t.block + j] * s - orig;
                    se2 += (double) err * err;
                    sw2 += (double) orig * orig;
                    mx = std::max(mx, std::fabs((double) err));
                }
            }
        }
        std::printf("[swizzle] %-56s I8 q_stride=%u s_stride=%u %8.2f MB maxerr %.5f sqnr %.1f dB\n",
                    t.name.c_str(), t.q_stride, t.s_stride, (t.q_bytes + t.s_bytes) / 1e6,
                    mx, sw2 > 0 ? 10.0 * std::log10(sw2 / std::max(se2, 1e-30)) : 0.0);
    }
    std::fclose(g);
    std::fclose(f);
    std::printf("[swizzle] wrote %s: data_off=%llu file~%.2f MB (%.2f MB I8+scale, %.2f MB F32)\n",
                outp, (unsigned long long) data_off, file_bytes / 1e6, total_i8 / 1e6, total_f32 / 1e6);
    return 0;
}
