#include "cavlc2cabac.hpp"
#include "bitstream.hpp"
#include "h264_nal.hpp"
#include "h264_slice.hpp"
#include "h264_tables.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

using namespace cavlc2cabac;
using namespace cavlc2cabac::detail;

int g_failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);                 \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

std::filesystem::path make_temp_dir(const char* tag) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    auto dir = std::filesystem::temp_directory_path() /
               ("c2c_test_" + std::string(tag) + "_" + std::to_string(now));
    std::filesystem::create_directories(dir);
    return dir;
}

std::vector<uint8_t> read_all(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) return {};
    const auto sz = in.tellg();
    if (sz <= 0) return {};
    std::vector<uint8_t> buf(static_cast<std::size_t>(sz));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

void write_all(const std::filesystem::path& p, const std::vector<uint8_t>& buf) {
    std::ofstream out(p, std::ios::binary);
    if (!buf.empty()) out.write(reinterpret_cast<const char*>(buf.data()),
                                static_cast<std::streamsize>(buf.size()));
}

// ============================================================================
// Synthetic H.264 CAVLC Bitstream Helpers
// ============================================================================

struct SynthBW {
    BitWriter bw;

    void u(uint32_t v, int n) { bw.write(v, n); }
    void ue(uint32_t v) { bw.write_ue(v); }
    void se(int32_t v) {
        const uint32_t c = (v > 0) ? static_cast<uint32_t>(2 * v - 1)
                                   : static_cast<uint32_t>(-2 * v);
        ue(c);
    }
    void te(uint32_t v, uint32_t rmax) {
        if (rmax == 1u) u(1u - v, 1);
        else ue(v);
    }
    void rbsp_trailing() {
        u(1u, 1);
        bw.align_with_zeros();
    }
    std::vector<uint8_t> to_nal_payload(uint8_t hdr) const {
        std::vector<uint8_t> ebsp;
        rbsp_to_ebsp(bw.buf.data(), bw.buf.size(), ebsp);
        std::vector<uint8_t> nal;
        nal.reserve(1u + ebsp.size());
        nal.push_back(hdr);
        nal.insert(nal.end(), ebsp.begin(), ebsp.end());
        return nal;
    }
    std::vector<uint8_t> to_annexb(uint8_t hdr) const {
        auto nal = to_nal_payload(hdr);
        std::vector<uint8_t> out = {0, 0, 0, 1};
        out.insert(out.end(), nal.begin(), nal.end());
        return out;
    }
};

std::vector<uint8_t> build_sps_nal(uint32_t w_mbs, uint32_t h_mbs, uint8_t profile = 66u,
                                   uint8_t constraint = 0xC0u, uint8_t level = 31u,
                                   uint32_t max_ref = 4u, bool frame_mbs_only = true,
                                   uint32_t chroma_fmt = 1u, uint32_t bd_luma_m8 = 0u) {
    SynthBW bw;
    bw.u(profile, 8);
    bw.u(constraint, 8);
    bw.u(level, 8);
    bw.ue(0u);
    if (profile == 100u || profile == 110u || profile == 122u || profile == 244u) {
        bw.ue(chroma_fmt);
        if (chroma_fmt == 3u) bw.u(0u, 1);
        bw.ue(bd_luma_m8);
        bw.ue(0u);
        bw.u(0u, 1); // qpprime_y_zero_transform_bypass_flag
        bw.u(0u, 1); // seq_scaling_matrix_present_flag
    }
    bw.ue(0u); // log2_max_frame_num_minus4
    bw.ue(0u); // pic_order_cnt_type
    bw.ue(0u); // log2_max_pic_order_cnt_lsb_minus4
    bw.ue(max_ref);
    bw.u(0u, 1); // gaps
    bw.ue(w_mbs - 1u);
    bw.ue(h_mbs - 1u);
    bw.u(frame_mbs_only ? 1u : 0u, 1);
    if (!frame_mbs_only) bw.u(0u, 1);
    bw.u(1u, 1); // direct_8x8_inference
    bw.u(0u, 1); // crop
    bw.u(0u, 1); // vui
    bw.rbsp_trailing();
    return bw.to_nal_payload(0x67u);
}

std::vector<uint8_t> build_pps_nal(bool cabac = false, uint32_t num_sg_m1 = 0u,
                                   bool weightp = false, uint32_t weightb = 0u,
                                   bool redundant = false, bool dct8x8 = false,
                                   uint32_t ref_l0_m1 = 0u, uint32_t ref_l1_m1 = 0u) {
    SynthBW bw;
    bw.ue(0u); // pps_id
    bw.ue(0u); // sps_id
    bw.u(cabac ? 1u : 0u, 1);
    bw.u(0u, 1); // bottom_field
    bw.ue(num_sg_m1);
    if (num_sg_m1 > 0u) {
        bw.ue(0u); // slice_group_map_type
        bw.ue(0u);
        bw.ue(0u);
    } else {
        bw.ue(ref_l0_m1);
        bw.ue(ref_l1_m1);
        bw.u(weightp ? 1u : 0u, 1);
        bw.u(weightb, 2);
        bw.se(0); // pic_init_qp_minus26
        bw.se(0); // pic_init_qs_minus26
        bw.se(0); // chroma_qp_index_offset
        bw.u(0u, 1); // deblocking_filter_control_present
        bw.u(0u, 1); // constrained_intra_pred
        bw.u(redundant ? 1u : 0u, 1);
        if (dct8x8) {
            bw.u(1u, 1); // transform_8x8_mode_flag
            bw.u(0u, 1); // pic_scaling_matrix_present_flag
            bw.se(0);    // second_chroma_qp_index_offset
        }
    }
    bw.rbsp_trailing();
    return bw.to_nal_payload(0x68u);
}

void write_cavlc_single_coeff(SynthBW& bw, int32_t level, int nc = 0) {
    if (nc >= 8) {
        // fixed 6-bit: TC=1, T1=0 -> 000000
        bw.u(0u, 6);
    } else {
        // nC in [0,2): TC=1, T1=0 -> 000101 (6 bits)
        bw.u(0x05u, 6);
    }
    int32_t lc = (level > 0) ? (2 * level - 2) : (-2 * level - 1);
    lc -= 2; // i == T1 and T1 < 3
    if (lc < 14) {
        bw.u(0u, lc);
        bw.u(1u, 1);
    } else if (lc < 30) {
        bw.u(0u, 14);
        bw.u(1u, 1);
        bw.u(static_cast<uint32_t>(lc - 14), 4);
    } else {
        bw.u(0u, 15);
        bw.u(1u, 1);
        bw.u(static_cast<uint32_t>(lc - 30), 12);
    }
    bw.u(1u, 1); // total_zeros = 0 (TC=1)
}

// build a valid 4-frame CAVLC Annex-B stream (I + 2 P + B) with I_PCM, P_8x8ref0, all B types, SEI
std::vector<uint8_t> build_torture_annexb(std::vector<std::vector<uint8_t>>* out_samples = nullptr,
                                          std::vector<uint8_t>* out_sps = nullptr,
                                          std::vector<uint8_t>* out_pps = nullptr) {
    const uint32_t W = 6u, H = 5u; // 30 MBs
    auto sps = build_sps_nal(W, H, 66u, 0xC0u, 31u, 4u);
    auto pps = build_pps_nal(false);
    if (out_sps) *out_sps = sps;
    if (out_pps) *out_pps = pps;

    std::vector<uint8_t> stream;
    auto push_nal = [&](const std::vector<uint8_t>& nal) {
        stream.insert(stream.end(), {0, 0, 0, 1});
        stream.insert(stream.end(), nal.begin(), nal.end());
    };
    push_nal(sps);
    push_nal(pps);

    // SEI NAL (unregistered user data)
    std::vector<uint8_t> sei = {0x06u, 0x05u, 0x04u, 'T', 'E', 'S', 'T', 0x80u};
    push_nal(sei);

    auto emit_sample = [&](const std::vector<std::vector<uint8_t>>& nals) {
        std::vector<uint8_t> samp;
        for (const auto& n : nals) {
            push_nal(n);
            uint8_t lb[4];
            write_be32(lb, static_cast<uint32_t>(n.size()));
            samp.insert(samp.end(), lb, lb + 4);
            samp.insert(samp.end(), n.begin(), n.end());
        }
        if (out_samples) out_samples->push_back(std::move(samp));
    };

    // Frame 0: 2 slices (slice 0: MB 0..14, slice 1: MB 15..29 — starts mid-row!)
    // exercises I_PCM (first, mid, last), I_4x4 (all rem_intra4x4 0..7), I_16x16, large coeffs (EG0), qp_delta
    auto make_i_slice = [&](uint32_t first_mb, uint32_t count) {
        SynthBW bw;
        bw.ue(first_mb);
        bw.ue(7u); // I-slice
        bw.ue(0u); // pps
        bw.u(0u, 4); // frame_num
        bw.ue(0u);   // idr_pic_id
        bw.u(0u, 4); // poc
        bw.u(0u, 1);
        bw.u(0u, 1);
        bw.se(0);
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t addr = first_mb + k;
            const uint32_t mbx = addr % W;
            const bool is_pcm = (k == 0u || k == 5u || k + 1u == count);
            if (is_pcm) {
                bw.ue(25u);
                bw.bw.align_with_zeros();
                for (int j = 0; j < 384; ++j) {
                    bw.u(static_cast<uint32_t>((addr * 19u + static_cast<uint32_t>(j) * 7u) & 0xFFu), 8);
                }
            } else if (k == 1u || k == 7u) {
                // I_4x4 with all rem_intra4x4_mode 0..7 and non-zero CBP=1 (luma blk 0..3)
                bw.ue(0u);
                for (int b = 0; b < 16; ++b) {
                    if ((b & 1) == 0) {
                        bw.u(1u, 1);
                    } else {
                        bw.u(0u, 1);
                        bw.u(static_cast<uint32_t>((b >> 1) & 7), 3);
                    }
                }
                bw.ue(k & 3u); // intra_chroma_pred_mode
                bw.ue(3u);     // cbp = 0
            } else {
                const bool left_pcm = (mbx > 0u && k >= 1u && (k - 1u == 0u || k - 1u == 5u));
                const bool top_pcm = (k >= W && (k - W == 0u || k - W == 5u));
                const int32_t qpd = (k % 3u == 0u) ? -12 : ((k % 3u == 1u) ? 15 : 0);
                bw.ue(3u); // I_16x16 DC (pred=2), cbpL=0, cbpC=0
                bw.ue(0u); // chroma DC
                bw.se(qpd);
                if (left_pcm || top_pcm) {
                    bw.u(3u, 6); // nC >= 8, TC=0
                } else {
                    write_cavlc_single_coeff(bw, (k & 1u) ? 35 : -52, 0);
                }
            }
        }
        bw.rbsp_trailing();
        return bw.to_nal_payload(0x65u);
    };
    emit_sample({sei, make_i_slice(0u, 15u), make_i_slice(15u, 15u)});

    // Frame 1: Ref P (fn=1, poc=4) with P_8x8ref0, P_8x8, P_16x8, P_8x16, I_PCM, large MVDs, P_Skip
    {
        SynthBW bw;
        bw.ue(0u); bw.ue(5u); bw.ue(0u);
        bw.u(1u, 4); bw.u(4u, 4);
        bw.u(0u, 1); bw.u(0u, 1); bw.u(0u, 1);
        bw.se(1);
        // MB 0: P_8x8ref0 (mb_type = 4) with all 4 sub_mb_types (0,1,2,3) + large MVDs (EG3)
        bw.ue(0u); bw.ue(4u);
        bw.ue(0u); bw.ue(1u); bw.ue(2u); bw.ue(3u);
        const int32_t mvs[9][2] = {{0,0},{15,-22},{-1,3},{40,-45},{2,0},{-10,10},{0,-1},{9,-9},{100,-120}};
        for (const auto& mv : mvs) { bw.se(mv[0]); bw.se(mv[1]); }
        bw.ue(0u); // cbp = 0
        // MB 1: P_L0_L0_16x8
        bw.ue(0u); bw.ue(1u); bw.se(-30); bw.se(25); bw.se(0); bw.se(0); bw.ue(0u);
        // MB 2: P_L0_L0_8x16
        bw.ue(0u); bw.ue(2u); bw.se(1); bw.se(-1); bw.se(60); bw.se(-70); bw.ue(0u);
        // MB 3: I_PCM inside P-slice
        bw.ue(0u); bw.ue(30u); bw.bw.align_with_zeros();
        for (uint32_t j = 0; j < 384u; ++j) bw.u((0x5Au ^ j) & 0xFFu, 8);
        // MB 4..5 skip, MB 6: I_16x16 DC inside P
        bw.ue(2u); bw.ue(8u); bw.ue(0u); bw.se(-5); bw.u(1u, 1);
        // MB 7..29: trailing skip_run = 23
        bw.ue(23u);
        bw.rbsp_trailing();
        emit_sample({bw.to_nal_payload(0x41u)});
    }

    // Frame 2: Ref P (fn=2, poc=8) with l0_active_m1 = 1 (1-bit te)
    {
        SynthBW bw;
        bw.ue(0u); bw.ue(5u); bw.ue(0u);
        bw.u(2u, 4); bw.u(8u, 4);
        bw.u(1u, 1); bw.ue(1u);
        bw.u(0u, 1); bw.u(0u, 1); bw.se(0);
        bw.ue(0u); bw.ue(3u); bw.ue(0u); bw.ue(0u); bw.ue(0u); bw.ue(0u);
        bw.te(0u, 1u); bw.te(1u, 1u); bw.te(1u, 1u); bw.te(0u, 1u);
        for (int i = 0; i < 4; ++i) { bw.se(i * 5 - 7); bw.se(-i * 3 + 2); }
        bw.ue(0u);
        bw.ue(0u); bw.ue(4u); bw.ue(3u); bw.ue(2u); bw.ue(1u); bw.ue(0u);
        for (int i = 0; i < 9; ++i) { bw.se(-4 + i); bw.se(8 - i); }
        bw.ue(0u);
        bw.ue(28u);
        bw.rbsp_trailing();
        emit_sample({bw.to_nal_payload(0x41u)});
    }

    // Frame 3: B-slice covering ALL 23 B mb_types (0..22) + ALL 13 B sub_mb_types (0..12) + B_Skip + I_4x4 + I_16x16 + I_PCM
    {
        SynthBW bw;
        bw.ue(0u); bw.ue(6u); bw.ue(0u);
        bw.u(3u, 4); bw.u(6u, 4);
        bw.u(1u, 1); // direct_spatial
        bw.u(1u, 1); bw.ue(1u); bw.ue(0u); // l0_active_m1=1, l1_active_m1=0
        bw.u(0u, 1); bw.u(0u, 1); bw.se(0);

        for (uint32_t mt = 0u; mt < 22u; ++mt) {
            bw.ue(0u);
            bw.ue(mt);
            const auto& bi = kBMbTypeInfo[mt];
            const int nparts = bi.is_direct ? 0 : (bi.shape == PartShape::p16x16 ? 1 : 2);
            const PredDir dirs[2] = {bi.dir0, bi.dir1};
            for (int p = 0; p < nparts; ++p) {
                if (dirs[p] == PredDir::l0 || dirs[p] == PredDir::bi) bw.te(mt & 1u, 1u);
            }
            for (int p = 0; p < nparts; ++p) {
                if (dirs[p] == PredDir::l0 || dirs[p] == PredDir::bi) {
                    bw.se(static_cast<int32_t>(mt) * 2 - 15 + p);
                    bw.se(-static_cast<int32_t>(mt) - p);
                }
            }
            for (int p = 0; p < nparts; ++p) {
                if (dirs[p] == PredDir::l1 || dirs[p] == PredDir::bi) {
                    bw.se(static_cast<int32_t>(mt) - 8 + p);
                    bw.se(static_cast<int32_t>(mt) * 3 - 25);
                }
            }
            bw.ue(0u);
        }

        const uint8_t sgroups[4][4] = {{0,1,2,3},{4,5,6,7},{8,9,10,11},{12,0,3,10}};
        for (const auto& sg : sgroups) {
            bw.ue(0u); bw.ue(22u);
            for (uint8_t s : sg) bw.ue(s);
            for (int i = 0; i < 4; ++i) {
                const auto d = kBSubMbTypeInfo[sg[i]].dir;
                if (d == PredDir::l0 || d == PredDir::bi) bw.te(static_cast<uint32_t>(i & 1), 1u);
            }
            for (uint8_t s : sg) {
                const auto& si = kBSubMbTypeInfo[s];
                if (si.dir == PredDir::l0 || si.dir == PredDir::bi) {
                    for (uint8_t p = 0; p < si.num_parts; ++p) {
                        bw.se(static_cast<int32_t>(s) - 4 + p);
                        bw.se(-static_cast<int32_t>(s) - p);
                    }
                }
            }
            for (uint8_t s : sg) {
                const auto& si = kBSubMbTypeInfo[s];
                if (si.dir == PredDir::l1 || si.dir == PredDir::bi) {
                    for (uint8_t p = 0; p < si.num_parts; ++p) {
                        bw.se(-static_cast<int32_t>(s) + p * 3);
                        bw.se(static_cast<int32_t>(s) + 7);
                    }
                }
            }
            bw.ue(0u);
        }

        // MB 26: B_Skip, MB 27: I_4x4 (23), MB 28: I_16x16 DC (26), MB 29: I_PCM (48)
        bw.ue(1u); bw.ue(23u);
        for (int b = 0; b < 16; ++b) bw.u(1u, 1);
        bw.ue(0u); bw.ue(3u);
        bw.ue(0u); bw.ue(26u); bw.ue(0u); bw.se(5); bw.u(1u, 1);
        bw.ue(0u); bw.ue(48u); bw.bw.align_with_zeros();
        for (int j = 0; j < 384; ++j) bw.u(static_cast<uint32_t>((j * 11 + 3) & 0xFF), 8);
        bw.rbsp_trailing();
        emit_sample({bw.to_nal_payload(0x01u)});
    }

    return stream;
}

// ============================================================================
// Synthetic ISOBMFF Builder Helpers
// ============================================================================

constexpr std::size_t kVisualSampleEntryHeaderBytes = 86u;

std::vector<uint8_t> make_box(const char tag[4], const std::vector<uint8_t>& payload, bool largesize = false) {
    std::vector<uint8_t> out;
    if (largesize) {
        out.resize(16u + payload.size());
        write_be32(out.data(), 1u);
        std::memcpy(out.data() + 4, tag, 4);
        write_be64(out.data() + 8, 16u + payload.size());
        if (!payload.empty()) std::memcpy(out.data() + 16, payload.data(), payload.size());
    } else {
        out.resize(8u + payload.size());
        write_be32(out.data(), static_cast<uint32_t>(8u + payload.size()));
        std::memcpy(out.data() + 4, tag, 4);
        if (!payload.empty()) std::memcpy(out.data() + 8, payload.data(), payload.size());
    }
    return out;
}

void append_vec(std::vector<uint8_t>& dst, const std::vector<uint8_t>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

std::vector<uint8_t> make_avcc_payload(const std::vector<uint8_t>& sps, const std::vector<uint8_t>& pps,
                                       uint8_t len_size = 4u) {
    std::vector<uint8_t> p;
    p.push_back(1u);
    p.push_back(sps.size() > 1u ? sps[1] : 66u);
    p.push_back(sps.size() > 2u ? sps[2] : 0xC0u);
    p.push_back(sps.size() > 3u ? sps[3] : 31u);
    p.push_back(static_cast<uint8_t>(0xFCu | ((len_size - 1u) & 3u)));
    p.push_back(0xE1u);
    uint8_t lb[2];
    write_be16(lb, static_cast<uint16_t>(sps.size()));
    p.insert(p.end(), lb, lb + 2);
    p.insert(p.end(), sps.begin(), sps.end());
    p.push_back(1u);
    write_be16(lb, static_cast<uint16_t>(pps.size()));
    p.insert(p.end(), lb, lb + 2);
    p.insert(p.end(), pps.begin(), pps.end());
    return p;
}

struct IsoBuildOpts {
    bool moov_first = true;
    bool use_co64 = false;
    bool largesize_mdat = false;
    bool add_padding = true;
    bool add_non_video_track = true;
    bool add_empty_edge_chunks = false;
    bool add_moof = false;
    bool add_iloc_udta_qt_zero = false;
    bool add_hint_track = false;
    bool add_encv = false;
    bool add_saio = false;
    bool add_external_dref = false;
    bool leading_free_before_unknown = false;
};

std::vector<uint8_t> build_test_mp4(const std::vector<uint8_t>& sps,
                                    const std::vector<uint8_t>& pps,
                                    const std::vector<std::vector<uint8_t>>& samples,
                                    const IsoBuildOpts& opts) {
    std::vector<uint8_t> ftyp_p = {'i','s','o','m', 0,0,2,0, 'i','s','o','m','a','v','c','1'};
    auto ftyp = make_box("ftyp", ftyp_p);

    // build mdat payload with leading gap + interleaved samples + trailing gap
    std::vector<uint8_t> mdat_p;
    const std::vector<uint8_t> gap_head = {0xDE, 0xAD, 0xBE, 0xEF};
    const std::vector<uint8_t> gap_mid = {0xCA, 0xFE};
    const std::vector<uint8_t> gap_tail = {0xBA, 0xAD, 0xF0, 0x0D};
    const std::vector<uint8_t> aux_chunk = {'A','U','D','I','O','_','C','H','U','N','K','!'};

    std::vector<uint64_t> vid_rel_offs;
    std::vector<uint32_t> vid_spc;
    uint64_t aux_rel_off = 0;

    if (opts.add_empty_edge_chunks) {
        // empty chunk at very beginning of mdat payload (offset 0)
        vid_rel_offs.push_back(0u);
        vid_spc.push_back(0u);
    }
    append_vec(mdat_p, gap_head);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        vid_rel_offs.push_back(mdat_p.size());
        vid_spc.push_back(1u);
        append_vec(mdat_p, samples[i]);
        if (i == 1u && opts.add_non_video_track) {
            append_vec(mdat_p, gap_mid);
            aux_rel_off = mdat_p.size();
            append_vec(mdat_p, aux_chunk);
        }
    }
    append_vec(mdat_p, gap_tail);
    if (opts.add_empty_edge_chunks) {
        // empty chunk at very end of mdat payload
        vid_rel_offs.push_back(mdat_p.size());
        vid_spc.push_back(0u);
    }

    auto build_stco = [&](const std::vector<uint64_t>& offs) {
        std::vector<uint8_t> p(8u + offs.size() * (opts.use_co64 ? 8u : 4u), 0u);
        write_be32(p.data() + 4, static_cast<uint32_t>(offs.size()));
        for (std::size_t i = 0; i < offs.size(); ++i) {
            if (opts.use_co64) write_be64(p.data() + 8u + i * 8u, offs[i]);
            else write_be32(p.data() + 8u + i * 4u, static_cast<uint32_t>(offs[i]));
        }
        return make_box(opts.use_co64 ? "co64" : "stco", p);
    };

    auto build_moov = [&](uint64_t mdat_payload_file_off) {
        std::vector<uint8_t> moov_p;

        // video track
        std::vector<uint8_t> avc1_p(kVisualSampleEntryHeaderBytes - 8u, 0u);
        append_vec(avc1_p, make_box("avcC", make_avcc_payload(sps, pps)));
        auto sample_entry = make_box(opts.add_encv ? "encv" : "avc1", avc1_p);
        std::vector<uint8_t> stsd_p(8u, 0u);
        write_be32(stsd_p.data() + 4, 1u);
        append_vec(stsd_p, sample_entry);

        std::vector<uint8_t> stsz_p(12u + samples.size() * 4u, 0u);
        write_be32(stsz_p.data() + 8, static_cast<uint32_t>(samples.size()));
        for (std::size_t i = 0; i < samples.size(); ++i) {
            write_be32(stsz_p.data() + 12u + i * 4u, static_cast<uint32_t>(samples[i].size()));
        }

        std::vector<uint8_t> stsc_p;
        stsc_p.resize(8u + vid_spc.size() * 12u, 0u);
        write_be32(stsc_p.data() + 4, static_cast<uint32_t>(vid_spc.size()));
        for (std::size_t i = 0; i < vid_spc.size(); ++i) {
            write_be32(stsc_p.data() + 8u + i * 12u, static_cast<uint32_t>(i + 1u));
            write_be32(stsc_p.data() + 8u + i * 12u + 4u, vid_spc[i]);
            write_be32(stsc_p.data() + 8u + i * 12u + 8u, 1u);
        }

        std::vector<uint64_t> abs_offs;
        for (uint64_t r : vid_rel_offs) abs_offs.push_back(mdat_payload_file_off + r);

        std::vector<uint8_t> stbl_p;
        append_vec(stbl_p, make_box("stsd", stsd_p));
        append_vec(stbl_p, make_box("stsz", stsz_p));
        append_vec(stbl_p, make_box("stsc", stsc_p));
        append_vec(stbl_p, build_stco(abs_offs));
        if (opts.add_saio) {
            append_vec(stbl_p, make_box("saio", std::vector<uint8_t>(16u, 0u)));
        }

        std::vector<uint8_t> minf_p;
        if (opts.add_external_dref) {
            std::vector<uint8_t> url_p(8u, 0u); // flags=0 => external!
            std::vector<uint8_t> dref_p(8u, 0u);
            write_be32(dref_p.data() + 4, 1u);
            append_vec(dref_p, make_box("url ", url_p));
            append_vec(minf_p, make_box("dinf", make_box("dref", dref_p)));
        }
        append_vec(minf_p, make_box("stbl", stbl_p));

        std::vector<uint8_t> hdlr_p(24u, 0u);
        std::memcpy(hdlr_p.data() + 8, opts.add_hint_track ? "hint" : "vide", 4);
        std::vector<uint8_t> mdia_p;
        append_vec(mdia_p, make_box("hdlr", hdlr_p));
        append_vec(mdia_p, make_box("minf", minf_p));
        std::vector<uint8_t> trak_p;
        append_vec(trak_p, make_box("mdia", mdia_p));
        if (opts.add_padding) {
            append_vec(trak_p, make_box("free", std::vector<uint8_t>(24u, 0u)));
        }
        append_vec(moov_p, make_box("trak", trak_p));

        if (opts.add_non_video_track) {
            std::vector<uint8_t> mp4a_p(28u, 0u);
            std::vector<uint8_t> astsd(8u, 0u);
            write_be32(astsd.data() + 4, 1u);
            append_vec(astsd, make_box("mp4a", mp4a_p));
            std::vector<uint8_t> astsz(16u, 0u);
            write_be32(astsz.data() + 8, 1u);
            write_be32(astsz.data() + 12, static_cast<uint32_t>(aux_chunk.size()));
            std::vector<uint8_t> astsc(20u, 0u);
            write_be32(astsc.data() + 4, 1u);
            write_be32(astsc.data() + 8, 1u);
            write_be32(astsc.data() + 12, 1u);
            write_be32(astsc.data() + 16, 1u);
            std::vector<uint8_t> astbl;
            append_vec(astbl, make_box("stsd", astsd));
            append_vec(astbl, make_box("stsz", astsz));
            append_vec(astbl, make_box("stsc", astsc));
            append_vec(astbl, build_stco({mdat_payload_file_off + aux_rel_off}));
            std::vector<uint8_t> ahdlr(24u, 0u);
            std::memcpy(ahdlr.data() + 8, "soun", 4);
            std::vector<uint8_t> amdia;
            append_vec(amdia, make_box("hdlr", ahdlr));
            append_vec(amdia, make_box("minf", make_box("stbl", astbl)));
            append_vec(moov_p, make_box("trak", make_box("mdia", amdia)));
        }

        if (opts.add_padding || opts.add_iloc_udta_qt_zero) {
            std::vector<uint8_t> meta_p(4u, 0u); // FullBox version+flags = 0
            if (opts.add_padding) append_vec(meta_p, make_box("free", std::vector<uint8_t>(32u, 0u)));
            if (opts.add_iloc_udta_qt_zero) append_vec(meta_p, make_box("iloc", std::vector<uint8_t>(16u, 0u)));
            std::vector<uint8_t> udta_p = make_box("meta", meta_p);
            if (opts.add_iloc_udta_qt_zero) {
                // QuickTime 4-byte zero terminator inside udta!
                udta_p.insert(udta_p.end(), {0u, 0u, 0u, 0u});
            }
            append_vec(moov_p, make_box("udta", udta_p));
        }
        return make_box("moov", moov_p);
    };

    std::vector<uint8_t> file;
    auto pad_top = make_box("free", std::vector<uint8_t>(16u, 0u));
    auto unk_box = make_box("zzzz", std::vector<uint8_t>(8u, 0x42u));
    auto mdat_hdr_sz = opts.largesize_mdat ? 16u : 8u;

    if (opts.leading_free_before_unknown) {
        auto dummy_moov = build_moov(0u);
        const uint64_t mdat_p_off = pad_top.size() + unk_box.size() + dummy_moov.size() + mdat_hdr_sz;
        append_vec(file, pad_top);
        append_vec(file, unk_box);
        append_vec(file, build_moov(mdat_p_off));
        append_vec(file, make_box("mdat", mdat_p, opts.largesize_mdat));
    } else if (opts.moov_first) {
        auto dummy_moov = build_moov(0u);
        const uint64_t pad_sz = opts.add_padding ? pad_top.size() : 0u;
        const uint64_t mdat_p_off = ftyp.size() + pad_sz + dummy_moov.size() + mdat_hdr_sz;
        append_vec(file, ftyp);
        if (opts.add_padding) append_vec(file, pad_top);
        append_vec(file, build_moov(mdat_p_off));
        append_vec(file, make_box("mdat", mdat_p, opts.largesize_mdat));
    } else {
        const uint64_t mdat_p_off = ftyp.size() + mdat_hdr_sz;
        append_vec(file, ftyp);
        append_vec(file, make_box("mdat", mdat_p, opts.largesize_mdat));
        if (opts.add_padding) append_vec(file, pad_top);
        append_vec(file, build_moov(mdat_p_off));
    }

    if (opts.add_moof) {
        append_vec(file, make_box("moof", std::vector<uint8_t>(16u, 0u)));
    }
    return file;
}

// ============================================================================
// Test Suites
// ============================================================================

void suite1_bitstream_and_tables() {
    // floor_div16
    CHECK(floor_div16(0) == 0);
    CHECK(floor_div16(15) == 0);
    CHECK(floor_div16(16) == 1);
    CHECK(floor_div16(-1) == -1);
    CHECK(floor_div16(-16) == -1);
    CHECK(floor_div16(-17) == -2);

    // ue / se roundtrip
    SynthBW bw;
    const uint32_t ues[] = {0, 1, 2, 3, 7, 15, 16, 255, 1024, 65535};
    const int32_t ses[] = {0, 1, -1, 2, -2, 25, -26, 1000, -1000};
    for (uint32_t v : ues) bw.ue(v);
    for (int32_t v : ses) bw.se(v);
    bw.rbsp_trailing();
    BitReader br(bw.bw.buf.data(), bw.bw.buf.size());
    for (uint32_t v : ues) CHECK(br.read_ue() == v);
    for (int32_t v : ses) CHECK(br.read_se() == v);
    CHECK(!br.more_rbsp_data());
    CHECK(br.skip_trailing_bits_check());

    // EBSP <-> RBSP escaping including trailing 0x00 -> +0x03
    const std::vector<uint8_t> rbsp = {0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x02, 0x00, 0x00, 0x03, 0x00, 0x00};
    std::vector<uint8_t> ebsp, back;
    std::string err;
    rbsp_to_ebsp(rbsp.data(), rbsp.size(), ebsp);
    CHECK(!ebsp.empty() && ebsp.back() == 0x03u);
    CHECK(ebsp_to_rbsp(ebsp.data(), ebsp.size(), back, err));
    CHECK(back == rbsp);

    // invalid EBSP sequences rejected
    const uint8_t bad1[] = {0x00, 0x00, 0x03, 0x04};
    CHECK(!ebsp_to_rbsp(bad1, sizeof(bad1), back, err));
    const uint8_t bad2[] = {0x00, 0x00, 0x01, 0x65};
    CHECK(!ebsp_to_rbsp(bad2, sizeof(bad2), back, err));

    // Kraft sum checks on CAVLC tables (ChromaDC, TotalZeros4x4, TotalZerosChromaDc, RunBefore)
    double k_cdc = 0.0;
    for (int tc = 0; tc <= 4; ++tc)
        for (int t1 = 0; t1 <= 3; ++t1)
            if (kCoeffTokenChromaDc[tc][t1].len > 0)
                k_cdc += std::ldexp(1.0, -static_cast<int>(kCoeffTokenChromaDc[tc][t1].len));
    CHECK(std::fabs(k_cdc - 1.0) < 1e-9);

    for (int tc1 = 0; tc1 < 15; ++tc1) {
        double ks = 0.0;
        for (int tz = 0; tz < 16; ++tz)
            if (kTotalZeros4x4[tc1][tz].len > 0)
                ks += std::ldexp(1.0, -static_cast<int>(kTotalZeros4x4[tc1][tz].len));
        // tc = 1 leaves 000000000 unused (1 - 1/512)
        const double expected = (tc1 == 0) ? (1.0 - 1.0 / 512.0) : 1.0;
        CHECK(std::fabs(ks - expected) < 1e-9);
    }
    for (int zl = 0; zl < 6; ++zl) {
        double ks = 0.0;
        for (int rb = 0; rb < 15; ++rb)
            if (kRunBefore[zl][rb].len > 0)
                ks += std::ldexp(1.0, -static_cast<int>(kRunBefore[zl][rb].len));
        CHECK(std::fabs(ks - 1.0) < 1e-9);
    }
}

void suite2_sps_pps_scope() {
    std::string err;
    std::vector<uint8_t> rbsp, out;
    Sps sps;
    Pps pps;

    // Baseline Level 1b (constraint_set0=1, set1=1, set3=1 -> 0xD0) => Main (77) with set1=1, set3=1 (0x50)
    auto sps_b = build_sps_nal(4u, 4u, 66u, 0xD0u, 11u);
    CHECK(ebsp_to_rbsp(sps_b.data() + 1, sps_b.size() - 1, rbsp, err));
    CHECK(parse_sps(rbsp.data(), rbsp.size(), sps, err));
    CHECK(sps.valid && sps.supported);
    CHECK(rewrite_sps_for_cabac(rbsp.data(), rbsp.size(), sps, out));
    CHECK(out[0] == 77u && out[1] == 0x50u && out[2] == 11u);

    // High 8-bit 4:2:0 supported and keeps profile_idc = 100
    auto sps_h = build_sps_nal(4u, 4u, 100u, 0x00u, 31u);
    CHECK(ebsp_to_rbsp(sps_h.data() + 1, sps_h.size() - 1, rbsp, err));
    CHECK(parse_sps(rbsp.data(), rbsp.size(), sps, err));
    CHECK(sps.valid && sps.supported);
    CHECK(rewrite_sps_for_cabac(rbsp.data(), rbsp.size(), sps, out));
    CHECK(out[0] == 100u);

    // Out-of-scope SPS: High 10 (110), 4:2:2, 10-bit, interlaced
    for (auto bad_sps : {
             build_sps_nal(4u, 4u, 110u, 0u, 31u, 2u, true, 1u, 2u),
             build_sps_nal(4u, 4u, 122u, 0u, 31u, 2u, true, 2u, 0u),
             build_sps_nal(4u, 4u, 100u, 0u, 31u, 2u, true, 1u, 2u),
             build_sps_nal(4u, 4u, 77u, 0u, 31u, 2u, false, 1u, 0u)}) {
        CHECK(ebsp_to_rbsp(bad_sps.data() + 1, bad_sps.size() - 1, rbsp, err));
        CHECK(parse_sps(rbsp.data(), rbsp.size(), sps, err));
        CHECK(sps.valid && !sps.supported);
    }

    // Out-of-scope PPS: FMO, weightp, explicit weightb, redundant_pic, 8x8dct
    for (auto bad_pps : {
             build_pps_nal(false, 1u, false, 0u, false, false),
             build_pps_nal(false, 0u, true,  0u, false, false),
             build_pps_nal(false, 0u, false, 1u, false, false),
             build_pps_nal(false, 0u, false, 0u, true,  false),
             build_pps_nal(false, 0u, false, 0u, false, true)}) {
        CHECK(ebsp_to_rbsp(bad_pps.data() + 1, bad_pps.size() - 1, rbsp, err));
        CHECK(parse_pps(rbsp.data(), rbsp.size(), pps, err));
        CHECK(pps.valid && !pps.supported);
    }
}

void suite3_annexb_torture_and_verify() {
    auto in = build_torture_annexb();

    for (int forced : {-1, 0, 1, 2}) {
        Config cfg;
        cfg.forced_cabac_init_idc = forced;
        cfg.verify = true;
        std::vector<uint8_t> out;
        Stats st;
        CHECK(convert_annexb_buffer(in.data(), in.size(), out, cfg, &st));
        CHECK(st.modified);
        CHECK(st.slices_total == 5u && st.slices_converted == 5u);
        CHECK(st.slices_i == 2u && st.slices_p == 2u && st.slices_b == 1u);
        CHECK(verify_annexb_equal(in.data(), in.size(), out.data(), out.size()));

        // idempotence: converting CABAC output again produces identical bytes with modified == false
        std::vector<uint8_t> out2;
        Stats st2;
        CHECK(convert_annexb_buffer(out.data(), out.size(), out2, cfg, &st2));
        CHECK(!st2.modified);
        CHECK(out2 == out);

        // negative verifier check: mutate SEI byte -> verify_annexb_equal must fail
        auto mutated = out;
        for (std::size_t i = 0; i + 4u < mutated.size(); ++i) {
            if (mutated[i] == 'T' && mutated[i + 1] == 'E' && mutated[i + 2] == 'S' && mutated[i + 3] == 'T') {
                mutated[i] = 'X';
                break;
            }
        }
        CHECK(!verify_annexb_equal(in.data(), in.size(), mutated.data(), mutated.size(),
                                   [](MessageLevel, std::string_view) {}));
    }

    // determinism: -t 1 == -t 4 byte-identical
    Config c1, c4;
    c1.max_threads = 1;
    c4.max_threads = 4;
    std::vector<uint8_t> o1, o4;
    CHECK(convert_annexb_buffer(in.data(), in.size(), o1, c1));
    CHECK(convert_annexb_buffer(in.data(), in.size(), o4, c4));
    CHECK(o1 == o4);
}

void suite4_corrupt_and_unsupported_nals() {
    // unsupported NAL unit types (DPA=2, SPS_EXT=13, PREFIX=14, SUBSET_SPS=15, SLICE_EXT=20)
    auto base = build_torture_annexb();
    for (const uint8_t bad_t : {uint8_t{2}, uint8_t{3}, uint8_t{4}, uint8_t{13},
                                uint8_t{14}, uint8_t{15}, uint8_t{19}, uint8_t{20}}) {
        auto stream = base;
        stream.insert(stream.end(), {0, 0, 0, 1, bad_t, 0x80u});
        std::vector<uint8_t> out;
        Config cfg;
        cfg.on_message = [](MessageLevel, std::string_view) {};
        CHECK(!convert_annexb_buffer(stream.data(), stream.size(), out, cfg));
    }

    // truncated and random garbage inputs
    Config silent;
    silent.on_message = [](MessageLevel, std::string_view) {};
    std::vector<uint8_t> out;
    for (std::size_t len : {std::size_t{0}, std::size_t{3}, std::size_t{10}, base.size() / 2u, base.size() - 5u}) {
        CHECK(!convert_annexb_buffer(base.data(), len, out, silent));
    }
    const std::vector<uint8_t> junk = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F'};
    CHECK(!convert_annexb_buffer(junk.data(), junk.size(), out, silent));

    // fuzzer regression: mixed unsupported CABAC FMO PPS + valid CAVLC stream must be rejected cleanly
    {
        auto fmo_cabac_pps = build_pps_nal(true, 1u, false, 0u, false, false);
        std::vector<uint8_t> mixed = {0, 0, 0, 1};
        mixed.insert(mixed.end(), fmo_cabac_pps.begin(), fmo_cabac_pps.end());
        mixed.insert(mixed.end(), base.begin(), base.end());
        CHECK(!convert_annexb_buffer(mixed.data(), mixed.size(), out, silent));
    }
}

void suite5_isobmff_and_guards() {
    auto dir = make_temp_dir("iso");
    std::vector<std::vector<uint8_t>> samples;
    std::vector<uint8_t> sps, pps;
    (void)build_torture_annexb(&samples, &sps, &pps);

    // 5a: moov-first, mdat-first, co64+largesize, empty edge chunks, leading-free-before-unknown
    const std::pair<const char*, IsoBuildOpts> good_cases[] = {
        {"faststart", [] { IsoBuildOpts o; o.moov_first = true; return o; }()},
        {"mdatfirst", [] { IsoBuildOpts o; o.moov_first = false; return o; }()},
        {"co64_large", [] { IsoBuildOpts o; o.use_co64 = true; o.largesize_mdat = true; return o; }()},
        {"empty_edges", [] { IsoBuildOpts o; o.add_empty_edge_chunks = true; return o; }()},
        {"lead_free", [] { IsoBuildOpts o; o.leading_free_before_unknown = true; return o; }()},
    };

    for (const auto& [name, opts] : good_cases) {
        auto mp4 = build_test_mp4(sps, pps, samples, opts);
        auto p_in = dir / (std::string(name) + "_in.mp4");
        auto p_out = dir / (std::string(name) + "_out.mp4");
        write_all(p_in, mp4);
        CHECK(detect_format(p_in) == ContainerFormat::isobmff);

        Config cfg;
        cfg.verify = true;
        Stats st;
        CHECK(convert_file(p_in, p_out, cfg, &st));
        CHECK(st.modified);
        CHECK(st.video_tracks == 1u && st.video_tracks_converted == 1u);
        CHECK(st.slices_converted == 5u);
        CHECK(detect_format(p_out) == ContainerFormat::isobmff);
        CHECK(verify_equal(p_in, p_out));

        // idempotency
        auto p_out2 = dir / (std::string(name) + "_out2.mp4");
        Stats st2;
        CHECK(convert_file(p_out, p_out2, cfg, &st2));
        CHECK(!st2.modified);
        CHECK(read_all(p_out) == read_all(p_out2));

        // strict verifier rejects mutated non-video chunk byte
        auto mut = read_all(p_out);
        for (std::size_t i = 0; i + 12u <= mut.size(); ++i) {
            if (std::memcmp(mut.data() + i, "AUDIO_CHUNK!", 12) == 0) {
                mut[i] = 'X';
                break;
            }
        }
        auto p_mut = dir / (std::string(name) + "_mut.mp4");
        write_all(p_mut, mut);
        CHECK(!verify_equal(p_in, p_mut, [](MessageLevel, std::string_view) {}));
    }

    // 5b: safety guards (moof, iloc in QuickTime zero-terminated udta, hint, encv, saio, external dref)
    const std::pair<const char*, IsoBuildOpts> bad_cases[] = {
        {"moof", [] { IsoBuildOpts o; o.add_moof = true; return o; }()},
        {"iloc_qt", [] { IsoBuildOpts o; o.add_iloc_udta_qt_zero = true; return o; }()},
        {"hint", [] { IsoBuildOpts o; o.add_hint_track = true; return o; }()},
        {"encv", [] { IsoBuildOpts o; o.add_encv = true; return o; }()},
        {"saio", [] { IsoBuildOpts o; o.add_saio = true; return o; }()},
        {"ext_dref", [] { IsoBuildOpts o; o.add_external_dref = true; return o; }()},
    };
    for (const auto& [name, opts] : bad_cases) {
        auto mp4 = build_test_mp4(sps, pps, samples, opts);
        auto p = dir / (std::string("bad_") + name + ".mp4");
        write_all(p, mp4);
        Config cfg;
        cfg.on_message = [](MessageLevel, std::string_view) {};
        CHECK(!convert_file(p, p, cfg));
        CHECK(read_all(p) == mp4); // original left completely untouched!
    }

    std::filesystem::remove_all(dir);
}

void suite6_api_threading_unicode_and_fs() {
    auto dir = make_temp_dir("api");
    auto annexb = build_torture_annexb();

    // 6a: off-thread parallel_for + owner-thread on_message guarantee
    const std::thread::id main_tid = std::this_thread::get_id();
    std::atomic<int> msg_count{0};
    std::atomic<bool> wrong_tid{false};
    std::atomic<int> pfor_calls{0};

    Config cfg;
    cfg.verbose = true;
    cfg.parallel_for = [&](std::size_t n, const std::function<void(std::size_t)>& body) {
        ++pfor_calls;
        std::vector<std::thread> ts;
        for (std::size_t i = 0; i < n; ++i) ts.emplace_back([&, i]() { body(i); });
        for (auto& t : ts) t.join();
    };
    cfg.on_message = [&](MessageLevel, std::string_view) {
        ++msg_count;
        if (std::this_thread::get_id() != main_tid) wrong_tid = true;
    };

    std::vector<uint8_t> out;
    CHECK(convert_annexb_buffer(annexb.data(), annexb.size(), out, cfg));
    CHECK(pfor_calls > 0);
    CHECK(!wrong_tid);

    // trigger a message from an already-CABAC run on the same config
    std::vector<uint8_t> out2;
    CHECK(convert_annexb_buffer(out.data(), out.size(), out2, cfg));
    CHECK(msg_count > 0 && !wrong_tid);

    // 6b: Unicode path support
    auto uni_in = dir / std::filesystem::u8path("vid\xC3\xA9o_\xE6\x97\xA5\xE6\x9C\xAC.h264");
    auto uni_out = dir / std::filesystem::u8path("out_\xC3\xA0\xC3\xA8.h264");
    write_all(uni_in, annexb);
    CHECK(convert_file(uni_in, uni_out));
    CHECK(verify_equal(uni_in, uni_out));

    // 6c: POSIX symlink + 0600 permissions preserved on in-place replace
#ifndef _WIN32
    auto real_f = dir / "real_target.h264";
    auto link_f = dir / "sym_link.h264";
    write_all(real_f, annexb);
    CHECK(::chmod(real_f.c_str(), 0600) == 0);
    std::filesystem::create_symlink(real_f, link_f);
    CHECK(convert_file(link_f, link_f));
    CHECK(std::filesystem::is_symlink(link_f));
    struct stat st{};
    CHECK(::stat(real_f.c_str(), &st) == 0);
    CHECK((st.st_mode & 0777) == 0600);
#endif

    // 6d: Concurrent in-place conversions in one directory (TempFile exclusivity)
    std::vector<std::filesystem::path> files;
    for (int i = 0; i < 8; ++i) {
        auto f = dir / ("par_" + std::to_string(i) + ".h264");
        write_all(f, annexb);
        files.push_back(f);
    }
    std::atomic<int> par_ok{0};
    std::vector<std::thread> workers;
    for (const auto& f : files) {
        workers.emplace_back([&, f]() {
            Config lc;
            lc.max_threads = 1;
            if (convert_file(f, f, lc)) ++par_ok;
        });
    }
    for (auto& w : workers) w.join();
    CHECK(par_ok == 8);

    // 6e: O(N log N) ISOBMFF scalability (2,000 chunks + 500 free boxes inside moov)
    {
        std::vector<std::vector<uint8_t>> samples;
        std::vector<uint8_t> sps, pps;
        (void)build_torture_annexb(&samples, &sps, &pps);

        std::vector<uint8_t> mdat_p;
        std::vector<uint64_t> rel_offs;
        std::vector<uint32_t> szs;
        for (int i = 0; i < 2000; ++i) {
            rel_offs.push_back(mdat_p.size());
            const auto& s = samples[static_cast<std::size_t>(i) % samples.size()];
            szs.push_back(static_cast<uint32_t>(s.size()));
            append_vec(mdat_p, s);
        }
        // note: reuse frame 0 (IDR) so all 2000 samples are valid standalone IDR frames!
        mdat_p.clear();
        rel_offs.clear();
        szs.clear();
        for (int i = 0; i < 2000; ++i) {
            rel_offs.push_back(mdat_p.size());
            szs.push_back(static_cast<uint32_t>(samples[0].size()));
            append_vec(mdat_p, samples[0]);
        }

        auto ftyp = make_box("ftyp", {'i','s','o','m', 0,0,2,0, 'i','s','o','m','a','v','c','1'});
        auto make_scale_moov = [&](uint64_t mdat_off) {
            std::vector<uint8_t> avc1_p(kVisualSampleEntryHeaderBytes - 8u, 0u);
            append_vec(avc1_p, make_box("avcC", make_avcc_payload(sps, pps)));
            std::vector<uint8_t> stsd_p(8u, 0u);
            write_be32(stsd_p.data() + 4, 1u);
            append_vec(stsd_p, make_box("avc1", avc1_p));

            std::vector<uint8_t> stsz_p(12u + szs.size() * 4u, 0u);
            write_be32(stsz_p.data() + 8, static_cast<uint32_t>(szs.size()));
            for (std::size_t i = 0; i < szs.size(); ++i) write_be32(stsz_p.data() + 12u + i * 4u, szs[i]);

            std::vector<uint8_t> stsc_p(20u, 0u);
            write_be32(stsc_p.data() + 4, 1u);
            write_be32(stsc_p.data() + 8, 1u);
            write_be32(stsc_p.data() + 12, 1u);
            write_be32(stsc_p.data() + 16, 1u);

            std::vector<uint8_t> stco_p(8u + rel_offs.size() * 4u, 0u);
            write_be32(stco_p.data() + 4, static_cast<uint32_t>(rel_offs.size()));
            for (std::size_t i = 0; i < rel_offs.size(); ++i) {
                write_be32(stco_p.data() + 8u + i * 4u, static_cast<uint32_t>(mdat_off + rel_offs[i]));
            }

            std::vector<uint8_t> stbl_p;
            append_vec(stbl_p, make_box("stsd", stsd_p));
            append_vec(stbl_p, make_box("stsz", stsz_p));
            append_vec(stbl_p, make_box("stsc", stsc_p));
            append_vec(stbl_p, make_box("stco", stco_p));
            std::vector<uint8_t> hdlr_p(24u, 0u);
            std::memcpy(hdlr_p.data() + 8, "vide", 4);
            std::vector<uint8_t> mdia_p;
            append_vec(mdia_p, make_box("hdlr", hdlr_p));
            append_vec(mdia_p, make_box("minf", make_box("stbl", stbl_p)));
            std::vector<uint8_t> moov_p;
            for (int f = 0; f < 500; ++f) append_vec(moov_p, make_box("free", {}));
            append_vec(moov_p, make_box("trak", make_box("mdia", mdia_p)));
            return make_box("moov", moov_p);
        };

        auto dummy = make_scale_moov(0u);
        std::vector<uint8_t> mp4;
        append_vec(mp4, ftyp);
        append_vec(mp4, make_scale_moov(ftyp.size() + dummy.size() + 8u));
        append_vec(mp4, make_box("mdat", mdat_p));

        auto p_in = dir / "scale_in.mp4";
        auto p_out = dir / "scale_out.mp4";
        write_all(p_in, mp4);

        const auto t0 = std::chrono::steady_clock::now();
        Stats sst;
        Config scfg;
        scfg.verify = false;
        CHECK(convert_file(p_in, p_out, scfg, &sst));
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        CHECK(sst.slices_converted == 4000u);
        CHECK(sst.mp4_padding_saved_bytes == 500u * 8u);
        std::printf("  [scale] 2000 chunks + 500 free boxes (4000 slices) in %lld ms\n",
                    static_cast<long long>(ms));
    }

    // 6f: verify_annexb_equal & verify_equal with Config / external parallel_for and deterministic error order
    {
        auto build_mutated_cabac = [](const std::vector<uint8_t>& cavlc_stream,
                                      const std::vector<std::size_t>& slice_indices,
                                      std::vector<uint8_t>* out_sps = nullptr,
                                      std::vector<uint8_t>* out_pps = nullptr,
                                      std::vector<std::vector<uint8_t>>* out_samples = nullptr) {
            std::vector<AnnexBNal> nals;
            std::string err;
            CHECK(parse_annexb_nals(cavlc_stream.data(), cavlc_stream.size(), nals, err));
            std::array<Sps, 32> sps_tab{};
            std::array<Pps, 256> pps_tab{};
            std::size_t vcl_idx = 0;
            std::vector<uint8_t> mutated;
            std::vector<uint8_t> cur_sample;
            auto flush_sample = [&]() {
                if (out_samples && !cur_sample.empty()) {
                    out_samples->push_back(std::move(cur_sample));
                    cur_sample.clear();
                }
            };
            for (const auto& nal : nals) {
                std::vector<uint8_t> payload(cavlc_stream.data() + nal.payload_off,
                                             cavlc_stream.data() + nal.payload_off + nal.payload_len);
                const uint8_t nt = nal.nal_type();
                if (nt == 7u) {
                    std::vector<uint8_t> rbsp, new_rbsp, new_ebsp;
                    Sps sps;
                    CHECK(ebsp_to_rbsp(payload.data() + 1u, payload.size() - 1u, rbsp, err));
                    CHECK(parse_sps(rbsp.data(), rbsp.size(), sps, err));
                    sps_tab[sps.sps_id] = sps;
                    CHECK(rewrite_sps_for_cabac(rbsp.data(), rbsp.size(), sps, new_rbsp));
                    rbsp_to_ebsp(new_rbsp.data(), new_rbsp.size(), new_ebsp);
                    payload.resize(1u + new_ebsp.size());
                    std::memcpy(payload.data() + 1u, new_ebsp.data(), new_ebsp.size());
                    if (out_sps) *out_sps = payload;
                } else if (nt == 8u) {
                    std::vector<uint8_t> rbsp, new_rbsp, new_ebsp;
                    Pps pps;
                    CHECK(ebsp_to_rbsp(payload.data() + 1u, payload.size() - 1u, rbsp, err));
                    CHECK(parse_pps(rbsp.data(), rbsp.size(), pps, err));
                    pps_tab[pps.pps_id] = pps;
                    CHECK(rewrite_pps_for_cabac(rbsp.data(), rbsp.size(), pps, new_rbsp));
                    rbsp_to_ebsp(new_rbsp.data(), new_rbsp.size(), new_ebsp);
                    payload.resize(1u + new_ebsp.size());
                    std::memcpy(payload.data() + 1u, new_ebsp.data(), new_ebsp.size());
                    if (out_pps) *out_pps = payload;
                } else if (nt == 6u) {
                    if (out_samples && cur_sample.empty()) {
                        uint8_t lb[4];
                        write_be32(lb, static_cast<uint32_t>(payload.size()));
                        cur_sample.insert(cur_sample.end(), lb, lb + 4);
                        append_vec(cur_sample, payload);
                    }
                } else if (nt == 1u || nt == 5u) {
                    std::vector<uint8_t> rbsp;
                    SliceHeader sh;
                    SliceData sd;
                    const Sps* asps = nullptr;
                    const Pps* apps = nullptr;
                    CHECK(ebsp_to_rbsp(payload.data() + 1u, payload.size() - 1u, rbsp, err));
                    CHECK(parse_slice_header(rbsp.data(), rbsp.size(), payload[0],
                                             sps_tab.data(), pps_tab.data(),
                                             sh, asps, apps, err));
                    CHECK(decode_cavlc_slice(rbsp.data(), rbsp.size(), *asps, sh, sd, err));
                    const bool want = std::find(slice_indices.begin(), slice_indices.end(), vcl_idx) !=
                                      slice_indices.end();
                    if (want) {
                        if (!sd.mvds.empty()) sd.mvds[0][0] += 1;
                        else if (!sd.pcm_bytes.empty()) sd.pcm_bytes[0] ^= 1u;
                        else sd.mbs[0].intra_chroma_pred_mode ^= 1u;
                    }
                    std::vector<uint8_t> new_nal;
                    CHECK(encode_cabac_slice_nal(rbsp.data(), rbsp.size(), payload[0],
                                                 *asps, sh, sd, 0u, new_nal, err));
                    payload = std::move(new_nal);
                    // build_torture_annexb puts slices 0+1 in sample 0, then 2, 3, 4 each in its own sample
                    if (out_samples) {
                        if (vcl_idx == 2u || vcl_idx == 3u || vcl_idx == 4u) flush_sample();
                        uint8_t lb[4];
                        write_be32(lb, static_cast<uint32_t>(payload.size()));
                        cur_sample.insert(cur_sample.end(), lb, lb + 4);
                        append_vec(cur_sample, payload);
                    }
                    ++vcl_idx;
                }
                mutated.insert(mutated.end(), {0u, 0u, 0u, 1u});
                append_vec(mutated, payload);
            }
            flush_sample();
            return mutated;
        };

        auto make_verify_cfg = [&](bool use_threads, bool reverse_order,
                                   std::atomic<int>& calls, std::atomic<bool>& bad_tid,
                                   std::vector<std::string>& msgs) {
            Config vc;
            vc.max_threads = 1u;
            if (use_threads) {
                vc.parallel_for = [&, reverse_order](std::size_t n, const std::function<void(std::size_t)>& body) {
                    ++calls;
                    if (reverse_order) {
                        // run strictly in reverse order on a worker thread so later failing slices finish first
                        std::thread t([&]() {
                            for (std::size_t i = n; i-- > 0;) body(i);
                        });
                        t.join();
                    } else {
                        std::vector<std::thread> ts;
                        ts.reserve(n);
                        for (std::size_t i = n; i-- > 0;) {
                            ts.emplace_back([&, i]() { body(i); });
                        }
                        for (auto& t : ts) t.join();
                    }
                };
            }
            vc.on_message = [&, main_tid](MessageLevel, std::string_view text) {
                if (std::this_thread::get_id() != main_tid) bad_tid = true;
                msgs.emplace_back(text);
            };
            return vc;
        };

        // Annex-B buffer + file verification with external parallel_for
        const auto p_h264_in = dir / "vpar_in.h264";
        const auto p_h264_out = dir / "vpar_out.h264";
        const auto p_h264_mut1 = dir / "vpar_mut1.h264";
        const auto p_h264_mut2 = dir / "vpar_mut2.h264";
        write_all(p_h264_in, annexb);
        write_all(p_h264_out, out);
        const auto mut_one = build_mutated_cabac(annexb, {2u});
        const auto mut_two = build_mutated_cabac(annexb, {1u, 3u});
        write_all(p_h264_mut1, mut_one);
        write_all(p_h264_mut2, mut_two);

        {
            std::atomic<int> calls{0};
            std::atomic<bool> bad_tid{false};
            std::vector<std::string> msgs;
            Config vc = make_verify_cfg(true, false, calls, bad_tid, msgs);
            CHECK(verify_annexb_equal(annexb.data(), annexb.size(), out.data(), out.size(), vc));
            CHECK(calls.load() > 0 && !bad_tid.load() && msgs.empty());

            calls = 0;
            CHECK(verify_equal(p_h264_in, p_h264_out, vc));
            CHECK(calls.load() > 0 && !bad_tid.load() && msgs.empty());

            // legacy MessageSink overload still compiles and succeeds
            CHECK(verify_annexb_equal(annexb.data(), annexb.size(), out.data(), out.size(),
                                      [](MessageLevel, std::string_view) {}));
            CHECK(verify_equal(p_h264_in, p_h264_out, [](MessageLevel, std::string_view) {}));
        }

        // Single and multiple mutated slices: parallel_for (concurrent & reversed) matches serial error exactly
        for (const auto& [mut_buf, mut_path, expected_slice] : {
                 std::tuple<const std::vector<uint8_t>*, std::filesystem::path, std::string>{&mut_one, p_h264_mut1, "#2"},
                 std::tuple<const std::vector<uint8_t>*, std::filesystem::path, std::string>{&mut_two, p_h264_mut2, "#1"}}) {
            std::atomic<int> scalls{0};
            std::atomic<bool> sbad{false};
            std::vector<std::string> smsg_buf, smsg_file;
            Config sc_buf = make_verify_cfg(false, false, scalls, sbad, smsg_buf);
            CHECK(!verify_annexb_equal(annexb.data(), annexb.size(), mut_buf->data(), mut_buf->size(), sc_buf));
            CHECK(smsg_buf.size() == 1u && smsg_buf[0].find(expected_slice) != std::string::npos);

            Config sc_file = make_verify_cfg(false, false, scalls, sbad, smsg_file);
            CHECK(!verify_equal(p_h264_in, mut_path, sc_file));
            CHECK(smsg_file == smsg_buf);

            for (const bool rev : {false, true}) {
                std::atomic<int> pcalls{0};
                std::atomic<bool> pbad{false};
                std::vector<std::string> pmsg_buf, pmsg_file;
                Config pc_buf = make_verify_cfg(true, rev, pcalls, pbad, pmsg_buf);
                CHECK(!verify_annexb_equal(annexb.data(), annexb.size(), mut_buf->data(), mut_buf->size(), pc_buf));
                CHECK(pcalls.load() > 0 && !pbad.load() && pmsg_buf == smsg_buf);

                pcalls = 0;
                Config pc_file = make_verify_cfg(true, rev, pcalls, pbad, pmsg_file);
                CHECK(!verify_equal(p_h264_in, mut_path, pc_file));
                CHECK(pcalls.load() > 0 && !pbad.load() && pmsg_file == smsg_file);
            }
        }

        // ISOBMFF verification with external parallel_for (valid + mutated samples #1 and #3)
        std::vector<std::vector<uint8_t>> mp4_samples;
        std::vector<uint8_t> mp4_sps, mp4_pps;
        (void)build_torture_annexb(&mp4_samples, &mp4_sps, &mp4_pps);
        IsoBuildOpts o;
        o.add_padding = false;
        const auto mp4_in_bytes = build_test_mp4(mp4_sps, mp4_pps, mp4_samples, o);
        const auto p_mp4_in = dir / "vpar_in.mp4";
        const auto p_mp4_out = dir / "vpar_out.mp4";
        const auto p_mp4_mut = dir / "vpar_mut.mp4";
        write_all(p_mp4_in, mp4_in_bytes);
        Config conv_cfg;
        conv_cfg.only_if_smaller = false;
        CHECK(convert_file(p_mp4_in, p_mp4_out, conv_cfg));

        std::vector<uint8_t> cabac_sps, cabac_pps;
        std::vector<std::vector<uint8_t>> mut_mp4_samples;
        (void)build_mutated_cabac(annexb, {2u, 4u}, &cabac_sps, &cabac_pps, &mut_mp4_samples);
        CHECK(mut_mp4_samples.size() == mp4_samples.size());
        write_all(p_mp4_mut, build_test_mp4(cabac_sps, cabac_pps, mut_mp4_samples, o));

        {
            std::atomic<int> calls{0};
            std::atomic<bool> bad_tid{false};
            std::vector<std::string> msgs;
            Config vc = make_verify_cfg(true, false, calls, bad_tid, msgs);
            CHECK(verify_equal(p_mp4_in, p_mp4_out, vc));
            CHECK(calls.load() > 0 && !bad_tid.load() && msgs.empty());

            std::atomic<int> scalls{0};
            std::atomic<bool> sbad{false};
            std::vector<std::string> smsg;
            Config sc = make_verify_cfg(false, false, scalls, sbad, smsg);
            CHECK(!verify_equal(p_mp4_in, p_mp4_mut, sc));
            CHECK(smsg.size() == 1u && smsg[0].find("sample #1") != std::string::npos);

            for (const bool rev : {false, true}) {
                std::atomic<int> pcalls{0};
                std::atomic<bool> pbad{false};
                std::vector<std::string> pmsg;
                Config pc = make_verify_cfg(true, rev, pcalls, pbad, pmsg);
                CHECK(!verify_equal(p_mp4_in, p_mp4_mut, pc));
                CHECK(pcalls.load() > 0 && !pbad.load() && pmsg == smsg);
            }
        }
    }

    std::filesystem::remove_all(dir);
}

void suite7_review_regressions() {
    auto dir = make_temp_dir("rev");
    std::vector<std::vector<uint8_t>> base_samples;
    std::vector<uint8_t> base_sps, base_pps;
    auto base_annexb = build_torture_annexb(&base_samples, &base_sps, &base_pps);

    Config force_cfg;
    force_cfg.only_if_smaller = false;
    force_cfg.max_threads = 2;
    force_cfg.on_message = [](MessageLevel, std::string_view) {};

    // R1: SPS/PPS ending with 1 or 2 trailing zero bytes in avcC and Annex-B
    {
        for (std::size_t nzeros : {std::size_t{1}, std::size_t{2}}) {
            auto pps_z = base_pps;
            pps_z.insert(pps_z.end(), nzeros, 0u);
            auto sps_z = base_sps;
            sps_z.push_back(0u);
            IsoBuildOpts o;
            o.add_padding = false;
            auto mp4 = build_test_mp4(sps_z, pps_z, base_samples, o);
            auto p_in = dir / ("r1_in_" + std::to_string(nzeros) + ".mp4");
            auto p_out = dir / ("r1_out_" + std::to_string(nzeros) + ".mp4");
            write_all(p_in, mp4);
            Stats st;
            CHECK(convert_file(p_in, p_out, force_cfg, &st));
            CHECK(st.modified);
            CHECK(verify_equal(p_in, p_out, [](MessageLevel, std::string_view) {}));
            // verify output avcC PPS does not end in 0x00 or 0x03
            auto out_bytes = read_all(p_out);
            std::size_t avcc_pos = 0;
            for (std::size_t i = 4; i + 4 <= out_bytes.size(); ++i) {
                if (std::memcmp(out_bytes.data() + i, "avcC", 4) == 0) { avcc_pos = i; break; }
            }
            CHECK(avcc_pos >= 4u);
            if (avcc_pos >= 4u) {
                const uint32_t avcc_sz = read_be32(out_bytes.data() + avcc_pos - 4u);
                const uint8_t last_b = out_bytes[avcc_pos - 4u + avcc_sz - 1u];
                CHECK(last_b != 0x00u && last_b != 0x03u);
            }
        }
    }

    // R2: Out-of-order chunks with changing in-band PPS (pic_init_qp_minus26 changes)
    {
        auto make_pps_qp = [](int32_t init_qp_m26) {
            SynthBW bw;
            bw.ue(0u); bw.ue(0u);
            bw.u(0u, 1); bw.u(0u, 1); bw.ue(0u);
            bw.ue(0u); bw.ue(0u);
            bw.u(0u, 1); bw.u(0u, 2);
            bw.se(init_qp_m26); bw.se(0); bw.se(0);
            bw.u(0u, 1); bw.u(0u, 1); bw.u(0u, 1);
            bw.rbsp_trailing();
            return bw.to_nal_payload(0x68u);
        };
        auto make_i_frame = [&](uint32_t frame_num, uint32_t idr_id, int32_t coeff) {
            SynthBW bw;
            bw.ue(0u); bw.ue(7u); bw.ue(0u);
            bw.u(frame_num, 4); bw.ue(idr_id); bw.u(0u, 4);
            bw.u(0u, 1); bw.u(0u, 1); bw.se(0);
            for (uint32_t k = 0; k < 30u; ++k) {
                bw.ue(3u); bw.ue(0u); bw.se((k & 1u) ? 2 : -2);
                write_cavlc_single_coeff(bw, coeff + static_cast<int32_t>(k & 3u), 0);
            }
            bw.rbsp_trailing();
            return bw.to_nal_payload(0x65u);
        };
        auto make_p_frame = [&](uint32_t frame_num, uint32_t poc, int32_t mvx) {
            SynthBW bw;
            bw.ue(0u); bw.ue(5u); bw.ue(0u);
            bw.u(frame_num, 4); bw.u(poc, 4);
            bw.u(0u, 1); bw.u(0u, 1); bw.u(0u, 1); bw.se(0);
            for (uint32_t k = 0; k < 10u; ++k) {
                bw.ue(0u); bw.ue(1u); // P_16x8
                bw.se(mvx + static_cast<int32_t>(k)); bw.se(-3);
                bw.se(-mvx); bw.se(4);
                bw.ue(0u);
            }
            bw.ue(20u); // skip remaining
            bw.rbsp_trailing();
            return bw.to_nal_payload(0x41u);
        };
        auto pack_avcc_sample = [](const std::vector<std::vector<uint8_t>>& nals) {
            std::vector<uint8_t> s;
            for (const auto& n : nals) {
                uint8_t lb[4];
                write_be32(lb, static_cast<uint32_t>(n.size()));
                s.insert(s.end(), lb, lb + 4);
                s.insert(s.end(), n.begin(), n.end());
            }
            return s;
        };
        auto pps_a = make_pps_qp(-6);
        auto pps_b = make_pps_qp(16);
        // Sample 0 sets pps_a, Sample 1 uses pps_a, Sample 2 sets pps_b, Sample 3 uses pps_b
        auto s0 = pack_avcc_sample({base_sps, pps_a, make_i_frame(0u, 0u, 15)});
        auto s1 = pack_avcc_sample({make_p_frame(1u, 2u, 7)});
        auto s2 = pack_avcc_sample({base_sps, pps_b, make_i_frame(0u, 1u, -12)});
        auto s3 = pack_avcc_sample({make_p_frame(1u, 2u, -9)});

        // Store in mdat in OUT-OF-ORDER layout: s0, s2, s3, s1 (so s2's pps_b precedes s1 in file order!)
        std::vector<uint8_t> mdat_p;
        const uint64_t off0 = mdat_p.size(); append_vec(mdat_p, s0);
        const uint64_t off2 = mdat_p.size(); append_vec(mdat_p, s2);
        const uint64_t off3 = mdat_p.size(); append_vec(mdat_p, s3);
        const uint64_t off1 = mdat_p.size(); append_vec(mdat_p, s1);
        const std::vector<uint64_t> rel_offs = {off0, off1, off2, off3};
        const std::vector<uint32_t> szs = {
            static_cast<uint32_t>(s0.size()), static_cast<uint32_t>(s1.size()),
            static_cast<uint32_t>(s2.size()), static_cast<uint32_t>(s3.size())
        };

        auto ftyp = make_box("ftyp", {'i','s','o','m', 0,0,2,0, 'i','s','o','m','a','v','c','1'});
        auto mdat = make_box("mdat", mdat_p);
        const uint64_t mdat_pay_off = ftyp.size() + 8u;
        std::vector<uint8_t> avc1_p(kVisualSampleEntryHeaderBytes - 8u, 0u);
        append_vec(avc1_p, make_box("avcC", make_avcc_payload(base_sps, pps_a)));
        std::vector<uint8_t> stsd_p(8u, 0u);
        write_be32(stsd_p.data() + 4, 1u);
        append_vec(stsd_p, make_box("avc1", avc1_p));
        std::vector<uint8_t> stsz_p(12u + szs.size() * 4u, 0u);
        write_be32(stsz_p.data() + 8, static_cast<uint32_t>(szs.size()));
        for (std::size_t i = 0; i < szs.size(); ++i) write_be32(stsz_p.data() + 12u + i * 4u, szs[i]);
        std::vector<uint8_t> stsc_p(20u, 0u);
        write_be32(stsc_p.data() + 4, 1u); write_be32(stsc_p.data() + 8, 1u);
        write_be32(stsc_p.data() + 12, 1u); write_be32(stsc_p.data() + 16, 1u);
        std::vector<uint8_t> stco_p(8u + rel_offs.size() * 4u, 0u);
        write_be32(stco_p.data() + 4, static_cast<uint32_t>(rel_offs.size()));
        for (std::size_t i = 0; i < rel_offs.size(); ++i) {
            write_be32(stco_p.data() + 8u + i * 4u, static_cast<uint32_t>(mdat_pay_off + rel_offs[i]));
        }
        std::vector<uint8_t> stbl_p;
        append_vec(stbl_p, make_box("stsd", stsd_p));
        append_vec(stbl_p, make_box("stsz", stsz_p));
        append_vec(stbl_p, make_box("stsc", stsc_p));
        append_vec(stbl_p, make_box("stco", stco_p));
        std::vector<uint8_t> hdlr_p(24u, 0u); std::memcpy(hdlr_p.data() + 8, "vide", 4);
        std::vector<uint8_t> mdia_p;
        append_vec(mdia_p, make_box("hdlr", hdlr_p));
        append_vec(mdia_p, make_box("minf", make_box("stbl", stbl_p)));
        auto moov = make_box("moov", make_box("trak", make_box("mdia", mdia_p)));
        std::vector<uint8_t> mp4;
        append_vec(mp4, ftyp); append_vec(mp4, mdat); append_vec(mp4, moov);

        auto p_in = dir / "r2_ooo_in.mp4";
        auto p_out = dir / "r2_ooo_out.mp4";
        write_all(p_in, mp4);
        Stats st;
        CHECK(convert_file(p_in, p_out, force_cfg, &st));
        CHECK(st.modified);
        CHECK(verify_equal(p_in, p_out, [](MessageLevel, std::string_view) {}));
    }

    // R3: Non-zero free/skip/wide boxes preserved (top-level and inside moov) and checked by --verify
    {
        IsoBuildOpts o;
        o.moov_first = false;
        o.add_padding = true; // adds all-zero free boxes that SHOULD be stripped
        auto mp4 = build_test_mp4(base_sps, base_pps, base_samples, o);
        const std::string moov_meta = "CAM_MOOV_META_99";
        auto moov_free = make_box("free", std::vector<uint8_t>(moov_meta.begin(), moov_meta.end()));
        // inject non-zero free inside moov
        std::size_t moov_off = 0;
        for (std::size_t i = 4; i + 4 <= mp4.size(); ++i) {
            if (std::memcmp(mp4.data() + i, "moov", 4) == 0) { moov_off = i - 4u; break; }
        }
        const uint32_t old_moov_sz = read_be32(mp4.data() + moov_off);
        write_be32(mp4.data() + moov_off, old_moov_sz + static_cast<uint32_t>(moov_free.size()));
        mp4.insert(mp4.begin() + static_cast<std::ptrdiff_t>(moov_off + old_moov_sz),
                   moov_free.begin(), moov_free.end());

        const std::string gps_log = "$GPRMC,120000.00,A,4530.0000,N,00912.0000,E*00\r\n";
        std::vector<uint8_t> gps_free = make_box("free", std::vector<uint8_t>(gps_log.begin(), gps_log.end()));
        append_vec(mp4, gps_free);

        auto p_in = dir / "r3_gps_free_in.mp4";
        auto p_out = dir / "r3_gps_free_out.mp4";
        write_all(p_in, mp4);
        Stats st;
        CHECK(convert_file(p_in, p_out, force_cfg, &st));
        CHECK(st.modified);
        auto out_bytes = read_all(p_out);
        const bool has_gps = std::search(out_bytes.begin(), out_bytes.end(),
                                         gps_log.begin(), gps_log.end()) != out_bytes.end();
        const bool has_moov_meta = std::search(out_bytes.begin(), out_bytes.end(),
                                               moov_meta.begin(), moov_meta.end()) != out_bytes.end();
        CHECK(has_gps);
        CHECK(has_moov_meta);
        CHECK(verify_equal(p_in, p_out, [](MessageLevel, std::string_view) {}));

        // --verify must FAIL if non-zero free box is dropped
        if (out_bytes.size() > gps_free.size() && has_gps) {
            auto stripped = out_bytes;
            stripped.resize(stripped.size() - gps_free.size());
            auto p_stripped = dir / "r3_stripped.mp4";
            write_all(p_stripped, stripped);
            CHECK(!verify_equal(p_in, p_stripped, [](MessageLevel, std::string_view) {}));
        }
    }

    // R4: Novatek moov/'gps ' offset table refused cleanly (and rejected by --verify if shifted)
    {
        IsoBuildOpts o;
        o.moov_first = false;
        o.add_padding = false;
        auto mp4 = build_test_mp4(base_sps, base_pps, base_samples, o);
        // inject a moov/'gps ' child box at end of moov
        std::size_t moov_off = 0;
        for (std::size_t i = 4; i + 4 <= mp4.size(); ++i) {
            if (std::memcmp(mp4.data() + i, "moov", 4) == 0) { moov_off = i - 4u; break; }
        }
        auto gps_box = make_box("gps ", std::vector<uint8_t>(16u, 0x01u));
        const uint32_t old_moov_sz = read_be32(mp4.data() + moov_off);
        write_be32(mp4.data() + moov_off, old_moov_sz + static_cast<uint32_t>(gps_box.size()));
        mp4.insert(mp4.begin() + static_cast<std::ptrdiff_t>(moov_off + old_moov_sz),
                   gps_box.begin(), gps_box.end());

        auto p_in = dir / "r4_gps_box.mp4";
        write_all(p_in, mp4);
        CHECK(!convert_file(p_in, p_in, force_cfg));
        CHECK(read_all(p_in) == mp4);
    }

    // R5: Apple .mov avc1 sample entry ending with 4-byte zero terminator
    {
        IsoBuildOpts o;
        o.moov_first = false;
        o.add_padding = false;
        auto mp4 = build_test_mp4(base_sps, base_pps, base_samples, o);
        // find avc1 box inside moov and append 4 zero bytes, bumping avc1, stsd, stbl, minf, mdia, trak, moov
        auto bump_chain = [&](std::vector<uint8_t>& buf, const char* target_tag,
                              const std::vector<uint8_t>& extra) {
            auto find_child = [&](std::size_t s, std::size_t e, const char* tag) -> std::pair<std::size_t, std::size_t> {
                std::size_t p = s;
                while (p + 8u <= e) {
                    const uint32_t sz = read_be32(buf.data() + p);
                    if (std::memcmp(buf.data() + p + 4u, tag, 4) == 0) return {p, sz};
                    p += sz;
                }
                return {0, 0};
            };
            const auto moov = find_child(0, buf.size(), "moov");
            const auto trak = find_child(moov.first + 8u, moov.first + moov.second, "trak");
            const auto mdia = find_child(trak.first + 8u, trak.first + trak.second, "mdia");
            const auto minf = find_child(mdia.first + 8u, mdia.first + mdia.second, "minf");
            const auto stbl = find_child(minf.first + 8u, minf.first + minf.second, "stbl");
            const auto stsd = find_child(stbl.first + 8u, stbl.first + stbl.second, "stsd");
            const auto avc1 = find_child(stsd.first + 16u, stsd.first + stsd.second, target_tag);
            const std::size_t ins = avc1.first + avc1.second;
            buf.insert(buf.begin() + static_cast<std::ptrdiff_t>(ins), extra.begin(), extra.end());
            const uint32_t add = static_cast<uint32_t>(extra.size());
            for (auto [p, sz] : {moov, trak, mdia, minf, stbl, stsd, avc1}) {
                write_be32(buf.data() + p, static_cast<uint32_t>(sz) + add);
            }
        };
        bump_chain(mp4, "avc1", {0u, 0u, 0u, 0u});
        auto p_in = dir / "r5_qtterm.mov";
        auto p_out = dir / "r5_qtterm_out.mov";
        write_all(p_in, mp4);
        Stats st;
        CHECK(convert_file(p_in, p_out, force_cfg, &st));
        CHECK(st.modified && st.slices_converted == 5u);
        CHECK(verify_equal(p_in, p_out, [](MessageLevel, std::string_view) {}));
    }

    // R6: AVCC slice NAL ending with 4 trailing zero bytes (00 00 00 00)
    {
        auto samples_z = base_samples;
        // append 4 zero bytes to the last NAL of sample 1 (a single-NAL P-slice sample)
        const uint32_t orig_nl = read_be32(samples_z[1].data());
        write_be32(samples_z[1].data(), orig_nl + 4u);
        samples_z[1].insert(samples_z[1].end(), {0u, 0u, 0u, 0u});
        IsoBuildOpts o;
        o.add_padding = false;
        auto mp4 = build_test_mp4(base_sps, base_pps, samples_z, o);
        auto p_in = dir / "r6_zeros_in.mp4";
        auto p_out = dir / "r6_zeros_out.mp4";
        write_all(p_in, mp4);
        Stats st;
        CHECK(convert_file(p_in, p_out, force_cfg, &st));
        CHECK(st.modified && st.slices_converted == 5u);
        CHECK(verify_equal(p_in, p_out, [](MessageLevel, std::string_view) {}));
    }

    // R7: Default Config::only_if_smaller == true leaves growing streams untouched
    {
        Config def_cfg;
        CHECK(def_cfg.only_if_smaller);
        def_cfg.on_message = [](MessageLevel, std::string_view) {};
        // tiny 1-MB I-slice with I_PCM + 1-byte overhead grows in CABAC
        auto sps1 = build_sps_nal(1u, 1u);
        auto pps1 = build_pps_nal(false);
        SynthBW bw;
        bw.ue(0u); bw.ue(7u); bw.ue(0u);
        bw.u(0u, 4); bw.ue(0u); bw.u(0u, 4);
        bw.u(0u, 1); bw.u(0u, 1); bw.se(0);
        bw.ue(3u); bw.ue(0u); bw.se(0);
        write_cavlc_single_coeff(bw, 10, 0);
        bw.rbsp_trailing();
        auto sl1 = bw.to_nal_payload(0x65u);
        std::vector<uint8_t> tiny_h264;
        for (const auto& n : {sps1, pps1, sl1}) {
            tiny_h264.insert(tiny_h264.end(), {0, 0, 0, 1});
            tiny_h264.insert(tiny_h264.end(), n.begin(), n.end());
        }
        std::vector<uint8_t> out_def, out_force;
        Stats st_def, st_force;
        CHECK(convert_annexb_buffer(tiny_h264.data(), tiny_h264.size(), out_force, force_cfg, &st_force));
        CHECK(st_force.modified && out_force.size() >= tiny_h264.size());
        CHECK(convert_annexb_buffer(tiny_h264.data(), tiny_h264.size(), out_def, def_cfg, &st_def));
        CHECK(!st_def.modified && out_def == tiny_h264);
    }

    // R8: In-place safety: multiple hard links & read-only (0444) files refused; separate output still allowed
#ifndef _WIN32
    {
        auto hl1 = dir / "r8_hl1.h264";
        auto hl2 = dir / "r8_hl2.h264";
        auto hl_out = dir / "r8_hl_out.h264";
        write_all(hl1, base_annexb);
        CHECK(::link(hl1.c_str(), hl2.c_str()) == 0);
        struct stat s1_before{}, s2_before{};
        CHECK(::stat(hl1.c_str(), &s1_before) == 0 && ::stat(hl2.c_str(), &s2_before) == 0);
        CHECK(!convert_file(hl1, hl1, force_cfg));
        struct stat s1_after{}, s2_after{};
        CHECK(::stat(hl1.c_str(), &s1_after) == 0 && ::stat(hl2.c_str(), &s2_after) == 0);
        CHECK(s1_after.st_ino == s2_after.st_ino && s1_after.st_nlink == 2);
        CHECK(read_all(hl1) == base_annexb);
        // writing to a DIFFERENT output path must still succeed
        CHECK(convert_file(hl1, hl_out, force_cfg));

        auto ro = dir / "r8_ro.h264";
        auto ro_out = dir / "r8_ro_out.h264";
        write_all(ro, base_annexb);
        CHECK(::chmod(ro.c_str(), 0444) == 0);
        CHECK(!convert_file(ro, ro, force_cfg));
        CHECK(read_all(ro) == base_annexb);
        // reading read-only input to a different output path must still succeed
        CHECK(convert_file(ro, ro_out, force_cfg));
        (void)::chmod(ro.c_str(), 0644);
    }
#endif

    // R9: C2PA manifest uuid box refused cleanly
    {
        IsoBuildOpts o;
        o.add_padding = false;
        auto mp4 = build_test_mp4(base_sps, base_pps, base_samples, o);
        const std::vector<uint8_t> c2pa_payload = {
            0xd8u, 0xfeu, 0xc3u, 0xd6u, 0x1bu, 0x0eu, 0x48u, 0x3cu,
            0x92u, 0x97u, 0x58u, 0x28u, 0x87u, 0x7eu, 0xc4u, 0x81u,
            0x00u, 0x00u, 0x00u, 0x08u, 'j', 'u', 'm', 'd'
        };
        append_vec(mp4, make_box("uuid", c2pa_payload));
        auto p_in = dir / "r9_c2pa.mp4";
        write_all(p_in, mp4);
        CHECK(!convert_file(p_in, p_in, force_cfg));
        CHECK(read_all(p_in) == mp4);
    }

    // R10: Out-of-order slices within a picture (ASO) refused in Annex-B and MP4
    {
        // Build Frame 0 with slice 1 (first_mb=15) BEFORE slice 0 (first_mb=0)
        std::vector<AnnexBNal> nals;
        std::string err;
        CHECK(parse_annexb_nals(base_annexb.data(), base_annexb.size(), nals, err));
        std::size_t idr0 = nals.size(), idr1 = nals.size();
        for (std::size_t i = 0; i < nals.size(); ++i) {
            if (nals[i].nal_type() == 5u) {
                if (idr0 == nals.size()) idr0 = i;
                else if (idr1 == nals.size()) { idr1 = i; break; }
            }
        }
        CHECK(idr0 < nals.size() && idr1 < nals.size());
        std::vector<uint8_t> aso_stream;
        for (std::size_t i = 0; i < nals.size(); ++i) {
            const std::size_t idx = (i == idr0) ? idr1 : ((i == idr1) ? idr0 : i);
            aso_stream.insert(aso_stream.end(), {0, 0, 0, 1});
            aso_stream.insert(aso_stream.end(),
                              base_annexb.data() + nals[idx].payload_off,
                              base_annexb.data() + nals[idx].payload_off + nals[idx].payload_len);
        }
        std::vector<uint8_t> out;
        CHECK(!convert_annexb_buffer(aso_stream.data(), aso_stream.size(), out, force_cfg));

        // Also test ASO where picture DOES start at MB 0, then goes backwards (0 -> 15 -> 15)
        std::vector<uint8_t> aso_back;
        for (std::size_t i = 0; i < nals.size(); ++i) {
            aso_back.insert(aso_back.end(), {0, 0, 0, 1});
            aso_back.insert(aso_back.end(),
                            base_annexb.data() + nals[i].payload_off,
                            base_annexb.data() + nals[i].payload_off + nals[i].payload_len);
            if (i == idr1) {
                // repeat slice 0 (first_mb=0) after slice 1 (first_mb=15) within same picture
                aso_back.insert(aso_back.end(), {0, 0, 0, 1});
                aso_back.insert(aso_back.end(),
                                base_annexb.data() + nals[idr0].payload_off,
                                base_annexb.data() + nals[idr0].payload_off + nals[idr0].payload_len);
            }
        }
        CHECK(!convert_annexb_buffer(aso_back.data(), aso_back.size(), out, force_cfg));

        // Also test ASO inside an ISOBMFF video sample
        std::vector<uint8_t> aso_sample;
        for (const std::size_t idx : {idr1, idr0}) {
            uint8_t lb[4];
            write_be32(lb, static_cast<uint32_t>(nals[idx].payload_len));
            aso_sample.insert(aso_sample.end(), lb, lb + 4);
            aso_sample.insert(aso_sample.end(),
                              base_annexb.data() + nals[idx].payload_off,
                              base_annexb.data() + nals[idx].payload_off + nals[idx].payload_len);
        }
        auto aso_samples = base_samples;
        aso_samples[0] = aso_sample;
        IsoBuildOpts o;
        o.add_padding = false;
        auto mp4 = build_test_mp4(base_sps, base_pps, aso_samples, o);
        auto p_in = dir / "r10_aso.mp4";
        write_all(p_in, mp4);
        CHECK(!convert_file(p_in, p_in, force_cfg));
        CHECK(read_all(p_in) == mp4);
    }

    // R11: subs (Sub-Sample Information Box) inside stbl refused cleanly
    {
        IsoBuildOpts o;
        o.moov_first = false;
        o.add_padding = false;
        auto mp4 = build_test_mp4(base_sps, base_pps, base_samples, o);
        auto find_child = [&](std::size_t s, std::size_t e, const char* tag) -> std::pair<std::size_t, std::size_t> {
            std::size_t p = s;
            while (p + 8u <= e) {
                const uint32_t sz = read_be32(mp4.data() + p);
                if (std::memcmp(mp4.data() + p + 4u, tag, 4) == 0) return {p, sz};
                p += sz;
            }
            return {0, 0};
        };
        const auto moov = find_child(0, mp4.size(), "moov");
        const auto trak = find_child(moov.first + 8u, moov.first + moov.second, "trak");
        const auto mdia = find_child(trak.first + 8u, trak.first + trak.second, "mdia");
        const auto minf = find_child(mdia.first + 8u, mdia.first + mdia.second, "minf");
        const auto stbl = find_child(minf.first + 8u, minf.first + minf.second, "stbl");
        auto subs = make_box("subs", std::vector<uint8_t>(8u, 0u));
        mp4.insert(mp4.begin() + static_cast<std::ptrdiff_t>(stbl.first + stbl.second),
                   subs.begin(), subs.end());
        for (auto [p, sz] : {moov, trak, mdia, minf, stbl}) {
            write_be32(mp4.data() + p, static_cast<uint32_t>(sz + subs.size()));
        }
        auto p_in = dir / "r11_subs.mp4";
        write_all(p_in, mp4);
        CHECK(!convert_file(p_in, p_in, force_cfg));
        CHECK(read_all(p_in) == mp4);
    }

    // R12: avc3 with empty avcC (in-band SPS/PPS only) converts and updates avcC profile
    {
        std::vector<std::vector<uint8_t>> avc3_samples = base_samples;
        // prepend SPS + PPS in-band into sample 0
        std::vector<uint8_t> s0_with_params;
        for (const auto& n : {base_sps, base_pps}) {
            uint8_t lb[4];
            write_be32(lb, static_cast<uint32_t>(n.size()));
            s0_with_params.insert(s0_with_params.end(), lb, lb + 4);
            s0_with_params.insert(s0_with_params.end(), n.begin(), n.end());
        }
        append_vec(s0_with_params, avc3_samples[0]);
        avc3_samples[0] = std::move(s0_with_params);

        std::vector<uint8_t> mdat_p;
        std::vector<uint64_t> rel_offs;
        for (const auto& s : avc3_samples) { rel_offs.push_back(mdat_p.size()); append_vec(mdat_p, s); }
        auto ftyp = make_box("ftyp", {'i','s','o','m', 0,0,2,0, 'i','s','o','m','a','v','c','3'});
        auto mdat = make_box("mdat", mdat_p);
        const uint64_t mdat_pay = ftyp.size() + 8u;
        const std::vector<uint8_t> empty_avcc = {1u, 66u, 0xC0u, 31u, 0xFFu, 0xE0u, 0x00u};
        std::vector<uint8_t> avc3_p(kVisualSampleEntryHeaderBytes - 8u, 0u);
        append_vec(avc3_p, make_box("avcC", empty_avcc));
        std::vector<uint8_t> stsd_p(8u, 0u);
        write_be32(stsd_p.data() + 4, 1u);
        append_vec(stsd_p, make_box("avc3", avc3_p));
        std::vector<uint8_t> stsz_p(12u + avc3_samples.size() * 4u, 0u);
        write_be32(stsz_p.data() + 8, static_cast<uint32_t>(avc3_samples.size()));
        for (std::size_t i = 0; i < avc3_samples.size(); ++i) {
            write_be32(stsz_p.data() + 12u + i * 4u, static_cast<uint32_t>(avc3_samples[i].size()));
        }
        std::vector<uint8_t> stsc_p(20u, 0u);
        write_be32(stsc_p.data() + 4, 1u); write_be32(stsc_p.data() + 8, 1u);
        write_be32(stsc_p.data() + 12, 1u); write_be32(stsc_p.data() + 16, 1u);
        std::vector<uint8_t> stco_p(8u + rel_offs.size() * 4u, 0u);
        write_be32(stco_p.data() + 4, static_cast<uint32_t>(rel_offs.size()));
        for (std::size_t i = 0; i < rel_offs.size(); ++i) {
            write_be32(stco_p.data() + 8u + i * 4u, static_cast<uint32_t>(mdat_pay + rel_offs[i]));
        }
        std::vector<uint8_t> stbl_p;
        append_vec(stbl_p, make_box("stsd", stsd_p));
        append_vec(stbl_p, make_box("stsz", stsz_p));
        append_vec(stbl_p, make_box("stsc", stsc_p));
        append_vec(stbl_p, make_box("stco", stco_p));
        std::vector<uint8_t> hdlr_p(24u, 0u); std::memcpy(hdlr_p.data() + 8, "vide", 4);
        std::vector<uint8_t> mdia_p;
        append_vec(mdia_p, make_box("hdlr", hdlr_p));
        append_vec(mdia_p, make_box("minf", make_box("stbl", stbl_p)));
        auto moov = make_box("moov", make_box("trak", make_box("mdia", mdia_p)));
        std::vector<uint8_t> mp4;
        append_vec(mp4, ftyp); append_vec(mp4, mdat); append_vec(mp4, moov);

        auto p_in = dir / "r12_avc3_in.mp4";
        auto p_out = dir / "r12_avc3_out.mp4";
        write_all(p_in, mp4);
        Stats st;
        CHECK(convert_file(p_in, p_out, force_cfg, &st));
        CHECK(st.modified && st.slices_converted == 5u);
        auto out_bytes = read_all(p_out);
        std::size_t avcc_pos = 0;
        for (std::size_t i = 4; i + 8 <= out_bytes.size(); ++i) {
            if (std::memcmp(out_bytes.data() + i, "avcC", 4) == 0) { avcc_pos = i; break; }
        }
        CHECK(avcc_pos >= 4u && out_bytes[avcc_pos + 5u] == 77u);
        CHECK(verify_equal(p_in, p_out, [](MessageLevel, std::string_view) {}));
    }

    // R13: btrt avgBitrate/maxBitrate updated & VUI HRD warning emitted
    {
        // 13a: btrt inside avc1 with mdhd (timescale=4) and stts (4 samples, delta=1 -> 1.0 s)
        std::vector<uint8_t> mdat_p;
        std::vector<uint64_t> rel_offs;
        for (const auto& s : base_samples) { rel_offs.push_back(mdat_p.size()); append_vec(mdat_p, s); }
        auto ftyp = make_box("ftyp", {'i','s','o','m', 0,0,2,0, 'i','s','o','m','a','v','c','1'});
        auto mdat = make_box("mdat", mdat_p);
        const uint64_t mdat_pay = ftyp.size() + 8u;
        std::vector<uint8_t> btrt_p(12u, 0u);
        write_be32(btrt_p.data() + 0, 0u);
        write_be32(btrt_p.data() + 4, 999999u);
        write_be32(btrt_p.data() + 8, 999999u);
        std::vector<uint8_t> avc1_p(kVisualSampleEntryHeaderBytes - 8u, 0u);
        append_vec(avc1_p, make_box("avcC", make_avcc_payload(base_sps, base_pps)));
        append_vec(avc1_p, make_box("btrt", btrt_p));
        std::vector<uint8_t> stsd_p(8u, 0u);
        write_be32(stsd_p.data() + 4, 1u);
        append_vec(stsd_p, make_box("avc1", avc1_p));
        std::vector<uint8_t> stsz_p(12u + base_samples.size() * 4u, 0u);
        write_be32(stsz_p.data() + 8, static_cast<uint32_t>(base_samples.size()));
        for (std::size_t i = 0; i < base_samples.size(); ++i) {
            write_be32(stsz_p.data() + 12u + i * 4u, static_cast<uint32_t>(base_samples[i].size()));
        }
        std::vector<uint8_t> stts_p(16u, 0u);
        write_be32(stts_p.data() + 4, 1u);
        write_be32(stts_p.data() + 8, static_cast<uint32_t>(base_samples.size()));
        write_be32(stts_p.data() + 12, 1u);
        std::vector<uint8_t> stsc_p(20u, 0u);
        write_be32(stsc_p.data() + 4, 1u); write_be32(stsc_p.data() + 8, 1u);
        write_be32(stsc_p.data() + 12, 1u); write_be32(stsc_p.data() + 16, 1u);
        std::vector<uint8_t> stco_p(8u + rel_offs.size() * 4u, 0u);
        write_be32(stco_p.data() + 4, static_cast<uint32_t>(rel_offs.size()));
        for (std::size_t i = 0; i < rel_offs.size(); ++i) {
            write_be32(stco_p.data() + 8u + i * 4u, static_cast<uint32_t>(mdat_pay + rel_offs[i]));
        }
        std::vector<uint8_t> stbl_p;
        append_vec(stbl_p, make_box("stsd", stsd_p));
        append_vec(stbl_p, make_box("stts", stts_p));
        append_vec(stbl_p, make_box("stsz", stsz_p));
        append_vec(stbl_p, make_box("stsc", stsc_p));
        append_vec(stbl_p, make_box("stco", stco_p));
        std::vector<uint8_t> mdhd_p(24u, 0u); // version 0: creation(4), mod(4), timescale(4), duration(4)
        write_be32(mdhd_p.data() + 12, static_cast<uint32_t>(base_samples.size())); // timescale = 4 -> total dur = 1s
        write_be32(mdhd_p.data() + 16, static_cast<uint32_t>(base_samples.size()));
        std::vector<uint8_t> hdlr_p(24u, 0u); std::memcpy(hdlr_p.data() + 8, "vide", 4);
        std::vector<uint8_t> mdia_p;
        append_vec(mdia_p, make_box("mdhd", mdhd_p));
        append_vec(mdia_p, make_box("hdlr", hdlr_p));
        append_vec(mdia_p, make_box("minf", make_box("stbl", stbl_p)));
        auto moov = make_box("moov", make_box("trak", make_box("mdia", mdia_p)));
        std::vector<uint8_t> mp4;
        append_vec(mp4, ftyp); append_vec(mp4, mdat); append_vec(mp4, moov);

        auto p_in = dir / "r13_btrt_in.mp4";
        auto p_out = dir / "r13_btrt_out.mp4";
        write_all(p_in, mp4);
        Stats st;
        CHECK(convert_file(p_in, p_out, force_cfg, &st));
        CHECK(st.modified);
        auto out_bytes = read_all(p_out);
        std::size_t btrt_pos = 0;
        for (std::size_t i = 4; i + 16 <= out_bytes.size(); ++i) {
            if (std::memcmp(out_bytes.data() + i, "btrt", 4) == 0) { btrt_pos = i; break; }
        }
        CHECK(btrt_pos >= 4u);
        if (btrt_pos >= 4u) {
            const uint32_t max_br = read_be32(out_bytes.data() + btrt_pos + 8u);
            const uint32_t avg_br = read_be32(out_bytes.data() + btrt_pos + 12u);
            CHECK(avg_br != 999999u && avg_br > 0u);
            CHECK(max_br != 999999u && max_br >= avg_br);
        }
        CHECK(verify_equal(p_in, p_out, [](MessageLevel, std::string_view) {}));

        // 13b: SPS VUI with nal_hrd_parameters_present_flag == 1 emits a warning
        SynthBW sbw;
        sbw.u(66u, 8); sbw.u(0xC0u, 8); sbw.u(31u, 8);
        sbw.ue(0u); sbw.ue(0u); sbw.ue(0u); sbw.ue(0u); sbw.ue(4u); sbw.u(0u, 1);
        sbw.ue(5u); sbw.ue(4u); sbw.u(1u, 1); sbw.u(1u, 1); sbw.u(0u, 1);
        sbw.u(1u, 1); // vui_parameters_present_flag = 1
        sbw.u(0u, 1); // aspect_ratio_info_present_flag
        sbw.u(0u, 1); // overscan_info_present_flag
        sbw.u(0u, 1); // video_signal_type_present_flag
        sbw.u(0u, 1); // chroma_loc_info_present_flag
        sbw.u(0u, 1); // timing_info_present_flag
        sbw.u(1u, 1); // nal_hrd_parameters_present_flag = 1
        sbw.ue(0u);   // cpb_cnt_minus1 = 0
        sbw.u(0u, 4); // bit_rate_scale
        sbw.u(0u, 4); // cpb_size_scale
        sbw.ue(1000u); // bit_rate_value_minus1[0]
        sbw.ue(1000u); // cpb_size_value_minus1[0]
        sbw.u(1u, 1); // cbr_flag[0] = 1
        sbw.u(23u, 5); sbw.u(23u, 5); sbw.u(23u, 5); sbw.u(5u, 5);
        sbw.u(0u, 1); // vcl_hrd_parameters_present_flag
        sbw.u(0u, 1); // low_delay_hrd_flag
        sbw.u(0u, 1); // pic_struct_present_flag
        sbw.u(0u, 1); // bitstream_restriction_flag
        sbw.rbsp_trailing();
        auto hrd_sps = sbw.to_nal_payload(0x67u);
        std::vector<AnnexBNal> nals;
        std::string err;
        CHECK(parse_annexb_nals(base_annexb.data(), base_annexb.size(), nals, err));
        std::vector<uint8_t> hrd_stream = {0, 0, 0, 1};
        append_vec(hrd_stream, hrd_sps);
        for (std::size_t i = 1; i < nals.size(); ++i) {
            hrd_stream.insert(hrd_stream.end(), {0, 0, 0, 1});
            hrd_stream.insert(hrd_stream.end(),
                              base_annexb.data() + nals[i].payload_off,
                              base_annexb.data() + nals[i].payload_off + nals[i].payload_len);
        }
        bool got_hrd_warning = false;
        Config wcfg = force_cfg;
        wcfg.on_message = [&](MessageLevel lvl, std::string_view text) {
            if (lvl == MessageLevel::warning && text.find("HRD") != std::string_view::npos) {
                got_hrd_warning = true;
            }
        };
        std::vector<uint8_t> hrd_out;
        CHECK(convert_annexb_buffer(hrd_stream.data(), hrd_stream.size(), hrd_out, wcfg));
        CHECK(got_hrd_warning);
    }

    // R14: Non-mdat raw scan catches iloc inside meco/unknown box, cmov, and unknown stco outside stbl;
    //      empty stco (entry_count == 0) in a valid track is NOT a false positive.
    {
        IsoBuildOpts o;
        o.moov_first = false;
        o.add_padding = false;
        auto clean_mp4 = build_test_mp4(base_sps, base_pps, base_samples, o);

        // Build a converted copy of clean_mp4 first to test --verify negative detection
        auto p_clean_in = dir / "r14_clean_in.mp4";
        auto p_clean_out = dir / "r14_clean_out.mp4";
        write_all(p_clean_in, clean_mp4);
        CHECK(convert_file(p_clean_in, p_clean_out, force_cfg));
        auto clean_out_bytes = read_all(p_clean_out);

        // 14a: iloc inside top-level meco -> meta -> iloc (mirrors meco_iloc.mp4)
        {
            std::vector<uint8_t> iloc_pay(22u, 0u);
            std::vector<uint8_t> meta_pay(4u, 0u);
            append_vec(meta_pay, make_box("iloc", iloc_pay));
            auto meco_box = make_box("meco", make_box("meta", meta_pay));

            auto mp4_in = clean_mp4;
            append_vec(mp4_in, meco_box);
            auto p_in = dir / "r14a_meco_iloc.mp4";
            write_all(p_in, mp4_in);
            CHECK(!convert_file(p_in, p_in, force_cfg));
            CHECK(read_all(p_in) == mp4_in);

            // --verify must reject a shifted file carrying meco/iloc
            auto mp4_shifted = clean_out_bytes;
            append_vec(mp4_shifted, meco_box);
            auto p_shifted = dir / "r14a_meco_shifted.mp4";
            write_all(p_shifted, mp4_shifted);
            CHECK(!verify_equal(p_in, p_shifted, [](MessageLevel, std::string_view) {}));
        }

        // 14b: iloc inside an arbitrary unknown container inside moov (covers mere, mdia/meta, etc.)
        {
            auto mp4 = clean_mp4;
            std::size_t moov_off = 0;
            for (std::size_t i = 4; i + 4 <= mp4.size(); ++i) {
                if (std::memcmp(mp4.data() + i, "moov", 4) == 0) { moov_off = i - 4u; break; }
            }
            auto unk_box = make_box("mere", make_box("iloc", std::vector<uint8_t>(16u, 0u)));
            const uint32_t old_moov_sz = read_be32(mp4.data() + moov_off);
            write_be32(mp4.data() + moov_off, old_moov_sz + static_cast<uint32_t>(unk_box.size()));
            mp4.insert(mp4.begin() + static_cast<std::ptrdiff_t>(moov_off + old_moov_sz),
                       unk_box.begin(), unk_box.end());
            auto p_in = dir / "r14b_mere_iloc.mp4";
            write_all(p_in, mp4);
            CHECK(!convert_file(p_in, p_in, force_cfg));
            CHECK(read_all(p_in) == mp4);
        }

        // 14c: cmov (compressed moov) inside moov
        {
            auto mp4 = clean_mp4;
            std::size_t moov_off = 0;
            for (std::size_t i = 4; i + 4 <= mp4.size(); ++i) {
                if (std::memcmp(mp4.data() + i, "moov", 4) == 0) { moov_off = i - 4u; break; }
            }
            auto cmov_box = make_box("cmov", std::vector<uint8_t>(16u, 0u));
            const uint32_t old_moov_sz = read_be32(mp4.data() + moov_off);
            write_be32(mp4.data() + moov_off, old_moov_sz + static_cast<uint32_t>(cmov_box.size()));
            mp4.insert(mp4.begin() + static_cast<std::ptrdiff_t>(moov_off + old_moov_sz),
                       cmov_box.begin(), cmov_box.end());
            auto p_in = dir / "r14c_cmov.mp4";
            write_all(p_in, mp4);
            CHECK(!convert_file(p_in, p_in, force_cfg));
            CHECK(read_all(p_in) == mp4);
        }

        // 14d: unknown stco hidden outside stbl (e.g. inside an unknown container at top level)
        {
            std::vector<uint8_t> rogue_stco_pay(12u, 0u);
            write_be32(rogue_stco_pay.data() + 4, 1u); // entry_count = 1
            write_be32(rogue_stco_pay.data() + 8, 40u);
            auto rogue_wrap = make_box("xtra", make_box("stco", rogue_stco_pay));

            auto mp4_in = clean_mp4;
            append_vec(mp4_in, rogue_wrap);
            auto p_in = dir / "r14d_rogue_stco.mp4";
            write_all(p_in, mp4_in);
            CHECK(!convert_file(p_in, p_in, force_cfg));
            CHECK(read_all(p_in) == mp4_in);

            auto mp4_shifted = clean_out_bytes;
            append_vec(mp4_shifted, rogue_wrap);
            auto p_shifted = dir / "r14d_rogue_shifted.mp4";
            write_all(p_shifted, mp4_shifted);
            CHECK(!verify_equal(p_in, p_shifted, [](MessageLevel, std::string_view) {}));
        }

        // 14e: control — valid track with empty stco (entry_count == 0) must still convert cleanly
        {
            auto mp4 = clean_mp4;
            std::size_t moov_off = 0;
            for (std::size_t i = 4; i + 4 <= mp4.size(); ++i) {
                if (std::memcmp(mp4.data() + i, "moov", 4) == 0) { moov_off = i - 4u; break; }
            }
            std::vector<uint8_t> estsd(8u, 0u);
            std::vector<uint8_t> estsz(12u, 0u);
            std::vector<uint8_t> estsc(8u, 0u);
            std::vector<uint8_t> estco(8u, 0u); // entry_count = 0
            std::vector<uint8_t> estbl;
            append_vec(estbl, make_box("stsd", estsd));
            append_vec(estbl, make_box("stsz", estsz));
            append_vec(estbl, make_box("stsc", estsc));
            append_vec(estbl, make_box("stco", estco));
            std::vector<uint8_t> ehdlr(24u, 0u);
            std::memcpy(ehdlr.data() + 8, "text", 4);
            std::vector<uint8_t> emdia;
            append_vec(emdia, make_box("hdlr", ehdlr));
            append_vec(emdia, make_box("minf", make_box("stbl", estbl)));
            auto empty_trak = make_box("trak", make_box("mdia", emdia));
            const uint32_t old_moov_sz = read_be32(mp4.data() + moov_off);
            write_be32(mp4.data() + moov_off, old_moov_sz + static_cast<uint32_t>(empty_trak.size()));
            mp4.insert(mp4.begin() + static_cast<std::ptrdiff_t>(moov_off + old_moov_sz),
                       empty_trak.begin(), empty_trak.end());
            auto p_in = dir / "r14e_empty_stco_in.mp4";
            auto p_out = dir / "r14e_empty_stco_out.mp4";
            write_all(p_in, mp4);
            Stats st;
            CHECK(convert_file(p_in, p_out, force_cfg, &st));
            CHECK(st.modified);
            CHECK(verify_equal(p_in, p_out, [](MessageLevel, std::string_view) {}));
        }
    }

    std::filesystem::remove_all(dir);
}

} // namespace

int main() {
    suite1_bitstream_and_tables();
    suite2_sps_pps_scope();
    suite3_annexb_torture_and_verify();
    suite4_corrupt_and_unsupported_nals();
    suite5_isobmff_and_guards();
    suite6_api_threading_unicode_and_fs();
    suite7_review_regressions();

    if (g_failures == 0) {
        std::printf("All 7 cavlc2cabac unit test suites passed.\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "%d check(s) failed.\n", g_failures);
    return EXIT_FAILURE;
}
