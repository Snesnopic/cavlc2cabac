#include "h264_slice.hpp"
#include "bitstream.hpp"
#include "h264_tables.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cavlc2cabac::detail {

namespace {

// 4x4 block index <-> (x4, y4) in 0..3
constexpr int luma_blk_x(int idx) {
    const unsigned u = static_cast<unsigned>(idx);
    return static_cast<int>((u & 1u) | ((u >> 1u) & 2u));
}
constexpr int luma_blk_y(int idx) {
    const unsigned u = static_cast<unsigned>(idx);
    return static_cast<int>(((u >> 1u) & 1u) | ((u >> 2u) & 2u));
}
constexpr int luma_blk_idx(int x4, int y4) {
    const unsigned ux = static_cast<unsigned>(x4);
    const unsigned uy = static_cast<unsigned>(y4);
    return static_cast<int>((ux & 1u) | ((uy & 1u) << 1u) | ((ux & 2u) << 1u) | ((uy & 2u) << 2u));
}

constexpr uint8_t intra_base_for_slice(uint8_t slice_type_mod) {
    return (slice_type_mod == 2u) ? 0u : (slice_type_mod == 0u ? 5u : 23u);
}

bool is_intra_mb(uint8_t slice_type_mod, const MacroblockData& mb) {
    if (mb.is_skip) return false;
    return mb.mb_type >= intra_base_for_slice(slice_type_mod);
}

bool is_i_pcm_mb(uint8_t slice_type_mod, const MacroblockData& mb) {
    if (mb.is_skip) return false;
    return mb.mb_type == static_cast<uint8_t>(intra_base_for_slice(slice_type_mod) + 25u);
}

bool is_i_16x16_mb(uint8_t slice_type_mod, const MacroblockData& mb) {
    if (mb.is_skip) return false;
    const uint8_t base = intra_base_for_slice(slice_type_mod);
    return mb.mb_type >= static_cast<uint8_t>(base + 1u) &&
           mb.mb_type <= static_cast<uint8_t>(base + 24u);
}

bool is_i_4x4_mb(uint8_t slice_type_mod, const MacroblockData& mb) {
    if (mb.is_skip) return false;
    return mb.mb_type == intra_base_for_slice(slice_type_mod);
}

uint8_t i16x16_pred_mode(uint8_t slice_type_mod, uint8_t mb_type) {
    return static_cast<uint8_t>((mb_type - intra_base_for_slice(slice_type_mod) - 1u) & 3u);
}

uint8_t i16x16_cbp_chroma(uint8_t slice_type_mod, uint8_t mb_type) {
    return static_cast<uint8_t>(((mb_type - intra_base_for_slice(slice_type_mod) - 1u) >> 2u) % 3u);
}

uint8_t i16x16_cbp_luma(uint8_t slice_type_mod, uint8_t mb_type) {
    return ((mb_type - intra_base_for_slice(slice_type_mod) - 1u) >= 12u) ? 15u : 0u;
}

bool has_pred_l0(PredDir d) { return d == PredDir::l0 || d == PredDir::bi; }
bool has_pred_l1(PredDir d) { return d == PredDir::l1 || d == PredDir::bi; }

// ============================================================================
// Thread-safe static-const CAVLC VLC binary tries
// ============================================================================

struct VlcTrieNode {
    int16_t child[2] = {-1, -1};
    int16_t sym = -1;
};

struct VlcTrie {
    std::vector<VlcTrieNode> nodes;

    VlcTrie() { nodes.emplace_back(); }

    void insert(uint16_t bits, uint8_t len, int16_t sym) {
        int cur = 0;
        for (int i = static_cast<int>(len) - 1; i >= 0; --i) {
            const unsigned b = (static_cast<unsigned>(bits) >> static_cast<unsigned>(i)) & 1u;
            if (nodes[static_cast<std::size_t>(cur)].child[b] < 0) {
                const int16_t next = static_cast<int16_t>(nodes.size());
                nodes[static_cast<std::size_t>(cur)].child[b] = next;
                nodes.emplace_back();
            }
            cur = nodes[static_cast<std::size_t>(cur)].child[b];
        }
        nodes[static_cast<std::size_t>(cur)].sym = sym;
    }

    int decode(BitReader& br) const {
        int cur = 0;
        while (true) {
            const uint32_t b = br.read1();
            if (br.error) return -1;
            const int next = nodes[static_cast<std::size_t>(cur)].child[b];
            if (next < 0) {
                br.error = true;
                return -1;
            }
            cur = next;
            if (nodes[static_cast<std::size_t>(cur)].sym >= 0) {
                return nodes[static_cast<std::size_t>(cur)].sym;
            }
        }
    }
};

struct CavlcTries {
    VlcTrie coeff_token[3];
    VlcTrie coeff_token_cdc;
    VlcTrie total_zeros_4x4[15];
    VlcTrie total_zeros_cdc[3];
    VlcTrie run_before[7];

    CavlcTries() {
        for (int t = 0; t < 3; ++t) {
            for (int tc = 0; tc <= 16; ++tc) {
                for (int t1 = 0; t1 <= 3; ++t1) {
                    const VlcCode c = kCoeffTokenTable[t][tc][t1];
                    if (c.len > 0u) {
                        coeff_token[t].insert(c.bits, c.len,
                                              static_cast<int16_t>((static_cast<unsigned>(tc) << 2u) |
                                                                   static_cast<unsigned>(t1)));
                    }
                }
            }
        }
        for (int tc = 0; tc <= 4; ++tc) {
            for (int t1 = 0; t1 <= 3; ++t1) {
                const VlcCode c = kCoeffTokenChromaDc[tc][t1];
                if (c.len > 0u) {
                    coeff_token_cdc.insert(c.bits, c.len,
                                           static_cast<int16_t>((static_cast<unsigned>(tc) << 2u) |
                                                                static_cast<unsigned>(t1)));
                }
            }
        }
        for (int tc1 = 0; tc1 < 15; ++tc1) {
            for (int tz = 0; tz < 16; ++tz) {
                const VlcCode c = kTotalZeros4x4[tc1][tz];
                if (c.len > 0u) {
                    total_zeros_4x4[tc1].insert(c.bits, c.len, static_cast<int16_t>(tz));
                }
            }
        }
        for (int tc1 = 0; tc1 < 3; ++tc1) {
            for (int tz = 0; tz < 4; ++tz) {
                const VlcCode c = kTotalZerosChromaDc[tc1][tz];
                if (c.len > 0u) {
                    total_zeros_cdc[tc1].insert(c.bits, c.len, static_cast<int16_t>(tz));
                }
            }
        }
        for (int zl = 0; zl < 7; ++zl) {
            for (int rb = 0; rb < 15; ++rb) {
                const VlcCode c = kRunBefore[zl][rb];
                if (c.len > 0u) {
                    run_before[zl].insert(c.bits, c.len, static_cast<int16_t>(rb));
                }
            }
        }
    }
};

const CavlcTries& cavlc_tries() {
    static const CavlcTries tries;
    return tries;
}

// ============================================================================
// CAVLC Slice Decoder (ITU-T H.264 §7.3.4, §7.3.5, §9.2)
// ============================================================================

struct CavlcNzState {
    uint8_t luma[16]{};     // TotalCoeff of 4x4 block (16 for I_PCM)
    uint8_t chroma[2][4]{}; // TotalCoeff of 4x4 chroma block (16 for I_PCM)
};

int derive_nc_luma(int blk_idx, bool has_left, bool has_top,
                   const CavlcNzState& cur, const CavlcNzState& left, const CavlcNzState& top) {
    const int x4 = luma_blk_x(blk_idx);
    const int y4 = luma_blk_y(blk_idx);
    const bool avail_a = (x4 > 0) || has_left;
    const bool avail_b = (y4 > 0) || has_top;
    const int na = (x4 > 0) ? cur.luma[luma_blk_idx(x4 - 1, y4)]
                 : (has_left ? left.luma[luma_blk_idx(3, y4)] : 0);
    const int nb = (y4 > 0) ? cur.luma[luma_blk_idx(x4, y4 - 1)]
                 : (has_top ? top.luma[luma_blk_idx(x4, 3)] : 0);
    if (avail_a && avail_b) return (na + nb + 1) / 2;
    if (avail_a) return na;
    if (avail_b) return nb;
    return 0;
}

int derive_nc_chroma(int plane, int cidx, bool has_left, bool has_top,
                     const CavlcNzState& cur, const CavlcNzState& left, const CavlcNzState& top) {
    const unsigned uc = static_cast<unsigned>(cidx);
    const int cx = static_cast<int>(uc & 1u);
    const int cy = static_cast<int>((uc >> 1u) & 1u);
    const bool avail_a = (cx > 0) || has_left;
    const bool avail_b = (cy > 0) || has_top;
    const std::size_t row2 = static_cast<std::size_t>(cy) * std::size_t{2};
    const int na = (cx > 0) ? cur.chroma[plane][row2]
                 : (has_left ? left.chroma[plane][row2 + 1u] : 0);
    const int nb = (cy > 0) ? cur.chroma[plane][cx]
                 : (has_top ? top.chroma[plane][2 + cx] : 0);
    if (avail_a && avail_b) return (na + nb + 1) / 2;
    if (avail_a) return na;
    if (avail_b) return nb;
    return 0;
}

bool decode_cavlc_block(BitReader& br, int max_num_coeff, int nc,
                        std::array<int32_t, 16>& coeffs, int& out_total_coeff) {
    coeffs.fill(0);
    out_total_coeff = 0;

    const CavlcTries& tries = cavlc_tries();
    int total_coeff = 0;
    int trailing_ones = 0;

    if (nc == -1) {
        const int sym = tries.coeff_token_cdc.decode(br);
        if (sym < 0 || br.error) return false;
        const unsigned usym = static_cast<unsigned>(sym);
        total_coeff = static_cast<int>(usym >> 2u);
        trailing_ones = static_cast<int>(usym & 3u);
    } else if (nc >= 8) {
        const uint32_t val = br.read(6);
        if (br.error) return false;
        if (val == 3u) {
            total_coeff = 0;
            trailing_ones = 0;
        } else {
            total_coeff = static_cast<int>(val >> 2u) + 1;
            trailing_ones = static_cast<int>(val & 3u);
        }
    } else {
        const int tbl = (nc < 2) ? 0 : (nc < 4 ? 1 : 2);
        const int sym = tries.coeff_token[tbl].decode(br);
        if (sym < 0 || br.error) return false;
        const unsigned usym = static_cast<unsigned>(sym);
        total_coeff = static_cast<int>(usym >> 2u);
        trailing_ones = static_cast<int>(usym & 3u);
    }

    if (total_coeff < 0 || total_coeff > max_num_coeff || trailing_ones > total_coeff || trailing_ones > 3) {
        return false;
    }
    out_total_coeff = total_coeff;
    if (total_coeff == 0) return true;

    int32_t level[16]{};
    for (int i = 0; i < trailing_ones; ++i) {
        const uint32_t sign = br.read1();
        if (br.error) return false;
        level[i] = (sign != 0u) ? -1 : 1;
    }

    int suffix_length = (total_coeff > 10 && trailing_ones < 3) ? 1 : 0;
    for (int i = trailing_ones; i < total_coeff; ++i) {
        int level_prefix = 0;
        while (br.bits_left() > 0u && br.read1() == 0u) {
            ++level_prefix;
            if (level_prefix > 28) return false;
        }
        if (br.error) return false;

        int level_suffix_size = suffix_length;
        if (level_prefix == 14 && suffix_length == 0) {
            level_suffix_size = 4;
        } else if (level_prefix >= 15) {
            level_suffix_size = level_prefix - 3;
        }
        if (level_suffix_size > 25) return false;

        const uint32_t level_suffix = (level_suffix_size > 0) ? br.read(level_suffix_size) : 0u;
        if (br.error) return false;

        uint64_t level_code = (static_cast<uint64_t>(std::min(15, level_prefix))
                               << static_cast<unsigned>(suffix_length)) +
                              static_cast<uint64_t>(level_suffix);
        if (level_prefix >= 15 && suffix_length == 0) {
            level_code += 15u;
        }
        if (level_prefix >= 16) {
            level_code += (uint64_t{1} << static_cast<unsigned>(level_prefix - 3)) - 4096u;
        }
        if (i == trailing_ones && trailing_ones < 3) {
            level_code += 2u;
        }

        const int64_t val = ((level_code & 1u) == 0u)
            ? static_cast<int64_t>((level_code + 2u) >> 1u)
            : -static_cast<int64_t>((level_code + 1u) >> 1u);
        if (val < -65536 || val > 65535) return false;
        level[i] = static_cast<int32_t>(val);

        if (suffix_length == 0) suffix_length = 1;
        const uint64_t abs_val = static_cast<uint64_t>((val < 0) ? -val : val);
        if (abs_val > (uint64_t{3} << static_cast<unsigned>(suffix_length - 1)) && suffix_length < 6) {
            ++suffix_length;
        }
    }

    int zeros_left = 0;
    if (total_coeff < max_num_coeff) {
        if (max_num_coeff == 4) {
            zeros_left = tries.total_zeros_cdc[total_coeff - 1].decode(br);
        } else {
            zeros_left = tries.total_zeros_4x4[total_coeff - 1].decode(br);
        }
        if (zeros_left < 0 || br.error || zeros_left > max_num_coeff - total_coeff) {
            return false;
        }
    }

    int run_before[16]{};
    for (int i = 0; i < total_coeff - 1; ++i) {
        if (zeros_left > 0) {
            const int zl_idx = std::min(zeros_left, 7) - 1;
            const int rb = tries.run_before[zl_idx].decode(br);
            if (rb < 0 || br.error || rb > zeros_left) return false;
            run_before[i] = rb;
            zeros_left -= rb;
        } else {
            run_before[i] = 0;
        }
    }
    run_before[total_coeff - 1] = zeros_left;

    int coeff_num = -1;
    for (int i = total_coeff - 1; i >= 0; --i) {
        coeff_num += run_before[i] + 1;
        if (coeff_num < 0 || coeff_num >= max_num_coeff) return false;
        coeffs[static_cast<std::size_t>(coeff_num)] = level[i];
    }
    return true;
}

bool decode_cavlc_macroblock(BitReader& br, const SliceHeader& sh,
                             bool has_left, bool has_top,
                             const CavlcNzState& left_nz, const CavlcNzState& top_nz,
                             CavlcNzState& cur_nz,
                             SliceData& slice, MacroblockData& mb, std::string& err) {
    cur_nz = CavlcNzState{};
    const uint32_t raw_mb_type = br.read_ue();
    if (br.error) { err = "truncated mb_type"; return false; }

    const uint8_t st = sh.slice_type_mod;
    const uint32_t max_type = (st == 2u) ? 25u : (st == 0u ? 30u : 48u);
    if (raw_mb_type > max_type) {
        err = "mb_type out of range";
        return false;
    }

    const bool is_p8x8_ref0 = (st == 0u && raw_mb_type == 4u);
    // normalize P_8x8ref0 (4) to P_8x8 (3) with ref_idx_l0 = 0
    mb.mb_type = is_p8x8_ref0 ? 3u : static_cast<uint8_t>(raw_mb_type);

    if (is_i_pcm_mb(st, mb)) {
        while (!br.byte_aligned()) {
            if (br.read1() != 0u) {
                err = "non-zero pcm_alignment_zero_bit";
                return false;
            }
        }
        if (br.bits_left() < std::size_t{384} * std::size_t{8}) {
            err = "truncated I_PCM samples";
            return false;
        }
        mb.pcm_offset = static_cast<int32_t>(slice.pcm_bytes.size());
        const std::size_t byte_off = br.bit_pos >> 3u;
        slice.pcm_bytes.insert(slice.pcm_bytes.end(),
                               br.data + byte_off, br.data + byte_off + 384u);
        br.skip(std::size_t{384} * std::size_t{8});
        std::memset(cur_nz.luma, 16, sizeof(cur_nz.luma));
        std::memset(cur_nz.chroma, 16, sizeof(cur_nz.chroma));
        return true;
    }

    const bool is_intra = is_intra_mb(st, mb);
    const bool is_i16 = is_i_16x16_mb(st, mb);

    if (is_intra) {
        if (!is_i16) {
            for (int i = 0; i < 16; ++i) {
                const uint32_t prev_flag = br.read1();
                mb.prev_intra4x4_flag[static_cast<std::size_t>(i)] = static_cast<uint8_t>(prev_flag);
                if (prev_flag == 0u) {
                    mb.rem_intra4x4_mode[static_cast<std::size_t>(i)] = static_cast<uint8_t>(br.read(3));
                }
            }
        }
        const uint32_t cpm = br.read_ue();
        if (br.error || cpm > 3u) {
            err = "invalid intra_chroma_pred_mode";
            return false;
        }
        mb.intra_chroma_pred_mode = static_cast<uint8_t>(cpm);
    } else if ((st == 0u && mb.mb_type == 3u) || (st == 1u && mb.mb_type == 22u)) {
        // sub_mb_pred (P_8x8 / P_8x8ref0 / B_8x8)
        const uint32_t max_sub = (st == 0u) ? 3u : 12u;
        for (int s = 0; s < 4; ++s) {
            const uint32_t smt = br.read_ue();
            if (br.error || smt > max_sub) {
                err = "invalid sub_mb_type";
                return false;
            }
            mb.sub_mb_type[static_cast<std::size_t>(s)] = static_cast<uint8_t>(smt);
        }
        // ref_idx_l0
        if (!is_p8x8_ref0 && sh.num_ref_idx_l0_active_minus1 > 0u) {
            for (int s = 0; s < 4; ++s) {
                const bool need_l0 = (st == 0u) || has_pred_l0(kBSubMbTypeInfo[mb.sub_mb_type[static_cast<std::size_t>(s)]].dir);
                if (need_l0) {
                    const uint32_t r = br.read_te(sh.num_ref_idx_l0_active_minus1);
                    if (br.error || r > sh.num_ref_idx_l0_active_minus1) {
                        err = "invalid sub_mb ref_idx_l0";
                        return false;
                    }
                    mb.ref_idx[0][static_cast<std::size_t>(s)] = static_cast<int8_t>(r);
                }
            }
        }
        // ref_idx_l1 (B only)
        if (st == 1u && sh.num_ref_idx_l1_active_minus1 > 0u) {
            for (int s = 0; s < 4; ++s) {
                if (has_pred_l1(kBSubMbTypeInfo[mb.sub_mb_type[static_cast<std::size_t>(s)]].dir)) {
                    const uint32_t r = br.read_te(sh.num_ref_idx_l1_active_minus1);
                    if (br.error || r > sh.num_ref_idx_l1_active_minus1) {
                        err = "invalid sub_mb ref_idx_l1";
                        return false;
                    }
                    mb.ref_idx[1][static_cast<std::size_t>(s)] = static_cast<int8_t>(r);
                }
            }
        }
        // mvd_l0
        mb.mvd_offset[0] = static_cast<uint32_t>(slice.mvds.size());
        for (int s = 0; s < 4; ++s) {
            const uint8_t smt = mb.sub_mb_type[static_cast<std::size_t>(s)];
            const bool need_l0 = (st == 0u) || has_pred_l0(kBSubMbTypeInfo[smt].dir);
            if (!need_l0) continue;
            const int nparts = (st == 0u) ? (smt == 0u ? 1 : (smt == 3u ? 4 : 2))
                                          : static_cast<int>(kBSubMbTypeInfo[smt].num_parts);
            for (int p = 0; p < nparts; ++p) {
                const int32_t dx = br.read_se();
                const int32_t dy = br.read_se();
                if (br.error) { err = "truncated sub_mb mvd_l0"; return false; }
                slice.mvds.push_back({dx, dy});
                ++mb.mvd_count[0];
            }
        }
        // mvd_l1 (B only)
        if (st == 1u) {
            mb.mvd_offset[1] = static_cast<uint32_t>(slice.mvds.size());
            for (int s = 0; s < 4; ++s) {
                const uint8_t smt = mb.sub_mb_type[static_cast<std::size_t>(s)];
                if (!has_pred_l1(kBSubMbTypeInfo[smt].dir)) continue;
                const int nparts = static_cast<int>(kBSubMbTypeInfo[smt].num_parts);
                for (int p = 0; p < nparts; ++p) {
                    const int32_t dx = br.read_se();
                    const int32_t dy = br.read_se();
                    if (br.error) { err = "truncated sub_mb mvd_l1"; return false; }
                    slice.mvds.push_back({dx, dy});
                    ++mb.mvd_count[1];
                }
            }
        }
    } else {
        // non-8x8 Inter mb_pred
        int nparts = 1;
        PredDir dirs[2] = {PredDir::l0, PredDir::none};
        if (st == 0u) {
            nparts = (mb.mb_type == 0u) ? 1 : 2;
            dirs[0] = PredDir::l0;
            dirs[1] = PredDir::l0;
        } else {
            const BMbTypeInfo& bi = kBMbTypeInfo[mb.mb_type];
            if (bi.is_direct) {
                nparts = 0;
            } else {
                nparts = (bi.shape == PartShape::p16x16) ? 1 : 2;
                dirs[0] = bi.dir0;
                dirs[1] = bi.dir1;
            }
        }
        if (sh.num_ref_idx_l0_active_minus1 > 0u) {
            for (int p = 0; p < nparts; ++p) {
                if (has_pred_l0(dirs[p])) {
                    const uint32_t r = br.read_te(sh.num_ref_idx_l0_active_minus1);
                    if (br.error || r > sh.num_ref_idx_l0_active_minus1) {
                        err = "invalid ref_idx_l0";
                        return false;
                    }
                    mb.ref_idx[0][static_cast<std::size_t>(p)] = static_cast<int8_t>(r);
                }
            }
        }
        if (st == 1u && sh.num_ref_idx_l1_active_minus1 > 0u) {
            for (int p = 0; p < nparts; ++p) {
                if (has_pred_l1(dirs[p])) {
                    const uint32_t r = br.read_te(sh.num_ref_idx_l1_active_minus1);
                    if (br.error || r > sh.num_ref_idx_l1_active_minus1) {
                        err = "invalid ref_idx_l1";
                        return false;
                    }
                    mb.ref_idx[1][static_cast<std::size_t>(p)] = static_cast<int8_t>(r);
                }
            }
        }
        mb.mvd_offset[0] = static_cast<uint32_t>(slice.mvds.size());
        for (int p = 0; p < nparts; ++p) {
            if (has_pred_l0(dirs[p])) {
                const int32_t dx = br.read_se();
                const int32_t dy = br.read_se();
                if (br.error) { err = "truncated mvd_l0"; return false; }
                slice.mvds.push_back({dx, dy});
                ++mb.mvd_count[0];
            }
        }
        if (st == 1u) {
            mb.mvd_offset[1] = static_cast<uint32_t>(slice.mvds.size());
            for (int p = 0; p < nparts; ++p) {
                if (has_pred_l1(dirs[p])) {
                    const int32_t dx = br.read_se();
                    const int32_t dy = br.read_se();
                    if (br.error) { err = "truncated mvd_l1"; return false; }
                    slice.mvds.push_back({dx, dy});
                    ++mb.mvd_count[1];
                }
            }
        }
    }

    // coded_block_pattern
    if (is_i16) {
        mb.cbp_luma = i16x16_cbp_luma(st, mb.mb_type);
        mb.cbp_chroma = i16x16_cbp_chroma(st, mb.mb_type);
    } else {
        const uint32_t code = br.read_ue();
        if (br.error || code >= 48u) {
            err = "invalid coded_block_pattern";
            return false;
        }
        const uint8_t cbp = is_intra ? kCbpIntra420[code] : kCbpInter420[code];
        mb.cbp_luma = static_cast<uint8_t>(cbp & 15u);
        mb.cbp_chroma = static_cast<uint8_t>(cbp >> 4u);
    }

    // mb_qp_delta + residual
    if (mb.cbp_luma > 0u || mb.cbp_chroma > 0u || is_i16) {
        mb.mb_qp_delta = br.read_se();
        if (br.error || mb.mb_qp_delta < -26 || mb.mb_qp_delta > 25) {
            err = "invalid mb_qp_delta";
            return false;
        }

        mb.first_block = static_cast<uint32_t>(slice.blocks.size());
        std::array<int32_t, 16> tmp{};
        int tc = 0;

        if (is_i16) {
            const int nc = derive_nc_luma(0, has_left, has_top, cur_nz, left_nz, top_nz);
            if (!decode_cavlc_block(br, 16, nc, tmp, tc)) {
                err = "invalid CAVLC Intra16x16DC residual";
                return false;
            }
            if (tc > 0) {
                mb.cbf_mask |= 1u;
                slice.blocks.push_back(tmp);
            }
            if (mb.cbp_luma != 0u) {
                for (int blk = 0; blk < 16; ++blk) {
                    const int ac_nc = derive_nc_luma(blk, has_left, has_top, cur_nz, left_nz, top_nz);
                    if (!decode_cavlc_block(br, 15, ac_nc, tmp, tc)) {
                        err = "invalid CAVLC Intra16x16AC residual";
                        return false;
                    }
                    cur_nz.luma[blk] = static_cast<uint8_t>(tc);
                    if (tc > 0) {
                        mb.cbf_mask |= (1u << static_cast<unsigned>(1 + blk));
                        slice.blocks.push_back(tmp);
                    }
                }
            }
        } else {
            for (int i8 = 0; i8 < 4; ++i8) {
                if ((mb.cbp_luma & (1u << static_cast<unsigned>(i8))) == 0u) continue;
                for (int i4 = 0; i4 < 4; ++i4) {
                    const int blk = i8 * 4 + i4;
                    const int nc = derive_nc_luma(blk, has_left, has_top, cur_nz, left_nz, top_nz);
                    if (!decode_cavlc_block(br, 16, nc, tmp, tc)) {
                        err = "invalid CAVLC Luma4x4 residual";
                        return false;
                    }
                    cur_nz.luma[blk] = static_cast<uint8_t>(tc);
                    if (tc > 0) {
                        mb.cbf_mask |= (1u << static_cast<unsigned>(1 + blk));
                        slice.blocks.push_back(tmp);
                    }
                }
            }
        }

        if (mb.cbp_chroma >= 1u) {
            for (int plane = 0; plane < 2; ++plane) {
                if (!decode_cavlc_block(br, 4, -1, tmp, tc)) {
                    err = "invalid CAVLC ChromaDC residual";
                    return false;
                }
                if (tc > 0) {
                    mb.cbf_mask |= (1u << static_cast<unsigned>(17 + plane));
                    slice.blocks.push_back(tmp);
                }
            }
        }
        if (mb.cbp_chroma == 2u) {
            for (int plane = 0; plane < 2; ++plane) {
                for (int cidx = 0; cidx < 4; ++cidx) {
                    const int nc = derive_nc_chroma(plane, cidx, has_left, has_top,
                                                    cur_nz, left_nz, top_nz);
                    if (!decode_cavlc_block(br, 15, nc, tmp, tc)) {
                        err = "invalid CAVLC ChromaAC residual";
                        return false;
                    }
                    cur_nz.chroma[plane][cidx] = static_cast<uint8_t>(tc);
                    if (tc > 0) {
                        mb.cbf_mask |= (1u << static_cast<unsigned>(19 + plane * 4 + cidx));
                        slice.blocks.push_back(tmp);
                    }
                }
            }
        }
    }

    return !br.error;
}

// ============================================================================
// CABAC Context State, Neighbor State, Arithmetic Encoder & Decoder (§9.3)
// ============================================================================

using CabacContexts = std::array<uint8_t, 276>; // packed (pStateIdx << 1) | valMPS

void init_cabac_contexts(uint8_t slice_type_mod, uint32_t cabac_init_idc,
                         int32_t slice_qp_y, CabacContexts& ctx) {
    const int model = (slice_type_mod == 2u) ? 0 : static_cast<int>(cabac_init_idc + 1u);
    const int qp = std::clamp(static_cast<int>(slice_qp_y), 0, 51);
    for (int i = 0; i < 276; ++i) {
        const int m = kCabacContextInit[i][model][0];
        const int n = kCabacContextInit[i][model][1];
        const int pre = std::clamp(floor_div16(m * qp) + n, 1, 126);
        if (pre <= 63) {
            ctx[static_cast<std::size_t>(i)] = static_cast<uint8_t>(static_cast<unsigned>(63 - pre) << 1u);
        } else {
            ctx[static_cast<std::size_t>(i)] = static_cast<uint8_t>((static_cast<unsigned>(pre - 64) << 1u) | 1u);
        }
    }
}

struct CabacNeighborState {
    bool is_skip = false;
    bool is_intra = false;
    bool is_i_pcm = false;
    bool is_i_nxn = false;
    bool is_b_direct_16x16 = false;
    uint8_t cbp_luma = 0;
    uint8_t cbp_chroma = 0;
    uint8_t intra_chroma_pred_mode = 0;
    uint32_t cbf_mask = 0; // bit layout identical to MacroblockData::cbf_mask (all 1s for I_PCM)
    // 4x4 grid indexed by y4 * 4 + x4; ref_idx == -1 if intra/skip/direct/not predicted from list
    int8_t ref4x4[2][16]{};
    int32_t mvd4x4[2][16][2]{};

    void clear_inter() {
        std::memset(ref4x4, -1, sizeof(ref4x4));
        std::memset(mvd4x4, 0, sizeof(mvd4x4));
    }
};

void fill_ref_rect(CabacNeighborState& st, int list, int x4, int y4, int w4, int h4, int8_t ref) {
    for (int dy = 0; dy < h4; ++dy) {
        for (int dx = 0; dx < w4; ++dx) {
            st.ref4x4[list][(y4 + dy) * 4 + (x4 + dx)] = ref;
        }
    }
}

void fill_mvd_rect(CabacNeighborState& st, int list, int x4, int y4, int w4, int h4,
                   int32_t dx_val, int32_t dy_val) {
    for (int dy = 0; dy < h4; ++dy) {
        for (int dx = 0; dx < w4; ++dx) {
            st.mvd4x4[list][(y4 + dy) * 4 + (x4 + dx)][0] = dx_val;
            st.mvd4x4[list][(y4 + dy) * 4 + (x4 + dx)][1] = dy_val;
        }
    }
}

int ref_idx_ctx_inc(int list, int x4, int y4, bool has_left, bool has_top,
                    const CabacNeighborState& cur,
                    const CabacNeighborState& left,
                    const CabacNeighborState& top) {
    int8_t ra = -1;
    if (x4 > 0) ra = cur.ref4x4[list][y4 * 4 + (x4 - 1)];
    else if (has_left) ra = left.ref4x4[list][y4 * 4 + 3];

    int8_t rb = -1;
    if (y4 > 0) rb = cur.ref4x4[list][(y4 - 1) * 4 + x4];
    else if (has_top) rb = top.ref4x4[list][3 * 4 + x4];

    const int cond_a = (ra > 0) ? 1 : 0;
    const int cond_b = (rb > 0) ? 1 : 0;
    return cond_a + 2 * cond_b;
}

int mvd_ctx_inc(int list, int comp, int x4, int y4, bool has_left, bool has_top,
                const CabacNeighborState& cur,
                const CabacNeighborState& left,
                const CabacNeighborState& top) {
    int32_t ma = 0;
    if (x4 > 0) ma = cur.mvd4x4[list][y4 * 4 + (x4 - 1)][comp];
    else if (has_left) ma = left.mvd4x4[list][y4 * 4 + 3][comp];

    int32_t mb = 0;
    if (y4 > 0) mb = cur.mvd4x4[list][(y4 - 1) * 4 + x4][comp];
    else if (has_top) mb = top.mvd4x4[list][3 * 4 + x4][comp];

    const int64_t sum = std::llabs(static_cast<long long>(ma)) +
                        std::llabs(static_cast<long long>(mb));
    if (sum < 3) return 0;
    if (sum <= 32) return 1;
    return 2;
}

int cbf_ctx_inc(int cat, int blk_idx, int plane, bool cur_is_intra,
                bool has_left, bool has_top,
                const CabacNeighborState& cur,
                const CabacNeighborState& left,
                const CabacNeighborState& top) {
    int cond_a = 0;
    int cond_b = 0;
    const int default_unavail = cur_is_intra ? 1 : 0;

    if (cat == 0) {
        // Intra16x16DC
        cond_a = has_left ? static_cast<int>(left.cbf_mask & 1u) : default_unavail;
        cond_b = has_top ? static_cast<int>(top.cbf_mask & 1u) : default_unavail;
    } else if (cat == 1 || cat == 2) {
        // Intra16x16AC / Luma4x4
        const int x4 = luma_blk_x(blk_idx);
        const int y4 = luma_blk_y(blk_idx);
        if (x4 > 0) {
            const int na = luma_blk_idx(x4 - 1, y4);
            cond_a = static_cast<int>((cur.cbf_mask >> static_cast<unsigned>(1 + na)) & 1u);
        } else if (has_left) {
            const int na = luma_blk_idx(3, y4);
            cond_a = static_cast<int>((left.cbf_mask >> static_cast<unsigned>(1 + na)) & 1u);
        } else {
            cond_a = default_unavail;
        }
        if (y4 > 0) {
            const int nb = luma_blk_idx(x4, y4 - 1);
            cond_b = static_cast<int>((cur.cbf_mask >> static_cast<unsigned>(1 + nb)) & 1u);
        } else if (has_top) {
            const int nb = luma_blk_idx(x4, 3);
            cond_b = static_cast<int>((top.cbf_mask >> static_cast<unsigned>(1 + nb)) & 1u);
        } else {
            cond_b = default_unavail;
        }
    } else if (cat == 3) {
        // ChromaDC
        const unsigned bit = static_cast<unsigned>(17 + plane);
        cond_a = has_left ? static_cast<int>((left.cbf_mask >> bit) & 1u) : default_unavail;
        cond_b = has_top ? static_cast<int>((top.cbf_mask >> bit) & 1u) : default_unavail;
    } else {
        // ChromaAC
        const unsigned ub = static_cast<unsigned>(blk_idx);
        const int cx = static_cast<int>(ub & 1u);
        const int cy = static_cast<int>((ub >> 1u) & 1u);
        const int base = 19 + plane * 4;
        if (cx > 0) {
            cond_a = static_cast<int>((cur.cbf_mask >> static_cast<unsigned>(base + cy * 2)) & 1u);
        } else if (has_left) {
            cond_a = static_cast<int>((left.cbf_mask >> static_cast<unsigned>(base + cy * 2 + 1)) & 1u);
        } else {
            cond_a = default_unavail;
        }
        if (cy > 0) {
            cond_b = static_cast<int>((cur.cbf_mask >> static_cast<unsigned>(base + cx)) & 1u);
        } else if (has_top) {
            cond_b = static_cast<int>((top.cbf_mask >> static_cast<unsigned>(base + 2 + cx)) & 1u);
        } else {
            cond_b = default_unavail;
        }
    }
    return cond_a + 2 * cond_b;
}

// ITU-T H.264 Table 9-36: B-slice inter mb_type 0..22 bitstrings (and Intra prefix at index 23)
struct BinStr {
    uint8_t bits;
    uint8_t len;
};

inline constexpr std::array<BinStr, 24> kBMbTypeBins = {{
    {0b0,       1}, //  0: B_Direct_16x16
    {0b100,     3}, //  1: B_L0_16x16
    {0b101,     3}, //  2: B_L1_16x16
    {0b110000,  6}, //  3: B_Bi_16x16
    {0b110001,  6}, //  4: B_L0_L0_16x8
    {0b110010,  6}, //  5: B_L0_L0_8x16
    {0b110011,  6}, //  6: B_L1_L1_16x8
    {0b110100,  6}, //  7: B_L1_L1_8x16
    {0b110101,  6}, //  8: B_L0_L1_16x8
    {0b110110,  6}, //  9: B_L0_L1_8x16
    {0b110111,  6}, // 10: B_L1_L0_16x8
    {0b111110,  6}, // 11: B_L1_L0_8x16
    {0b1110000, 7}, // 12: B_L0_Bi_16x8
    {0b1110001, 7}, // 13: B_L0_Bi_8x16
    {0b1110010, 7}, // 14: B_L1_Bi_16x8
    {0b1110011, 7}, // 15: B_L1_Bi_8x16
    {0b1110100, 7}, // 16: B_Bi_L0_16x8
    {0b1110101, 7}, // 17: B_Bi_L0_8x16
    {0b1110110, 7}, // 18: B_Bi_L1_16x8
    {0b1110111, 7}, // 19: B_Bi_L1_8x16
    {0b1111000, 7}, // 20: B_Bi_Bi_16x8
    {0b1111001, 7}, // 21: B_Bi_Bi_8x16
    {0b111111,  6}, // 22: B_8x8
    {0b111101,  6}, // 23: Intra prefix
}};

// ITU-T H.264 Table 9-37: B-slice sub_mb_type 0..12 bitstrings
inline constexpr std::array<BinStr, 13> kBSubMbTypeBins = {{
    {0b0,      1}, //  0: B_Direct_8x8
    {0b100,    3}, //  1: B_L0_8x8
    {0b101,    3}, //  2: B_L1_8x8
    {0b11000,  5}, //  3: B_Bi_8x8
    {0b11001,  5}, //  4: B_L0_8x4
    {0b11010,  5}, //  5: B_L0_4x8
    {0b11011,  5}, //  6: B_L1_8x4
    {0b111000, 6}, //  7: B_L1_4x8
    {0b111001, 6}, //  8: B_Bi_8x4
    {0b111010, 6}, //  9: B_Bi_4x8
    {0b111011, 6}, // 10: B_L0_4x4
    {0b11110,  5}, // 11: B_L1_4x4
    {0b11111,  5}, // 12: B_Bi_4x4
}};

// ============================================================================
// CABAC Arithmetic Encoder (ITU-T H.264 §9.3.4)
// ============================================================================

struct CabacEncoder {
    BitWriter bw;
    CabacContexts ctx{};
    uint32_t low = 0u;
    uint32_t range = 510u;
    uint32_t bits_outstanding = 0u;
    bool first_bit_flag = true;
    uint64_t bin_count = 0u;

    void init_engine() {
        low = 0u;
        range = 510u;
        bits_outstanding = 0u;
        first_bit_flag = true;
    }

    void put_bit(uint32_t b) {
        if (first_bit_flag) {
            first_bit_flag = false;
        } else {
            bw.write1(b);
        }
        while (bits_outstanding > 0u) {
            bw.write1(b ^ 1u);
            --bits_outstanding;
        }
    }

    void renormalize() {
        while (range < 256u) {
            if (low < 256u) {
                put_bit(0u);
            } else if (low >= 512u) {
                low -= 512u;
                put_bit(1u);
            } else {
                low -= 256u;
                ++bits_outstanding;
            }
            range <<= 1u;
            low <<= 1u;
        }
    }

    void encode_decision(int ctx_idx, uint32_t bin_val) {
        ++bin_count;
        uint8_t& state = ctx[static_cast<std::size_t>(ctx_idx)];
        const uint32_t p_state = static_cast<uint32_t>(state >> 1u);
        const uint32_t val_mps = static_cast<uint32_t>(state & 1u);
        const uint32_t q_range = (range >> 6u) & 3u;
        const uint32_t r_lps = kRangeTabLps[p_state][q_range];
        range -= r_lps;
        if (bin_val != val_mps) {
            low += range;
            range = r_lps;
            if (p_state == 0u) {
                state = static_cast<uint8_t>(state ^ 1u);
            } else {
                state = static_cast<uint8_t>((static_cast<uint32_t>(kTransIdxLps[p_state]) << 1u) | val_mps);
            }
        } else {
            state = static_cast<uint8_t>((static_cast<uint32_t>(kTransIdxMps[p_state]) << 1u) | val_mps);
        }
        renormalize();
    }

    void encode_bypass(uint32_t bin_val) {
        ++bin_count;
        low <<= 1u;
        if (bin_val != 0u) {
            low += range;
        }
        if (low >= 1024u) {
            put_bit(1u);
            low -= 1024u;
        } else if (low < 512u) {
            put_bit(0u);
        } else {
            low -= 512u;
            ++bits_outstanding;
        }
    }

    void encode_terminate(uint32_t bin_val) {
        ++bin_count;
        range -= 2u;
        if (bin_val != 0u) {
            low += range;
            range = 2u;
            renormalize();
            // §9.3.4.5 EncodeFlush
            put_bit((low >> 9u) & 1u);
            bw.write1((low >> 8u) & 1u);
            bw.write1(1u);
            bw.align_with_zeros();
        } else {
            renormalize();
        }
    }

    void encode_eg_bypass(uint32_t val, int k) {
        while (val >= (1u << static_cast<unsigned>(k))) {
            encode_bypass(1u);
            val -= (1u << static_cast<unsigned>(k));
            ++k;
        }
        encode_bypass(0u);
        for (int i = k - 1; i >= 0; --i) {
            encode_bypass((val >> static_cast<unsigned>(i)) & 1u);
        }
    }

    void encode_ref_idx(int ctx_inc, int32_t ref) {
        if (ref == 0) {
            encode_decision(54 + ctx_inc, 0u);
            return;
        }
        encode_decision(54 + ctx_inc, 1u);
        for (int32_t i = 1; i < ref; ++i) {
            encode_decision((i == 1) ? 58 : 59, 1u);
        }
        encode_decision((ref == 1) ? 58 : 59, 0u);
    }

    void encode_mvd(int comp, int ctx_inc, int32_t val) {
        const int base = (comp == 0) ? 40 : 47;
        if (val == 0) {
            encode_decision(base + ctx_inc, 0u);
            return;
        }
        const uint32_t abs_v = static_cast<uint32_t>(val < 0 ? -static_cast<int64_t>(val) : static_cast<int64_t>(val));
        const uint32_t prefix = std::min<uint32_t>(abs_v, 9u);
        encode_decision(base + ctx_inc, 1u);
        static constexpr int kCtxOff[8] = {3, 4, 5, 6, 6, 6, 6, 6};
        for (uint32_t i = 1u; i < prefix; ++i) {
            encode_decision(base + kCtxOff[i - 1u], 1u);
        }
        if (abs_v < 9u) {
            encode_decision(base + kCtxOff[abs_v - 1u], 0u);
        } else {
            encode_eg_bypass(abs_v - 9u, 3);
        }
        encode_bypass(val < 0 ? 1u : 0u);
    }

    void encode_intra_suffix(int ctx_offset, uint8_t intra_type) {
        // intra_type: 0 = I_4x4, 1..24 = I_16x16, 25 = I_PCM
        if (intra_type == 0u) {
            encode_decision(ctx_offset, 0u);
            return;
        }
        encode_decision(ctx_offset, 1u);
        if (intra_type == 25u) {
            encode_terminate(1u);
            return;
        }
        encode_terminate(0u);
        const uint32_t idx = static_cast<uint32_t>(intra_type - 1u);
        const uint32_t pred = idx & 3u;
        const uint32_t cbp_c = (idx >> 2u) % 3u;
        const uint32_t cbp_l = (idx >= 12u) ? 1u : 0u;
        // Table 9-39: suffix in P/B uses offsets +1 (cbpL), +2 (cbpC), +3 (pred)
        encode_decision(ctx_offset + 1, cbp_l);
        encode_decision(ctx_offset + 2, cbp_c != 0u ? 1u : 0u);
        if (cbp_c != 0u) {
            encode_decision(ctx_offset + 2, cbp_c == 2u ? 1u : 0u);
        }
        encode_decision(ctx_offset + 3, (pred >> 1u) & 1u);
        encode_decision(ctx_offset + 3, pred & 1u);
    }

    void encode_residual_block(int cat, int max_num_coeff, int cbf_inc,
                               bool has_coeffs, const std::array<int32_t, 16>* coeffs) {
        static constexpr int kCbfOff[5] = {85, 89, 93, 97, 101};
        static constexpr int kSigOff[5] = {105, 120, 134, 149, 152};
        static constexpr int kLastOff[5] = {166, 181, 195, 210, 213};
        static constexpr int kAbsOff[5] = {227, 237, 247, 257, 266};

        encode_decision(kCbfOff[cat] + cbf_inc, has_coeffs ? 1u : 0u);
        if (!has_coeffs) return;

        int last_pos = -1;
        for (int i = max_num_coeff - 1; i >= 0; --i) {
            if ((*coeffs)[static_cast<std::size_t>(i)] != 0) {
                last_pos = i;
                break;
            }
        }
        for (int i = 0; i < max_num_coeff - 1; ++i) {
            const bool sig = ((*coeffs)[static_cast<std::size_t>(i)] != 0);
            encode_decision(kSigOff[cat] + i, sig ? 1u : 0u);
            if (sig) {
                const bool is_last = (i == last_pos);
                encode_decision(kLastOff[cat] + i, is_last ? 1u : 0u);
                if (is_last) break;
            }
        }

        int num_eq1 = 0;
        int num_gt1 = 0;
        const int max_gt1_ctx = (cat == 3) ? 3 : 4;
        for (int i = last_pos; i >= 0; --i) {
            const int32_t c = (*coeffs)[static_cast<std::size_t>(i)];
            if (c == 0) continue;
            const uint32_t abs_c = static_cast<uint32_t>(c < 0 ? -c : c);
            const uint32_t val = abs_c - 1u;
            const int ctx0 = kAbsOff[cat] + ((num_gt1 != 0) ? 0 : std::min(4, 1 + num_eq1));
            if (val == 0u) {
                encode_decision(ctx0, 0u);
            } else {
                encode_decision(ctx0, 1u);
                const int ctx1 = kAbsOff[cat] + 5 + std::min(max_gt1_ctx, num_gt1);
                const uint32_t pref = std::min<uint32_t>(val, 14u);
                for (uint32_t b = 1u; b < pref; ++b) {
                    encode_decision(ctx1, 1u);
                }
                if (val < 14u) {
                    encode_decision(ctx1, 0u);
                } else {
                    encode_eg_bypass(val - 14u, 0);
                }
            }
            encode_bypass(c < 0 ? 1u : 0u);
            if (abs_c == 1u) ++num_eq1;
            else ++num_gt1;
        }
    }
};

// ============================================================================
// CABAC Arithmetic Decoder (ITU-T H.264 §9.3.3.2) — for built-in verification
// ============================================================================

struct CabacDecoder {
    BitReader br;
    CabacContexts ctx{};
    uint32_t range = 510u;
    uint32_t offset = 0u;
    bool error = false;

    bool init_engine() {
        range = 510u;
        offset = br.read(9);
        if (br.error) {
            error = true;
            return false;
        }
        return true;
    }

    uint32_t decode_decision(int ctx_idx) {
        uint8_t& state = ctx[static_cast<std::size_t>(ctx_idx)];
        const uint32_t p_state = static_cast<uint32_t>(state >> 1u);
        const uint32_t val_mps = static_cast<uint32_t>(state & 1u);
        const uint32_t q_range = (range >> 6u) & 3u;
        const uint32_t r_lps = kRangeTabLps[p_state][q_range];
        range -= r_lps;
        uint32_t bin = val_mps;
        if (offset >= range) {
            offset -= range;
            range = r_lps;
            bin = val_mps ^ 1u;
            if (p_state == 0u) {
                state = static_cast<uint8_t>(state ^ 1u);
            } else {
                state = static_cast<uint8_t>((static_cast<uint32_t>(kTransIdxLps[p_state]) << 1u) | val_mps);
            }
        } else {
            state = static_cast<uint8_t>((static_cast<uint32_t>(kTransIdxMps[p_state]) << 1u) | val_mps);
        }
        while (range < 256u) {
            range <<= 1u;
            offset = (offset << 1u) | br.read1();
        }
        if (br.error) error = true;
        return bin;
    }

    uint32_t decode_bypass() {
        offset = (offset << 1u) | br.read1();
        if (br.error) {
            error = true;
            return 0u;
        }
        if (offset >= range) {
            offset -= range;
            return 1u;
        }
        return 0u;
    }

    uint32_t decode_terminate() {
        range -= 2u;
        if (offset >= range) {
            return 1u;
        }
        while (range < 256u) {
            range <<= 1u;
            offset = (offset << 1u) | br.read1();
        }
        if (br.error) error = true;
        return 0u;
    }

    uint32_t decode_eg_bypass(int k) {
        int leading = 0;
        while (!error && decode_bypass() != 0u) {
            ++leading;
            if (leading > 24) {
                error = true;
                return 0u;
            }
        }
        if (error) return 0u;
        uint32_t prefix_sum = 0u;
        for (int i = 0; i < leading; ++i) {
            prefix_sum += (1u << static_cast<unsigned>(k + i));
        }
        uint32_t suf = 0u;
        const int bits = k + leading;
        for (int i = 0; i < bits; ++i) {
            suf = (suf << 1u) | decode_bypass();
        }
        return prefix_sum + suf;
    }

    int32_t decode_ref_idx(int ctx_inc, uint32_t max_ref) {
        if (decode_decision(54 + ctx_inc) == 0u) return 0;
        uint32_t val = 1u;
        while (!error && val <= max_ref) {
            const int c = (val == 1u) ? 58 : 59;
            if (decode_decision(c) == 0u) break;
            ++val;
        }
        if (val > max_ref) {
            error = true;
            return 0;
        }
        return static_cast<int32_t>(val);
    }

    int32_t decode_mvd(int comp, int ctx_inc) {
        const int base = (comp == 0) ? 40 : 47;
        if (decode_decision(base + ctx_inc) == 0u) return 0;
        static constexpr int kCtxOff[8] = {3, 4, 5, 6, 6, 6, 6, 6};
        uint32_t abs_v = 1u;
        while (abs_v < 9u) {
            if (decode_decision(base + kCtxOff[abs_v - 1u]) == 0u) break;
            ++abs_v;
        }
        if (abs_v == 9u) {
            const uint32_t suf = decode_eg_bypass(3);
            if (error || suf > 1000000u) {
                error = true;
                return 0;
            }
            abs_v = 9u + suf;
        }
        const uint32_t sign = decode_bypass();
        return (sign != 0u) ? -static_cast<int32_t>(abs_v) : static_cast<int32_t>(abs_v);
    }

    uint8_t decode_intra_suffix(int ctx_offset) {
        if (decode_decision(ctx_offset) == 0u) return 0u;
        if (decode_terminate() != 0u) return 25u;
        const uint32_t cbp_l = decode_decision(ctx_offset + 1);
        uint32_t cbp_c = decode_decision(ctx_offset + 2);
        if (cbp_c != 0u) {
            cbp_c += decode_decision(ctx_offset + 2);
        }
        const uint32_t pred_hi = decode_decision(ctx_offset + 3);
        const uint32_t pred_lo = decode_decision(ctx_offset + 3);
        const uint32_t pred = (pred_hi << 1u) | pred_lo;
        return static_cast<uint8_t>(1u + pred + cbp_c * 4u + cbp_l * 12u);
    }

    bool decode_residual_block(int cat, int max_num_coeff, int cbf_inc,
                               std::array<int32_t, 16>& coeffs) {
        static constexpr int kCbfOff[5] = {85, 89, 93, 97, 101};
        static constexpr int kSigOff[5] = {105, 120, 134, 149, 152};
        static constexpr int kLastOff[5] = {166, 181, 195, 210, 213};
        static constexpr int kAbsOff[5] = {227, 237, 247, 257, 266};

        coeffs.fill(0);
        if (decode_decision(kCbfOff[cat] + cbf_inc) == 0u) return false;

        int sig_pos[16]{};
        int num_sig = 0;
        for (int i = 0; i < max_num_coeff - 1; ++i) {
            if (decode_decision(kSigOff[cat] + i) != 0u) {
                sig_pos[num_sig++] = i;
                if (decode_decision(kLastOff[cat] + i) != 0u) break;
            }
            if (i == max_num_coeff - 2) {
                sig_pos[num_sig++] = max_num_coeff - 1;
            }
        }

        int num_eq1 = 0;
        int num_gt1 = 0;
        const int max_gt1_ctx = (cat == 3) ? 3 : 4;
        for (int k = num_sig - 1; k >= 0; --k) {
            const int ctx0 = kAbsOff[cat] + ((num_gt1 != 0) ? 0 : std::min(4, 1 + num_eq1));
            uint32_t val = 0u;
            if (decode_decision(ctx0) != 0u) {
                const int ctx1 = kAbsOff[cat] + 5 + std::min(max_gt1_ctx, num_gt1);
                val = 1u;
                while (val < 14u) {
                    if (decode_decision(ctx1) == 0u) break;
                    ++val;
                }
                if (val == 14u) {
                    const uint32_t suf = decode_eg_bypass(0);
                    if (error || suf > 65536u) {
                        error = true;
                        return false;
                    }
                    val = 14u + suf;
                }
            }
            const uint32_t sign = decode_bypass();
            const int32_t level = static_cast<int32_t>(val + 1u);
            coeffs[static_cast<std::size_t>(sig_pos[k])] = (sign != 0u) ? -level : level;
            if (val == 0u) ++num_eq1;
            else ++num_gt1;
        }
        return true;
    }
};

} // namespace

bool slices_equal(const SliceData& a, const SliceData& b) {
    if (a.slice_type_mod != b.slice_type_mod ||
        a.first_mb_in_slice != b.first_mb_in_slice ||
        a.slice_qp_y != b.slice_qp_y ||
        a.num_ref_idx_l0_active_minus1 != b.num_ref_idx_l0_active_minus1 ||
        a.num_ref_idx_l1_active_minus1 != b.num_ref_idx_l1_active_minus1 ||
        a.mbs.size() != b.mbs.size() ||
        a.mvds != b.mvds ||
        a.blocks != b.blocks ||
        a.pcm_bytes != b.pcm_bytes) {
        return false;
    }
    for (std::size_t i = 0; i < a.mbs.size(); ++i) {
        const MacroblockData& ma = a.mbs[i];
        const MacroblockData& mb = b.mbs[i];
        if (ma.is_skip != mb.is_skip ||
            ma.mb_type != mb.mb_type ||
            ma.cbp_luma != mb.cbp_luma ||
            ma.cbp_chroma != mb.cbp_chroma ||
            ma.mb_qp_delta != mb.mb_qp_delta ||
            ma.intra_chroma_pred_mode != mb.intra_chroma_pred_mode ||
            ma.prev_intra4x4_flag != mb.prev_intra4x4_flag ||
            ma.rem_intra4x4_mode != mb.rem_intra4x4_mode ||
            ma.sub_mb_type != mb.sub_mb_type ||
            ma.ref_idx != mb.ref_idx ||
            ma.mvd_count[0] != mb.mvd_count[0] ||
            ma.mvd_count[1] != mb.mvd_count[1] ||
            (ma.mvd_count[0] > 0u && ma.mvd_offset[0] != mb.mvd_offset[0]) ||
            (ma.mvd_count[1] > 0u && ma.mvd_offset[1] != mb.mvd_offset[1]) ||
            ma.cbf_mask != mb.cbf_mask ||
            (ma.cbf_mask != 0u && ma.first_block != mb.first_block) ||
            ma.pcm_offset != mb.pcm_offset) {
            return false;
        }
    }
    return true;
}

bool decode_cavlc_slice(const uint8_t* rbsp, std::size_t len,
                        const Sps& sps, const SliceHeader& sh,
                        SliceData& out, std::string& err) {
    out = SliceData{};
    out.slice_type_mod = sh.slice_type_mod;
    out.first_mb_in_slice = sh.first_mb_in_slice;
    out.slice_qp_y = sh.slice_qp_y;
    out.num_ref_idx_l0_active_minus1 = sh.num_ref_idx_l0_active_minus1;
    out.num_ref_idx_l1_active_minus1 = sh.num_ref_idx_l1_active_minus1;

    BitReader br(rbsp, len);
    br.skip(sh.data_bit_offset);
    if (br.error) {
        err = "slice header past end of RBSP";
        return false;
    }

    const uint32_t pic_w = sps.pic_width_in_mbs;
    const uint32_t pic_mbs = sps.pic_size_in_mbs();
    std::vector<CavlcNzState> row_nz(pic_w);
    CavlcNzState left_nz{};

    uint32_t mb_addr = sh.first_mb_in_slice;
    uint32_t k = 0;

    bool more_data = br.more_rbsp_data();
    while (more_data) {
        if (sh.slice_type_mod != 2u) {
            const uint32_t skip_run = br.read_ue();
            if (br.error || skip_run > pic_mbs - mb_addr) {
                err = "mb_skip_run out of bounds";
                return false;
            }
            for (uint32_t i = 0; i < skip_run; ++i) {
                MacroblockData skip_mb;
                skip_mb.is_skip = true;
                out.mbs.push_back(skip_mb);
                const uint32_t mb_x = mb_addr % pic_w;
                left_nz = CavlcNzState{};
                row_nz[mb_x] = left_nz;
                ++mb_addr;
                ++k;
            }
            more_data = br.more_rbsp_data();
            if (!more_data) break;
        }

        if (mb_addr >= pic_mbs) {
            err = "macroblock address exceeds picture size";
            return false;
        }

        const uint32_t mb_x = mb_addr % pic_w;
        const uint32_t mb_y = mb_addr / pic_w;
        const bool has_left = (mb_x > 0u) && (k >= 1u);
        const bool has_top = (mb_y > 0u) && (k >= pic_w);

        MacroblockData mb;
        CavlcNzState cur_nz{};
        if (!decode_cavlc_macroblock(br, sh, has_left, has_top,
                                     left_nz, row_nz[mb_x], cur_nz, out, mb, err)) {
            return false;
        }
        out.mbs.push_back(mb);
        left_nz = cur_nz;
        row_nz[mb_x] = cur_nz;
        ++mb_addr;
        ++k;

        more_data = br.more_rbsp_data();
    }

    if (out.mbs.empty()) {
        err = "empty CAVLC slice";
        return false;
    }
    if (!br.skip_trailing_bits_check()) {
        err = "invalid CAVLC slice rbsp_trailing_bits";
        return false;
    }
    return true;
}

bool encode_cabac_slice_nal(const uint8_t* in_rbsp, std::size_t in_rbsp_len,
                            uint8_t nal_header,
                            const Sps& sps, const SliceHeader& sh,
                            const SliceData& slice, uint32_t cabac_init_idc,
                            std::vector<uint8_t>& out_nal, std::string& err) {
    if (slice.mbs.empty()) {
        err = "cannot encode empty slice";
        return false;
    }

    std::vector<uint8_t> rbsp;
    write_cabac_slice_header(in_rbsp, in_rbsp_len, sh, cabac_init_idc, rbsp);

    CabacEncoder enc;
    enc.bw.buf = std::move(rbsp);
    enc.bw.reserve(in_rbsp_len + 64u);
    init_cabac_contexts(slice.slice_type_mod, cabac_init_idc, slice.slice_qp_y, enc.ctx);
    enc.init_engine();

    const uint32_t pic_w = sps.pic_width_in_mbs;
    const uint8_t st = slice.slice_type_mod;
    std::vector<CabacNeighborState> row_st(pic_w);
    CabacNeighborState left_st{};
    int prev_qp_delta_nz = 0;

    for (std::size_t k = 0; k < slice.mbs.size(); ++k) {
        const MacroblockData& mb = slice.mbs[k];
        const uint32_t mb_addr = slice.first_mb_in_slice + static_cast<uint32_t>(k);
        const uint32_t mb_x = mb_addr % pic_w;
        const uint32_t mb_y = mb_addr / pic_w;
        const bool has_left = (mb_x > 0u) && (k >= 1u);
        const bool has_top = (mb_y > 0u) && (k >= pic_w);
        const CabacNeighborState& top_st = row_st[mb_x];

        CabacNeighborState cur{};
        cur.clear_inter();

        // 1. mb_skip_flag (P and B slices)
        if (st != 2u) {
            const int base = (st == 0u) ? 11 : 24;
            const int cond_a = (has_left && !left_st.is_skip) ? 1 : 0;
            const int cond_b = (has_top && !top_st.is_skip) ? 1 : 0;
            enc.encode_decision(base + cond_a + cond_b, mb.is_skip ? 1u : 0u);
            if (mb.is_skip) {
                cur.is_skip = true;
                prev_qp_delta_nz = 0;
                left_st = cur;
                row_st[mb_x] = cur;
                enc.encode_terminate((k + 1u == slice.mbs.size()) ? 1u : 0u);
                continue;
            }
        }

        // 2. mb_type
        const bool is_intra = is_intra_mb(st, mb);
        const bool is_i16 = is_i_16x16_mb(st, mb);
        const bool is_pcm = is_i_pcm_mb(st, mb);
        cur.is_intra = is_intra;
        cur.is_i_pcm = is_pcm;
        cur.is_i_nxn = is_i_4x4_mb(st, mb);
        cur.is_b_direct_16x16 = (st == 1u && mb.mb_type == 0u);

        if (st == 2u) {
            // I-slice mb_type (ctx 3..10)
            const int cond_a = (has_left && !left_st.is_i_nxn) ? 1 : 0;
            const int cond_b = (has_top && !top_st.is_i_nxn) ? 1 : 0;
            if (mb.mb_type == 0u) {
                enc.encode_decision(3 + cond_a + cond_b, 0u);
            } else {
                enc.encode_decision(3 + cond_a + cond_b, 1u);
                if (is_pcm) {
                    enc.encode_terminate(1u);
                } else {
                    enc.encode_terminate(0u);
                    const uint32_t pred = i16x16_pred_mode(st, mb.mb_type);
                    const uint32_t cbp_c = i16x16_cbp_chroma(st, mb.mb_type);
                    const uint32_t cbp_l = (i16x16_cbp_luma(st, mb.mb_type) != 0u) ? 1u : 0u;
                    enc.encode_decision(6, cbp_l);
                    enc.encode_decision(7, cbp_c != 0u ? 1u : 0u);
                    if (cbp_c != 0u) {
                        enc.encode_decision(8, cbp_c == 2u ? 1u : 0u);
                    }
                    enc.encode_decision(9, (pred >> 1u) & 1u);
                    enc.encode_decision(10, pred & 1u);
                }
            }
        } else if (st == 0u) {
            // P-slice mb_type (prefix ctx 14..17, intra suffix ctx 17..20)
            if (is_intra) {
                enc.encode_decision(14, 1u);
                enc.encode_intra_suffix(17, static_cast<uint8_t>(mb.mb_type - 5u));
            } else {
                enc.encode_decision(14, 0u);
                if (mb.mb_type == 0u) { // 000
                    enc.encode_decision(15, 0u);
                    enc.encode_decision(16, 0u);
                } else if (mb.mb_type == 3u) { // 001
                    enc.encode_decision(15, 0u);
                    enc.encode_decision(16, 1u);
                } else if (mb.mb_type == 2u) { // 010
                    enc.encode_decision(15, 1u);
                    enc.encode_decision(17, 0u);
                } else { // 1: 011
                    enc.encode_decision(15, 1u);
                    enc.encode_decision(17, 1u);
                }
            }
        } else {
            // B-slice mb_type (prefix ctx 27..32, intra suffix ctx 32..35)
            const int cond_a = (has_left && !left_st.is_skip && !left_st.is_b_direct_16x16) ? 1 : 0;
            const int cond_b = (has_top && !top_st.is_skip && !top_st.is_b_direct_16x16) ? 1 : 0;
            const BinStr bs = is_intra ? kBMbTypeBins[23] : kBMbTypeBins[mb.mb_type];
            uint32_t bin1 = 0u;
            for (int b = 0; b < static_cast<int>(bs.len); ++b) {
                const uint32_t bit = (static_cast<uint32_t>(bs.bits) >>
                                      static_cast<unsigned>(bs.len - 1 - b)) & 1u;
                int c = 32;
                if (b == 0) c = 27 + cond_a + cond_b;
                else if (b == 1) { c = 30; bin1 = bit; }
                else if (b == 2) c = (bin1 != 0u) ? 31 : 32;
                enc.encode_decision(c, bit);
            }
            if (is_intra) {
                enc.encode_intra_suffix(32, static_cast<uint8_t>(mb.mb_type - 23u));
            }
        }

        // 3. I_PCM raw samples + arithmetic engine re-init
        if (is_pcm) {
            if (mb.pcm_offset < 0 || static_cast<std::size_t>(mb.pcm_offset) + 384u > slice.pcm_bytes.size()) {
                err = "missing I_PCM payload";
                return false;
            }
            const uint8_t* pcm = slice.pcm_bytes.data() + mb.pcm_offset;
            enc.bw.buf.insert(enc.bw.buf.end(), pcm, pcm + 384u);
            enc.init_engine();
            cur.cbp_luma = 15u;
            cur.cbp_chroma = 2u;
            cur.cbf_mask = 0x07FFFFFFu; // all 27 blocks treated as cbf=1
            prev_qp_delta_nz = 0;
            left_st = cur;
            row_st[mb_x] = cur;
            enc.encode_terminate((k + 1u == slice.mbs.size()) ? 1u : 0u);
            continue;
        }

        // 4. Prediction data (intra or inter)
        if (is_intra) {
            if (!is_i16) {
                for (int i = 0; i < 16; ++i) {
                    const uint32_t pf = mb.prev_intra4x4_flag[static_cast<std::size_t>(i)];
                    enc.encode_decision(68, pf);
                    if (pf == 0u) {
                        // ITU-T H.264 §9.3.2.4: FL binarization is LSB-first!
                        const uint32_t rm = mb.rem_intra4x4_mode[static_cast<std::size_t>(i)];
                        enc.encode_decision(69, rm & 1u);
                        enc.encode_decision(69, (rm >> 1u) & 1u);
                        enc.encode_decision(69, (rm >> 2u) & 1u);
                    }
                }
            }
            const int cond_a = (has_left && left_st.is_intra && !left_st.is_i_pcm &&
                                left_st.intra_chroma_pred_mode != 0u) ? 1 : 0;
            const int cond_b = (has_top && top_st.is_intra && !top_st.is_i_pcm &&
                                top_st.intra_chroma_pred_mode != 0u) ? 1 : 0;
            const uint32_t cpm = mb.intra_chroma_pred_mode;
            if (cpm == 0u) {
                enc.encode_decision(64 + cond_a + cond_b, 0u);
            } else {
                enc.encode_decision(64 + cond_a + cond_b, 1u);
                for (uint32_t v = 1u; v < cpm; ++v) enc.encode_decision(67, 1u);
                if (cpm < 3u) enc.encode_decision(67, 0u);
            }
            cur.intra_chroma_pred_mode = mb.intra_chroma_pred_mode;
        } else if ((st == 0u && mb.mb_type == 3u) || (st == 1u && mb.mb_type == 22u)) {
            // sub_mb_pred
            for (int s = 0; s < 4; ++s) {
                const uint8_t smt = mb.sub_mb_type[static_cast<std::size_t>(s)];
                if (st == 0u) {
                    if (smt == 0u) { // 1
                        enc.encode_decision(21, 1u);
                    } else if (smt == 1u) { // 00
                        enc.encode_decision(21, 0u);
                        enc.encode_decision(22, 0u);
                    } else if (smt == 2u) { // 011
                        enc.encode_decision(21, 0u);
                        enc.encode_decision(22, 1u);
                        enc.encode_decision(23, 1u);
                    } else { // 3: 010
                        enc.encode_decision(21, 0u);
                        enc.encode_decision(22, 1u);
                        enc.encode_decision(23, 0u);
                    }
                } else {
                    const BinStr bs = kBSubMbTypeBins[smt];
                    uint32_t bin1 = 0u;
                    for (int b = 0; b < static_cast<int>(bs.len); ++b) {
                        const uint32_t bit = (static_cast<uint32_t>(bs.bits) >>
                                              static_cast<unsigned>(bs.len - 1 - b)) & 1u;
                        int c = 39;
                        if (b == 0) c = 36;
                        else if (b == 1) { c = 37; bin1 = bit; }
                        else if (b == 2) c = (bin1 != 0u) ? 38 : 39;
                        enc.encode_decision(c, bit);
                    }
                }
            }

            // ref_idx_l0 & ref_idx_l1
            for (int list = 0; list < (st == 1u ? 2 : 1); ++list) {
                const uint32_t max_ref = (list == 0) ? slice.num_ref_idx_l0_active_minus1
                                                     : slice.num_ref_idx_l1_active_minus1;
                for (int s = 0; s < 4; ++s) {
                    const uint8_t smt = mb.sub_mb_type[static_cast<std::size_t>(s)];
                    const bool need = (st == 0u)
                        ? (list == 0)
                        : ((list == 0) ? has_pred_l0(kBSubMbTypeInfo[smt].dir)
                                       : has_pred_l1(kBSubMbTypeInfo[smt].dir));
                    if (!need) continue;
                    const int bx = (s % 2) * 2;
                    const int by = (s / 2) * 2;
                    const int8_t r = mb.ref_idx[static_cast<std::size_t>(list)][static_cast<std::size_t>(s)];
                    if (max_ref > 0u) {
                        const int inc = ref_idx_ctx_inc(list, bx, by, has_left, has_top, cur, left_st, top_st);
                        enc.encode_ref_idx(inc, r);
                    }
                    fill_ref_rect(cur, list, bx, by, 2, 2, r);
                }
            }

            // mvd_l0 & mvd_l1
            for (int list = 0; list < (st == 1u ? 2 : 1); ++list) {
                uint32_t mi = mb.mvd_offset[list];
                for (int s = 0; s < 4; ++s) {
                    const uint8_t smt = mb.sub_mb_type[static_cast<std::size_t>(s)];
                    const bool need = (st == 0u)
                        ? (list == 0)
                        : ((list == 0) ? has_pred_l0(kBSubMbTypeInfo[smt].dir)
                                       : has_pred_l1(kBSubMbTypeInfo[smt].dir));
                    if (!need) continue;
                    const PartShape shape = (st == 0u)
                        ? (smt == 0u ? PartShape::p8x8 : (smt == 1u ? PartShape::p8x4 : (smt == 2u ? PartShape::p4x8 : PartShape::p4x4)))
                        : kBSubMbTypeInfo[smt].shape;
                    const int bx = (s % 2) * 2;
                    const int by = (s / 2) * 2;
                    const int nparts = (shape == PartShape::p8x8) ? 1 : (shape == PartShape::p4x4 ? 4 : 2);
                    for (int p = 0; p < nparts; ++p) {
                        int px = bx, py = by, pw = 2, ph = 2;
                        if (shape == PartShape::p8x4) { py = by + p; ph = 1; }
                        else if (shape == PartShape::p4x8) { px = bx + p; pw = 1; }
                        else if (shape == PartShape::p4x4) { px = bx + (p % 2); py = by + (p / 2); pw = 1; ph = 1; }
                        const auto mv = slice.mvds[mi++];
                        const int inc_x = mvd_ctx_inc(list, 0, px, py, has_left, has_top, cur, left_st, top_st);
                        const int inc_y = mvd_ctx_inc(list, 1, px, py, has_left, has_top, cur, left_st, top_st);
                        enc.encode_mvd(0, inc_x, mv[0]);
                        enc.encode_mvd(1, inc_y, mv[1]);
                        fill_mvd_rect(cur, list, px, py, pw, ph, mv[0], mv[1]);
                    }
                }
            }
        } else {
            // non-8x8 Inter mb_pred
            int nparts = 1;
            PartShape shape = PartShape::p16x16;
            PredDir dirs[2] = {PredDir::l0, PredDir::none};
            if (st == 0u) {
                shape = (mb.mb_type == 0u) ? PartShape::p16x16
                      : (mb.mb_type == 1u ? PartShape::p16x8 : PartShape::p8x16);
                nparts = (mb.mb_type == 0u) ? 1 : 2;
                dirs[0] = PredDir::l0;
                dirs[1] = PredDir::l0;
            } else {
                const BMbTypeInfo& bi = kBMbTypeInfo[mb.mb_type];
                shape = bi.shape;
                nparts = bi.is_direct ? 0 : (shape == PartShape::p16x16 ? 1 : 2);
                dirs[0] = bi.dir0;
                dirs[1] = bi.dir1;
            }

            auto part_rect = [&](int p, int& px, int& py, int& pw, int& ph) {
                if (shape == PartShape::p16x16) { px = 0; py = 0; pw = 4; ph = 4; }
                else if (shape == PartShape::p16x8) { px = 0; py = p * 2; pw = 4; ph = 2; }
                else { px = p * 2; py = 0; pw = 2; ph = 4; }
            };

            for (int list = 0; list < (st == 1u ? 2 : 1); ++list) {
                const uint32_t max_ref = (list == 0) ? slice.num_ref_idx_l0_active_minus1
                                                     : slice.num_ref_idx_l1_active_minus1;
                for (int p = 0; p < nparts; ++p) {
                    const bool need = (list == 0) ? has_pred_l0(dirs[p]) : has_pred_l1(dirs[p]);
                    if (!need) continue;
                    int px = 0, py = 0, pw = 4, ph = 4;
                    part_rect(p, px, py, pw, ph);
                    const int8_t r = mb.ref_idx[static_cast<std::size_t>(list)][static_cast<std::size_t>(p)];
                    if (max_ref > 0u) {
                        const int inc = ref_idx_ctx_inc(list, px, py, has_left, has_top, cur, left_st, top_st);
                        enc.encode_ref_idx(inc, r);
                    }
                    fill_ref_rect(cur, list, px, py, pw, ph, r);
                }
            }
            for (int list = 0; list < (st == 1u ? 2 : 1); ++list) {
                uint32_t mi = mb.mvd_offset[list];
                for (int p = 0; p < nparts; ++p) {
                    const bool need = (list == 0) ? has_pred_l0(dirs[p]) : has_pred_l1(dirs[p]);
                    if (!need) continue;
                    int px = 0, py = 0, pw = 4, ph = 4;
                    part_rect(p, px, py, pw, ph);
                    const auto mv = slice.mvds[mi++];
                    const int inc_x = mvd_ctx_inc(list, 0, px, py, has_left, has_top, cur, left_st, top_st);
                    const int inc_y = mvd_ctx_inc(list, 1, px, py, has_left, has_top, cur, left_st, top_st);
                    enc.encode_mvd(0, inc_x, mv[0]);
                    enc.encode_mvd(1, inc_y, mv[1]);
                    fill_mvd_rect(cur, list, px, py, pw, ph, mv[0], mv[1]);
                }
            }
        }

        // 5. coded_block_pattern (not coded for I_16x16)
        if (!is_i16) {
            uint8_t cur_cbp_l = 0u;
            for (int i8 = 0; i8 < 4; ++i8) {
                const int lx = i8 % 2;
                const int ly = i8 / 2;
                int cond_a = 0;
                if (lx > 0) {
                    cond_a = ((cur_cbp_l & (1u << static_cast<unsigned>(ly * 2))) == 0u) ? 1 : 0;
                } else if (has_left && !left_st.is_i_pcm) {
                    cond_a = (left_st.is_skip || ((left_st.cbp_luma & (1u << static_cast<unsigned>(ly * 2 + 1))) == 0u)) ? 1 : 0;
                }
                int cond_b = 0;
                if (ly > 0) {
                    cond_b = ((cur_cbp_l & (1u << static_cast<unsigned>(lx))) == 0u) ? 1 : 0;
                } else if (has_top && !top_st.is_i_pcm) {
                    cond_b = (top_st.is_skip || ((top_st.cbp_luma & (1u << static_cast<unsigned>(2 + lx))) == 0u)) ? 1 : 0;
                }
                const uint32_t bit = (static_cast<uint32_t>(mb.cbp_luma) >> static_cast<unsigned>(i8)) & 1u;
                enc.encode_decision(73 + cond_a + 2 * cond_b, bit);
                if (bit != 0u) cur_cbp_l = static_cast<uint8_t>(cur_cbp_l | (1u << static_cast<unsigned>(i8)));
            }
            const int ca0 = (has_left && (left_st.is_i_pcm || (!left_st.is_skip && left_st.cbp_chroma != 0u))) ? 1 : 0;
            const int cb0 = (has_top && (top_st.is_i_pcm || (!top_st.is_skip && top_st.cbp_chroma != 0u))) ? 1 : 0;
            enc.encode_decision(77 + ca0 + 2 * cb0, mb.cbp_chroma != 0u ? 1u : 0u);
            if (mb.cbp_chroma != 0u) {
                const int ca1 = (has_left && (left_st.is_i_pcm || (!left_st.is_skip && left_st.cbp_chroma == 2u))) ? 1 : 0;
                const int cb1 = (has_top && (top_st.is_i_pcm || (!top_st.is_skip && top_st.cbp_chroma == 2u))) ? 1 : 0;
                enc.encode_decision(81 + ca1 + 2 * cb1, mb.cbp_chroma == 2u ? 1u : 0u);
            }
        }
        cur.cbp_luma = mb.cbp_luma;
        cur.cbp_chroma = mb.cbp_chroma;

        // 6. mb_qp_delta + residual
        if (mb.cbp_luma > 0u || mb.cbp_chroma > 0u || is_i16) {
            const int32_t d = mb.mb_qp_delta;
            const uint32_t mapped = (d > 0) ? static_cast<uint32_t>(2 * d - 1)
                                            : static_cast<uint32_t>(-2 * d);
            if (mapped == 0u) {
                enc.encode_decision(60 + prev_qp_delta_nz, 0u);
            } else {
                enc.encode_decision(60 + prev_qp_delta_nz, 1u);
                for (uint32_t i = 1u; i < mapped; ++i) {
                    enc.encode_decision((i == 1u) ? 62 : 63, 1u);
                }
                enc.encode_decision((mapped == 1u) ? 62 : 63, 0u);
            }
            prev_qp_delta_nz = (d != 0) ? 1 : 0;

            uint32_t blk_cursor = mb.first_block;
            auto encode_blk = [&](int cat, int max_c, int idx, int plane, unsigned bit) {
                const int inc = cbf_ctx_inc(cat, idx, plane, is_intra, has_left, has_top, cur, left_st, top_st);
                const bool nz = ((mb.cbf_mask >> bit) & 1u) != 0u;
                const std::array<int32_t, 16>* ptr = nz ? &slice.blocks[blk_cursor++] : nullptr;
                enc.encode_residual_block(cat, max_c, inc, nz, ptr);
                if (nz) cur.cbf_mask |= (1u << bit);
            };

            if (is_i16) {
                encode_blk(0, 16, 0, 0, 0u);
                if (mb.cbp_luma != 0u) {
                    for (int blk = 0; blk < 16; ++blk) {
                        encode_blk(1, 15, blk, 0, static_cast<unsigned>(1 + blk));
                    }
                }
            } else {
                for (int i8 = 0; i8 < 4; ++i8) {
                    if ((mb.cbp_luma & (1u << static_cast<unsigned>(i8))) == 0u) continue;
                    for (int i4 = 0; i4 < 4; ++i4) {
                        const int blk = i8 * 4 + i4;
                        encode_blk(2, 16, blk, 0, static_cast<unsigned>(1 + blk));
                    }
                }
            }
            if (mb.cbp_chroma >= 1u) {
                for (int plane = 0; plane < 2; ++plane) {
                    encode_blk(3, 4, 0, plane, static_cast<unsigned>(17 + plane));
                }
            }
            if (mb.cbp_chroma == 2u) {
                for (int plane = 0; plane < 2; ++plane) {
                    for (int cidx = 0; cidx < 4; ++cidx) {
                        encode_blk(4, 15, cidx, plane, static_cast<unsigned>(19 + plane * 4 + cidx));
                    }
                }
            }
        } else {
            prev_qp_delta_nz = 0;
        }

        left_st = cur;
        row_st[mb_x] = cur;
        enc.encode_terminate((k + 1u == slice.mbs.size()) ? 1u : 0u);
    }

    // RBSP -> EBSP (with 1-byte NAL header)
    std::vector<uint8_t> ebsp;
    rbsp_to_ebsp(enc.bw.buf.data(), enc.bw.buf.size(), ebsp);

    // ITU-T H.264 §7.4.2.10 cabac_zero_word stuffing for 4:2:0 8-bit (RawMbBits = 3072)
    const int64_t excess_bins = 32 * static_cast<int64_t>(enc.bin_count) -
                                3072 * static_cast<int64_t>(slice.mbs.size());
    if (excess_bins > 0) {
        const int64_t min_bytes = (3 * excess_bins + 1023) / 1024;
        const int64_t cur_nal_bytes = 1 + static_cast<int64_t>(ebsp.size());
        if (min_bytes > cur_nal_bytes) {
            const int64_t zero_words = (min_bytes - cur_nal_bytes + 2) / 3;
            ebsp.reserve(ebsp.size() + static_cast<std::size_t>(zero_words) * 3u);
            for (int64_t w = 0; w < zero_words; ++w) {
                ebsp.push_back(0x00u);
                ebsp.push_back(0x00u);
                ebsp.push_back(0x03u);
            }
        }
    }

    out_nal.clear();
    out_nal.reserve(1u + ebsp.size());
    out_nal.push_back(nal_header);
    out_nal.insert(out_nal.end(), ebsp.begin(), ebsp.end());
    return true;
}

bool decode_cabac_slice(const uint8_t* rbsp, std::size_t len,
                        const Sps& sps, const SliceHeader& sh,
                        SliceData& out, std::string& err) {
    out = SliceData{};
    out.slice_type_mod = sh.slice_type_mod;
    out.first_mb_in_slice = sh.first_mb_in_slice;
    out.slice_qp_y = sh.slice_qp_y;
    out.num_ref_idx_l0_active_minus1 = sh.num_ref_idx_l0_active_minus1;
    out.num_ref_idx_l1_active_minus1 = sh.num_ref_idx_l1_active_minus1;

    CabacDecoder dec;
    dec.br = BitReader(rbsp, len);
    dec.br.skip(sh.data_bit_offset);
    // verify cabac_alignment_one_bit
    while (!dec.br.byte_aligned()) {
        if (dec.br.read1() != 1u) {
            err = "invalid cabac_alignment_one_bit";
            return false;
        }
    }
    if (dec.br.error || !dec.init_engine()) {
        err = "truncated CABAC slice init";
        return false;
    }

    init_cabac_contexts(sh.slice_type_mod, sh.cabac_init_idc, sh.slice_qp_y, dec.ctx);

    const uint32_t pic_w = sps.pic_width_in_mbs;
    const uint32_t pic_mbs = sps.pic_size_in_mbs();
    const uint8_t st = sh.slice_type_mod;
    std::vector<CabacNeighborState> row_st(pic_w);
    CabacNeighborState left_st{};
    int prev_qp_delta_nz = 0;

    uint32_t mb_addr = sh.first_mb_in_slice;
    uint32_t k = 0;

    while (true) {
        if (mb_addr >= pic_mbs) {
            err = "CABAC slice exceeds picture size";
            return false;
        }
        const uint32_t mb_x = mb_addr % pic_w;
        const uint32_t mb_y = mb_addr / pic_w;
        const bool has_left = (mb_x > 0u) && (k >= 1u);
        const bool has_top = (mb_y > 0u) && (k >= pic_w);
        const CabacNeighborState& top_st = row_st[mb_x];

        MacroblockData mb;
        CabacNeighborState cur{};
        cur.clear_inter();

        if (st != 2u) {
            const int base = (st == 0u) ? 11 : 24;
            const int cond_a = (has_left && !left_st.is_skip) ? 1 : 0;
            const int cond_b = (has_top && !top_st.is_skip) ? 1 : 0;
            if (dec.decode_decision(base + cond_a + cond_b) != 0u) {
                mb.is_skip = true;
                cur.is_skip = true;
                prev_qp_delta_nz = 0;
                out.mbs.push_back(mb);
                left_st = cur;
                row_st[mb_x] = cur;
                ++mb_addr;
                ++k;
                const uint32_t eos = dec.decode_terminate();
                if (dec.error) { err = "CABAC decode error after skip"; return false; }
                if (eos != 0u) break;
                continue;
            }
        }

        // decode mb_type
        if (st == 2u) {
            const int cond_a = (has_left && !left_st.is_i_nxn) ? 1 : 0;
            const int cond_b = (has_top && !top_st.is_i_nxn) ? 1 : 0;
            if (dec.decode_decision(3 + cond_a + cond_b) == 0u) {
                mb.mb_type = 0u;
            } else if (dec.decode_terminate() != 0u) {
                mb.mb_type = 25u;
            } else {
                const uint32_t cbp_l = dec.decode_decision(6);
                uint32_t cbp_c = dec.decode_decision(7);
                if (cbp_c != 0u) cbp_c += dec.decode_decision(8);
                const uint32_t p_hi = dec.decode_decision(9);
                const uint32_t p_lo = dec.decode_decision(10);
                mb.mb_type = static_cast<uint8_t>(1u + ((p_hi << 1u) | p_lo) + cbp_c * 4u + cbp_l * 12u);
            }
        } else if (st == 0u) {
            if (dec.decode_decision(14) != 0u) {
                mb.mb_type = static_cast<uint8_t>(5u + dec.decode_intra_suffix(17));
            } else if (dec.decode_decision(15) == 0u) {
                mb.mb_type = (dec.decode_decision(16) == 0u) ? 0u : 3u;
            } else {
                mb.mb_type = (dec.decode_decision(17) == 0u) ? 2u : 1u;
            }
        } else {
            const int cond_a = (has_left && !left_st.is_skip && !left_st.is_b_direct_16x16) ? 1 : 0;
            const int cond_b = (has_top && !top_st.is_skip && !top_st.is_b_direct_16x16) ? 1 : 0;
            if (dec.decode_decision(27 + cond_a + cond_b) == 0u) {
                mb.mb_type = 0u;
            } else if (dec.decode_decision(30) == 0u) {
                mb.mb_type = static_cast<uint8_t>(1u + dec.decode_decision(32));
            } else if (dec.decode_decision(31) == 0u) {
                const uint32_t b3 = dec.decode_decision(32);
                const uint32_t b4 = dec.decode_decision(32);
                const uint32_t b5 = dec.decode_decision(32);
                mb.mb_type = static_cast<uint8_t>(3u + (b3 << 2u) + (b4 << 1u) + b5);
            } else {
                const uint32_t b3 = dec.decode_decision(32);
                const uint32_t b4 = dec.decode_decision(32);
                const uint32_t b5 = dec.decode_decision(32);
                if (b3 == 0u) {
                    const uint32_t b6 = dec.decode_decision(32);
                    mb.mb_type = static_cast<uint8_t>(12u + (b4 << 2u) + (b5 << 1u) + b6);
                } else if (b4 == 0u) {
                    if (b5 == 0u) {
                        mb.mb_type = static_cast<uint8_t>(20u + dec.decode_decision(32));
                    } else {
                        mb.mb_type = static_cast<uint8_t>(23u + dec.decode_intra_suffix(32));
                    }
                } else {
                    mb.mb_type = (b5 == 0u) ? 11u : 22u;
                }
            }
        }
        if (dec.error) { err = "CABAC decode error in mb_type"; return false; }

        const bool is_intra = is_intra_mb(st, mb);
        const bool is_i16 = is_i_16x16_mb(st, mb);
        const bool is_pcm = is_i_pcm_mb(st, mb);
        cur.is_intra = is_intra;
        cur.is_i_pcm = is_pcm;
        cur.is_i_nxn = is_i_4x4_mb(st, mb);
        cur.is_b_direct_16x16 = (st == 1u && mb.mb_type == 0u);

        if (is_pcm) {
            while (!dec.br.byte_aligned()) {
                if (dec.br.read1() != 0u) {
                    err = "non-zero CABAC I_PCM alignment bit";
                    return false;
                }
            }
            if (dec.br.bits_left() < std::size_t{384} * std::size_t{8}) {
                err = "truncated CABAC I_PCM bytes";
                return false;
            }
            mb.pcm_offset = static_cast<int32_t>(out.pcm_bytes.size());
            const std::size_t boff = dec.br.bit_pos >> 3u;
            out.pcm_bytes.insert(out.pcm_bytes.end(),
                                 dec.br.data + boff, dec.br.data + boff + 384u);
            dec.br.skip(std::size_t{384} * std::size_t{8});
            if (!dec.init_engine()) {
                err = "truncated CABAC re-init after I_PCM";
                return false;
            }
            cur.cbp_luma = 15u;
            cur.cbp_chroma = 2u;
            cur.cbf_mask = 0x07FFFFFFu;
            prev_qp_delta_nz = 0;
            out.mbs.push_back(mb);
            left_st = cur;
            row_st[mb_x] = cur;
            ++mb_addr;
            ++k;
            const uint32_t eos = dec.decode_terminate();
            if (dec.error) { err = "CABAC decode error after I_PCM"; return false; }
            if (eos != 0u) break;
            continue;
        }

        if (is_intra) {
            if (!is_i16) {
                for (int i = 0; i < 16; ++i) {
                    const uint32_t pf = dec.decode_decision(68);
                    mb.prev_intra4x4_flag[static_cast<std::size_t>(i)] = static_cast<uint8_t>(pf);
                    if (pf == 0u) {
                        uint32_t rm = 0u;
                        rm |= dec.decode_decision(69) << 0u;
                        rm |= dec.decode_decision(69) << 1u;
                        rm |= dec.decode_decision(69) << 2u;
                        mb.rem_intra4x4_mode[static_cast<std::size_t>(i)] = static_cast<uint8_t>(rm);
                    }
                }
            }
            const int cond_a = (has_left && left_st.is_intra && !left_st.is_i_pcm &&
                                left_st.intra_chroma_pred_mode != 0u) ? 1 : 0;
            const int cond_b = (has_top && top_st.is_intra && !top_st.is_i_pcm &&
                                top_st.intra_chroma_pred_mode != 0u) ? 1 : 0;
            uint32_t cpm = 0u;
            if (dec.decode_decision(64 + cond_a + cond_b) != 0u) {
                cpm = 1u;
                if (dec.decode_decision(67) != 0u) {
                    cpm = 2u + dec.decode_decision(67);
                }
            }
            mb.intra_chroma_pred_mode = static_cast<uint8_t>(cpm);
            cur.intra_chroma_pred_mode = mb.intra_chroma_pred_mode;
        } else if ((st == 0u && mb.mb_type == 3u) || (st == 1u && mb.mb_type == 22u)) {
            for (int s = 0; s < 4; ++s) {
                uint8_t smt = 0u;
                if (st == 0u) {
                    if (dec.decode_decision(21) != 0u) smt = 0u;
                    else if (dec.decode_decision(22) == 0u) smt = 1u;
                    else smt = (dec.decode_decision(23) != 0u) ? 2u : 3u;
                } else {
                    if (dec.decode_decision(36) == 0u) smt = 0u;
                    else if (dec.decode_decision(37) == 0u) smt = static_cast<uint8_t>(1u + dec.decode_decision(39));
                    else if (dec.decode_decision(38) == 0u) {
                        const uint32_t b3 = dec.decode_decision(39);
                        const uint32_t b4 = dec.decode_decision(39);
                        smt = static_cast<uint8_t>(3u + (b3 << 1u) + b4);
                    } else if (dec.decode_decision(39) == 0u) {
                        const uint32_t b4 = dec.decode_decision(39);
                        const uint32_t b5 = dec.decode_decision(39);
                        smt = static_cast<uint8_t>(7u + (b4 << 1u) + b5);
                    } else {
                        smt = static_cast<uint8_t>(11u + dec.decode_decision(39));
                    }
                }
                mb.sub_mb_type[static_cast<std::size_t>(s)] = smt;
            }
            for (int list = 0; list < (st == 1u ? 2 : 1); ++list) {
                const uint32_t max_ref = (list == 0) ? out.num_ref_idx_l0_active_minus1
                                                     : out.num_ref_idx_l1_active_minus1;
                for (int s = 0; s < 4; ++s) {
                    const uint8_t smt = mb.sub_mb_type[static_cast<std::size_t>(s)];
                    const bool need = (st == 0u)
                        ? (list == 0)
                        : ((list == 0) ? has_pred_l0(kBSubMbTypeInfo[smt].dir)
                                       : has_pred_l1(kBSubMbTypeInfo[smt].dir));
                    if (!need) continue;
                    const int bx = (s % 2) * 2;
                    const int by = (s / 2) * 2;
                    int32_t r = 0;
                    if (max_ref > 0u) {
                        const int inc = ref_idx_ctx_inc(list, bx, by, has_left, has_top, cur, left_st, top_st);
                        r = dec.decode_ref_idx(inc, max_ref);
                    }
                    mb.ref_idx[static_cast<std::size_t>(list)][static_cast<std::size_t>(s)] = static_cast<int8_t>(r);
                    fill_ref_rect(cur, list, bx, by, 2, 2, static_cast<int8_t>(r));
                }
            }
            for (int list = 0; list < (st == 1u ? 2 : 1); ++list) {
                mb.mvd_offset[list] = static_cast<uint32_t>(out.mvds.size());
                for (int s = 0; s < 4; ++s) {
                    const uint8_t smt = mb.sub_mb_type[static_cast<std::size_t>(s)];
                    const bool need = (st == 0u)
                        ? (list == 0)
                        : ((list == 0) ? has_pred_l0(kBSubMbTypeInfo[smt].dir)
                                       : has_pred_l1(kBSubMbTypeInfo[smt].dir));
                    if (!need) continue;
                    const PartShape shape = (st == 0u)
                        ? (smt == 0u ? PartShape::p8x8 : (smt == 1u ? PartShape::p8x4 : (smt == 2u ? PartShape::p4x8 : PartShape::p4x4)))
                        : kBSubMbTypeInfo[smt].shape;
                    const int bx = (s % 2) * 2;
                    const int by = (s / 2) * 2;
                    const int nparts = (shape == PartShape::p8x8) ? 1 : (shape == PartShape::p4x4 ? 4 : 2);
                    for (int p = 0; p < nparts; ++p) {
                        int px = bx, py = by, pw = 2, ph = 2;
                        if (shape == PartShape::p8x4) { py = by + p; ph = 1; }
                        else if (shape == PartShape::p4x8) { px = bx + p; pw = 1; }
                        else if (shape == PartShape::p4x4) { px = bx + (p % 2); py = by + (p / 2); pw = 1; ph = 1; }
                        const int inc_x = mvd_ctx_inc(list, 0, px, py, has_left, has_top, cur, left_st, top_st);
                        const int inc_y = mvd_ctx_inc(list, 1, px, py, has_left, has_top, cur, left_st, top_st);
                        const int32_t dx = dec.decode_mvd(0, inc_x);
                        const int32_t dy = dec.decode_mvd(1, inc_y);
                        out.mvds.push_back({dx, dy});
                        ++mb.mvd_count[list];
                        fill_mvd_rect(cur, list, px, py, pw, ph, dx, dy);
                    }
                }
            }
        } else {
            int nparts = 1;
            PartShape shape = PartShape::p16x16;
            PredDir dirs[2] = {PredDir::l0, PredDir::none};
            if (st == 0u) {
                shape = (mb.mb_type == 0u) ? PartShape::p16x16
                      : (mb.mb_type == 1u ? PartShape::p16x8 : PartShape::p8x16);
                nparts = (mb.mb_type == 0u) ? 1 : 2;
                dirs[0] = PredDir::l0;
                dirs[1] = PredDir::l0;
            } else {
                const BMbTypeInfo& bi = kBMbTypeInfo[mb.mb_type];
                shape = bi.shape;
                nparts = bi.is_direct ? 0 : (shape == PartShape::p16x16 ? 1 : 2);
                dirs[0] = bi.dir0;
                dirs[1] = bi.dir1;
            }
            auto part_rect = [&](int p, int& px, int& py, int& pw, int& ph) {
                if (shape == PartShape::p16x16) { px = 0; py = 0; pw = 4; ph = 4; }
                else if (shape == PartShape::p16x8) { px = 0; py = p * 2; pw = 4; ph = 2; }
                else { px = p * 2; py = 0; pw = 2; ph = 4; }
            };
            for (int list = 0; list < (st == 1u ? 2 : 1); ++list) {
                const uint32_t max_ref = (list == 0) ? out.num_ref_idx_l0_active_minus1
                                                     : out.num_ref_idx_l1_active_minus1;
                for (int p = 0; p < nparts; ++p) {
                    const bool need = (list == 0) ? has_pred_l0(dirs[p]) : has_pred_l1(dirs[p]);
                    if (!need) continue;
                    int px = 0, py = 0, pw = 4, ph = 4;
                    part_rect(p, px, py, pw, ph);
                    int32_t r = 0;
                    if (max_ref > 0u) {
                        const int inc = ref_idx_ctx_inc(list, px, py, has_left, has_top, cur, left_st, top_st);
                        r = dec.decode_ref_idx(inc, max_ref);
                    }
                    mb.ref_idx[static_cast<std::size_t>(list)][static_cast<std::size_t>(p)] = static_cast<int8_t>(r);
                    fill_ref_rect(cur, list, px, py, pw, ph, static_cast<int8_t>(r));
                }
            }
            for (int list = 0; list < (st == 1u ? 2 : 1); ++list) {
                mb.mvd_offset[list] = static_cast<uint32_t>(out.mvds.size());
                for (int p = 0; p < nparts; ++p) {
                    const bool need = (list == 0) ? has_pred_l0(dirs[p]) : has_pred_l1(dirs[p]);
                    if (!need) continue;
                    int px = 0, py = 0, pw = 4, ph = 4;
                    part_rect(p, px, py, pw, ph);
                    const int inc_x = mvd_ctx_inc(list, 0, px, py, has_left, has_top, cur, left_st, top_st);
                    const int inc_y = mvd_ctx_inc(list, 1, px, py, has_left, has_top, cur, left_st, top_st);
                    const int32_t dx = dec.decode_mvd(0, inc_x);
                    const int32_t dy = dec.decode_mvd(1, inc_y);
                    out.mvds.push_back({dx, dy});
                    ++mb.mvd_count[list];
                    fill_mvd_rect(cur, list, px, py, pw, ph, dx, dy);
                }
            }
        }

        if (is_i16) {
            mb.cbp_luma = i16x16_cbp_luma(st, mb.mb_type);
            mb.cbp_chroma = i16x16_cbp_chroma(st, mb.mb_type);
        } else {
            uint8_t cur_cbp_l = 0u;
            for (int i8 = 0; i8 < 4; ++i8) {
                const int lx = i8 % 2;
                const int ly = i8 / 2;
                int cond_a = 0;
                if (lx > 0) {
                    cond_a = ((cur_cbp_l & (1u << static_cast<unsigned>(ly * 2))) == 0u) ? 1 : 0;
                } else if (has_left && !left_st.is_i_pcm) {
                    cond_a = (left_st.is_skip || ((left_st.cbp_luma & (1u << static_cast<unsigned>(ly * 2 + 1))) == 0u)) ? 1 : 0;
                }
                int cond_b = 0;
                if (ly > 0) {
                    cond_b = ((cur_cbp_l & (1u << static_cast<unsigned>(lx))) == 0u) ? 1 : 0;
                } else if (has_top && !top_st.is_i_pcm) {
                    cond_b = (top_st.is_skip || ((top_st.cbp_luma & (1u << static_cast<unsigned>(2 + lx))) == 0u)) ? 1 : 0;
                }
                if (dec.decode_decision(73 + cond_a + 2 * cond_b) != 0u) {
                    cur_cbp_l = static_cast<uint8_t>(cur_cbp_l | (1u << static_cast<unsigned>(i8)));
                }
            }
            mb.cbp_luma = cur_cbp_l;
            const int ca0 = (has_left && (left_st.is_i_pcm || (!left_st.is_skip && left_st.cbp_chroma != 0u))) ? 1 : 0;
            const int cb0 = (has_top && (top_st.is_i_pcm || (!top_st.is_skip && top_st.cbp_chroma != 0u))) ? 1 : 0;
            uint8_t cbp_c = 0u;
            if (dec.decode_decision(77 + ca0 + 2 * cb0) != 0u) {
                const int ca1 = (has_left && (left_st.is_i_pcm || (!left_st.is_skip && left_st.cbp_chroma == 2u))) ? 1 : 0;
                const int cb1 = (has_top && (top_st.is_i_pcm || (!top_st.is_skip && top_st.cbp_chroma == 2u))) ? 1 : 0;
                cbp_c = (dec.decode_decision(81 + ca1 + 2 * cb1) != 0u) ? 2u : 1u;
            }
            mb.cbp_chroma = cbp_c;
        }
        cur.cbp_luma = mb.cbp_luma;
        cur.cbp_chroma = mb.cbp_chroma;

        if (mb.cbp_luma > 0u || mb.cbp_chroma > 0u || is_i16) {
            uint32_t mapped = 0u;
            if (dec.decode_decision(60 + prev_qp_delta_nz) != 0u) {
                mapped = 1u;
                while (!dec.error && mapped <= 53u) {
                    const int c = (mapped == 1u) ? 62 : 63;
                    if (dec.decode_decision(c) == 0u) break;
                    ++mapped;
                }
            }
            const int32_t mag = static_cast<int32_t>((mapped + 1u) >> 1u);
            mb.mb_qp_delta = ((mapped & 1u) != 0u) ? mag : -mag;
            if (mb.mb_qp_delta < -26 || mb.mb_qp_delta > 25) {
                err = "CABAC mb_qp_delta out of range";
                return false;
            }
            prev_qp_delta_nz = (mb.mb_qp_delta != 0) ? 1 : 0;

            mb.first_block = static_cast<uint32_t>(out.blocks.size());
            std::array<int32_t, 16> tmp{};
            auto decode_blk = [&](int cat, int max_c, int idx, int plane, unsigned bit) {
                const int inc = cbf_ctx_inc(cat, idx, plane, is_intra, has_left, has_top, cur, left_st, top_st);
                if (dec.decode_residual_block(cat, max_c, inc, tmp)) {
                    mb.cbf_mask |= (1u << bit);
                    cur.cbf_mask |= (1u << bit);
                    out.blocks.push_back(tmp);
                }
            };

            if (is_i16) {
                decode_blk(0, 16, 0, 0, 0u);
                if (mb.cbp_luma != 0u) {
                    for (int blk = 0; blk < 16; ++blk) {
                        decode_blk(1, 15, blk, 0, static_cast<unsigned>(1 + blk));
                    }
                }
            } else {
                for (int i8 = 0; i8 < 4; ++i8) {
                    if ((mb.cbp_luma & (1u << static_cast<unsigned>(i8))) == 0u) continue;
                    for (int i4 = 0; i4 < 4; ++i4) {
                        const int blk = i8 * 4 + i4;
                        decode_blk(2, 16, blk, 0, static_cast<unsigned>(1 + blk));
                    }
                }
            }
            if (mb.cbp_chroma >= 1u) {
                for (int plane = 0; plane < 2; ++plane) {
                    decode_blk(3, 4, 0, plane, static_cast<unsigned>(17 + plane));
                }
            }
            if (mb.cbp_chroma == 2u) {
                for (int plane = 0; plane < 2; ++plane) {
                    for (int cidx = 0; cidx < 4; ++cidx) {
                        decode_blk(4, 15, cidx, plane, static_cast<unsigned>(19 + plane * 4 + cidx));
                    }
                }
            }
        } else {
            prev_qp_delta_nz = 0;
        }

        if (dec.error) {
            err = "CABAC decode error in macroblock";
            return false;
        }
        out.mbs.push_back(mb);
        left_st = cur;
        row_st[mb_x] = cur;
        ++mb_addr;
        ++k;

        const uint32_t eos = dec.decode_terminate();
        if (dec.error) {
            err = "CABAC decode error in end_of_slice_flag";
            return false;
        }
        if (eos != 0u) break;
    }

    // verify rbsp_alignment_zero_bit and optional cabac_zero_word (0x0000)
    while (!dec.br.byte_aligned()) {
        if (dec.br.read1() != 0u) {
            err = "non-zero CABAC rbsp_alignment_zero_bit";
            return false;
        }
    }
    if ((dec.br.bits_left() & 15u) != 0u) {
        err = "odd trailing byte count after CABAC slice";
        return false;
    }
    while (dec.br.bits_left() >= 16u) {
        if (dec.br.read(16) != 0u) {
            err = "non-zero cabac_zero_word";
            return false;
        }
    }
    return !dec.error && !dec.br.error;
}

bool transcode_slice_nal(const uint8_t* in_nal, std::size_t in_nal_len,
                         const Sps& sps, const Pps& pps,
                         bool optimize_cabac_init, int forced_cabac_init_idc,
                         bool verify_roundtrip,
                         std::vector<uint8_t>& out_nal,
                         uint8_t& out_slice_type_mod,
                         uint32_t& out_cabac_init_idc,
                         std::string& err) {
    if (!in_nal || in_nal_len < 2u) {
        err = "truncated slice NAL unit";
        return false;
    }
    const uint8_t nal_hdr = in_nal[0];
    std::vector<uint8_t> in_rbsp;
    if (!ebsp_to_rbsp(in_nal + 1u, in_nal_len - 1u, in_rbsp, err)) return false;

    Sps sps_tab[32];
    Pps pps_tab[256];
    sps_tab[sps.sps_id] = sps;
    pps_tab[pps.pps_id] = pps;

    SliceHeader sh;
    const Sps* sp = nullptr;
    const Pps* pp = nullptr;
    if (!parse_slice_header(in_rbsp.data(), in_rbsp.size(), nal_hdr,
                            sps_tab, pps_tab, sh, sp, pp, err)) {
        return false;
    }
    if (pp->entropy_coding_mode_flag) {
        err = "slice PPS already uses CABAC";
        return false;
    }

    SliceData decoded;
    if (!decode_cavlc_slice(in_rbsp.data(), in_rbsp.size(), *sp, sh, decoded, err)) {
        return false;
    }

    out_slice_type_mod = sh.slice_type_mod;

    std::vector<uint8_t> best_nal;
    uint32_t best_idc = 0u;
    if (sh.slice_type_mod == 2u) {
        if (!encode_cabac_slice_nal(in_rbsp.data(), in_rbsp.size(), nal_hdr,
                                    *sp, sh, decoded, 0u, best_nal, err)) {
            return false;
        }
        best_idc = 0u;
    } else if (forced_cabac_init_idc >= 0 && forced_cabac_init_idc <= 2) {
        best_idc = static_cast<uint32_t>(forced_cabac_init_idc);
        if (!encode_cabac_slice_nal(in_rbsp.data(), in_rbsp.size(), nal_hdr,
                                    *sp, sh, decoded, best_idc, best_nal, err)) {
            return false;
        }
    } else if (!optimize_cabac_init) {
        best_idc = 0u;
        if (!encode_cabac_slice_nal(in_rbsp.data(), in_rbsp.size(), nal_hdr,
                                    *sp, sh, decoded, 0u, best_nal, err)) {
            return false;
        }
    } else {
        std::vector<uint8_t> cand;
        for (uint32_t idc = 0u; idc < 3u; ++idc) {
            if (!encode_cabac_slice_nal(in_rbsp.data(), in_rbsp.size(), nal_hdr,
                                        *sp, sh, decoded, idc, cand, err)) {
                return false;
            }
            if (idc == 0u || cand.size() < best_nal.size()) {
                best_nal.swap(cand);
                best_idc = idc;
            }
        }
    }

    if (verify_roundtrip) {
        std::vector<uint8_t> out_rbsp;
        if (!ebsp_to_rbsp(best_nal.data() + 1u, best_nal.size() - 1u, out_rbsp, err)) {
            err = "verify failed (EBSP): " + err;
            return false;
        }
        Pps cabac_pps = pps;
        cabac_pps.entropy_coding_mode_flag = true;
        pps_tab[cabac_pps.pps_id] = std::move(cabac_pps);
        SliceHeader out_sh;
        const Sps* osp = nullptr;
        const Pps* opp = nullptr;
        if (!parse_slice_header(out_rbsp.data(), out_rbsp.size(), best_nal[0],
                                sps_tab, pps_tab, out_sh, osp, opp, err)) {
            err = "verify failed (slice header): " + err;
            return false;
        }
        SliceData roundtrip;
        if (!decode_cabac_slice(out_rbsp.data(), out_rbsp.size(), *osp, out_sh, roundtrip, err)) {
            err = "verify failed (CABAC decode): " + err;
            return false;
        }
        if (!slices_equal(decoded, roundtrip)) {
            err = "verify failed: transcoded CABAC slice symbols mismatch CAVLC input";
            return false;
        }
    }

    out_nal = std::move(best_nal);
    out_cabac_init_idc = best_idc;
    return true;
}

} // namespace cavlc2cabac::detail
