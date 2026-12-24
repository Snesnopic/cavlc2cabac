#ifndef CAVLC2CABAC_H264_SLICE_HPP
#define CAVLC2CABAC_H264_SLICE_HPP

#include "h264_nal.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cavlc2cabac::detail {

struct MacroblockData {
    bool is_skip = false;
    // canonical slice-relative mb_type (P_8x8ref0 normalized to P_8x8 with ref_idx_l0 = 0)
    uint8_t mb_type = 0;
    uint8_t cbp_luma = 0;
    uint8_t cbp_chroma = 0;
    int32_t mb_qp_delta = 0;

    // intra prediction syntax (valid for I_4x4 / I_16x16)
    uint8_t intra_chroma_pred_mode = 0;
    std::array<uint8_t, 16> prev_intra4x4_flag{};
    std::array<uint8_t, 16> rem_intra4x4_mode{};

    // inter prediction syntax
    std::array<uint8_t, 4> sub_mb_type{};
    std::array<std::array<int8_t, 4>, 2> ref_idx{{{0, 0, 0, 0}, {0, 0, 0, 0}}};
    uint32_t mvd_offset[2] = {0, 0};
    uint8_t mvd_count[2] = {0, 0};

    // residual syntax: bitmask of non-empty blocks (27 bits) + index into SliceData::blocks
    // bit 0: Intra16x16DC, bits 1..16: Luma 4x4/AC 0..15,
    // bits 17..18: ChromaDC Cb/Cr, bits 19..22: ChromaAC Cb 0..3, bits 23..26: ChromaAC Cr 0..3
    uint32_t cbf_mask = 0;
    uint32_t first_block = 0;

    // I_PCM raw samples offset into SliceData::pcm_bytes (-1 if not I_PCM)
    int32_t pcm_offset = -1;
};

struct SliceData {
    uint8_t slice_type_mod = 0; // 0 = P, 1 = B, 2 = I
    uint32_t first_mb_in_slice = 0;
    int32_t slice_qp_y = 26;
    uint32_t num_ref_idx_l0_active_minus1 = 0;
    uint32_t num_ref_idx_l1_active_minus1 = 0;

    std::vector<MacroblockData> mbs;
    std::vector<std::array<int32_t, 2>> mvds;
    std::vector<std::array<int32_t, 16>> blocks;
    std::vector<uint8_t> pcm_bytes;
};

// compare two decoded slices symbol-for-symbol
bool slices_equal(const SliceData& a, const SliceData& b);

// decode CAVLC slice_data() from RBSP starting at sh.data_bit_offset
bool decode_cavlc_slice(const uint8_t* rbsp, std::size_t len,
                        const Sps& sps, const SliceHeader& sh,
                        SliceData& out, std::string& err);

// encode SliceData into CABAC RBSP bytes (slice header + alignment + CABAC + cabac_zero_word)
// returns the complete NAL payload (1-byte NAL header + EBSP) in out_nal
bool encode_cabac_slice_nal(const uint8_t* in_rbsp, std::size_t in_rbsp_len,
                            uint8_t nal_header,
                            const Sps& sps, const SliceHeader& sh,
                            const SliceData& slice, uint32_t cabac_init_idc,
                            std::vector<uint8_t>& out_nal, std::string& err);

// decode CABAC slice_data() from RBSP starting at sh.data_bit_offset (for built-in verification)
bool decode_cabac_slice(const uint8_t* rbsp, std::size_t len,
                        const Sps& sps, const SliceHeader& sh,
                        SliceData& out, std::string& err);

// transcode one CAVLC slice NAL (header + EBSP) into CABAC slice NAL (header + EBSP)
bool transcode_slice_nal(const uint8_t* in_nal, std::size_t in_nal_len,
                         const Sps& sps, const Pps& pps,
                         bool optimize_cabac_init, int forced_cabac_init_idc,
                         bool verify_roundtrip,
                         std::vector<uint8_t>& out_nal,
                         uint8_t& out_slice_type_mod,
                         uint32_t& out_cabac_init_idc,
                         std::string& err);

} // namespace cavlc2cabac::detail

#endif // CAVLC2CABAC_H264_SLICE_HPP
