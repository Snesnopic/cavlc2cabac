#ifndef CAVLC2CABAC_H264_NAL_HPP
#define CAVLC2CABAC_H264_NAL_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cavlc2cabac::detail {

enum class NalUnitType : uint8_t {
    unspecified0 = 0,
    slice_non_idr = 1,
    slice_dpa = 2,
    slice_dpb = 3,
    slice_dpc = 4,
    slice_idr = 5,
    sei = 6,
    sps = 7,
    pps = 8,
    aud = 9,
    end_of_seq = 10,
    end_of_stream = 11,
    filler = 12,
    sps_ext = 13,
    prefix = 14,
    subset_sps = 15,
    aux_slice = 19,
    slice_ext = 20
};

struct AnnexBNal {
    std::size_t sc_offset = 0;    // start code offset (including leading 0x00 bytes)
    std::size_t sc_len = 0;       // start code length (3 or 4, or leading zeros + 3)
    std::size_t payload_off = 0;  // NAL header byte offset
    std::size_t payload_len = 0;  // NAL length excluding trailing zero bytes before next start code
    std::size_t trailing_zeros = 0; // trailing zero bytes preserved after payload
    uint8_t header = 0;

    [[nodiscard]] uint8_t forbidden_zero() const { return static_cast<uint8_t>(static_cast<uint32_t>(header) >> 7u); }
    [[nodiscard]] uint8_t nal_ref_idc() const { return static_cast<uint8_t>((static_cast<uint32_t>(header) >> 5u) & 3u); }
    [[nodiscard]] uint8_t nal_type() const { return static_cast<uint8_t>(static_cast<uint32_t>(header) & 0x1Fu); }
};

struct Sps {
    std::string unsupported_reason;
    uint32_t sps_id = 0;
    uint32_t chroma_format_idc = 1;
    uint32_t bit_depth_luma_minus8 = 0;
    uint32_t bit_depth_chroma_minus8 = 0;
    uint32_t log2_max_frame_num = 4;
    uint32_t pic_order_cnt_type = 0;
    uint32_t log2_max_pic_order_cnt_lsb = 4;
    uint32_t max_num_ref_frames = 0;
    uint32_t pic_width_in_mbs = 0;
    uint32_t pic_height_in_mbs = 0;
    uint8_t profile_idc = 0;
    uint8_t constraint_byte = 0;
    uint8_t level_idc = 0;
    bool qpprime_y_zero_transform_bypass = false;
    bool delta_pic_order_always_zero = false;
    bool frame_mbs_only = false;
    bool direct_8x8_inference = false;
    bool hrd_present = false;
    bool hrd_cbr = false;
    bool valid = false;
    bool supported = false;

    [[nodiscard]] uint32_t pic_size_in_mbs() const { return pic_width_in_mbs * pic_height_in_mbs; }
};

struct Pps {
    std::size_t entropy_flag_bit_pos = 0; // bit offset of entropy_coding_mode_flag in PPS RBSP
    std::string unsupported_reason;
    uint32_t pps_id = 0;
    uint32_t sps_id = 0;
    uint32_t num_slice_groups_minus1 = 0;
    uint32_t num_ref_idx_l0_default_active_minus1 = 0;
    uint32_t num_ref_idx_l1_default_active_minus1 = 0;
    uint32_t weighted_bipred_idc = 0;
    int32_t pic_init_qp_minus26 = 0;
    int32_t pic_init_qs_minus26 = 0;
    int32_t chroma_qp_index_offset = 0;
    bool entropy_coding_mode_flag = false;
    bool bottom_field_pic_order_in_frame_present = false;
    bool weighted_pred_flag = false;
    bool deblocking_filter_control_present = false;
    bool constrained_intra_pred = false;
    bool redundant_pic_cnt_present = false;
    bool transform_8x8_mode_flag = false;
    bool valid = false;
    bool supported = false;
};

struct SliceHeader {
    uint32_t first_mb_in_slice = 0;
    uint32_t slice_type_raw = 0;
    uint8_t slice_type_mod = 0; // 0 = P, 1 = B, 2 = I
    uint32_t pps_id = 0;
    uint32_t frame_num = 0;
    uint32_t idr_pic_id = 0;
    uint32_t pic_order_cnt_type = 0;
    uint32_t pic_order_cnt_lsb = 0;
    int32_t delta_pic_order_cnt_bottom = 0;
    int32_t delta_pic_order_cnt[2] = {0, 0};
    bool is_idr = false;
    uint8_t nal_ref_idc = 0;
    uint32_t num_ref_idx_l0_active_minus1 = 0;
    uint32_t num_ref_idx_l1_active_minus1 = 0;
    uint32_t cabac_init_idc = 0;
    int32_t slice_qp_delta = 0;
    int32_t slice_qp_y = 26;
    std::size_t cabac_init_insert_bit = 0; // bit offset in input RBSP right before slice_qp_delta
    std::size_t data_bit_offset = 0;       // bit offset in input RBSP where slice_data() begins
};

// scan Annex-B byte stream into NAL units (preserves exact start-code / trailing-zero spans)
bool parse_annexb_nals(const uint8_t* data, std::size_t size,
                       std::vector<AnnexBNal>& out, std::string& err);

// EBSP (without 1-byte NAL header) -> RBSP
bool ebsp_to_rbsp(const uint8_t* ebsp, std::size_t len,
                  std::vector<uint8_t>& rbsp, std::string& err);

// RBSP -> EBSP (without 1-byte NAL header); appends trailing 0x03 if RBSP ends in 0x00
void rbsp_to_ebsp(const uint8_t* rbsp, std::size_t len, std::vector<uint8_t>& ebsp);

// parse SPS RBSP (excluding 1-byte NAL header)
bool parse_sps(const uint8_t* rbsp, std::size_t len, Sps& out, std::string& err);

// rewrite SPS RBSP profile/constraints for CABAC (66/88 -> 77, 77 -> 77, 100 -> 100)
bool rewrite_sps_for_cabac(const uint8_t* rbsp, std::size_t len,
                           const Sps& sps, std::vector<uint8_t>& out_rbsp);

// parse PPS RBSP (excluding 1-byte NAL header)
bool parse_pps(const uint8_t* rbsp, std::size_t len, Pps& out, std::string& err);

// rewrite PPS RBSP flipping entropy_coding_mode_flag 0 -> 1
bool rewrite_pps_for_cabac(const uint8_t* rbsp, std::size_t len,
                           const Pps& pps, std::vector<uint8_t>& out_rbsp);

// parse slice header from RBSP (excluding 1-byte NAL header)
bool parse_slice_header(const uint8_t* rbsp, std::size_t len,
                        uint8_t nal_header,
                        const Sps* sps_table, const Pps* pps_table,
                        SliceHeader& out, const Sps*& active_sps,
                        const Pps*& active_pps, std::string& err);

// write rewritten CABAC slice header (inserting cabac_init_idc for P/B and aligning with 1-bits)
void write_cabac_slice_header(const uint8_t* in_rbsp, std::size_t in_rbsp_len,
                              const SliceHeader& sh, uint32_t cabac_init_idc,
                              std::vector<uint8_t>& out_rbsp);

// ITU-T H.264 §7.4.1.2.4 primary coded picture boundary test (for progressive streams)
bool slices_in_same_picture(const SliceHeader& prev, const SliceHeader& cur);

} // namespace cavlc2cabac::detail

#endif // CAVLC2CABAC_H264_NAL_HPP
