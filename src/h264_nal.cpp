#include "h264_nal.hpp"
#include "bitstream.hpp"

#include <cstring>

namespace cavlc2cabac::detail {

namespace {

constexpr uint32_t kMaxPicDimMbs = 2048u; // up to 32768 px
constexpr uint32_t kMaxPicMbs = 262144u;  // up to 16K

bool skip_scaling_list(BitReader& br, int size) {
    int last_scale = 8;
    int next_scale = 8;
    for (int j = 0; j < size; ++j) {
        if (next_scale != 0) {
            const int32_t delta = br.read_se();
            if (br.error || delta < -128 || delta > 127) return false;
            next_scale = (last_scale + delta + 256) % 256;
        }
        last_scale = (next_scale == 0) ? last_scale : next_scale;
    }
    return !br.error;
}

bool is_high_profile(uint8_t profile_idc) {
    switch (profile_idc) {
        case 100: case 110: case 122: case 244: case 44:
        case 83:  case 86:  case 118: case 128: case 138:
        case 139: case 134: case 135:
            return true;
        default:
            return false;
    }
}

bool find_next_start_code(const uint8_t* data, std::size_t size,
                          std::size_t from, std::size_t& sc_pos, std::size_t& sc_len) {
    if (size < 3u || from + 3u > size) return false;
    for (std::size_t i = from; i + 3u <= size; ++i) {
        if (data[i] == 0u && data[i + 1u] == 0u) {
            if (data[i + 2u] == 1u) {
                sc_pos = i;
                sc_len = 3u;
                return true;
            }
            if (i + 4u <= size && data[i + 2u] == 0u && data[i + 3u] == 1u) {
                sc_pos = i;
                sc_len = 4u;
                return true;
            }
        }
    }
    return false;
}

} // namespace

bool parse_annexb_nals(const uint8_t* data, std::size_t size,
                       std::vector<AnnexBNal>& out, std::string& err) {
    out.clear();
    if (!data || size < 4u) {
        err = "empty or truncated Annex-B stream";
        return false;
    }

    std::size_t sc_pos = 0;
    std::size_t sc_len = 0;
    if (!find_next_start_code(data, size, 0, sc_pos, sc_len)) {
        err = "no Annex-B start code found";
        return false;
    }
    // leading bytes before first start code must be all zero (Annex B.1.2)
    for (std::size_t i = 0; i < sc_pos; ++i) {
        if (data[i] != 0u) {
            err = "non-zero garbage before first Annex-B start code";
            return false;
        }
    }
    // absorb leading zero bytes into the first start code prefix
    sc_len += sc_pos;
    sc_pos = 0;

    while (sc_pos + sc_len < size) {
        const std::size_t payload_off = sc_pos + sc_len;
        std::size_t next_sc_pos = 0;
        std::size_t next_sc_len = 0;
        const bool has_next = find_next_start_code(data, size, payload_off, next_sc_pos, next_sc_len);
        const std::size_t raw_end = has_next ? next_sc_pos : size;

        // strip trailing zero_8bits before next start code (or EOF) per Annex B.1.2
        std::size_t payload_end = raw_end;
        while (payload_end > payload_off && data[payload_end - 1u] == 0u) {
            --payload_end;
        }
        if (payload_end == payload_off) {
            err = "empty NAL unit in Annex-B stream";
            return false;
        }

        AnnexBNal nal;
        nal.sc_offset = sc_pos;
        nal.sc_len = sc_len;
        nal.payload_off = payload_off;
        nal.payload_len = payload_end - payload_off;
        nal.trailing_zeros = raw_end - payload_end;
        nal.header = data[payload_off];
        if (nal.forbidden_zero() != 0u) {
            err = "NAL unit has non-zero forbidden_zero_bit";
            return false;
        }
        out.push_back(nal);

        if (!has_next) break;
        sc_pos = next_sc_pos;
        sc_len = next_sc_len;
    }

    if (out.empty()) {
        err = "no NAL units found in Annex-B stream";
        return false;
    }
    return true;
}

bool ebsp_to_rbsp(const uint8_t* ebsp, std::size_t len,
                  std::vector<uint8_t>& rbsp, std::string& err) {
    rbsp.clear();
    // drop trailing zero_8bits padding at end of NAL unit (valid RBSPs end with non-zero stop bit or 00 00 03)
    while (len > 0u && ebsp[len - 1u] == 0u) {
        --len;
    }
    rbsp.reserve(len);
    int zeros = 0;
    for (std::size_t i = 0; i < len; ++i) {
        const uint8_t b = ebsp[i];
        if (zeros == 2) {
            if (b == 0x03u) {
                // ITU-T H.264 §7.4.1: next byte (if present) must be 0x00..0x03
                if (i + 1u < len && ebsp[i + 1u] > 0x03u) {
                    err = "invalid emulation prevention sequence 00 00 03 xx";
                    return false;
                }
                zeros = 0;
                continue;
            }
            if (b < 0x03u) {
                err = "unescaped 00 00 00/01/02 inside NAL payload";
                return false;
            }
            zeros = 0;
        }
        rbsp.push_back(b);
        if (b == 0u) {
            ++zeros;
        } else {
            zeros = 0;
        }
    }
    return true;
}

void rbsp_to_ebsp(const uint8_t* rbsp, std::size_t len, std::vector<uint8_t>& ebsp) {
    ebsp.clear();
    ebsp.reserve(len + (len >> 7u) + 4u);
    int zeros = 0;
    for (std::size_t i = 0; i < len; ++i) {
        const uint8_t b = rbsp[i];
        if (zeros == 2 && b <= 0x03u) {
            ebsp.push_back(0x03u);
            zeros = 0;
        }
        ebsp.push_back(b);
        if (b == 0u) {
            ++zeros;
        } else {
            zeros = 0;
        }
    }
    // ITU-T H.264 §7.4.1.1: append 0x03 only when RBSP ends in 0x00 0x00 (e.g. cabac_zero_word)
    if (zeros == 2) {
        ebsp.push_back(0x03u);
    }
}

bool parse_sps(const uint8_t* rbsp, std::size_t len, Sps& out, std::string& err) {
    out = Sps{};
    if (!rbsp || len < 4u) {
        err = "truncated SPS";
        return false;
    }

    BitReader br(rbsp, len);
    out.profile_idc = static_cast<uint8_t>(br.read(8));
    out.constraint_byte = static_cast<uint8_t>(br.read(8));
    out.level_idc = static_cast<uint8_t>(br.read(8));
    out.sps_id = br.read_ue();
    if (br.error || out.sps_id > 31u) {
        err = "invalid SPS id";
        return false;
    }

    out.chroma_format_idc = 1u;
    out.bit_depth_luma_minus8 = 0u;
    out.bit_depth_chroma_minus8 = 0u;
    out.qpprime_y_zero_transform_bypass = false;

    if (is_high_profile(out.profile_idc)) {
        out.chroma_format_idc = br.read_ue();
        if (br.error || out.chroma_format_idc > 3u) {
            err = "invalid chroma_format_idc in SPS";
            return false;
        }
        if (out.chroma_format_idc == 3u) {
            (void)br.read1(); // separate_colour_plane_flag
        }
        out.bit_depth_luma_minus8 = br.read_ue();
        out.bit_depth_chroma_minus8 = br.read_ue();
        out.qpprime_y_zero_transform_bypass = (br.read1() != 0u);
        const uint32_t seq_scaling = br.read1();
        if (br.error || out.bit_depth_luma_minus8 > 6u || out.bit_depth_chroma_minus8 > 6u) {
            err = "invalid bit depth in SPS";
            return false;
        }
        if (seq_scaling != 0u) {
            const int count = (out.chroma_format_idc != 3u) ? 8 : 12;
            for (int i = 0; i < count; ++i) {
                if (br.read1() != 0u) {
                    if (!skip_scaling_list(br, i < 6 ? 16 : 64)) {
                        err = "invalid scaling list in SPS";
                        return false;
                    }
                }
            }
        }
    }

    const uint32_t log2_fn_m4 = br.read_ue();
    if (br.error || log2_fn_m4 > 12u) {
        err = "invalid log2_max_frame_num_minus4 in SPS";
        return false;
    }
    out.log2_max_frame_num = log2_fn_m4 + 4u;

    out.pic_order_cnt_type = br.read_ue();
    if (br.error || out.pic_order_cnt_type > 2u) {
        err = "invalid pic_order_cnt_type in SPS";
        return false;
    }
    if (out.pic_order_cnt_type == 0u) {
        const uint32_t log2_poc_m4 = br.read_ue();
        if (br.error || log2_poc_m4 > 12u) {
            err = "invalid log2_max_pic_order_cnt_lsb_minus4 in SPS";
            return false;
        }
        out.log2_max_pic_order_cnt_lsb = log2_poc_m4 + 4u;
    } else if (out.pic_order_cnt_type == 1u) {
        out.delta_pic_order_always_zero = (br.read1() != 0u);
        (void)br.read_se(); // offset_for_non_ref_pic
        (void)br.read_se(); // offset_for_top_to_bottom_field
        const uint32_t cycle = br.read_ue();
        if (br.error || cycle > 255u) {
            err = "invalid num_ref_frames_in_pic_order_cnt_cycle in SPS";
            return false;
        }
        for (uint32_t i = 0; i < cycle; ++i) {
            (void)br.read_se();
        }
    }

    out.max_num_ref_frames = br.read_ue();
    if (br.error || out.max_num_ref_frames > 16u) {
        err = "invalid max_num_ref_frames in SPS";
        return false;
    }
    (void)br.read1(); // gaps_in_frame_num_value_allowed_flag

    const uint32_t w_m1 = br.read_ue();
    const uint32_t h_m1 = br.read_ue();
    if (br.error || w_m1 >= kMaxPicDimMbs || h_m1 >= kMaxPicDimMbs) {
        err = "SPS picture dimensions out of range";
        return false;
    }
    out.pic_width_in_mbs = w_m1 + 1u;
    out.pic_height_in_mbs = h_m1 + 1u;
    if (static_cast<uint64_t>(out.pic_width_in_mbs) * out.pic_height_in_mbs > kMaxPicMbs) {
        err = "SPS macroblock count exceeds limit";
        return false;
    }

    out.frame_mbs_only = (br.read1() != 0u);
    if (!out.frame_mbs_only) {
        (void)br.read1(); // mb_adaptive_frame_field_flag
    }
    out.direct_8x8_inference = (br.read1() != 0u);
    if (br.error) {
        err = "truncated SPS";
        return false;
    }

    // parse optional cropping and VUI HRD flags (non-fatal if trailing VUI is malformed)
    const uint32_t frame_cropping_flag = br.read1();
    if (!br.error && frame_cropping_flag != 0u) {
        (void)br.read_ue();
        (void)br.read_ue();
        (void)br.read_ue();
        (void)br.read_ue();
    }
    const uint32_t vui_present = !br.error ? br.read1() : 0u;
    if (!br.error && vui_present != 0u) {
        if (br.read1() != 0u) { // aspect_ratio_info_present_flag
            const uint32_t sar_idc = br.read(8);
            if (sar_idc == 255u) {
                (void)br.read(16);
                (void)br.read(16);
            }
        }
        if (!br.error && br.read1() != 0u) { // overscan_info_present_flag
            (void)br.read1();
        }
        if (!br.error && br.read1() != 0u) { // video_signal_type_present_flag
            (void)br.read(3);
            (void)br.read1();
            if (!br.error && br.read1() != 0u) { // colour_description_present_flag
                (void)br.read(8);
                (void)br.read(8);
                (void)br.read(8);
            }
        }
        if (!br.error && br.read1() != 0u) { // chroma_loc_info_present_flag
            (void)br.read_ue();
            (void)br.read_ue();
        }
        if (!br.error && br.read1() != 0u) { // timing_info_present_flag
            (void)br.read(32);
            (void)br.read(32);
            (void)br.read1();
        }
        auto parse_hrd = [&]() {
            const uint32_t cpb_cnt_m1 = br.read_ue();
            if (br.error || cpb_cnt_m1 > 31u) return;
            (void)br.read(4);
            (void)br.read(4);
            for (uint32_t i = 0; i <= cpb_cnt_m1 && !br.error; ++i) {
                (void)br.read_ue();
                (void)br.read_ue();
                if (br.read1() != 0u) out.hrd_cbr = true;
            }
            (void)br.read(5);
            (void)br.read(5);
            (void)br.read(5);
            (void)br.read(5);
        };
        if (!br.error && br.read1() != 0u) { // nal_hrd_parameters_present_flag
            out.hrd_present = true;
            parse_hrd();
        }
        if (!br.error && br.read1() != 0u) { // vcl_hrd_parameters_present_flag
            out.hrd_present = true;
            parse_hrd();
        }
    }

    out.valid = true;

    // validate v0.1 scope constraints
    if (out.profile_idc != 66u && out.profile_idc != 77u &&
        out.profile_idc != 88u && out.profile_idc != 100u) {
        out.unsupported_reason = "unsupported H.264 profile_idc";
        return true;
    }
    if (out.chroma_format_idc != 1u) {
        out.unsupported_reason = "only 4:2:0 chroma_format_idc == 1 is supported";
        return true;
    }
    if (out.bit_depth_luma_minus8 != 0u || out.bit_depth_chroma_minus8 != 0u) {
        out.unsupported_reason = "only 8-bit H.264 is supported";
        return true;
    }
    if (out.qpprime_y_zero_transform_bypass) {
        out.unsupported_reason = "qpprime_y_zero_transform_bypass_flag is not supported";
        return true;
    }
    if (!out.frame_mbs_only) {
        out.unsupported_reason = "interlaced / MBAFF / PAFF streams are not supported";
        return true;
    }
    out.supported = true;
    return true;
}

bool rewrite_sps_for_cabac(const uint8_t* rbsp, std::size_t len,
                           const Sps& sps, std::vector<uint8_t>& out_rbsp) {
    if (!rbsp || len < 4u || !sps.valid || !sps.supported) return false;
    // drop any trailing zero padding so rbsp_to_ebsp never emits a bogus 0x03 byte on an SPS
    while (len > 4u && rbsp[len - 1u] == 0u) {
        --len;
    }
    out_rbsp.assign(rbsp, rbsp + len);

    // Baseline (66) and Extended (88) forbid CABAC -> upgrade to Main (77);
    // Main (77) and High (100) keep their profile_idc so post-header SPS syntax is unchanged
    uint8_t new_profile = sps.profile_idc;
    uint8_t new_constraints = sps.constraint_byte;
    if (new_profile == 66u || new_profile == 88u) {
        new_profile = 77u;
    }
    // clear constraint_set0_flag (Baseline) and constraint_set2_flag (Extended) since CABAC is enabled;
    // preserve constraint_set1_flag, constraint_set3_flag (Level 1b), and constraint_set4/5 (High)
    new_constraints = static_cast<uint8_t>(static_cast<uint32_t>(new_constraints) & ~(0x80u | 0x20u));
    if (new_profile == 77u) {
        // Main profile: bits 0..3 (constraint_set4/5 + reserved_zero_2bits) must be 0
        new_constraints = static_cast<uint8_t>(new_constraints & 0x50u);
    }

    out_rbsp[0] = new_profile;
    out_rbsp[1] = new_constraints;
    return true;
}

bool parse_pps(const uint8_t* rbsp, std::size_t len, Pps& out, std::string& err) {
    out = Pps{};
    if (!rbsp || len < 2u) {
        err = "truncated PPS";
        return false;
    }

    BitReader br(rbsp, len);
    out.pps_id = br.read_ue();
    out.sps_id = br.read_ue();
    if (br.error || out.pps_id > 255u || out.sps_id > 31u) {
        err = "invalid PPS or referenced SPS id";
        return false;
    }

    out.entropy_flag_bit_pos = br.bit_pos;
    out.entropy_coding_mode_flag = (br.read1() != 0u);
    out.bottom_field_pic_order_in_frame_present = (br.read1() != 0u);
    out.num_slice_groups_minus1 = br.read_ue();
    if (br.error) {
        err = "truncated PPS";
        return false;
    }
    if (out.num_slice_groups_minus1 > 0u) {
        out.valid = true;
        out.unsupported_reason = "FMO / slice groups (num_slice_groups_minus1 > 0) not supported";
        return true;
    }

    out.num_ref_idx_l0_default_active_minus1 = br.read_ue();
    out.num_ref_idx_l1_default_active_minus1 = br.read_ue();
    out.weighted_pred_flag = (br.read1() != 0u);
    out.weighted_bipred_idc = br.read(2);
    out.pic_init_qp_minus26 = br.read_se();
    out.pic_init_qs_minus26 = br.read_se();
    out.chroma_qp_index_offset = br.read_se();
    out.deblocking_filter_control_present = (br.read1() != 0u);
    out.constrained_intra_pred = (br.read1() != 0u);
    out.redundant_pic_cnt_present = (br.read1() != 0u);

    if (br.error ||
        out.num_ref_idx_l0_default_active_minus1 > 31u ||
        out.num_ref_idx_l1_default_active_minus1 > 31u ||
        out.pic_init_qp_minus26 < -26 || out.pic_init_qp_minus26 > 25 ||
        out.pic_init_qs_minus26 < -26 || out.pic_init_qs_minus26 > 25 ||
        out.chroma_qp_index_offset < -12 || out.chroma_qp_index_offset > 12) {
        err = "PPS syntax field out of range";
        return false;
    }

    if (br.more_rbsp_data()) {
        out.transform_8x8_mode_flag = (br.read1() != 0u);
        const uint32_t pic_scaling = br.read1();
        if (pic_scaling != 0u) {
            const int count = 6 + (out.transform_8x8_mode_flag ? 2 : 0);
            for (int i = 0; i < count; ++i) {
                if (br.read1() != 0u) {
                    if (!skip_scaling_list(br, i < 6 ? 16 : 64)) {
                        err = "invalid scaling list in PPS";
                        return false;
                    }
                }
            }
        }
        const int32_t second_chroma = br.read_se();
        if (br.error || second_chroma < -12 || second_chroma > 12) {
            err = "invalid High-profile PPS extension";
            return false;
        }
    }

    if (!br.skip_trailing_bits_check()) {
        err = "invalid PPS rbsp_trailing_bits";
        return false;
    }

    out.valid = true;

    if (out.weighted_pred_flag) {
        out.unsupported_reason = "weighted_pred_flag == 1 is not supported";
        return true;
    }
    if (out.weighted_bipred_idc == 1u) {
        out.unsupported_reason = "explicit weighted biprediction (weighted_bipred_idc == 1) is not supported";
        return true;
    }
    if (out.redundant_pic_cnt_present) {
        out.unsupported_reason = "redundant_pic_cnt_present_flag == 1 is not supported";
        return true;
    }
    if (out.transform_8x8_mode_flag) {
        out.unsupported_reason = "transform_8x8_mode_flag == 1 is not supported";
        return true;
    }
    out.supported = true;
    return true;
}

bool rewrite_pps_for_cabac(const uint8_t* rbsp, std::size_t len,
                           const Pps& pps, std::vector<uint8_t>& out_rbsp) {
    if (!rbsp || !pps.valid || !pps.supported) return false;
    // drop any trailing zero padding so rbsp_to_ebsp never appends 0x03 to a PPS
    while (len > 0u && rbsp[len - 1u] == 0u) {
        --len;
    }
    const std::size_t byte_idx = pps.entropy_flag_bit_pos >> 3u;
    const unsigned shift = 7u - static_cast<unsigned>(pps.entropy_flag_bit_pos & 7u);
    if (byte_idx >= len) return false;
    out_rbsp.assign(rbsp, rbsp + len);
    out_rbsp[byte_idx] = static_cast<uint8_t>(out_rbsp[byte_idx] | (1u << shift));
    return true;
}

bool parse_slice_header(const uint8_t* rbsp, std::size_t len,
                        uint8_t nal_header,
                        const Sps* sps_table, const Pps* pps_table,
                        SliceHeader& out, const Sps*& active_sps,
                        const Pps*& active_pps, std::string& err) {
    out = SliceHeader{};
    active_sps = nullptr;
    active_pps = nullptr;

    const uint8_t nal_type = static_cast<uint8_t>(static_cast<uint32_t>(nal_header) & 0x1Fu);
    out.is_idr = (nal_type == static_cast<uint8_t>(NalUnitType::slice_idr));
    out.nal_ref_idc = static_cast<uint8_t>((static_cast<uint32_t>(nal_header) >> 5u) & 3u);

    BitReader br(rbsp, len);
    out.first_mb_in_slice = br.read_ue();
    out.slice_type_raw = br.read_ue();
    out.pps_id = br.read_ue();
    if (br.error || out.slice_type_raw > 9u || out.pps_id > 255u) {
        err = "invalid slice header prefix";
        return false;
    }

    out.slice_type_mod = static_cast<uint8_t>(out.slice_type_raw % 5u);
    if (out.slice_type_mod > 2u) {
        err = "SI/SP slices are not supported";
        return false;
    }

    const Pps& pps = pps_table[out.pps_id];
    if (!pps.valid) {
        err = "slice references missing PPS";
        return false;
    }
    if (!pps.supported) {
        err = pps.unsupported_reason;
        return false;
    }

    const Sps& sps = sps_table[pps.sps_id];
    if (!sps.valid) {
        err = "PPS references missing SPS";
        return false;
    }
    if (!sps.supported) {
        err = sps.unsupported_reason;
        return false;
    }

    if (out.first_mb_in_slice >= sps.pic_size_in_mbs()) {
        err = "first_mb_in_slice out of picture bounds";
        return false;
    }

    out.frame_num = br.read(static_cast<int>(sps.log2_max_frame_num));
    out.pic_order_cnt_type = sps.pic_order_cnt_type;
    if (out.is_idr) {
        out.idr_pic_id = br.read_ue();
        if (br.error || out.idr_pic_id > 65535u) {
            err = "invalid idr_pic_id";
            return false;
        }
    }

    if (sps.pic_order_cnt_type == 0u) {
        out.pic_order_cnt_lsb = br.read(static_cast<int>(sps.log2_max_pic_order_cnt_lsb));
        if (pps.bottom_field_pic_order_in_frame_present) {
            out.delta_pic_order_cnt_bottom = br.read_se();
        }
    } else if (sps.pic_order_cnt_type == 1u && !sps.delta_pic_order_always_zero) {
        out.delta_pic_order_cnt[0] = br.read_se();
        if (pps.bottom_field_pic_order_in_frame_present) {
            out.delta_pic_order_cnt[1] = br.read_se();
        }
    }

    if (out.slice_type_mod == 1u) { // B slice
        (void)br.read1(); // direct_spatial_mv_pred_flag
    }

    out.num_ref_idx_l0_active_minus1 = pps.num_ref_idx_l0_default_active_minus1;
    out.num_ref_idx_l1_active_minus1 = pps.num_ref_idx_l1_default_active_minus1;
    if (out.slice_type_mod == 0u || out.slice_type_mod == 1u) {
        if (br.read1() != 0u) { // num_ref_idx_active_override_flag
            out.num_ref_idx_l0_active_minus1 = br.read_ue();
            if (out.slice_type_mod == 1u) {
                out.num_ref_idx_l1_active_minus1 = br.read_ue();
            }
        }
        if (br.error || out.num_ref_idx_l0_active_minus1 > 15u ||
            out.num_ref_idx_l1_active_minus1 > 15u) {
            err = "invalid num_ref_idx_active_minus1";
            return false;
        }
    }

    // ref_pic_list_modification()
    if (out.slice_type_mod != 2u) {
        if (br.read1() != 0u) {
            for (int iter = 0; iter < 64; ++iter) {
                const uint32_t idc = br.read_ue();
                if (br.error) { err = "truncated ref_pic_list_modification L0"; return false; }
                if (idc == 3u) break;
                if (idc == 0u || idc == 1u || idc == 2u) {
                    (void)br.read_ue();
                } else {
                    err = "invalid modification_of_pic_nums_idc";
                    return false;
                }
                if (iter == 63) { err = "unterminated ref_pic_list_modification L0"; return false; }
            }
        }
        if (out.slice_type_mod == 1u && br.read1() != 0u) {
            for (int iter = 0; iter < 64; ++iter) {
                const uint32_t idc = br.read_ue();
                if (br.error) { err = "truncated ref_pic_list_modification L1"; return false; }
                if (idc == 3u) break;
                if (idc == 0u || idc == 1u || idc == 2u) {
                    (void)br.read_ue();
                } else {
                    err = "invalid modification_of_pic_nums_idc L1";
                    return false;
                }
                if (iter == 63) { err = "unterminated ref_pic_list_modification L1"; return false; }
            }
        }
    }

    // dec_ref_pic_marking()
    if (out.nal_ref_idc != 0u) {
        if (out.is_idr) {
            (void)br.read1(); // no_output_of_prior_pics_flag
            (void)br.read1(); // long_term_reference_flag
        } else if (br.read1() != 0u) { // adaptive_ref_pic_marking_mode_flag
            for (int iter = 0; iter < 64; ++iter) {
                const uint32_t op = br.read_ue();
                if (br.error) { err = "truncated dec_ref_pic_marking"; return false; }
                if (op == 0u) break;
                if (op == 1u || op == 3u) (void)br.read_ue();
                if (op == 2u) (void)br.read_ue();
                if (op == 3u || op == 6u) (void)br.read_ue();
                if (op == 4u) (void)br.read_ue();
                if (op > 6u) { err = "invalid mmco in dec_ref_pic_marking"; return false; }
                if (iter == 63) { err = "unterminated dec_ref_pic_marking"; return false; }
            }
        }
    }

    // position where cabac_init_idc lives (only present when entropy_coding_mode_flag == 1 and slice != I)
    out.cabac_init_insert_bit = br.bit_pos;
    if (pps.entropy_coding_mode_flag && out.slice_type_mod != 2u) {
        out.cabac_init_idc = br.read_ue();
        if (br.error || out.cabac_init_idc > 2u) {
            err = "invalid cabac_init_idc";
            return false;
        }
    }

    out.slice_qp_delta = br.read_se();
    out.slice_qp_y = 26 + pps.pic_init_qp_minus26 + out.slice_qp_delta;
    if (br.error || out.slice_qp_y < 0 || out.slice_qp_y > 51) {
        err = "SliceQPY out of [0, 51]";
        return false;
    }

    if (pps.deblocking_filter_control_present) {
        const uint32_t idc = br.read_ue();
        if (br.error || idc > 2u) {
            err = "invalid disable_deblocking_filter_idc";
            return false;
        }
        if (idc != 1u) {
            const int32_t alpha = br.read_se();
            const int32_t beta = br.read_se();
            if (br.error || alpha < -6 || alpha > 6 || beta < -6 || beta > 6) {
                err = "invalid deblocking filter offset";
                return false;
            }
        }
    }

    if (br.error) {
        err = "truncated slice header";
        return false;
    }

    out.data_bit_offset = br.bit_pos;
    active_sps = &sps;
    active_pps = &pps;
    return true;
}

void write_cabac_slice_header(const uint8_t* in_rbsp, std::size_t in_rbsp_len,
                              const SliceHeader& sh, uint32_t cabac_init_idc,
                              std::vector<uint8_t>& out_rbsp) {
    (void)in_rbsp_len;
    BitWriter bw;
    bw.reserve((sh.data_bit_offset >> 3u) + 8u);
    bw.copy_bits(in_rbsp, 0u, sh.cabac_init_insert_bit);
    if (sh.slice_type_mod != 2u) {
        bw.write_ue(cabac_init_idc);
    }
    bw.copy_bits(in_rbsp, sh.cabac_init_insert_bit,
                 sh.data_bit_offset - sh.cabac_init_insert_bit);
    // ITU-T H.264 §7.3.4: cabac_alignment_one_bit until byte aligned
    bw.align_with_ones();
    out_rbsp = std::move(bw.buf);
}

bool slices_in_same_picture(const SliceHeader& prev, const SliceHeader& cur) {
    if (prev.frame_num != cur.frame_num) return false;
    if (prev.pps_id != cur.pps_id) return false;
    if ((prev.nal_ref_idc == 0u) != (cur.nal_ref_idc == 0u)) return false;
    if (prev.is_idr != cur.is_idr) return false;
    if (prev.is_idr && prev.idr_pic_id != cur.idr_pic_id) return false;
    if (prev.pic_order_cnt_type != cur.pic_order_cnt_type) return false;
    if (prev.pic_order_cnt_type == 0u) {
        if (prev.pic_order_cnt_lsb != cur.pic_order_cnt_lsb ||
            prev.delta_pic_order_cnt_bottom != cur.delta_pic_order_cnt_bottom) {
            return false;
        }
    } else if (prev.pic_order_cnt_type == 1u) {
        if (prev.delta_pic_order_cnt[0] != cur.delta_pic_order_cnt[0] ||
            prev.delta_pic_order_cnt[1] != cur.delta_pic_order_cnt[1]) {
            return false;
        }
    }
    return true;
}

} // namespace cavlc2cabac::detail
