#include "annexb.hpp"
#include "bitstream.hpp"
#include "h264_nal.hpp"
#include "h264_slice.hpp"

#include <array>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace cavlc2cabac::detail {

namespace {

bool is_unsupported_nal_type(uint8_t t) {
    switch (t) {
        case 2u:  // DPA
        case 3u:  // DPB
        case 4u:  // DPC
        case 13u: // SPS ext
        case 14u: // prefix (SVC/MVC)
        case 15u: // subset SPS (SVC/MVC)
        case 19u: // aux slice
        case 20u: // slice ext (SVC/MVC)
        case 21u: // MVC slice ext
            return true;
        default:
            return false;
    }
}

bool read_file_bytes(const std::filesystem::path& p, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) {
        err = "cannot open file: " + p.u8string();
        return false;
    }
    const std::streamoff sz = in.tellg();
    if (sz < 0) {
        err = "cannot determine file size: " + p.u8string();
        return false;
    }
    out.resize(static_cast<std::size_t>(sz));
    in.seekg(0);
    if (sz > 0 && !in.read(reinterpret_cast<char*>(out.data()), sz)) {
        err = "read failed: " + p.u8string();
        return false;
    }
    return true;
}

bool decode_stream_slices(const uint8_t* data, std::size_t size,
                          std::vector<SliceData>& slices,
                          std::vector<uint8_t>& non_vcl_signature,
                          std::string& err,
                          const Config* cfg = nullptr) {
    slices.clear();
    non_vcl_signature.clear();

    std::vector<AnnexBNal> nals;
    if (!parse_annexb_nals(data, size, nals, err)) return false;

    struct DecodeJob {
        std::size_t nal_idx = 0;
        Sps sps;
        Pps pps;
    };

    Sps sps_tab[32];
    Pps pps_tab[256];
    std::vector<DecodeJob> jobs;
    std::vector<uint8_t> rbsp;

    for (std::size_t i = 0; i < nals.size(); ++i) {
        const auto& nal = nals[i];
        const uint8_t t = nal.nal_type();
        if (is_unsupported_nal_type(t)) {
            err = "unsupported NAL unit type";
            return false;
        }
        const uint8_t* p = data + nal.payload_off;
        if (t == 7u) {
            if (!ebsp_to_rbsp(p + 1u, nal.payload_len - 1u, rbsp, err)) return false;
            Sps sps;
            if (!parse_sps(rbsp.data(), rbsp.size(), sps, err)) return false;
            if (!sps.supported) { err = sps.unsupported_reason; return false; }
            sps_tab[sps.sps_id] = sps;
            std::vector<uint8_t> canon_sps;
            if (!rewrite_sps_for_cabac(rbsp.data(), rbsp.size(), sps, canon_sps)) return false;
            non_vcl_signature.push_back(7u);
            non_vcl_signature.insert(non_vcl_signature.end(), canon_sps.begin(), canon_sps.end());
        } else if (t == 8u) {
            if (!ebsp_to_rbsp(p + 1u, nal.payload_len - 1u, rbsp, err)) return false;
            Pps pps;
            if (!parse_pps(rbsp.data(), rbsp.size(), pps, err)) return false;
            if (!pps.supported) { err = pps.unsupported_reason; return false; }
            pps_tab[pps.pps_id] = pps;
            std::vector<uint8_t> canon_pps;
            if (!rewrite_pps_for_cabac(rbsp.data(), rbsp.size(), pps, canon_pps)) return false;
            non_vcl_signature.push_back(8u);
            non_vcl_signature.insert(non_vcl_signature.end(), canon_pps.begin(), canon_pps.end());
        } else if (t == 1u || t == 5u) {
            if (!ebsp_to_rbsp(p + 1u, nal.payload_len - 1u, rbsp, err)) return false;
            SliceHeader sh;
            const Sps* sp = nullptr;
            const Pps* pp = nullptr;
            if (!parse_slice_header(rbsp.data(), rbsp.size(), nal.header,
                                    sps_tab, pps_tab, sh, sp, pp, err)) {
                return false;
            }
            DecodeJob dj;
            dj.nal_idx = i;
            dj.sps = *sp;
            dj.pps = *pp;
            jobs.push_back(dj);
        } else {
            // preserve non-VCL NAL payload verbatim for comparison (SEI, AUD, filler, etc.)
            non_vcl_signature.push_back(t);
            non_vcl_signature.insert(non_vcl_signature.end(), p, p + nal.payload_len);
        }
    }
    if (jobs.empty()) return false;

    slices.resize(jobs.size());
    std::vector<std::string> job_errs(jobs.size());
    std::vector<uint8_t> job_ok(jobs.size(), 0u);
    Config local_cfg;
    local_cfg.max_threads = 1u;
    const Config& run_cfg = cfg ? *cfg : local_cfg;

    run_parallel(jobs.size(), run_cfg, [&](std::size_t j) {
        const DecodeJob& dj = jobs[j];
        const AnnexBNal& nal = nals[dj.nal_idx];
        const uint8_t* p = data + nal.payload_off;
        std::vector<uint8_t> lrbsp;
        std::string lerr;
        if (!ebsp_to_rbsp(p + 1u, nal.payload_len - 1u, lrbsp, lerr)) {
            job_errs[j] = std::move(lerr);
            return;
        }
        Sps local_sps[32];
        Pps local_pps[256];
        local_sps[dj.sps.sps_id] = dj.sps;
        local_pps[dj.pps.pps_id] = dj.pps;
        SliceHeader sh;
        const Sps* sp = nullptr;
        const Pps* pp = nullptr;
        if (!parse_slice_header(lrbsp.data(), lrbsp.size(), nal.header,
                                local_sps, local_pps, sh, sp, pp, lerr)) {
            job_errs[j] = std::move(lerr);
            return;
        }
        const bool ok = pp->entropy_coding_mode_flag
            ? decode_cabac_slice(lrbsp.data(), lrbsp.size(), *sp, sh, slices[j], lerr)
            : decode_cavlc_slice(lrbsp.data(), lrbsp.size(), *sp, sh, slices[j], lerr);
        if (!ok) {
            job_errs[j] = std::move(lerr);
            return;
        }
        job_ok[j] = 1u;
    });

    for (std::size_t j = 0; j < jobs.size(); ++j) {
        if (!job_ok[j]) {
            err = job_errs[j];
            return false;
        }
    }
    return true;
}

} // namespace

bool process_annexb_buffer(const uint8_t* data, std::size_t size,
                           std::vector<uint8_t>& out,
                           const Config& cfg, Stats& stats, Messages& msg) {
    stats.format = ContainerFormat::annexb;
    stats.input_bytes = size;
    stats.output_bytes = size;
    stats.modified = false;

    std::string err;
    std::vector<AnnexBNal> nals;
    if (!parse_annexb_nals(data, size, nals, err)) {
        msg.report(MessageLevel::error, err);
        return false;
    }

    struct SliceJob {
        std::size_t nal_idx = 0;
        Sps sps;
        Pps pps;
    };

    Sps sps_tab[32];
    Pps pps_tab[256];
    std::array<std::size_t, 32> sps_last_nal{};
    sps_last_nal.fill(nals.size());
    std::vector<std::vector<uint8_t>> rewritten_nals(nals.size());
    std::vector<bool> nal_rewritten(nals.size(), false);
    std::vector<SliceJob> jobs;
    std::vector<uint8_t> rbsp;
    std::vector<uint8_t> out_rbsp;
    std::vector<uint8_t> out_ebsp;
    std::array<bool, 32> sps_needs_cabac{};
    std::vector<std::pair<std::size_t, Sps>> sps_nals;

    bool has_any_slice = false;
    bool has_cavlc_slice = false;
    bool has_unsupported_cabac_pps = false;
    std::string unsupported_cabac_pps_reason;
    bool has_prev_slice = false;
    SliceHeader prev_sh;

    for (std::size_t i = 0; i < nals.size(); ++i) {
        const AnnexBNal& nal = nals[i];
        const uint8_t t = nal.nal_type();
        if (is_unsupported_nal_type(t)) {
            msg.report(MessageLevel::error, "unsupported H.264 NAL unit type (" + std::to_string(t) + ")");
            return false;
        }
        const uint8_t* p = data + nal.payload_off;

        if (t == 7u) {
            has_prev_slice = false;
            if (!ebsp_to_rbsp(p + 1u, nal.payload_len - 1u, rbsp, err)) {
                msg.report(MessageLevel::error, "SPS EBSP error: " + err);
                return false;
            }
            Sps sps;
            if (!parse_sps(rbsp.data(), rbsp.size(), sps, err)) {
                msg.report(MessageLevel::error, "SPS parse error: " + err);
                return false;
            }
            if (!sps.supported) {
                msg.report(MessageLevel::error, "unsupported SPS: " + sps.unsupported_reason);
                return false;
            }
            sps_tab[sps.sps_id] = sps;
            sps_last_nal[sps.sps_id] = i;
            sps_nals.emplace_back(i, sps);
        } else if (t == 8u) {
            has_prev_slice = false;
            if (!ebsp_to_rbsp(p + 1u, nal.payload_len - 1u, rbsp, err)) {
                msg.report(MessageLevel::error, "PPS EBSP error: " + err);
                return false;
            }
            Pps pps;
            if (!parse_pps(rbsp.data(), rbsp.size(), pps, err)) {
                msg.report(MessageLevel::error, "PPS parse error: " + err);
                return false;
            }
            pps_tab[pps.pps_id] = pps;
            if (!pps.entropy_coding_mode_flag) {
                if (!pps.supported) {
                    msg.report(MessageLevel::error, "unsupported PPS: " + pps.unsupported_reason);
                    return false;
                }
                if (!rewrite_pps_for_cabac(rbsp.data(), rbsp.size(), pps, out_rbsp)) {
                    msg.report(MessageLevel::error, "failed to rewrite PPS for CABAC");
                    return false;
                }
                rbsp_to_ebsp(out_rbsp.data(), out_rbsp.size(), out_ebsp);
                rewritten_nals[i].clear();
                rewritten_nals[i].reserve(1u + out_ebsp.size());
                rewritten_nals[i].push_back(nal.header);
                rewritten_nals[i].insert(rewritten_nals[i].end(), out_ebsp.begin(), out_ebsp.end());
                nal_rewritten[i] = true;
                sps_needs_cabac[pps.sps_id] = true;
            } else if (!pps.supported && !has_unsupported_cabac_pps) {
                has_unsupported_cabac_pps = true;
                unsupported_cabac_pps_reason = pps.unsupported_reason;
            }
        } else if (t == 1u || t == 5u) {
            has_any_slice = true;
            ++stats.slices_total;
            if (!ebsp_to_rbsp(p + 1u, nal.payload_len - 1u, rbsp, err)) {
                msg.report(MessageLevel::error, "slice EBSP error: " + err);
                return false;
            }
            // peek slice pps_id first so already-CABAC slices (e.g. with weightp/8x8dct) are skipped cleanly
            BitReader peek_br(rbsp.data(), rbsp.size());
            (void)peek_br.read_ue(); // first_mb_in_slice
            (void)peek_br.read_ue(); // slice_type
            const uint32_t peek_pps_id = peek_br.read_ue();
            if (!peek_br.error && peek_pps_id <= 255u &&
                pps_tab[peek_pps_id].valid && pps_tab[peek_pps_id].entropy_coding_mode_flag) {
                has_prev_slice = false;
                continue;
            }
            SliceHeader sh;
            const Sps* sp = nullptr;
            const Pps* pp = nullptr;
            if (!parse_slice_header(rbsp.data(), rbsp.size(), nal.header,
                                    sps_tab, pps_tab, sh, sp, pp, err)) {
                msg.report(MessageLevel::error, "slice header error: " + err);
                return false;
            }
            // Main/High profiles forbid arbitrary slice order (ASO): slices within a picture must increase from MB 0
            if (has_prev_slice && slices_in_same_picture(prev_sh, sh)) {
                if (sh.first_mb_in_slice <= prev_sh.first_mb_in_slice) {
                    msg.report(MessageLevel::error, "out-of-order slices (ASO) within a picture are not supported");
                    return false;
                }
            } else if (sh.first_mb_in_slice != 0u) {
                msg.report(MessageLevel::error, "picture does not start at macroblock 0 (ASO or truncated picture)");
                return false;
            }
            prev_sh = sh;
            has_prev_slice = true;

            if (!pp->entropy_coding_mode_flag) {
                has_cavlc_slice = true;
                SliceJob job;
                job.nal_idx = i;
                job.sps = *sp;
                job.pps = *pp;
                jobs.push_back(job);
            }
        } else if (t == 6u || t == 9u || t == 10u || t == 11u) {
            has_prev_slice = false;
        }
    }

    if (!has_any_slice) {
        msg.report(MessageLevel::error, "no H.264 coded slices found");
        return false;
    }

    if (!has_cavlc_slice) {
        msg.report(MessageLevel::info, "stream already uses CABAC (no CAVLC slices to convert)");
        out.assign(data, data + size);
        stats.output_bytes = out.size();
        stats.modified = false;
        return true;
    }

    if (has_unsupported_cabac_pps) {
        msg.report(MessageLevel::error, "unsupported PPS: " + unsupported_cabac_pps_reason);
        return false;
    }

    // rewrite all SPS NALs referenced by converted CAVLC PPSs
    bool warned_hrd = false;
    for (const auto& [nal_idx, sps] : sps_nals) {
        if (!sps_needs_cabac[sps.sps_id]) continue;
        if (sps.hrd_present && !warned_hrd) {
            warned_hrd = true;
            msg.report(MessageLevel::warning,
                       "SPS VUI contains HRD parameters; original HRD bitrate/CPB values are kept unchanged");
        }
        const AnnexBNal& nal = nals[nal_idx];
        const uint8_t* p = data + nal.payload_off;
        if (!ebsp_to_rbsp(p + 1u, nal.payload_len - 1u, rbsp, err)) {
            msg.report(MessageLevel::error, "SPS rewrite EBSP error: " + err);
            return false;
        }
        if (!rewrite_sps_for_cabac(rbsp.data(), rbsp.size(), sps, out_rbsp)) {
            msg.report(MessageLevel::error, "failed to rewrite SPS for CABAC");
            return false;
        }
        rbsp_to_ebsp(out_rbsp.data(), out_rbsp.size(), out_ebsp);
        rewritten_nals[nal_idx].clear();
        rewritten_nals[nal_idx].reserve(1u + out_ebsp.size());
        rewritten_nals[nal_idx].push_back(nal.header);
        rewritten_nals[nal_idx].insert(rewritten_nals[nal_idx].end(), out_ebsp.begin(), out_ebsp.end());
        nal_rewritten[nal_idx] = true;
    }

    // transcode all CAVLC slices in parallel (end-to-end verify runs below when cfg.verify is true)
    struct JobOut {
        bool ok = false;
        std::vector<uint8_t> nal;
        uint8_t slice_type_mod = 0;
        uint32_t cabac_init_idc = 0;
        std::string err;
    };
    std::vector<JobOut> results(jobs.size());

    run_parallel(jobs.size(), cfg, [&](std::size_t j) {
        const SliceJob& job = jobs[j];
        const AnnexBNal& nal = nals[job.nal_idx];
        JobOut& r = results[j];
        r.ok = transcode_slice_nal(data + nal.payload_off, nal.payload_len,
                                   job.sps, job.pps,
                                   cfg.optimize_cabac_init, cfg.forced_cabac_init_idc,
                                   false,
                                   r.nal, r.slice_type_mod, r.cabac_init_idc, r.err);
    });
    msg.flush();

    for (std::size_t j = 0; j < jobs.size(); ++j) {
        if (!results[j].ok) {
            msg.report(MessageLevel::error, "slice #" + std::to_string(j) + " failed: " + results[j].err);
            return false;
        }
        rewritten_nals[jobs[j].nal_idx] = std::move(results[j].nal);
        nal_rewritten[jobs[j].nal_idx] = true;
        ++stats.slices_converted;
        if (results[j].slice_type_mod == 2u) {
            ++stats.slices_i;
        } else {
            if (results[j].slice_type_mod == 0u) ++stats.slices_p;
            else ++stats.slices_b;
            if (results[j].cabac_init_idc < 3u) {
                ++stats.cabac_init_picked[results[j].cabac_init_idc];
            }
        }
    }

    // deterministic reassembly
    std::vector<uint8_t> assembled;
    assembled.reserve(size);
    for (std::size_t i = 0; i < nals.size(); ++i) {
        const AnnexBNal& nal = nals[i];
        assembled.insert(assembled.end(),
                         data + nal.sc_offset, data + nal.sc_offset + nal.sc_len);
        if (nal_rewritten[i]) {
            assembled.insert(assembled.end(),
                             rewritten_nals[i].begin(), rewritten_nals[i].end());
        } else {
            assembled.insert(assembled.end(),
                             data + nal.payload_off, data + nal.payload_off + nal.payload_len);
        }
        if (nal.trailing_zeros > 0u) {
            assembled.insert(assembled.end(), nal.trailing_zeros, 0u);
        }
    }

    if (cfg.only_if_smaller && assembled.size() >= size) {
        msg.report(MessageLevel::info, "CABAC output is not smaller, leaving input untouched");
        out.assign(data, data + size);
        stats.output_bytes = size;
        stats.modified = false;
        return true;
    }

    if (cfg.verify && !verify_annexb_buffers(data, size, assembled.data(), assembled.size(), msg, &cfg)) {
        msg.report(MessageLevel::error, "post-conversion verification failed, leaving input untouched");
        return false;
    }

    out = std::move(assembled);
    stats.output_bytes = out.size();
    stats.modified = true;
    return true;
}

bool process_annexb_file(const std::filesystem::path& input,
                         const std::filesystem::path& output,
                         const Config& cfg, Stats& stats, Messages& msg) {
    std::vector<uint8_t> in_buf;
    std::string err;
    if (!read_file_bytes(input, in_buf, err)) {
        msg.report(MessageLevel::error, err);
        return false;
    }

    std::vector<uint8_t> out_buf;
    if (!process_annexb_buffer(in_buf.data(), in_buf.size(), out_buf, cfg, stats, msg)) {
        return false;
    }

    std::error_code ec;
    const bool same_path = std::filesystem::exists(output, ec) &&
                           std::filesystem::equivalent(input, output, ec) && !ec;
    if (!stats.modified && same_path) {
        return true;
    }

    TempFile tmp;
    if (!tmp.create(output, err)) {
        msg.report(MessageLevel::error, err + ": " + output.u8string());
        return false;
    }
    if (!tmp.write(out_buf.data(), out_buf.size())) {
        msg.report(MessageLevel::error, "write failed: " + output.u8string());
        return false;
    }
    if (!tmp.commit(err)) {
        msg.report(MessageLevel::error, err + ": " + output.u8string());
        return false;
    }
    return true;
}

bool verify_annexb_buffers(const uint8_t* a, std::size_t a_size,
                           const uint8_t* b, std::size_t b_size,
                           Messages& msg, const Config* cfg) {
    std::vector<SliceData> sa;
    std::vector<SliceData> sb;
    std::vector<uint8_t> nv_a;
    std::vector<uint8_t> nv_b;
    std::string err;
    if (!decode_stream_slices(a, a_size, sa, nv_a, err, cfg)) {
        msg.report(MessageLevel::error, "verify stream A decode error: " + err);
        return false;
    }
    if (!decode_stream_slices(b, b_size, sb, nv_b, err, cfg)) {
        msg.report(MessageLevel::error, "verify stream B decode error: " + err);
        return false;
    }
    if (nv_a != nv_b) {
        msg.report(MessageLevel::error, "verify mismatch in non-VCL NAL units");
        return false;
    }
    if (sa.size() != sb.size()) {
        msg.report(MessageLevel::error, "verify slice count mismatch");
        return false;
    }
    for (std::size_t i = 0; i < sa.size(); ++i) {
        if (!slices_equal(sa[i], sb[i])) {
            msg.report(MessageLevel::error, "verify symbol mismatch in slice #" + std::to_string(i));
            return false;
        }
    }
    return true;
}

bool verify_annexb_files(const std::filesystem::path& a,
                         const std::filesystem::path& b,
                         Messages& msg) {
    std::vector<uint8_t> ba;
    std::vector<uint8_t> bb;
    std::string err;
    if (!read_file_bytes(a, ba, err) || !read_file_bytes(b, bb, err)) {
        msg.report(MessageLevel::error, err);
        return false;
    }
    return verify_annexb_buffers(ba.data(), ba.size(), bb.data(), bb.size(), msg);
}

} // namespace cavlc2cabac::detail
