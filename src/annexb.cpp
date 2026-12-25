#include "annexb.hpp"
#include "bitstream.hpp"
#include "h264_nal.hpp"
#include "h264_slice.hpp"

#include <array>
#include <atomic>
#include <cstring>
#include <fstream>
#include <mutex>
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

struct VerifySliceRef {
    std::size_t nal_idx = 0;
    uint32_t sps_idx = 0;
    uint32_t pps_idx = 0;
};

struct PrescannedAnnexB {
    std::vector<AnnexBNal> nals;
    std::vector<Sps> sps_pool;
    std::vector<Pps> pps_pool;
    std::vector<VerifySliceRef> slices;
    std::vector<uint8_t> non_vcl_signature;
};

bool prescan_annexb_verify_stream(const uint8_t* data, std::size_t size,
                                  PrescannedAnnexB& out, std::string& err) {
    out = PrescannedAnnexB{};
    if (!parse_annexb_nals(data, size, out.nals, err)) return false;

    Sps sps_tab[32];
    Pps pps_tab[256];
    std::array<uint32_t, 32> sps_pool_idx{};
    std::array<uint32_t, 256> pps_pool_idx{};
    std::vector<uint8_t> rbsp;

    for (std::size_t i = 0; i < out.nals.size(); ++i) {
        const auto& nal = out.nals[i];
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
            sps_pool_idx[sps.sps_id] = static_cast<uint32_t>(out.sps_pool.size());
            out.sps_pool.push_back(std::move(sps));
            std::vector<uint8_t> canon_sps;
            if (!rewrite_sps_for_cabac(rbsp.data(), rbsp.size(), out.sps_pool.back(), canon_sps)) return false;
            out.non_vcl_signature.push_back(7u);
            out.non_vcl_signature.insert(out.non_vcl_signature.end(), canon_sps.begin(), canon_sps.end());
        } else if (t == 8u) {
            if (!ebsp_to_rbsp(p + 1u, nal.payload_len - 1u, rbsp, err)) return false;
            Pps pps;
            if (!parse_pps(rbsp.data(), rbsp.size(), pps, err)) return false;
            if (!pps.supported) { err = pps.unsupported_reason; return false; }
            pps_tab[pps.pps_id] = pps;
            pps_pool_idx[pps.pps_id] = static_cast<uint32_t>(out.pps_pool.size());
            out.pps_pool.push_back(std::move(pps));
            std::vector<uint8_t> canon_pps;
            if (!rewrite_pps_for_cabac(rbsp.data(), rbsp.size(), out.pps_pool.back(), canon_pps)) return false;
            out.non_vcl_signature.push_back(8u);
            out.non_vcl_signature.insert(out.non_vcl_signature.end(), canon_pps.begin(), canon_pps.end());
        } else if (t == 1u || t == 5u) {
            if (!ebsp_to_rbsp(p + 1u, nal.payload_len - 1u, rbsp, err)) return false;
            SliceHeader sh;
            const Sps* sp = nullptr;
            const Pps* pp = nullptr;
            if (!parse_slice_header(rbsp.data(), rbsp.size(), nal.header,
                                    sps_tab, pps_tab, sh, sp, pp, err)) {
                return false;
            }
            VerifySliceRef ref;
            ref.nal_idx = i;
            ref.sps_idx = sps_pool_idx[sp->sps_id];
            ref.pps_idx = pps_pool_idx[pp->pps_id];
            out.slices.push_back(ref);
        } else {
            // preserve non-VCL NAL payload verbatim for comparison (SEI, AUD, filler, etc.)
            out.non_vcl_signature.push_back(t);
            out.non_vcl_signature.insert(out.non_vcl_signature.end(), p, p + nal.payload_len);
        }
    }
    return !out.slices.empty();
}

bool decode_one_verify_slice(const uint8_t* data, const AnnexBNal& nal,
                             const Sps& sps, const Pps& pps,
                             SliceData& out, std::string& err) {
    const uint8_t* p = data + nal.payload_off;
    std::vector<uint8_t> rbsp;
    if (!ebsp_to_rbsp(p + 1u, nal.payload_len - 1u, rbsp, err)) return false;
    Sps local_sps[32];
    Pps local_pps[256];
    local_sps[sps.sps_id] = sps;
    local_pps[pps.pps_id] = pps;
    SliceHeader sh;
    const Sps* sp = nullptr;
    const Pps* pp = nullptr;
    if (!parse_slice_header(rbsp.data(), rbsp.size(), nal.header,
                            local_sps, local_pps, sh, sp, pp, err)) {
        return false;
    }
    return pp->entropy_coding_mode_flag
        ? decode_cabac_slice(rbsp.data(), rbsp.size(), *sp, sh, out, err)
        : decode_cavlc_slice(rbsp.data(), rbsp.size(), *sp, sh, out, err);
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
        uint32_t sps_idx = 0;
        uint32_t pps_idx = 0;
    };

    Sps sps_tab[32];
    Pps pps_tab[256];
    std::vector<Sps> sps_pool;
    std::vector<Pps> pps_pool;
    std::array<uint32_t, 32> sps_pool_idx{};
    std::array<uint32_t, 256> pps_pool_idx{};
    std::vector<std::vector<uint8_t>> rewritten_nals(nals.size());
    std::vector<bool> nal_rewritten(nals.size(), false);
    std::vector<SliceJob> jobs;
    std::vector<uint8_t> rbsp;
    std::vector<uint8_t> out_rbsp;
    std::vector<uint8_t> out_ebsp;
    std::array<bool, 32> sps_needs_cabac{};
    std::vector<std::pair<std::size_t, uint32_t>> sps_nals;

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
            const uint32_t s_idx = static_cast<uint32_t>(sps_pool.size());
            sps_pool_idx[sps.sps_id] = s_idx;
            sps_pool.push_back(std::move(sps));
            sps_nals.emplace_back(i, s_idx);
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
            const uint32_t p_idx = static_cast<uint32_t>(pps_pool.size());
            pps_pool_idx[pps.pps_id] = p_idx;
            pps_pool.push_back(pps);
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
                job.sps_idx = sps_pool_idx[sp->sps_id];
                job.pps_idx = pps_pool_idx[pp->pps_id];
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
    for (const auto& [nal_idx, s_idx] : sps_nals) {
        const Sps& sps = sps_pool[s_idx];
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
        std::vector<uint8_t> nal;
        std::string err;
        uint32_t cabac_init_idc = 0;
        uint8_t slice_type_mod = 0;
        bool ok = false;
    };
    std::vector<JobOut> results(jobs.size());

    run_parallel(jobs.size(), cfg, [&](std::size_t j) {
        const SliceJob& job = jobs[j];
        const AnnexBNal& nal = nals[job.nal_idx];
        JobOut& r = results[j];
        r.ok = transcode_slice_nal(data + nal.payload_off, nal.payload_len,
                                   sps_pool[job.sps_idx], pps_pool[job.pps_idx],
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
    std::vector<JobOut>().swap(results);
    std::vector<SliceJob>().swap(jobs);

    // deterministic reassembly (release each rewritten slice immediately to keep peak RSS low)
    std::size_t assembled_size = 0;
    for (std::size_t i = 0; i < nals.size(); ++i) {
        const AnnexBNal& nal = nals[i];
        assembled_size += nal.sc_len + (nal_rewritten[i] ? rewritten_nals[i].size() : nal.payload_len) +
                          nal.trailing_zeros;
    }
    std::vector<uint8_t> assembled;
    assembled.reserve(assembled_size);
    for (std::size_t i = 0; i < nals.size(); ++i) {
        const AnnexBNal& nal = nals[i];
        assembled.insert(assembled.end(),
                         data + nal.sc_offset, data + nal.sc_offset + nal.sc_len);
        if (nal_rewritten[i]) {
            assembled.insert(assembled.end(),
                             rewritten_nals[i].begin(), rewritten_nals[i].end());
            std::vector<uint8_t>().swap(rewritten_nals[i]);
        } else {
            assembled.insert(assembled.end(),
                             data + nal.payload_off, data + nal.payload_off + nal.payload_len);
        }
        if (nal.trailing_zeros > 0u) {
            assembled.insert(assembled.end(), nal.trailing_zeros, 0u);
        }
    }
    std::vector<std::vector<uint8_t>>().swap(rewritten_nals);
    std::vector<AnnexBNal>().swap(nals);
    std::vector<bool>().swap(nal_rewritten);
    std::vector<Sps>().swap(sps_pool);
    std::vector<Pps>().swap(pps_pool);
    std::vector<std::pair<std::size_t, uint32_t>>().swap(sps_nals);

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
    PrescannedAnnexB pa;
    PrescannedAnnexB pb;
    std::string err;
    if (!prescan_annexb_verify_stream(a, a_size, pa, err)) {
        msg.report(MessageLevel::error, "verify stream A decode error: " + err);
        return false;
    }
    if (!prescan_annexb_verify_stream(b, b_size, pb, err)) {
        msg.report(MessageLevel::error, "verify stream B decode error: " + err);
        return false;
    }
    if (pa.non_vcl_signature != pb.non_vcl_signature) {
        msg.report(MessageLevel::error, "verify mismatch in non-VCL NAL units");
        return false;
    }
    if (pa.slices.size() != pb.slices.size()) {
        msg.report(MessageLevel::error, "verify slice count mismatch");
        return false;
    }

    // decode and compare one slice pair at a time per worker so RAM stays O(threads)
    const std::size_t n_slices = pa.slices.size();
    Config local_cfg;
    local_cfg.max_threads = 1u;
    const Config& run_cfg = cfg ? *cfg : local_cfg;

    std::atomic<std::size_t> first_err_idx{n_slices};
    std::mutex err_mu;
    std::string first_err;

    auto record_err = [&](std::size_t idx, std::string text) {
        const std::scoped_lock lock(err_mu);
        if (idx < first_err_idx.load(std::memory_order_relaxed)) {
            first_err_idx.store(idx, std::memory_order_relaxed);
            first_err = std::move(text);
        }
    };

    run_parallel(n_slices, run_cfg, [&](std::size_t j) {
        if (j >= first_err_idx.load(std::memory_order_relaxed)) return;
        const VerifySliceRef& ra = pa.slices[j];
        const VerifySliceRef& rb = pb.slices[j];
        SliceData sa;
        SliceData sb;
        std::string lerr;
        if (!decode_one_verify_slice(a, pa.nals[ra.nal_idx],
                                     pa.sps_pool[ra.sps_idx], pa.pps_pool[ra.pps_idx],
                                     sa, lerr)) {
            record_err(j, "verify stream A decode error: " + lerr);
            return;
        }
        if (!decode_one_verify_slice(b, pb.nals[rb.nal_idx],
                                     pb.sps_pool[rb.sps_idx], pb.pps_pool[rb.pps_idx],
                                     sb, lerr)) {
            record_err(j, "verify stream B decode error: " + lerr);
            return;
        }
        if (!slices_equal(sa, sb)) {
            record_err(j, "verify symbol mismatch in slice #" + std::to_string(j));
        }
    });

    if (first_err_idx.load(std::memory_order_relaxed) < n_slices) {
        msg.report(MessageLevel::error, first_err);
        return false;
    }
    return true;
}

bool verify_annexb_files(const std::filesystem::path& a,
                         const std::filesystem::path& b,
                         Messages& msg, const Config* cfg) {
    std::vector<uint8_t> ba;
    std::vector<uint8_t> bb;
    std::string err;
    if (!read_file_bytes(a, ba, err) || !read_file_bytes(b, bb, err)) {
        msg.report(MessageLevel::error, err);
        return false;
    }
    return verify_annexb_buffers(ba.data(), ba.size(), bb.data(), bb.size(), msg, cfg);
}

} // namespace cavlc2cabac::detail
