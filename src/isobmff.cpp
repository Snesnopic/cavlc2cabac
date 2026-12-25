#include "isobmff.hpp"
#include "bitstream.hpp"
#include "h264_nal.hpp"
#include "h264_slice.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace cavlc2cabac::detail {

namespace {

constexpr int kMaxBoxDepth = 16;
constexpr uint64_t kMaxMoovBytes = 256ULL * 1024ULL * 1024ULL;
constexpr std::size_t kStreamBufBytes = std::size_t{1024} * std::size_t{1024};
constexpr uint64_t kVideoBatchTargetBytes = 16ULL * 1024ULL * 1024ULL;
constexpr std::size_t kVideoBatchMaxSamples = 128u;
constexpr std::size_t kVisualSampleEntryHeaderBytes = 86u;

// C2PA Manifest Store JUMBF UUID in ISOBMFF: d8fec3d6-1b0e-483c-9297-5828877ec481
constexpr uint8_t kC2paJumbfUuid[16] = {
    0xD8u, 0xFEu, 0xC3u, 0xD6u, 0x1Bu, 0x0Eu, 0x48u, 0x3Cu,
    0x92u, 0x97u, 0x58u, 0x28u, 0x87u, 0x7Eu, 0xC4u, 0x81u
};

struct Box {
    char fourcc[4]{};
    uint64_t start = 0;
    uint64_t header_size = 0;
    uint64_t total_size = 0;
    bool explicit_size = true;

    [[nodiscard]] bool is(const char (&tag)[5]) const {
        return std::memcmp(fourcc, tag, 4) == 0;
    }
    [[nodiscard]] uint64_t payload_start() const { return start + header_size; }
    [[nodiscard]] uint64_t payload_size() const { return total_size > header_size ? total_size - header_size : 0; }
    [[nodiscard]] uint64_t end() const { return start + total_size; }
};

bool is_padding_box(const Box& b) {
    return b.is("free") || b.is("skip") || b.is("wide");
}

bool is_zero_padding_mem(const uint8_t* base, uint64_t base_off, const Box& b) {
    if (!is_padding_box(b)) return false;
    const uint64_t plen = b.payload_size();
    const uint8_t* p = base + (b.payload_start() - base_off);
    for (uint64_t i = 0; i < plen; ++i) {
        if (p[i] != 0u) return false;
    }
    return true;
}

bool is_zero_padding_stream(std::ifstream& in, const Box& b, std::vector<char>& buf) {
    if (!is_padding_box(b)) return false;
    uint64_t left = b.payload_size();
    if (left == 0u) return true;
    in.seekg(static_cast<std::streamoff>(b.payload_start()));
    while (left > 0u) {
        const std::size_t n = static_cast<std::size_t>(std::min<uint64_t>(left, buf.size()));
        in.read(buf.data(), static_cast<std::streamsize>(n));
        if (!in) return false;
        for (std::size_t i = 0; i < n; ++i) {
            if (buf[i] != 0) return false;
        }
        left -= n;
    }
    return true;
}

bool is_unsupported_nal_type(uint8_t t) {
    switch (t) {
        case 2u: case 3u: case 4u:
        case 13u: case 14u: case 15u:
        case 19u: case 20u: case 21u:
            return true;
        default:
            return false;
    }
}

bool parse_boxes_stream(std::ifstream& in, uint64_t range_start, uint64_t range_end,
                        std::vector<Box>& out, std::string& err) {
    out.clear();
    uint64_t pos = range_start;
    while (pos + 8u <= range_end) {
        uint8_t hdr[16];
        in.seekg(static_cast<std::streamoff>(pos));
        in.read(reinterpret_cast<char*>(hdr), 8);
        if (!in) { err = "truncated box header"; return false; }

        Box box;
        box.start = pos;
        const uint32_t size32 = read_be32(hdr);
        std::memcpy(box.fourcc, hdr + 4, 4);

        if (size32 == 1u) {
            if (pos + 16u > range_end) { err = "truncated largesize box header"; return false; }
            in.read(reinterpret_cast<char*>(hdr + 8), 8);
            if (!in) { err = "truncated largesize box header"; return false; }
            box.header_size = 16u;
            box.total_size = read_be64(hdr + 8);
        } else if (size32 == 0u) {
            box.header_size = 8u;
            box.total_size = range_end - pos;
            box.explicit_size = false;
        } else {
            box.header_size = 8u;
            box.total_size = size32;
        }

        if (box.total_size < box.header_size || box.total_size > range_end - pos) {
            err = "box size out of range";
            return false;
        }
        out.push_back(box);
        pos += box.total_size;
        if (!box.explicit_size) break;
    }
    return pos == range_end;
}

bool parse_boxes_mem(const uint8_t* base, uint64_t base_file_off,
                     uint64_t range_start, uint64_t range_end,
                     std::vector<Box>& out, bool allow_qt_zero_term = false) {
    out.clear();
    uint64_t pos = range_start;
    while (pos + 8u <= range_end) {
        const uint8_t* p = base + (pos - base_file_off);
        Box box;
        box.start = pos;
        const uint32_t size32 = read_be32(p);
        std::memcpy(box.fourcc, p + 4, 4);
        if (size32 == 1u) {
            if (pos + 16u > range_end) return false;
            box.header_size = 16u;
            box.total_size = read_be64(p + 8);
        } else if (size32 == 0u) {
            box.header_size = 8u;
            box.total_size = range_end - pos;
            box.explicit_size = false;
        } else {
            box.header_size = 8u;
            box.total_size = size32;
        }
        if (box.total_size < box.header_size || box.total_size > range_end - pos) return false;
        out.push_back(box);
        pos += box.total_size;
        if (!box.explicit_size) break;
    }
    if (allow_qt_zero_term && range_end - pos == 4u) {
        const uint8_t* p = base + (pos - base_file_off);
        if (read_be32(p) == 0u) return true;
    }
    return pos == range_end;
}

struct UnsafeBoxFlags {
    bool has_iloc = false;
    bool has_gps = false;
    bool has_c2pa = false;
    bool has_offset_idx = false;
    bool has_saio = false;
    bool has_cmov = false;
    bool has_unknown_stco = false;

    [[nodiscard]] bool any() const {
        return has_iloc || has_gps || has_c2pa || has_offset_idx ||
               has_saio || has_cmov || has_unknown_stco;
    }
};

std::string describe_unsafe_flags(const UnsafeBoxFlags& f) {
    if (f.has_unknown_stco) return "chunk offset table (stco/co64) outside parsed sample tables";
    if (f.has_iloc) return "iloc item offsets";
    if (f.has_saio) return "saio auxiliary offset table";
    if (f.has_gps) return "camera gps offset table";
    if (f.has_cmov) return "compressed movie header (cmov)";
    if (f.has_c2pa) return "C2PA/JUMBF manifest";
    if (f.has_offset_idx) return "segment/fragment offset index (sidx/ssix/mfra)";
    return "offset-dependent box";
}

bool is_c2pa_uuid_mem(const uint8_t* base, uint64_t base_off, const Box& b) {
    if (!b.is("uuid") || b.payload_size() < 16u) return false;
    const uint8_t* p = base + (b.payload_start() - base_off);
    return std::memcmp(p, kC2paJumbfUuid, 16) == 0;
}

bool is_c2pa_uuid_stream(std::ifstream& in, const Box& b) {
    if (!b.is("uuid") || b.payload_size() < 16u) return false;
    uint8_t u[16]{};
    in.seekg(static_cast<std::streamoff>(b.payload_start()));
    in.read(reinterpret_cast<char*>(u), 16);
    return static_cast<bool>(in) && std::memcmp(u, kC2paJumbfUuid, 16) == 0;
}

void scan_meta_unsafe_mem(const uint8_t* base, uint64_t base_off, const Box& meta,
                          UnsafeBoxFlags& flags, int depth);

void scan_container_unsafe_mem(const uint8_t* base, uint64_t base_off, const Box& parent,
                               UnsafeBoxFlags& flags, int depth) {
    if (depth > kMaxBoxDepth) return;
    std::vector<Box> children;
    // inspect all parsed boxes even if a trailing quicktime 4-byte zero terminator stops parse_boxes_mem
    (void)parse_boxes_mem(base, base_off, parent.payload_start(), parent.end(), children, true);
    for (const auto& c : children) {
        if (c.is("iloc")) flags.has_iloc = true;
        else if (c.is("gps ")) flags.has_gps = true;
        else if (c.is("c2pa") || c.is("jumb") || is_c2pa_uuid_mem(base, base_off, c)) flags.has_c2pa = true;
        else if (c.is("sidx") || c.is("ssix") || c.is("mfra") || c.is("tfra")) flags.has_offset_idx = true;
        else if (c.is("meta")) scan_meta_unsafe_mem(base, base_off, c, flags, depth + 1);
        else if (c.is("trak") || c.is("udta") || c.is("mdia") || c.is("minf") || c.is("stbl")) {
            scan_container_unsafe_mem(base, base_off, c, flags, depth + 1);
        }
    }
}

void scan_meta_unsafe_mem(const uint8_t* base, uint64_t base_off, const Box& meta,
                          UnsafeBoxFlags& flags, int depth) {
    if (depth > kMaxBoxDepth) return;
    auto check_list = [&](const std::vector<Box>& ch) {
        for (const auto& c : ch) {
            if (c.is("iloc")) flags.has_iloc = true;
            else if (c.is("gps ")) flags.has_gps = true;
            else if (c.is("c2pa") || c.is("jumb") || is_c2pa_uuid_mem(base, base_off, c)) flags.has_c2pa = true;
            else if (c.is("sidx") || c.is("ssix") || c.is("mfra") || c.is("tfra")) flags.has_offset_idx = true;
        }
    };
    std::vector<Box> ch;
    if (meta.payload_size() >= 12u) {
        const bool ok4 = parse_boxes_mem(base, base_off, meta.payload_start() + 4u, meta.end(), ch, true);
        check_list(ch);
        if (ok4) return;
    }
    (void)parse_boxes_mem(base, base_off, meta.payload_start(), meta.end(), ch, true);
    check_list(ch);
}

void scan_top_box_unsafe_stream(std::ifstream& in, const Box& b,
                                UnsafeBoxFlags& flags, int depth) {
    if (depth > kMaxBoxDepth) return;
    if (b.is("iloc")) { flags.has_iloc = true; return; }
    if (b.is("gps ")) { flags.has_gps = true; return; }
    if (b.is("sidx") || b.is("ssix") || b.is("mfra") || b.is("tfra")) {
        flags.has_offset_idx = true;
        return;
    }
    if (b.is("c2pa") || b.is("jumb") || is_c2pa_uuid_stream(in, b)) {
        flags.has_c2pa = true;
        return;
    }
    std::vector<Box> ch;
    std::string err;
    if (b.is("meta")) {
        if (b.payload_size() >= 12u) {
            const bool ok4 = parse_boxes_stream(in, b.payload_start() + 4u, b.end(), ch, err);
            for (const auto& c : ch) scan_top_box_unsafe_stream(in, c, flags, depth + 1);
            if (ok4) return;
        }
        (void)parse_boxes_stream(in, b.payload_start(), b.end(), ch, err);
        for (const auto& c : ch) scan_top_box_unsafe_stream(in, c, flags, depth + 1);
        return;
    }
    if (b.is("udta")) {
        (void)parse_boxes_stream(in, b.payload_start(), b.end(), ch, err);
        for (const auto& c : ch) scan_top_box_unsafe_stream(in, c, flags, depth + 1);
    }
}

struct AvcCInfo {
    bool valid = false;
    bool is_avc3 = false;
    bool has_avcc_params = false;
    bool convertible = false; // has supported SPS + at least one CAVLC PPS (or avc3 in-band)
    bool has_cavlc_pps = false;
    bool has_cabac_pps = false;
    bool has_hrd_sps = false;
    bool unsupported = false;
    std::string unsupported_reason;

    uint8_t nal_length_size = 4u;
    std::array<Sps, 32> sps_tab{};
    std::array<Pps, 256> pps_tab{};
    std::vector<uint8_t> rewritten_payload; // new avcC payload when converted

    // relative byte range of avcC payload inside moov, plus ancestor box chain inside moov
    uint64_t avcc_payload_rel = 0;
    uint64_t avcc_payload_len = 0;
    std::vector<Box> ancestors; // moov -> trak -> mdia -> minf -> stbl -> stsd -> avc1 -> avcC

    bool has_btrt = false;
    uint64_t btrt_payload_rel = 0;
};

bool parse_and_prepare_avcc(const uint8_t* payload, std::size_t size,
                            AvcCInfo& out, std::string& err) {
    out = AvcCInfo{};
    if (size < 7u || payload[0] != 1u) {
        err = "invalid avcC header";
        return false;
    }
    const uint8_t len_m1 = static_cast<uint8_t>(payload[4] & 3u);
    if (len_m1 == 2u) {
        err = "invalid avcC lengthSizeMinusOne == 2";
        return false;
    }
    out.nal_length_size = static_cast<uint8_t>(len_m1 + 1u);

    std::size_t pos = 5u;
    const uint8_t num_sps = static_cast<uint8_t>(payload[pos++] & 0x1Fu);

    struct RawParam {
        uint8_t hdr = 0;
        std::vector<uint8_t> rbsp;
        Sps sps;
        Pps pps;
    };
    std::vector<RawParam> sps_list;
    sps_list.reserve(num_sps);
    std::vector<uint8_t> rbsp;

    for (uint8_t i = 0; i < num_sps; ++i) {
        if (pos + 2u > size) { err = "truncated avcC SPS length"; return false; }
        const uint16_t nlen = read_be16(payload + pos);
        pos += 2u;
        if (nlen < 2u || pos + nlen > size) { err = "truncated avcC SPS payload"; return false; }
        const uint8_t hdr = payload[pos];
        if ((hdr & 0x80u) != 0u || (hdr & 0x1Fu) != 7u) {
            err = "non-SPS NAL inside avcC SPS array";
            return false;
        }
        if (!ebsp_to_rbsp(payload + pos + 1u, nlen - 1u, rbsp, err)) return false;
        pos += nlen;

        Sps sps;
        if (!parse_sps(rbsp.data(), rbsp.size(), sps, err)) return false;
        if (!sps.supported) {
            out.valid = true;
            out.unsupported = true;
            out.unsupported_reason = sps.unsupported_reason;
            return true;
        }
        if (sps.hrd_present) out.has_hrd_sps = true;
        out.sps_tab[sps.sps_id] = sps;
        RawParam rp;
        rp.hdr = hdr;
        rp.rbsp = rbsp;
        rp.sps = sps;
        sps_list.push_back(std::move(rp));
    }

    if (pos >= size) { err = "truncated avcC PPS count"; return false; }
    const uint8_t num_pps = payload[pos++];
    std::vector<RawParam> pps_list;
    pps_list.reserve(num_pps);
    std::array<bool, 32> sps_needs_cabac{};
    bool has_unsupported_cabac_pps = false;
    std::string unsupported_cabac_reason;

    for (uint8_t i = 0; i < num_pps; ++i) {
        if (pos + 2u > size) { err = "truncated avcC PPS length"; return false; }
        const uint16_t nlen = read_be16(payload + pos);
        pos += 2u;
        if (nlen < 2u || pos + nlen > size) { err = "truncated avcC PPS payload"; return false; }
        const uint8_t hdr = payload[pos];
        if ((hdr & 0x80u) != 0u || (hdr & 0x1Fu) != 8u) {
            err = "non-PPS NAL inside avcC PPS array";
            return false;
        }
        if (!ebsp_to_rbsp(payload + pos + 1u, nlen - 1u, rbsp, err)) return false;
        pos += nlen;

        Pps pps;
        if (!parse_pps(rbsp.data(), rbsp.size(), pps, err)) return false;
        out.pps_tab[pps.pps_id] = pps;
        if (pps.entropy_coding_mode_flag) {
            out.has_cabac_pps = true;
            if (!pps.supported && !has_unsupported_cabac_pps) {
                has_unsupported_cabac_pps = true;
                unsupported_cabac_reason = pps.unsupported_reason;
            }
        } else {
            if (!pps.supported) {
                out.valid = true;
                out.unsupported = true;
                out.unsupported_reason = pps.unsupported_reason;
                return true;
            }
            out.has_cavlc_pps = true;
            sps_needs_cabac[pps.sps_id] = true;
        }
        RawParam rp;
        rp.hdr = hdr;
        rp.rbsp = rbsp;
        rp.pps = pps;
        pps_list.push_back(std::move(rp));
    }

    // optional ISO/IEC 14496-15 High profile extension suffix in avcC
    const std::size_t suffix_off = pos;
    const std::size_t suffix_len = size - pos;
    if (suffix_len > 0u) {
        if (suffix_len < 4u) { err = "truncated avcC profile extension"; return false; }
        const uint8_t num_sps_ext = payload[pos + 3u];
        if (num_sps_ext > 0u) {
            out.valid = true;
            out.unsupported = true;
            out.unsupported_reason = "SPS extensions in avcC are not supported";
            return true;
        }
    }

    out.valid = true;
    out.has_avcc_params = (num_sps > 0u || num_pps > 0u);
    if (!out.has_cavlc_pps) {
        return true;
    }
    if (has_unsupported_cabac_pps) {
        out.unsupported = true;
        out.unsupported_reason = unsupported_cabac_reason;
        return true;
    }

    // build rewritten avcC payload
    std::vector<uint8_t> new_avcc;
    new_avcc.reserve(size + 8u);
    new_avcc.push_back(payload[0]);
    new_avcc.push_back(payload[1]); // patched below from first rewritten SPS
    new_avcc.push_back(payload[2]);
    new_avcc.push_back(payload[3]);
    new_avcc.push_back(payload[4]);
    new_avcc.push_back(static_cast<uint8_t>(0xE0u | (num_sps & 0x1Fu)));

    bool header_updated = false;
    std::vector<uint8_t> new_rbsp;
    std::vector<uint8_t> new_ebsp;
    for (const auto& sp : sps_list) {
        if (sps_needs_cabac[sp.sps.sps_id]) {
            if (!rewrite_sps_for_cabac(sp.rbsp.data(), sp.rbsp.size(), sp.sps, new_rbsp)) {
                err = "failed to rewrite avcC SPS";
                return false;
            }
            if (!header_updated && new_rbsp.size() >= 3u) {
                new_avcc[1] = new_rbsp[0];
                new_avcc[2] = new_rbsp[1];
                new_avcc[3] = new_rbsp[2];
                header_updated = true;
            }
            rbsp_to_ebsp(new_rbsp.data(), new_rbsp.size(), new_ebsp);
        } else {
            rbsp_to_ebsp(sp.rbsp.data(), sp.rbsp.size(), new_ebsp);
        }
        const std::size_t nlen = 1u + new_ebsp.size();
        if (nlen > 65535u) { err = "rewritten avcC SPS too large"; return false; }
        uint8_t len_be[2];
        write_be16(len_be, static_cast<uint16_t>(nlen));
        new_avcc.insert(new_avcc.end(), len_be, len_be + 2);
        new_avcc.push_back(sp.hdr);
        new_avcc.insert(new_avcc.end(), new_ebsp.begin(), new_ebsp.end());
    }

    new_avcc.push_back(num_pps);
    for (const auto& pp : pps_list) {
        if (!pp.pps.entropy_coding_mode_flag) {
            if (!rewrite_pps_for_cabac(pp.rbsp.data(), pp.rbsp.size(), pp.pps, new_rbsp)) {
                err = "failed to rewrite avcC PPS";
                return false;
            }
            rbsp_to_ebsp(new_rbsp.data(), new_rbsp.size(), new_ebsp);
        } else {
            rbsp_to_ebsp(pp.rbsp.data(), pp.rbsp.size(), new_ebsp);
        }
        const std::size_t nlen = 1u + new_ebsp.size();
        if (nlen > 65535u) { err = "rewritten avcC PPS too large"; return false; }
        uint8_t len_be[2];
        write_be16(len_be, static_cast<uint16_t>(nlen));
        new_avcc.insert(new_avcc.end(), len_be, len_be + 2);
        new_avcc.push_back(pp.hdr);
        new_avcc.insert(new_avcc.end(), new_ebsp.begin(), new_ebsp.end());
    }

    if (suffix_len > 0u) {
        new_avcc.insert(new_avcc.end(), payload + suffix_off, payload + suffix_off + suffix_len);
    }

    out.rewritten_payload = std::move(new_avcc);
    out.convertible = true;
    return true;
}

bool probe_avc_stsd(const uint8_t* moov_data, uint64_t moov_start,
                    const Box& stsd_box, const std::vector<Box>& stsd_ancestors,
                    AvcCInfo& out_avcc, bool& out_encrypted, bool& out_is_avc,
                    std::string& err) {
    out_avcc = AvcCInfo{};
    out_encrypted = false;
    out_is_avc = false;

    const uint8_t* stsd_payload = moov_data + (stsd_box.payload_start() - moov_start);
    const std::size_t stsd_size = static_cast<std::size_t>(stsd_box.payload_size());
    if (stsd_size < 16u) return true;

    const uint32_t entry_count = read_be32(stsd_payload + 4u);
    if (entry_count == 0u) return true;

    // scan all sample entries for encryption (encv/enca/sinf)
    std::vector<Box> entries;
    if (!parse_boxes_mem(moov_data, moov_start, stsd_box.payload_start() + 8u, stsd_box.end(), entries)) {
        return true;
    }
    for (const auto& e : entries) {
        if (e.is("encv") || e.is("enca")) {
            out_encrypted = true;
            return true;
        }
    }
    if (entry_count != 1u || entries.size() != 1u) return true;

    const Box& entry = entries[0];
    if (!entry.is("avc1") && !entry.is("avc3")) return true;
    if (entry.total_size < kVisualSampleEntryHeaderBytes) return true;

    std::vector<Box> children;
    // QuickTime .mov avc1/avc3 sample entries may terminate child boxes with 4 zero bytes
    if (!parse_boxes_mem(moov_data, moov_start,
                         entry.start + kVisualSampleEntryHeaderBytes, entry.end(),
                         children, true)) {
        return true;
    }
    for (const auto& c : children) {
        if (c.is("sinf")) {
            out_encrypted = true;
            return true;
        }
    }
    bool found_btrt = false;
    uint64_t btrt_rel = 0;
    for (const auto& c : children) {
        if (c.is("btrt") && c.payload_size() == 12u) {
            found_btrt = true;
            btrt_rel = c.payload_start() - moov_start;
        }
    }
    for (const auto& c : children) {
        if (!c.is("avcC")) continue;
        out_is_avc = true;
        const uint8_t* p = moov_data + (c.payload_start() - moov_start);
        if (!parse_and_prepare_avcc(p, static_cast<std::size_t>(c.payload_size()), out_avcc, err)) {
            return false;
        }
        out_avcc.is_avc3 = entry.is("avc3");
        out_avcc.avcc_payload_rel = c.payload_start() - moov_start;
        out_avcc.avcc_payload_len = c.payload_size();
        out_avcc.ancestors = stsd_ancestors;
        out_avcc.ancestors.push_back(stsd_box);
        out_avcc.ancestors.push_back(entry);
        out_avcc.ancestors.push_back(c);
        out_avcc.has_btrt = found_btrt;
        out_avcc.btrt_payload_rel = btrt_rel;
        return true;
    }
    return true;
}

struct StscEntry {
    uint32_t first_chunk = 0;
    uint32_t samples_per_chunk = 0;
    uint32_t sample_desc_idx = 0;
};

struct SttsEntry {
    uint32_t sample_count = 0;
    uint32_t sample_delta = 0;
};

struct TrackInfo {
    bool is_avc = false;
    bool convert = false;
    AvcCInfo avcc;

    bool is_hint = false;
    bool has_stz2 = false;
    bool has_saio = false;
    bool has_subs = false;
    bool external_dref = false;
    bool encrypted = false;

    uint32_t media_timescale = 0;
    std::vector<SttsEntry> stts;

    uint32_t const_sample_size = 0;
    uint32_t sample_count = 0;
    uint64_t stsz_entries_rel = 0;
    std::vector<uint32_t> sample_sizes;

    bool has_stco = false;
    bool co64 = false;
    uint64_t stco_entries_rel = 0;
    std::vector<uint64_t> chunk_offsets;

    std::vector<StscEntry> stsc;
};

// scan every non-mdat byte for unknown stco/co64 tables and offset-bearing or signed boxes
// regardless of container hierarchy (covers meco, mere, mdia/meta, and unknown boxes)
bool scan_non_mdat_range(std::ifstream& in, uint64_t pos, uint64_t end,
                         uint64_t file_size,
                         const std::vector<uint64_t>& known_stco_entries,
                         UnsafeBoxFlags& flags) {
    constexpr std::size_t kOverlap = 32u; // up to 16B largesize header + 16B C2PA UUID / FullBox header
    std::vector<uint8_t> buf(kStreamBufBytes);
    while (pos < end) {
        const std::size_t want = static_cast<std::size_t>(
            std::min<uint64_t>(buf.size(), file_size - pos));
        in.clear();
        in.seekg(static_cast<std::streamoff>(pos));
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(want));
        if (!in) return false;

        for (std::size_t i = 0; i + 8u <= want && pos + i < end; ++i) {
            const uint8_t* p = buf.data() + i;
            const uint8_t* type = p + 4u;
            const auto is = [&](const char (&fourcc)[5]) {
                return std::memcmp(type, fourcc, 4) == 0;
            };
            const uint64_t box_pos = pos + i;
            const uint64_t rem = file_size - box_pos;

            if (is("stco") || is("co64")) {
                const uint32_t sz32 = read_be32(p);
                const uint64_t width = is("co64") ? 8u : 4u;
                if (sz32 == 1u) {
                    if (i + 24u <= want) {
                        const uint64_t entries = box_pos + 24u;
                        const uint32_t cnt = read_be32(p + 20u);
                        if (cnt <= (file_size - entries) / width &&
                            !std::binary_search(known_stco_entries.begin(),
                                                known_stco_entries.end(), entries)) {
                            flags.has_unknown_stco = true;
                        }
                    }
                } else if (i + 16u <= want) {
                    const uint64_t entries = box_pos + 16u;
                    const uint32_t cnt = read_be32(p + 12u);
                    if (cnt <= (file_size - entries) / width &&
                        !std::binary_search(known_stco_entries.begin(),
                                            known_stco_entries.end(), entries)) {
                        flags.has_unknown_stco = true;
                    }
                }
            } else if (is("iloc") || is("saio") || is("gps ") || is("cmov") ||
                       is("sidx") || is("ssix") || is("mfra") || is("tfra")) {
                const uint32_t sz32 = read_be32(p);
                bool plausible = false;
                if (sz32 == 0u) {
                    plausible = (rem >= 8u);
                } else if (sz32 == 1u) {
                    if (i + 16u <= want) {
                        const uint64_t sz64 = read_be64(p + 8u);
                        plausible = (sz64 >= 16u && sz64 <= rem);
                    }
                } else {
                    plausible = (sz32 >= 8u && sz32 <= rem);
                }
                if (plausible) {
                    if (is("iloc")) flags.has_iloc = true;
                    else if (is("saio")) flags.has_saio = true;
                    else if (is("gps ")) flags.has_gps = true;
                    else if (is("cmov")) flags.has_cmov = true;
                    else flags.has_offset_idx = true;
                }
            } else if (is("uuid")) {
                const uint32_t sz32 = read_be32(p);
                if (sz32 == 1u) {
                    if (i + 32u <= want) {
                        const uint64_t sz64 = read_be64(p + 8u);
                        if (sz64 >= 32u && sz64 <= rem &&
                            std::memcmp(p + 16u, kC2paJumbfUuid, 16) == 0) {
                            flags.has_c2pa = true;
                        }
                    }
                } else if (i + 24u <= want) {
                    const bool plausible = (sz32 == 0u && rem >= 24u) ||
                                           (sz32 >= 24u && sz32 <= rem);
                    if (plausible && std::memcmp(p + 8u, kC2paJumbfUuid, 16) == 0) {
                        flags.has_c2pa = true;
                    }
                }
            } else if (is("c2pa") || is("jumb")) {
                const uint32_t sz32 = read_be32(p);
                if (sz32 == 0u || (sz32 >= 8u && sz32 <= rem)) {
                    flags.has_c2pa = true;
                }
            }
        }

        if (want < buf.size() || pos + want >= end + kOverlap) break;
        pos += want - kOverlap + 1u;
    }
    return true;
}

bool scan_non_mdat_unknown_offsets(std::ifstream& in,
                                   const std::vector<Box>& mdats,
                                   uint64_t file_size,
                                   uint64_t moov_start,
                                   const std::vector<TrackInfo>& tracks,
                                   UnsafeBoxFlags& flags) {
    std::vector<uint64_t> known;
    known.reserve(tracks.size());
    for (const auto& tr : tracks) {
        if (tr.has_stco) known.push_back(moov_start + tr.stco_entries_rel);
    }
    std::sort(known.begin(), known.end());

    std::vector<std::pair<uint64_t, uint64_t>> skipped;
    skipped.reserve(mdats.size());
    for (const auto& mb : mdats) {
        if (mb.payload_size() > 0u) {
            skipped.emplace_back(mb.payload_start(), mb.end());
        }
    }
    std::sort(skipped.begin(), skipped.end());

    uint64_t pos = 0;
    for (const auto& [s, e] : skipped) {
        if (s > pos) {
            if (!scan_non_mdat_range(in, pos, s, file_size, known, flags)) return false;
        }
        pos = std::max(pos, e);
    }
    if (pos < file_size) {
        if (!scan_non_mdat_range(in, pos, file_size, file_size, known, flags)) return false;
    }
    return true;
}

struct ChunkRef {
    std::size_t track_idx = 0;
    std::size_t chunk_idx = 0;
    std::size_t mdat_idx = 0;
    uint64_t orig_offset = 0;
    uint64_t orig_size = 0;
    uint32_t first_sample = 0;
    uint32_t sample_count = 0;
    uint64_t new_offset = 0;
    uint64_t new_size = 0;
};

// generalized O(K log K) moov byte-range replacement plan (handles both padding removal and avcC resizing)
struct MoovPatchPlan {
    struct Edit {
        uint64_t rel_start = 0;
        uint64_t orig_len = 0;
        std::vector<uint8_t> replacement;
    };
    std::vector<Edit> edits;
    std::vector<int64_t> prefix_delta;
    std::map<uint64_t, int64_t> delta_by_rel;
    std::map<uint64_t, Box> box_by_rel;

    void add_removal(uint64_t rel_start, uint64_t len, const std::vector<Box>& ancestors, uint64_t moov_start) {
        Edit e;
        e.rel_start = rel_start;
        e.orig_len = len;
        edits.push_back(std::move(e));
        for (const auto& anc : ancestors) {
            const uint64_t rel = anc.start - moov_start;
            delta_by_rel[rel] -= static_cast<int64_t>(len);
            box_by_rel.emplace(rel, anc);
        }
    }

    void add_replacement(uint64_t rel_start, uint64_t orig_len, std::vector<uint8_t> repl,
                         const std::vector<Box>& ancestors, uint64_t moov_start) {
        const int64_t diff = static_cast<int64_t>(repl.size()) - static_cast<int64_t>(orig_len);
        Edit e;
        e.rel_start = rel_start;
        e.orig_len = orig_len;
        e.replacement = std::move(repl);
        edits.push_back(std::move(e));
        if (diff != 0) {
            for (const auto& anc : ancestors) {
                const uint64_t rel = anc.start - moov_start;
                delta_by_rel[rel] += diff;
                box_by_rel.emplace(rel, anc);
            }
        }
    }

    void finalize() {
        std::sort(edits.begin(), edits.end(),
                  [](const Edit& a, const Edit& b) { return a.rel_start < b.rel_start; });
        prefix_delta.resize(edits.size() + 1u);
        prefix_delta[0] = 0;
        for (std::size_t i = 0; i < edits.size(); ++i) {
            const int64_t d = static_cast<int64_t>(edits[i].replacement.size()) -
                              static_cast<int64_t>(edits[i].orig_len);
            prefix_delta[i + 1u] = prefix_delta[i] + d;
        }
    }

    [[nodiscard]] uint64_t shift(uint64_t rel_pos) const {
        if (edits.empty()) return rel_pos;
        const auto it = std::lower_bound(
            edits.begin(), edits.end(), rel_pos,
            [](const Edit& e, uint64_t pos) { return e.rel_start < pos; });
        const std::size_t idx = static_cast<std::size_t>(it - edits.begin());
        return static_cast<uint64_t>(static_cast<int64_t>(rel_pos) + prefix_delta[idx]);
    }

    bool apply(const std::vector<uint8_t>& moov_orig, std::vector<uint8_t>& moov_new) const {
        moov_new.clear();
        const int64_t final_sz = static_cast<int64_t>(moov_orig.size()) +
                                 (prefix_delta.empty() ? 0 : prefix_delta.back());
        if (final_sz < 8) return false;
        moov_new.reserve(static_cast<std::size_t>(final_sz));

        uint64_t cur = 0;
        for (const auto& e : edits) {
            if (e.rel_start < cur || e.rel_start + e.orig_len > moov_orig.size()) return false;
            if (e.rel_start > cur) {
                moov_new.insert(moov_new.end(),
                                moov_orig.begin() + static_cast<std::ptrdiff_t>(cur),
                                moov_orig.begin() + static_cast<std::ptrdiff_t>(e.rel_start));
            }
            if (!e.replacement.empty()) {
                moov_new.insert(moov_new.end(), e.replacement.begin(), e.replacement.end());
            }
            cur = e.rel_start + e.orig_len;
        }
        if (cur < moov_orig.size()) {
            moov_new.insert(moov_new.end(),
                            moov_orig.begin() + static_cast<std::ptrdiff_t>(cur),
                            moov_orig.end());
        }

        for (const auto& [rel, delta] : delta_by_rel) {
            const Box& b = box_by_rel.at(rel);
            if (!b.explicit_size) continue;
            const int64_t new_sz = static_cast<int64_t>(b.total_size) + delta;
            if (new_sz < static_cast<int64_t>(b.header_size)) return false;
            const uint64_t new_pos = shift(rel);
            if (b.header_size == 16u) {
                if (new_pos + 16u > moov_new.size()) return false;
                write_be64(moov_new.data() + new_pos + 8u, static_cast<uint64_t>(new_sz));
            } else {
                if (static_cast<uint64_t>(new_sz) > std::numeric_limits<uint32_t>::max() ||
                    new_pos + 4u > moov_new.size()) {
                    return false;
                }
                write_be32(moov_new.data() + new_pos, static_cast<uint32_t>(new_sz));
            }
        }
        return true;
    }
};

void collect_moov_padding(const uint8_t* moov_data, uint64_t moov_start,
                          const Box& parent, uint64_t child_start,
                          std::vector<Box>& ancestors, MoovPatchPlan& plan,
                          uint64_t& pad_bytes, int depth) {
    if (depth > kMaxBoxDepth) return;
    std::vector<Box> children;
    if (!parse_boxes_mem(moov_data, moov_start, child_start, parent.end(), children, parent.is("udta"))) return;

    for (const auto& c : children) {
        if (is_zero_padding_mem(moov_data, moov_start, c)) {
            plan.add_removal(c.start - moov_start, c.total_size, ancestors, moov_start);
            pad_bytes += c.total_size;
        } else if (c.is("trak") || c.is("mdia") || c.is("minf") || c.is("udta")) {
            ancestors.push_back(c);
            collect_moov_padding(moov_data, moov_start, c, c.payload_start(), ancestors, plan, pad_bytes, depth + 1);
            ancestors.pop_back();
        } else if (c.is("meta") && c.payload_size() >= 12u) {
            const uint8_t* mp = moov_data + (c.payload_start() - moov_start);
            std::vector<Box> probe;
            if (read_be32(mp) == 0u &&
                parse_boxes_mem(moov_data, moov_start, c.payload_start() + 4u, c.end(), probe)) {
                ancestors.push_back(c);
                collect_moov_padding(moov_data, moov_start, c, c.payload_start() + 4u, ancestors, plan, pad_bytes, depth + 1);
                ancestors.pop_back();
            } else if (parse_boxes_mem(moov_data, moov_start, c.payload_start(), c.end(), probe)) {
                ancestors.push_back(c);
                collect_moov_padding(moov_data, moov_start, c, c.payload_start(), ancestors, plan, pad_bytes, depth + 1);
                ancestors.pop_back();
            }
        }
    }
}

bool parse_track(const uint8_t* moov_data, uint64_t moov_start,
                 const Box& moov_box, const Box& trak,
                 TrackInfo& tr, std::string& err) {
    std::vector<Box> trak_ch;
    if (!parse_boxes_mem(moov_data, moov_start, trak.payload_start(), trak.end(), trak_ch)) {
        err = "malformed trak";
        return false;
    }
    for (const auto& tc : trak_ch) {
        if (!tc.is("mdia")) continue;
        std::vector<Box> mdia_ch;
        if (!parse_boxes_mem(moov_data, moov_start, tc.payload_start(), tc.end(), mdia_ch)) {
            err = "malformed mdia";
            return false;
        }
        for (const auto& mc : mdia_ch) {
            if (mc.is("mdhd")) {
                const uint64_t plen = mc.payload_size();
                if (plen >= 20u) {
                    const uint8_t* mp = moov_data + (mc.payload_start() - moov_start);
                    const uint8_t ver = mp[0];
                    if (ver == 0u) {
                        tr.media_timescale = read_be32(mp + 12u);
                    } else if (ver == 1u && plen >= 28u) {
                        tr.media_timescale = read_be32(mp + 20u);
                    }
                }
                continue;
            }
            if (mc.is("hdlr") && mc.payload_size() >= 12u) {
                const uint8_t* hp = moov_data + (mc.payload_start() - moov_start);
                if (std::memcmp(hp + 8, "hint", 4) == 0) tr.is_hint = true;
                continue;
            }
            if (!mc.is("minf")) continue;
            std::vector<Box> minf_ch;
            if (!parse_boxes_mem(moov_data, moov_start, mc.payload_start(), mc.end(), minf_ch)) {
                err = "malformed minf";
                return false;
            }
            for (const auto& mnc : minf_ch) {
                if (mnc.is("dinf")) {
                    std::vector<Box> dinf_ch;
                    if (parse_boxes_mem(moov_data, moov_start, mnc.payload_start(), mnc.end(), dinf_ch)) {
                        for (const auto& dc : dinf_ch) {
                            if (dc.is("dref") && dc.payload_size() >= 8u) {
                                const uint8_t* dp = moov_data + (dc.payload_start() - moov_start);
                                const uint32_t cnt = read_be32(dp + 4u);
                                std::vector<Box> refs;
                                if (!parse_boxes_mem(moov_data, moov_start, dc.payload_start() + 8u, dc.end(), refs) ||
                                    refs.size() != cnt) {
                                    tr.external_dref = true;
                                } else {
                                    for (const auto& r : refs) {
                                        if (r.payload_size() < 4u) { tr.external_dref = true; break; }
                                        const uint8_t* rp = moov_data + (r.payload_start() - moov_start);
                                        if ((read_be32(rp) & 1u) == 0u) tr.external_dref = true;
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
                if (!mnc.is("stbl")) continue;
                std::vector<Box> stbl_ch;
                if (!parse_boxes_mem(moov_data, moov_start, mnc.payload_start(), mnc.end(), stbl_ch)) {
                    err = "malformed stbl";
                    return false;
                }
                const std::vector<Box> stbl_anc = {moov_box, trak, tc, mc, mnc};
                for (const auto& sc : stbl_ch) {
                    const uint8_t* sp = moov_data + (sc.payload_start() - moov_start);
                    const uint64_t plen = sc.payload_size();
                    if (sc.is("saio")) {
                        tr.has_saio = true;
                    } else if (sc.is("subs")) {
                        tr.has_subs = true;
                    } else if (sc.is("stz2")) {
                        tr.has_stz2 = true;
                    } else if (sc.is("stts")) {
                        if (plen >= 8u) {
                            const uint32_t cnt = read_be32(sp + 4u);
                            if (static_cast<uint64_t>(cnt) <= (plen - 8u) / 8u) {
                                tr.stts.resize(cnt);
                                for (uint32_t i = 0; i < cnt; ++i) {
                                    tr.stts[i].sample_count = read_be32(sp + 8u + static_cast<std::size_t>(i) * 8u);
                                    tr.stts[i].sample_delta = read_be32(sp + 12u + static_cast<std::size_t>(i) * 8u);
                                }
                            }
                        }
                    } else if (sc.is("stsd")) {
                        bool enc = false;
                        bool is_avc = false;
                        if (!probe_avc_stsd(moov_data, moov_start, sc, stbl_anc,
                                            tr.avcc, enc, is_avc, err)) {
                            return false;
                        }
                        if (enc) tr.encrypted = true;
                        if (is_avc) tr.is_avc = true;
                    } else if (sc.is("stsz")) {
                        if (plen < 12u) { err = "truncated stsz"; return false; }
                        tr.const_sample_size = read_be32(sp + 4u);
                        tr.sample_count = read_be32(sp + 8u);
                        if (tr.const_sample_size == 0u) {
                            if (static_cast<uint64_t>(tr.sample_count) > (plen - 12u) / 4u) {
                                err = "stsz entry count out of range";
                                return false;
                            }
                            tr.stsz_entries_rel = (sc.payload_start() + 12u) - moov_start;
                            tr.sample_sizes.resize(tr.sample_count);
                            for (uint32_t i = 0; i < tr.sample_count; ++i) {
                                tr.sample_sizes[i] = read_be32(sp + 12u + static_cast<std::size_t>(i) * 4u);
                            }
                        }
                    } else if (sc.is("stsc")) {
                        if (plen < 8u) { err = "truncated stsc"; return false; }
                        const uint32_t cnt = read_be32(sp + 4u);
                        if (static_cast<uint64_t>(cnt) > (plen - 8u) / 12u) {
                            err = "stsc entry count out of range";
                            return false;
                        }
                        tr.stsc.resize(cnt);
                        for (uint32_t i = 0; i < cnt; ++i) {
                            const uint8_t* ep = sp + 8u + static_cast<std::size_t>(i) * 12u;
                            tr.stsc[i].first_chunk = read_be32(ep);
                            tr.stsc[i].samples_per_chunk = read_be32(ep + 4u);
                            tr.stsc[i].sample_desc_idx = read_be32(ep + 8u);
                            if (i > 0u && tr.stsc[i].first_chunk < tr.stsc[i - 1u].first_chunk) {
                                err = "unsorted stsc";
                                return false;
                            }
                        }
                    } else if (sc.is("stco") || sc.is("co64")) {
                        if (plen < 8u) { err = "truncated stco/co64"; return false; }
                        const bool is64 = sc.is("co64");
                        const uint32_t cnt = read_be32(sp + 4u);
                        const uint64_t width = is64 ? 8u : 4u;
                        if (static_cast<uint64_t>(cnt) > (plen - 8u) / width) {
                            err = "stco/co64 entry count out of range";
                            return false;
                        }
                        tr.has_stco = true;
                        tr.co64 = is64;
                        tr.stco_entries_rel = (sc.payload_start() + 8u) - moov_start;
                        tr.chunk_offsets.resize(cnt);
                        for (uint32_t i = 0; i < cnt; ++i) {
                            const uint8_t* ep = sp + 8u + static_cast<std::size_t>(i) * width;
                            tr.chunk_offsets[i] = is64 ? read_be64(ep) : read_be32(ep);
                        }
                    }
                }
            }
        }
    }
    return true;
}

bool build_track_chunks(const std::vector<TrackInfo>& tracks,
                        const std::vector<Box>& mdats,
                        uint64_t file_size,
                        std::vector<ChunkRef>& chunks,
                        std::string& err) {
    chunks.clear();
    for (std::size_t ti = 0; ti < tracks.size(); ++ti) {
        const auto& tr = tracks[ti];
        if (tr.chunk_offsets.empty()) continue;
        if (tr.stsc.empty()) { err = "track has chunks but empty stsc"; return false; }

        uint32_t sample_cursor = 0;
        const std::size_t n_chunks = tr.chunk_offsets.size();
        std::size_t se = 0;
        for (std::size_t ci = 0; ci < n_chunks; ++ci) {
            const uint32_t chunk_num_1 = static_cast<uint32_t>(ci + 1u);
            while (se + 1u < tr.stsc.size() && tr.stsc[se + 1u].first_chunk <= chunk_num_1) ++se;
            if (tr.stsc[se].first_chunk > chunk_num_1) { err = "invalid stsc first_chunk"; return false; }
            const uint32_t spc = tr.stsc[se].samples_per_chunk;
            if (static_cast<uint64_t>(sample_cursor) + spc > tr.sample_count) {
                err = "stsc sample count exceeds stsz";
                return false;
            }
            uint64_t bytes = 0;
            if (tr.const_sample_size > 0u) {
                bytes = static_cast<uint64_t>(spc) * tr.const_sample_size;
            } else {
                for (uint32_t k = 0; k < spc; ++k) bytes += tr.sample_sizes[sample_cursor + k];
            }

            const uint64_t off = tr.chunk_offsets[ci];
            if (off > file_size || bytes > file_size - off) {
                err = "chunk outside file";
                return false;
            }

            // O(log M) binary search over sorted mdats; also handles zero-byte chunks at mdat edges
            std::size_t mdat_idx = mdats.size();
            if (!mdats.empty()) {
                const auto it = std::upper_bound(
                    mdats.begin(), mdats.end(), off,
                    [](uint64_t pos, const Box& b) { return pos < b.start; });
                if (it != mdats.begin()) {
                    const std::size_t mi = static_cast<std::size_t>((it - mdats.begin()) - 1);
                    if (off >= mdats[mi].payload_start() && off + bytes <= mdats[mi].end()) {
                        mdat_idx = mi;
                    } else if (mi > 0u && off >= mdats[mi - 1u].payload_start() &&
                               off + bytes <= mdats[mi - 1u].end()) {
                        mdat_idx = mi - 1u;
                    }
                }
            }
            if (mdat_idx == mdats.size()) {
                err = "chunk outside mdat";
                return false;
            }

            ChunkRef cr;
            cr.track_idx = ti;
            cr.chunk_idx = ci;
            cr.mdat_idx = mdat_idx;
            cr.orig_offset = off;
            cr.orig_size = bytes;
            cr.first_sample = sample_cursor;
            cr.sample_count = spc;
            cr.new_size = bytes;
            chunks.push_back(cr);
            sample_cursor += spc;
        }
        if (sample_cursor != tr.sample_count) {
            err = "stsc did not cover all samples";
            return false;
        }
    }

    std::sort(chunks.begin(), chunks.end(), [](const ChunkRef& a, const ChunkRef& b) {
        if (a.orig_offset != b.orig_offset) return a.orig_offset < b.orig_offset;
        return a.orig_size < b.orig_size;
    });
    for (std::size_t i = 1; i < chunks.size(); ++i) {
        if (chunks[i].orig_offset < chunks[i - 1u].orig_offset + chunks[i - 1u].orig_size) {
            err = "overlapping chunks in mdat";
            return false;
        }
    }
    return true;
}

bool stream_copy_range(std::ifstream& in, TempFile& out,
                       uint64_t start, uint64_t len, std::vector<char>& buf) {
    in.seekg(static_cast<std::streamoff>(start));
    uint64_t left = len;
    while (left > 0u) {
        const std::size_t n = static_cast<std::size_t>(std::min<uint64_t>(left, buf.size()));
        in.read(buf.data(), static_cast<std::streamsize>(n));
        if (!in) return false;
        if (!out.write(buf.data(), n)) return false;
        left -= n;
    }
    return true;
}

bool stream_compare_range(std::ifstream& fa, uint64_t off_a,
                          std::ifstream& fb, uint64_t off_b,
                          uint64_t len, std::vector<char>& ba, std::vector<char>& bb) {
    fa.seekg(static_cast<std::streamoff>(off_a));
    fb.seekg(static_cast<std::streamoff>(off_b));
    uint64_t left = len;
    while (left > 0u) {
        const std::size_t n = static_cast<std::size_t>(std::min<uint64_t>(left, ba.size()));
        fa.read(ba.data(), static_cast<std::streamsize>(n));
        fb.read(bb.data(), static_cast<std::streamsize>(n));
        if (!fa || !fb) return false;
        if (std::memcmp(ba.data(), bb.data(), n) != 0) return false;
        left -= n;
    }
    return true;
}

uint32_t read_nal_len(const uint8_t* p, uint8_t len_size) {
    if (len_size == 4u) return read_be32(p);
    if (len_size == 2u) return read_be16(p);
    return p[0];
}

bool write_nal_len(std::vector<uint8_t>& dst, std::size_t nlen, uint8_t len_size) {
    if (len_size == 4u) {
        if (nlen > std::numeric_limits<uint32_t>::max()) return false;
        uint8_t b[4];
        write_be32(b, static_cast<uint32_t>(nlen));
        dst.insert(dst.end(), b, b + 4);
        return true;
    }
    if (len_size == 2u) {
        if (nlen > 65535u) return false;
        uint8_t b[2];
        write_be16(b, static_cast<uint16_t>(nlen));
        dst.insert(dst.end(), b, b + 2);
        return true;
    }
    if (nlen > 255u) return false;
    dst.push_back(static_cast<uint8_t>(nlen));
    return true;
}

struct AvccSampleResult {
    bool ok = false;
    bool saw_hrd_sps = false;
    std::vector<uint8_t> data;
    uint64_t slices_total = 0;
    uint64_t slices_converted = 0;
    uint64_t slices_i = 0;
    uint64_t slices_p = 0;
    uint64_t slices_b = 0;
    uint64_t init_picked[3] = {0, 0, 0};
    std::string err;
};

struct ParamSnapshot {
    std::array<Sps, 32> sps_tab{};
    std::array<Pps, 256> pps_tab{};
};

// scan a sample for in-band SPS/PPS updates (serial per track so later samples see updated parameter sets)
bool prescan_avcc_sample_params(const uint8_t* sample, std::size_t size,
                                uint8_t len_size,
                                std::array<Sps, 32>& sps_tab,
                                std::array<Pps, 256>& pps_tab,
                                bool& saw_hrd_sps,
                                std::string& err) {
    std::size_t pos = 0;
    std::vector<uint8_t> rbsp;
    while (pos < size) {
        if (pos + len_size > size) { err = "truncated AVCC NAL length"; return false; }
        const uint32_t nlen = read_nal_len(sample + pos, len_size);
        pos += len_size;
        if (nlen == 0u || nlen > size - pos) { err = "AVCC NAL length out of sample bounds"; return false; }
        const uint8_t hdr = sample[pos];
        if ((hdr & 0x80u) != 0u) { err = "AVCC NAL forbidden_zero_bit set"; return false; }
        const uint8_t t = static_cast<uint8_t>(hdr & 0x1Fu);
        if (is_unsupported_nal_type(t)) {
            err = "unsupported in-band NAL unit type (" + std::to_string(t) + ")";
            return false;
        }
        if (t == 7u) {
            if (!ebsp_to_rbsp(sample + pos + 1u, nlen - 1u, rbsp, err)) return false;
            Sps sps;
            if (!parse_sps(rbsp.data(), rbsp.size(), sps, err)) return false;
            if (!sps.supported) { err = sps.unsupported_reason; return false; }
            if (sps.hrd_present) saw_hrd_sps = true;
            sps_tab[sps.sps_id] = sps;
        } else if (t == 8u) {
            if (!ebsp_to_rbsp(sample + pos + 1u, nlen - 1u, rbsp, err)) return false;
            Pps pps;
            if (!parse_pps(rbsp.data(), rbsp.size(), pps, err)) return false;
            if (!pps.supported) { err = pps.unsupported_reason; return false; }
            pps_tab[pps.pps_id] = pps;
        }
        pos += nlen;
    }
    return true;
}

struct TrackPrescanResult {
    bool has_cavlc_pps = false;
    bool has_unsupported = false;
    bool has_hrd_sps = false;
    bool has_rewritten_sps_hdr = false;
    uint8_t rewritten_sps_hdr[3] = {0, 0, 0};
    std::string unsupported_reason;
    std::vector<ParamSnapshot> snapshots;
    std::vector<uint32_t> sample_snap_idx;
};

// walk a track's chunks in sample (decoding) order to snapshot in-band SPS/PPS safely even when chunks are out of file order
bool prescan_track_sample_order_params(std::ifstream& in,
                                       const TrackInfo& tr,
                                       const std::vector<const ChunkRef*>& track_chunks_by_idx,
                                       TrackPrescanResult& out,
                                       std::string& err) {
    out = TrackPrescanResult{};
    out.snapshots.emplace_back();
    out.snapshots[0].sps_tab = tr.avcc.sps_tab;
    out.snapshots[0].pps_tab = tr.avcc.pps_tab;
    out.sample_snap_idx.assign(tr.sample_count, 0u);

    std::array<Sps, 32> cur_sps = tr.avcc.sps_tab;
    std::array<Pps, 256> cur_pps = tr.avcc.pps_tab;
    uint32_t cur_snap_idx = 0u;
    bool has_unsupported_cabac_pps = false;
    std::string unsupported_cabac_reason;

    const uint8_t len_size = tr.avcc.nal_length_size;
    std::vector<uint8_t> nal_buf;
    std::vector<uint8_t> rbsp;
    std::vector<uint8_t> out_rbsp;
    uint8_t hdr_buf[5]{};

    for (std::size_t ci = 0; ci < track_chunks_by_idx.size(); ++ci) {
        const ChunkRef* cr = track_chunks_by_idx[ci];
        if (!cr) continue;
        uint64_t off = cr->orig_offset;
        for (uint32_t k = 0; k < cr->sample_count; ++k) {
            const uint32_t sidx = cr->first_sample + k;
            const uint32_t ssz = tr.sample_sizes[sidx];
            out.sample_snap_idx[sidx] = cur_snap_idx;

            bool sample_changed_params = false;
            uint32_t pos = 0;
            while (pos < ssz) {
                if (pos + len_size > ssz) { err = "truncated AVCC NAL length"; return false; }
                in.seekg(static_cast<std::streamoff>(off + pos));
                in.read(reinterpret_cast<char*>(hdr_buf), static_cast<std::streamsize>(len_size));
                if (!in) { err = "cannot read AVCC NAL length"; return false; }
                const uint32_t nlen = read_nal_len(hdr_buf, len_size);
                pos += len_size;
                if (nlen == 0u || nlen > ssz - pos) { err = "AVCC NAL length out of sample bounds"; return false; }
                uint8_t nhdr = 0;
                in.read(reinterpret_cast<char*>(&nhdr), 1);
                if (!in) { err = "cannot read AVCC NAL header"; return false; }
                if ((nhdr & 0x80u) != 0u) { err = "AVCC NAL forbidden_zero_bit set"; return false; }
                const uint8_t t = static_cast<uint8_t>(nhdr & 0x1Fu);
                if (is_unsupported_nal_type(t)) {
                    err = "unsupported in-band NAL unit type (" + std::to_string(t) + ")";
                    return false;
                }
                if (t == 7u || t == 8u) {
                    nal_buf.resize(nlen - 1u);
                    if (nlen > 1u) {
                        in.read(reinterpret_cast<char*>(nal_buf.data()), static_cast<std::streamsize>(nlen - 1u));
                        if (!in) { err = "cannot read in-band parameter set"; return false; }
                    }
                    if (!ebsp_to_rbsp(nal_buf.data(), nal_buf.size(), rbsp, err)) return false;
                    if (t == 7u) {
                        Sps sps;
                        if (!parse_sps(rbsp.data(), rbsp.size(), sps, err)) return false;
                        if (!sps.supported) {
                            out.has_unsupported = true;
                            out.unsupported_reason = sps.unsupported_reason;
                            return true;
                        }
                        if (sps.hrd_present) out.has_hrd_sps = true;
                        if (!out.has_rewritten_sps_hdr &&
                            rewrite_sps_for_cabac(rbsp.data(), rbsp.size(), sps, out_rbsp) &&
                            out_rbsp.size() >= 3u) {
                            out.rewritten_sps_hdr[0] = out_rbsp[0];
                            out.rewritten_sps_hdr[1] = out_rbsp[1];
                            out.rewritten_sps_hdr[2] = out_rbsp[2];
                            out.has_rewritten_sps_hdr = true;
                        }
                        cur_sps[sps.sps_id] = sps;
                        sample_changed_params = true;
                    } else {
                        Pps pps;
                        if (!parse_pps(rbsp.data(), rbsp.size(), pps, err)) return false;
                        if (pps.entropy_coding_mode_flag) {
                            if (!pps.supported && !has_unsupported_cabac_pps) {
                                has_unsupported_cabac_pps = true;
                                unsupported_cabac_reason = pps.unsupported_reason;
                            }
                        } else {
                            if (!pps.supported) {
                                out.has_unsupported = true;
                                out.unsupported_reason = pps.unsupported_reason;
                                return true;
                            }
                            out.has_cavlc_pps = true;
                        }
                        cur_pps[pps.pps_id] = pps;
                        sample_changed_params = true;
                    }
                }
                pos += nlen;
            }
            if (sample_changed_params) {
                ParamSnapshot snap;
                snap.sps_tab = cur_sps;
                snap.pps_tab = cur_pps;
                cur_snap_idx = static_cast<uint32_t>(out.snapshots.size());
                out.snapshots.push_back(std::move(snap));
            }
            off += ssz;
        }
    }

    if ((tr.avcc.has_cavlc_pps || out.has_cavlc_pps) && has_unsupported_cabac_pps) {
        out.has_unsupported = true;
        out.unsupported_reason = unsupported_cabac_reason;
    }
    return true;
}

void compute_btrt_bitrates(const TrackInfo& tr,
                           const std::vector<uint32_t>& sizes,
                           uint32_t& out_max_br,
                           uint32_t& out_avg_br) {
    out_max_br = 0u;
    out_avg_br = 0u;
    if (tr.media_timescale == 0u || tr.stts.empty() || sizes.empty()) return;

    std::vector<uint32_t> deltas;
    deltas.reserve(sizes.size());
    for (const auto& e : tr.stts) {
        const std::size_t take = std::min<std::size_t>(e.sample_count, sizes.size() - deltas.size());
        deltas.insert(deltas.end(), take, e.sample_delta);
        if (deltas.size() == sizes.size()) break;
    }
    if (deltas.size() != sizes.size()) return;

    uint64_t total_bytes = 0;
    uint64_t total_ticks = 0;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        total_bytes += sizes[i];
        total_ticks += deltas[i];
    }
    if (total_ticks == 0u) return;

    const uint64_t ts = tr.media_timescale;
    const uint64_t avg_u64 = (total_bytes * 8ULL * ts) / total_ticks;
    uint64_t max_u64 = avg_u64;

    // O(N) 1-second sliding window peak bitrate
    std::size_t left = 0;
    uint64_t win_bytes = 0;
    uint64_t win_ticks = 0;
    for (std::size_t right = 0; right < sizes.size(); ++right) {
        win_bytes += sizes[right];
        win_ticks += deltas[right];
        while (win_ticks >= ts && left <= right) {
            const uint64_t br = (win_bytes * 8ULL * ts) / win_ticks;
            if (br > max_u64) max_u64 = br;
            win_bytes -= sizes[left];
            win_ticks -= deltas[left];
            ++left;
        }
    }

    const uint64_t cap = std::numeric_limits<uint32_t>::max();
    out_avg_br = static_cast<uint32_t>(std::min<uint64_t>(avg_u64, cap));
    out_max_br = static_cast<uint32_t>(std::min<uint64_t>(max_u64, cap));
}

void transcode_avcc_sample(const uint8_t* sample, std::size_t size,
                           uint8_t len_size,
                           const std::array<Sps, 32>& initial_sps,
                           const std::array<Pps, 256>& initial_pps,
                           const Config& cfg,
                           AvccSampleResult& res) {
    res = AvccSampleResult{};
    res.data.reserve(size);

    std::array<Sps, 32> sps_tab = initial_sps;
    std::array<Pps, 256> pps_tab = initial_pps;
    std::vector<uint8_t> rbsp;
    std::vector<uint8_t> out_rbsp;
    std::vector<uint8_t> out_ebsp;
    std::vector<uint8_t> out_nal;
    std::string err;

    bool seen_slice = false;
    uint32_t prev_first_mb = 0;

    std::size_t pos = 0;
    while (pos < size) {
        if (pos + len_size > size) { res.err = "truncated AVCC NAL length"; return; }
        const uint32_t nlen = read_nal_len(sample + pos, len_size);
        pos += len_size;
        if (nlen == 0u || nlen > size - pos) { res.err = "AVCC NAL out of bounds"; return; }
        const uint8_t* nal = sample + pos;
        const uint8_t hdr = nal[0];
        if ((hdr & 0x80u) != 0u) { res.err = "AVCC NAL forbidden_zero_bit set"; return; }
        const uint8_t t = static_cast<uint8_t>(hdr & 0x1Fu);
        if (is_unsupported_nal_type(t)) {
            res.err = "unsupported NAL type in AVCC sample";
            return;
        }

        if (t == 7u) {
            if (!ebsp_to_rbsp(nal + 1u, nlen - 1u, rbsp, err)) { res.err = err; return; }
            Sps sps;
            if (!parse_sps(rbsp.data(), rbsp.size(), sps, err) || !sps.supported) {
                res.err = sps.supported ? err : sps.unsupported_reason;
                return;
            }
            if (sps.hrd_present) res.saw_hrd_sps = true;
            sps_tab[sps.sps_id] = sps;
            if (!rewrite_sps_for_cabac(rbsp.data(), rbsp.size(), sps, out_rbsp)) {
                res.err = "failed to rewrite in-band SPS";
                return;
            }
            rbsp_to_ebsp(out_rbsp.data(), out_rbsp.size(), out_ebsp);
            if (!write_nal_len(res.data, 1u + out_ebsp.size(), len_size)) {
                res.err = "rewritten SPS exceeds AVCC NAL length size";
                return;
            }
            res.data.push_back(hdr);
            res.data.insert(res.data.end(), out_ebsp.begin(), out_ebsp.end());
        } else if (t == 8u) {
            if (!ebsp_to_rbsp(nal + 1u, nlen - 1u, rbsp, err)) { res.err = err; return; }
            Pps pps;
            if (!parse_pps(rbsp.data(), rbsp.size(), pps, err) || !pps.supported) {
                res.err = pps.supported ? err : pps.unsupported_reason;
                return;
            }
            pps_tab[pps.pps_id] = pps;
            if (!pps.entropy_coding_mode_flag) {
                if (!rewrite_pps_for_cabac(rbsp.data(), rbsp.size(), pps, out_rbsp)) {
                    res.err = "failed to rewrite in-band PPS";
                    return;
                }
                rbsp_to_ebsp(out_rbsp.data(), out_rbsp.size(), out_ebsp);
                if (!write_nal_len(res.data, 1u + out_ebsp.size(), len_size)) {
                    res.err = "rewritten PPS exceeds AVCC NAL length size";
                    return;
                }
                res.data.push_back(hdr);
                res.data.insert(res.data.end(), out_ebsp.begin(), out_ebsp.end());
            } else {
                if (!write_nal_len(res.data, nlen, len_size)) { res.err = "NAL length overflow"; return; }
                res.data.insert(res.data.end(), nal, nal + nlen);
            }
        } else if (t == 1u || t == 5u) {
            ++res.slices_total;
            if (!ebsp_to_rbsp(nal + 1u, nlen - 1u, rbsp, err)) { res.err = err; return; }
            SliceHeader sh;
            const Sps* sp = nullptr;
            const Pps* pp = nullptr;
            if (!parse_slice_header(rbsp.data(), rbsp.size(), hdr,
                                    sps_tab.data(), pps_tab.data(), sh, sp, pp, err)) {
                res.err = err;
                return;
            }
            if (!pp->entropy_coding_mode_flag) {
                if (!seen_slice) {
                    if (sh.first_mb_in_slice != 0u) {
                        res.err = "picture does not start at macroblock 0 (ASO or truncated picture)";
                        return;
                    }
                } else if (sh.first_mb_in_slice <= prev_first_mb) {
                    res.err = "out-of-order slices (ASO) within a picture are not supported";
                    return;
                }
                seen_slice = true;
                prev_first_mb = sh.first_mb_in_slice;

                uint8_t st_mod = 0;
                uint32_t picked_idc = 0;
                // end-to-end verify_isobmff_files runs on the temp file before commit when cfg.verify is true
                if (!transcode_slice_nal(nal, nlen, *sp, *pp,
                                         cfg.optimize_cabac_init, cfg.forced_cabac_init_idc,
                                         false,
                                         out_nal, st_mod, picked_idc, err)) {
                    res.err = err;
                    return;
                }
                if (!write_nal_len(res.data, out_nal.size(), len_size)) {
                    res.err = "transcoded slice exceeds AVCC NAL length size";
                    return;
                }
                res.data.insert(res.data.end(), out_nal.begin(), out_nal.end());
                ++res.slices_converted;
                if (st_mod == 2u) ++res.slices_i;
                else {
                    if (st_mod == 0u) ++res.slices_p;
                    else ++res.slices_b;
                    if (picked_idc < 3u) ++res.init_picked[picked_idc];
                }
            } else {
                if (!write_nal_len(res.data, nlen, len_size)) { res.err = "NAL length overflow"; return; }
                res.data.insert(res.data.end(), nal, nal + nlen);
            }
        } else {
            // SEI, AUD, filler, etc.: preserve verbatim
            if (!write_nal_len(res.data, nlen, len_size)) { res.err = "NAL length overflow"; return; }
            res.data.insert(res.data.end(), nal, nal + nlen);
        }

        pos += nlen;
    }

    res.ok = true;
}

bool decode_avcc_sample_slices(const uint8_t* sample, std::size_t size,
                               uint8_t len_size,
                               std::array<Sps, 32>& sps_tab,
                               std::array<Pps, 256>& pps_tab,
                               std::vector<SliceData>& slices,
                               std::vector<uint8_t>& non_vcl_sig,
                               std::string& err) {
    slices.clear();
    non_vcl_sig.clear();
    std::vector<uint8_t> rbsp;
    std::vector<uint8_t> canon;
    std::size_t pos = 0;

    while (pos < size) {
        if (pos + len_size > size) { err = "truncated AVCC NAL length"; return false; }
        const uint32_t nlen = read_nal_len(sample + pos, len_size);
        pos += len_size;
        if (nlen == 0u || nlen > size - pos) { err = "AVCC NAL out of bounds"; return false; }
        const uint8_t* nal = sample + pos;
        const uint8_t hdr = nal[0];
        if ((hdr & 0x80u) != 0u) { err = "AVCC NAL forbidden_zero_bit set"; return false; }
        const uint8_t t = static_cast<uint8_t>(hdr & 0x1Fu);
        if (is_unsupported_nal_type(t)) { err = "unsupported NAL type"; return false; }

        if (t == 7u) {
            if (!ebsp_to_rbsp(nal + 1u, nlen - 1u, rbsp, err)) return false;
            Sps sps;
            if (!parse_sps(rbsp.data(), rbsp.size(), sps, err) || !sps.supported) return false;
            sps_tab[sps.sps_id] = sps;
            if (!rewrite_sps_for_cabac(rbsp.data(), rbsp.size(), sps, canon)) return false;
            non_vcl_sig.push_back(7u);
            non_vcl_sig.insert(non_vcl_sig.end(), canon.begin(), canon.end());
        } else if (t == 8u) {
            if (!ebsp_to_rbsp(nal + 1u, nlen - 1u, rbsp, err)) return false;
            Pps pps;
            if (!parse_pps(rbsp.data(), rbsp.size(), pps, err) || !pps.supported) return false;
            pps_tab[pps.pps_id] = pps;
            if (!rewrite_pps_for_cabac(rbsp.data(), rbsp.size(), pps, canon)) return false;
            non_vcl_sig.push_back(8u);
            non_vcl_sig.insert(non_vcl_sig.end(), canon.begin(), canon.end());
        } else if (t == 1u || t == 5u) {
            if (!ebsp_to_rbsp(nal + 1u, nlen - 1u, rbsp, err)) return false;
            SliceHeader sh;
            const Sps* sp = nullptr;
            const Pps* pp = nullptr;
            if (!parse_slice_header(rbsp.data(), rbsp.size(), hdr,
                                    sps_tab.data(), pps_tab.data(), sh, sp, pp, err)) {
                return false;
            }
            SliceData sd;
            if (pp->entropy_coding_mode_flag) {
                if (!decode_cabac_slice(rbsp.data(), rbsp.size(), *sp, sh, sd, err)) return false;
            } else {
                if (!decode_cavlc_slice(rbsp.data(), rbsp.size(), *sp, sh, sd, err)) return false;
            }
            slices.push_back(std::move(sd));
        } else {
            non_vcl_sig.push_back(t);
            non_vcl_sig.insert(non_vcl_sig.end(), nal, nal + nlen);
        }
        pos += nlen;
    }
    return true;
}

bool copy_if_different(const std::filesystem::path& input,
                       const std::filesystem::path& output,
                       Messages& msg) {
    std::error_code ec;
    const bool same = (input == output) ||
                      (std::filesystem::exists(output, ec) && !ec &&
                       std::filesystem::equivalent(input, output, ec) && !ec);
    if (same) return true;
    std::filesystem::copy_file(input, output, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
        msg.report(MessageLevel::error, "cannot copy unchanged file to " + output.u8string());
        return false;
    }
    return true;
}

} // namespace

bool process_isobmff_file(const std::filesystem::path& input,
                          const std::filesystem::path& output,
                          const Config& cfg, Stats& stats, Messages& msg) {
    stats.format = ContainerFormat::isobmff;

    std::ifstream in(input, std::ios::binary | std::ios::ate);
    if (!in) {
        msg.report(MessageLevel::error, "cannot open " + input.u8string());
        return false;
    }
    const std::streampos end_pos = in.tellg();
    if (end_pos <= 0) {
        msg.report(MessageLevel::error, "empty file: " + input.u8string());
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(end_pos);
    stats.input_bytes = file_size;
    stats.output_bytes = file_size;
    in.seekg(0);

    std::vector<Box> top;
    std::string err;
    if (!parse_boxes_stream(in, 0, file_size, top, err)) {
        msg.report(MessageLevel::error, "damaged ISOBMFF (" + err + "): " + input.u8string());
        return false;
    }

    int moov_idx = -1;
    std::vector<Box> mdats;
    std::vector<std::size_t> mdat_top_indices;
    bool has_moof = false;
    UnsafeBoxFlags unsafe;
    for (std::size_t i = 0; i < top.size(); ++i) {
        if (top[i].is("moof")) has_moof = true;
        else if (top[i].is("moov")) {
            if (moov_idx >= 0) {
                msg.report(MessageLevel::error, "multiple moov boxes, skipping: " + input.u8string());
                return false;
            }
            moov_idx = static_cast<int>(i);
        } else if (top[i].is("mdat")) {
            mdats.push_back(top[i]);
            mdat_top_indices.push_back(i);
        } else {
            scan_top_box_unsafe_stream(in, top[i], unsafe, 0);
        }
    }

    if (has_moof) {
        msg.report(MessageLevel::error, "fragmented ISOBMFF (moof) not supported: " + input.u8string());
        return false;
    }
    if (unsafe.has_iloc) {
        msg.report(MessageLevel::error, "ISOBMFF contains iloc item offsets, refusing: " + input.u8string());
        return false;
    }
    if (unsafe.has_gps) {
        msg.report(MessageLevel::error, "ISOBMFF contains camera gps offset table, refusing: " + input.u8string());
        return false;
    }
    if (unsafe.has_c2pa) {
        msg.report(MessageLevel::error, "ISOBMFF contains C2PA/JUMBF manifest, refusing to avoid breaking signature: " + input.u8string());
        return false;
    }
    if (unsafe.has_offset_idx) {
        msg.report(MessageLevel::error, "ISOBMFF contains segment/fragment offset index (sidx/ssix/mfra), refusing: " + input.u8string());
        return false;
    }
    if (moov_idx < 0) {
        msg.report(MessageLevel::error, "missing moov box: " + input.u8string());
        return false;
    }

    const Box& moov_box = top[static_cast<std::size_t>(moov_idx)];
    if (moov_box.total_size > kMaxMoovBytes) {
        msg.report(MessageLevel::error, "moov box too large: " + input.u8string());
        return false;
    }

    std::vector<uint8_t> moov_orig(static_cast<std::size_t>(moov_box.total_size));
    in.seekg(static_cast<std::streamoff>(moov_box.start));
    in.read(reinterpret_cast<char*>(moov_orig.data()), static_cast<std::streamsize>(moov_orig.size()));
    if (!in) {
        msg.report(MessageLevel::error, "cannot read moov from " + input.u8string());
        return false;
    }

    scan_container_unsafe_mem(moov_orig.data(), moov_box.start, moov_box, unsafe, 0);
    if (unsafe.has_iloc) {
        msg.report(MessageLevel::error, "ISOBMFF contains iloc item offsets inside moov/udta, refusing: " + input.u8string());
        return false;
    }
    if (unsafe.has_gps) {
        msg.report(MessageLevel::error, "ISOBMFF contains camera gps offset table inside moov, refusing: " + input.u8string());
        return false;
    }
    if (unsafe.has_c2pa) {
        msg.report(MessageLevel::error, "ISOBMFF contains C2PA/JUMBF manifest inside moov, refusing to avoid breaking signature: " + input.u8string());
        return false;
    }
    if (unsafe.has_offset_idx) {
        msg.report(MessageLevel::error, "ISOBMFF contains offset index inside moov, refusing: " + input.u8string());
        return false;
    }

    std::vector<Box> moov_children;
    if (!parse_boxes_mem(moov_orig.data(), moov_box.start, moov_box.payload_start(), moov_box.end(), moov_children)) {
        msg.report(MessageLevel::error, "malformed moov box: " + input.u8string());
        return false;
    }

    std::vector<TrackInfo> tracks;
    std::size_t convertible_tracks = 0;
    std::size_t avc3_empty_candidates = 0;
    for (const auto& mc : moov_children) {
        if (!mc.is("trak")) continue;
        TrackInfo tr;
        if (!parse_track(moov_orig.data(), moov_box.start, moov_box, mc, tr, err)) {
            msg.report(MessageLevel::error, "damaged track (" + err + "): " + input.u8string());
            return false;
        }
        if (tr.external_dref || tr.has_saio || tr.encrypted || tr.is_hint || tr.has_subs) {
            msg.report(MessageLevel::error, "unsupported track feature (external dref/DRM/hint/subs), refusing: " + input.u8string());
            return false;
        }
        if (tr.is_avc) {
            ++stats.video_tracks;
            if (tr.avcc.unsupported) {
                msg.report(MessageLevel::error, "unsupported H.264 track: " + tr.avcc.unsupported_reason);
                return false;
            }
            if (tr.const_sample_size == 0u && !tr.has_stz2 && tr.sample_count > 0u) {
                if (tr.avcc.convertible) {
                    tr.convert = true;
                    ++convertible_tracks;
                } else if (tr.avcc.is_avc3 && !tr.avcc.has_avcc_params) {
                    ++avc3_empty_candidates;
                }
            }
        }
        tracks.push_back(std::move(tr));
    }

    if (!scan_non_mdat_unknown_offsets(in, mdats, file_size, moov_box.start, tracks, unsafe)) {
        msg.report(MessageLevel::error, "failed scanning non-mdat boxes for offset tables: " + input.u8string());
        return false;
    }
    if (unsafe.any()) {
        msg.report(MessageLevel::error,
                   "ISOBMFF contains " + describe_unsafe_flags(unsafe) + ", refusing: " + input.u8string());
        return false;
    }

    if (convertible_tracks == 0u && avc3_empty_candidates == 0u) {
        msg.report(MessageLevel::info, "no convertible H.264 CAVLC video track found, leaving untouched");
        stats.modified = false;
        return copy_if_different(input, output, msg);
    }

    std::vector<ChunkRef> chunks;
    if (!build_track_chunks(tracks, mdats, file_size, chunks, err)) {
        msg.report(MessageLevel::error, "unsupported ISOBMFF layout (" + err + "): " + input.u8string());
        return false;
    }

    // per-track mutable SPS/PPS state (including sample-order prescan for out-of-order chunks or avc3 empty avcC)
    struct TrackState {
        std::array<Sps, 32> sps_tab{};
        std::array<Pps, 256> pps_tab{};
        std::vector<uint32_t> new_sample_sizes;
        bool use_prescanned_snaps = false;
        std::vector<ParamSnapshot> snapshots;
        std::vector<uint32_t> sample_snap_idx;
    };
    std::vector<TrackState> tr_state(tracks.size());
    bool warned_hrd = false;

    for (std::size_t ti = 0; ti < tracks.size(); ++ti) {
        auto& tr = tracks[ti];
        const bool is_avc3_empty = tr.is_avc && tr.avcc.is_avc3 && !tr.avcc.has_avcc_params &&
                                   !tr.avcc.unsupported && tr.const_sample_size == 0u &&
                                   !tr.has_stz2 && tr.sample_count > 0u;
        if (!tr.convert && !is_avc3_empty) continue;

        bool chunks_monotonic = true;
        for (std::size_t ci = 1; ci < tr.chunk_offsets.size(); ++ci) {
            if (tr.chunk_offsets[ci] < tr.chunk_offsets[ci - 1u]) {
                chunks_monotonic = false;
                break;
            }
        }

        if (!chunks_monotonic || is_avc3_empty) {
            std::vector<const ChunkRef*> by_idx(tr.chunk_offsets.size(), nullptr);
            for (const auto& c : chunks) {
                if (c.track_idx == ti) by_idx[c.chunk_idx] = &c;
            }
            TrackPrescanResult pre;
            if (!prescan_track_sample_order_params(in, tr, by_idx, pre, err)) {
                msg.report(MessageLevel::error, "in-band H.264 parameter error: " + err);
                return false;
            }
            if (pre.has_unsupported) {
                msg.report(MessageLevel::error, "unsupported H.264 track: " + pre.unsupported_reason);
                return false;
            }
            if (pre.has_hrd_sps) tr.avcc.has_hrd_sps = true;

            if (is_avc3_empty) {
                if (!pre.has_cavlc_pps) {
                    continue; // already CABAC in-band
                }
                tr.convert = true;
                ++convertible_tracks;
                // build rewritten empty avcC updating profile/compat/level from first rewritten in-band SPS
                const uint8_t* raw_avcc = moov_orig.data() + tr.avcc.avcc_payload_rel;
                tr.avcc.rewritten_payload.assign(raw_avcc, raw_avcc + tr.avcc.avcc_payload_len);
                if (pre.has_rewritten_sps_hdr && tr.avcc.rewritten_payload.size() >= 4u) {
                    tr.avcc.rewritten_payload[1] = pre.rewritten_sps_hdr[0];
                    tr.avcc.rewritten_payload[2] = pre.rewritten_sps_hdr[1];
                    tr.avcc.rewritten_payload[3] = pre.rewritten_sps_hdr[2];
                }
                tr.avcc.convertible = true;
            }

            tr_state[ti].use_prescanned_snaps = true;
            tr_state[ti].snapshots = std::move(pre.snapshots);
            tr_state[ti].sample_snap_idx = std::move(pre.sample_snap_idx);
        }

        if (tr.convert) {
            tr_state[ti].sps_tab = tr.avcc.sps_tab;
            tr_state[ti].pps_tab = tr.avcc.pps_tab;
            tr_state[ti].new_sample_sizes = tr.sample_sizes;
            if (tr.avcc.has_hrd_sps && !warned_hrd) {
                warned_hrd = true;
                msg.report(MessageLevel::warning,
                           "SPS VUI contains HRD parameters; original HRD bitrate/CPB values are kept unchanged");
            }
        }
    }

    if (convertible_tracks == 0u) {
        msg.report(MessageLevel::info, "no convertible H.264 CAVLC video track found, leaving untouched");
        stats.modified = false;
        return copy_if_different(input, output, msg);
    }

    // plan moov patches (avcC rewrites + optional empty/all-zero padding removal)
    std::vector<char> sbuf(kStreamBufBytes);
    MoovPatchPlan moov_plan;
    uint64_t mp4_pad_bytes = 0;
    std::vector<uint8_t> strip_top(top.size(), 0);
    if (cfg.strip_mp4_padding) {
        std::vector<Box> ancestors = {moov_box};
        collect_moov_padding(moov_orig.data(), moov_box.start, moov_box, moov_box.payload_start(),
                             ancestors, moov_plan, mp4_pad_bytes, 0);
        for (std::size_t i = 0; i < top.size(); ++i) {
            if (is_zero_padding_stream(in, top[i], sbuf)) strip_top[i] = 1;
        }
        // never strip top[0] if doing so would expose an unrecognized leading box type
        if (!top.empty() && strip_top[0]) {
            std::size_t first_kept = 0;
            while (first_kept < top.size() && strip_top[first_kept]) ++first_kept;
            const bool valid_lead = first_kept < top.size() &&
                (top[first_kept].is("ftyp") || top[first_kept].is("moov") ||
                 top[first_kept].is("mdat") || top[first_kept].is("wide") ||
                 top[first_kept].is("free"));
            if (!valid_lead) strip_top[0] = 0;
        }
        for (std::size_t i = 0; i < top.size(); ++i) {
            if (strip_top[i]) mp4_pad_bytes += top[i].total_size;
        }
    }

    for (const auto& tr : tracks) {
        if (!tr.convert) continue;
        moov_plan.add_replacement(tr.avcc.avcc_payload_rel, tr.avcc.avcc_payload_len,
                                  tr.avcc.rewritten_payload, tr.avcc.ancestors, moov_box.start);
    }
    moov_plan.finalize();

    std::vector<uint8_t> moov_new;
    if (!moov_plan.apply(moov_orig, moov_new)) {
        msg.report(MessageLevel::error, "failed to rebuild moov box");
        return false;
    }

    // partition chunks by mdat (preserving ascending file offset order inside each mdat)
    std::vector<int> top_to_mdat(top.size(), -1);
    for (std::size_t mi = 0; mi < mdat_top_indices.size(); ++mi) {
        top_to_mdat[mdat_top_indices[mi]] = static_cast<int>(mi);
    }
    std::vector<std::vector<std::size_t>> mdat_chunks(mdats.size());
    for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
        mdat_chunks[chunks[ci].mdat_idx].push_back(ci);
    }

    // single-pass streaming write into an exclusively created TempFile (bounded RAM!)
    TempFile tf;
    if (!tf.create(output, err)) {
        msg.report(MessageLevel::error, err + ": " + output.u8string());
        return false;
    }

    uint64_t out_cursor = 0;
    uint64_t moov_out_offset = 0;
    std::vector<uint64_t> mdat_hdr_out_offset(mdats.size(), 0);
    std::vector<uint64_t> mdat_new_total(mdats.size(), 0);
    static constexpr uint8_t kMdatTag[4] = {'m', 'd', 'a', 't'};

    struct BatchSampleJob {
        std::size_t chunk_list_pos = 0; // index inside current batch's chunk list
        std::size_t track_idx = 0;
        uint32_t sample_idx = 0;
        uint8_t nal_len_size = 4u;
        std::vector<uint8_t> raw;
        std::array<Sps, 32> sps_snap{};
        std::array<Pps, 256> pps_snap{};
    };

    for (std::size_t i = 0; i < top.size(); ++i) {
        if (strip_top[i]) continue;

        if (static_cast<int>(i) == moov_idx) {
            moov_out_offset = out_cursor;
            if (!tf.write(moov_new.data(), moov_new.size())) {
                msg.report(MessageLevel::error, "failed writing moov placeholder");
                return false;
            }
            out_cursor += moov_new.size();
            continue;
        }

        if (top_to_mdat[i] < 0) {
            if (!stream_copy_range(in, tf, top[i].start, top[i].total_size, sbuf)) {
                msg.report(MessageLevel::error, "failed copying top-level box");
                return false;
            }
            out_cursor += top[i].total_size;
            continue;
        }

        const std::size_t mi = static_cast<std::size_t>(top_to_mdat[i]);
        const Box& mb = mdats[mi];
        mdat_hdr_out_offset[mi] = out_cursor;

        // write placeholder mdat header (patched at end once final size is known)
        uint8_t hdr[16]{};
        if (mb.header_size == 16u) {
            write_be32(hdr, 1u);
            std::memcpy(hdr + 4, kMdatTag, 4);
            write_be64(hdr + 8, mb.total_size);
        } else {
            write_be32(hdr, mb.explicit_size ? static_cast<uint32_t>(mb.total_size) : 0u);
            std::memcpy(hdr + 4, kMdatTag, 4);
        }
        if (!tf.write(hdr, static_cast<std::size_t>(mb.header_size))) {
            msg.report(MessageLevel::error, "failed writing mdat header");
            return false;
        }
        out_cursor += mb.header_size;

        const auto& mlist = mdat_chunks[mi];
        uint64_t in_pos = mb.payload_start();
        std::size_t idx = 0;

        while (idx < mlist.size()) {
            const std::size_t ci0 = mlist[idx];
            if (!tracks[chunks[ci0].track_idx].convert) {
                // non-converted track chunk: copy gap + chunk directly with 1 MiB streaming buffer
                auto& cr = chunks[ci0];
                if (cr.orig_offset > in_pos) {
                    const uint64_t gap = cr.orig_offset - in_pos;
                    if (!stream_copy_range(in, tf, in_pos, gap, sbuf)) {
                        msg.report(MessageLevel::error, "failed copying mdat gap");
                        return false;
                    }
                    out_cursor += gap;
                }
                cr.new_offset = out_cursor;
                cr.new_size = cr.orig_size;
                if (cr.orig_size > 0u) {
                    if (!stream_copy_range(in, tf, cr.orig_offset, cr.orig_size, sbuf)) {
                        msg.report(MessageLevel::error, "failed copying non-video chunk");
                        return false;
                    }
                    out_cursor += cr.orig_size;
                }
                in_pos = cr.orig_offset + cr.orig_size;
                ++idx;
                continue;
            }

            // gather a bounded batch of chunks (may interleave non-video chunks between video chunks)
            std::size_t batch_end = idx;
            uint64_t batch_video_bytes = 0;
            std::size_t batch_video_samples = 0;
            std::vector<BatchSampleJob> jobs;

            while (batch_end < mlist.size()) {
                const ChunkRef& cr = chunks[mlist[batch_end]];
                if (tracks[cr.track_idx].convert) {
                    if (!jobs.empty() &&
                        (batch_video_bytes + cr.orig_size > kVideoBatchTargetBytes ||
                         batch_video_samples + cr.sample_count > kVideoBatchMaxSamples)) {
                        break;
                    }
                    const TrackInfo& tr = tracks[cr.track_idx];
                    auto& ts = tr_state[cr.track_idx];
                    uint64_t off = cr.orig_offset;
                    for (uint32_t k = 0; k < cr.sample_count; ++k) {
                        const uint32_t sidx = cr.first_sample + k;
                        const uint32_t ssz = tr.sample_sizes[sidx];
                        BatchSampleJob job;
                        job.chunk_list_pos = batch_end - idx;
                        job.track_idx = cr.track_idx;
                        job.sample_idx = sidx;
                        job.nal_len_size = tr.avcc.nal_length_size;
                        job.raw.resize(ssz);
                        if (ssz > 0u) {
                            in.seekg(static_cast<std::streamoff>(off));
                            in.read(reinterpret_cast<char*>(job.raw.data()),
                                    static_cast<std::streamsize>(ssz));
                            if (!in) {
                                msg.report(MessageLevel::error, "cannot read video sample");
                                return false;
                            }
                        }
                        if (ts.use_prescanned_snaps) {
                            const uint32_t snap_i = ts.sample_snap_idx[sidx];
                            job.sps_snap = ts.snapshots[snap_i].sps_tab;
                            job.pps_snap = ts.snapshots[snap_i].pps_tab;
                        } else {
                            job.sps_snap = ts.sps_tab;
                            job.pps_snap = ts.pps_tab;
                            bool saw_hrd = false;
                            if (ssz > 0u && !prescan_avcc_sample_params(job.raw.data(), job.raw.size(),
                                                                        tr.avcc.nal_length_size,
                                                                        ts.sps_tab, ts.pps_tab, saw_hrd, err)) {
                                msg.report(MessageLevel::error, "in-band H.264 parameter error: " + err);
                                return false;
                            }
                            if (saw_hrd && !warned_hrd) {
                                warned_hrd = true;
                                msg.report(MessageLevel::warning,
                                           "SPS VUI contains HRD parameters; original HRD bitrate/CPB values are kept unchanged");
                            }
                        }
                        jobs.push_back(std::move(job));
                        off += ssz;
                    }
                    batch_video_bytes += cr.orig_size;
                    batch_video_samples += cr.sample_count;
                } else {
                    // stop batch before non-video chunk once we have a healthy batch size
                    if (batch_video_samples >= 32u || batch_video_bytes >= kVideoBatchTargetBytes / 2u) {
                        break;
                    }
                }
                ++batch_end;
            }

            // transcode all video samples in this batch in parallel
            std::vector<AvccSampleResult> results(jobs.size());
            run_parallel(jobs.size(), cfg, [&](std::size_t j) {
                const auto& job = jobs[j];
                transcode_avcc_sample(job.raw.data(), job.raw.size(), job.nal_len_size,
                                      job.sps_snap, job.pps_snap, cfg, results[j]);
            });
            msg.flush();

            for (std::size_t j = 0; j < jobs.size(); ++j) {
                if (!results[j].ok) {
                    msg.report(MessageLevel::error,
                               "video sample #" + std::to_string(jobs[j].sample_idx) +
                               " failed: " + results[j].err);
                    return false;
                }
                if (results[j].saw_hrd_sps && !warned_hrd) {
                    warned_hrd = true;
                    msg.report(MessageLevel::warning,
                               "SPS VUI contains HRD parameters; original HRD bitrate/CPB values are kept unchanged");
                }
                stats.slices_total += results[j].slices_total;
                stats.slices_converted += results[j].slices_converted;
                stats.slices_i += results[j].slices_i;
                stats.slices_p += results[j].slices_p;
                stats.slices_b += results[j].slices_b;
                for (int d = 0; d < 3; ++d) stats.cabac_init_picked[d] += results[j].init_picked[d];
                tr_state[jobs[j].track_idx].new_sample_sizes[jobs[j].sample_idx] =
                    static_cast<uint32_t>(results[j].data.size());
            }

            // flush batch chunks in exact original file order
            std::size_t job_cursor = 0;
            for (std::size_t p = idx; p < batch_end; ++p) {
                auto& cr = chunks[mlist[p]];
                if (cr.orig_offset > in_pos) {
                    const uint64_t gap = cr.orig_offset - in_pos;
                    if (!stream_copy_range(in, tf, in_pos, gap, sbuf)) {
                        msg.report(MessageLevel::error, "failed copying mdat gap");
                        return false;
                    }
                    out_cursor += gap;
                }
                cr.new_offset = out_cursor;
                if (tracks[cr.track_idx].convert) {
                    uint64_t chunk_written = 0;
                    for (uint32_t k = 0; k < cr.sample_count; ++k) {
                        const auto& sdata = results[job_cursor++].data;
                        if (!sdata.empty() && !tf.write(sdata.data(), sdata.size())) {
                            msg.report(MessageLevel::error, "failed writing transcoded video sample");
                            return false;
                        }
                        chunk_written += sdata.size();
                    }
                    cr.new_size = chunk_written;
                    out_cursor += chunk_written;
                } else {
                    cr.new_size = cr.orig_size;
                    if (cr.orig_size > 0u) {
                        if (!stream_copy_range(in, tf, cr.orig_offset, cr.orig_size, sbuf)) {
                            msg.report(MessageLevel::error, "failed copying interleaved non-video chunk");
                            return false;
                        }
                        out_cursor += cr.orig_size;
                    }
                }
                in_pos = cr.orig_offset + cr.orig_size;
            }
            idx = batch_end;
        }

        if (mb.end() > in_pos) {
            const uint64_t tail = mb.end() - in_pos;
            if (!stream_copy_range(in, tf, in_pos, tail, sbuf)) {
                msg.report(MessageLevel::error, "failed copying mdat tail");
                return false;
            }
            out_cursor += tail;
        }
        mdat_new_total[mi] = out_cursor - mdat_hdr_out_offset[mi];
    }

    if (stats.slices_converted == 0u) {
        msg.report(MessageLevel::info, "no CAVLC slices found in video tracks, leaving untouched");
        stats.modified = false;
        return copy_if_different(input, output, msg);
    }

    if (cfg.only_if_smaller && out_cursor >= file_size) {
        msg.report(MessageLevel::info, "CABAC output is not smaller, leaving input untouched");
        stats.output_bytes = file_size;
        stats.modified = false;
        return copy_if_different(input, output, msg);
    }

    // patch final mdat headers in TempFile
    for (std::size_t mi = 0; mi < mdats.size(); ++mi) {
        const Box& mb = mdats[mi];
        if (!mb.explicit_size) continue;
        uint8_t hdr[16]{};
        if (mb.header_size == 16u) {
            write_be32(hdr, 1u);
            std::memcpy(hdr + 4, kMdatTag, 4);
            write_be64(hdr + 8, mdat_new_total[mi]);
        } else {
            if (mdat_new_total[mi] > std::numeric_limits<uint32_t>::max()) {
                msg.report(MessageLevel::error, "rewritten 32-bit mdat exceeds 4 GiB");
                return false;
            }
            write_be32(hdr, static_cast<uint32_t>(mdat_new_total[mi]));
            std::memcpy(hdr + 4, kMdatTag, 4);
        }
        if (!tf.write_at(mdat_hdr_out_offset[mi], hdr, static_cast<std::size_t>(mb.header_size))) {
            msg.report(MessageLevel::error, "failed patching mdat header");
            return false;
        }
    }

    // patch stsz, stco/co64, and btrt inside moov_new using O(1) per-track cached shifted offsets
    std::vector<uint64_t> stco_off_by_track(tracks.size(), 0);
    for (std::size_t ti = 0; ti < tracks.size(); ++ti) {
        const auto& tr = tracks[ti];
        if (!tr.chunk_offsets.empty()) {
            stco_off_by_track[ti] = moov_plan.shift(tr.stco_entries_rel);
        }
        if (tr.convert) {
            const uint64_t stsz_off = moov_plan.shift(tr.stsz_entries_rel);
            const auto& ns = tr_state[ti].new_sample_sizes;
            for (uint32_t s = 0; s < tr.sample_count; ++s) {
                write_be32(moov_new.data() + stsz_off + static_cast<std::size_t>(s) * 4u, ns[s]);
            }
            if (tr.avcc.has_btrt) {
                uint32_t max_br = 0;
                uint32_t avg_br = 0;
                compute_btrt_bitrates(tr, ns, max_br, avg_br);
                if (avg_br > 0u) {
                    const uint64_t btrt_off = moov_plan.shift(tr.avcc.btrt_payload_rel);
                    if (btrt_off + 12u <= moov_new.size()) {
                        write_be32(moov_new.data() + btrt_off + 4u, max_br);
                        write_be32(moov_new.data() + btrt_off + 8u, avg_br);
                    }
                }
            }
        }
    }
    for (const auto& cr : chunks) {
        const auto& tr = tracks[cr.track_idx];
        const uint64_t stco_off = stco_off_by_track[cr.track_idx];
        if (tr.co64) {
            write_be64(moov_new.data() + stco_off + cr.chunk_idx * 8u, cr.new_offset);
        } else {
            if (cr.new_offset > std::numeric_limits<uint32_t>::max()) {
                msg.report(MessageLevel::error, "stco chunk offset exceeds 32 bits");
                return false;
            }
            write_be32(moov_new.data() + stco_off + cr.chunk_idx * 4u,
                       static_cast<uint32_t>(cr.new_offset));
        }
    }

    if (!tf.write_at(moov_out_offset, moov_new.data(), moov_new.size())) {
        msg.report(MessageLevel::error, "failed patching moov box");
        return false;
    }

    // flush and close TempFile so end-to-end verification can read it before atomic rename
    if (!tf.finish_writing(err)) {
        msg.report(MessageLevel::error, err + ": " + output.u8string());
        return false;
    }
    // close input before verify/replace (also required on Windows for in-place)
    in.close();

    if (cfg.verify && !verify_isobmff_files(input, tf.path(), msg, &cfg)) {
        msg.report(MessageLevel::error, "post-conversion verification failed, leaving input untouched");
        return false;
    }

    if (!tf.commit(err)) {
        msg.report(MessageLevel::error, err + ": " + output.u8string());
        return false;
    }

    stats.video_tracks_converted = convertible_tracks;
    stats.mp4_padding_saved_bytes = mp4_pad_bytes;
    stats.output_bytes = out_cursor;
    stats.modified = true;
    return true;
}

bool verify_isobmff_files(const std::filesystem::path& a,
                          const std::filesystem::path& b,
                          Messages& msg, const Config* cfg) {
    struct ParsedIso {
        std::ifstream in;
        uint64_t file_size = 0;
        std::vector<Box> top;
        Box moov_box;
        std::vector<uint8_t> moov_buf;
        std::vector<Box> mdats;
        std::vector<TrackInfo> tracks;
        std::vector<ChunkRef> chunks;
        UnsafeBoxFlags unsafe;
    };

    auto load = [&](const std::filesystem::path& p, ParsedIso& out) -> bool {
        out.in.open(p, std::ios::binary | std::ios::ate);
        if (!out.in) return false;
        const std::streampos ep = out.in.tellg();
        if (ep <= 0) return false;
        out.file_size = static_cast<uint64_t>(ep);
        out.in.seekg(0);

        std::string err;
        if (!parse_boxes_stream(out.in, 0, out.file_size, out.top, err)) return false;
        int moov_idx = -1;
        for (std::size_t i = 0; i < out.top.size(); ++i) {
            if (out.top[i].is("moof")) return false;
            if (out.top[i].is("moov")) {
                if (moov_idx >= 0) return false;
                moov_idx = static_cast<int>(i);
            } else if (out.top[i].is("mdat")) {
                out.mdats.push_back(out.top[i]);
            } else {
                scan_top_box_unsafe_stream(out.in, out.top[i], out.unsafe, 0);
            }
        }
        if (moov_idx < 0 || out.top[static_cast<std::size_t>(moov_idx)].total_size > kMaxMoovBytes) return false;
        out.moov_box = out.top[static_cast<std::size_t>(moov_idx)];
        out.moov_buf.resize(static_cast<std::size_t>(out.moov_box.total_size));
        out.in.seekg(static_cast<std::streamoff>(out.moov_box.start));
        out.in.read(reinterpret_cast<char*>(out.moov_buf.data()),
                    static_cast<std::streamsize>(out.moov_buf.size()));
        if (!out.in) return false;
        scan_container_unsafe_mem(out.moov_buf.data(), out.moov_box.start, out.moov_box, out.unsafe, 0);
        std::vector<Box> mc;
        if (!parse_boxes_mem(out.moov_buf.data(), out.moov_box.start,
                             out.moov_box.payload_start(), out.moov_box.end(), mc)) {
            return false;
        }
        for (const auto& c : mc) {
            if (!c.is("trak")) continue;
            TrackInfo tr;
            if (!parse_track(out.moov_buf.data(), out.moov_box.start, out.moov_box, c, tr, err)) return false;
            out.tracks.push_back(std::move(tr));
        }
        if (!scan_non_mdat_unknown_offsets(out.in, out.mdats, out.file_size,
                                           out.moov_box.start, out.tracks, out.unsafe)) {
            return false;
        }
        return build_track_chunks(out.tracks, out.mdats, out.file_size, out.chunks, err);
    };

    auto normalize_moov = [](const ParsedIso& pi, std::vector<uint8_t>& norm) -> bool {
        MoovPatchPlan plan;
        uint64_t pad = 0;
        std::vector<Box> ancestors = {pi.moov_box};
        collect_moov_padding(pi.moov_buf.data(), pi.moov_box.start, pi.moov_box,
                             pi.moov_box.payload_start(), ancestors, plan, pad, 0);
        // replace avcC payload of supported AVC tracks with empty placeholder so moov structural bytes match
        for (const auto& tr : pi.tracks) {
            if (tr.is_avc && tr.avcc.valid && !tr.avcc.unsupported &&
                tr.const_sample_size == 0u && !tr.has_stz2) {
                plan.add_replacement(tr.avcc.avcc_payload_rel, tr.avcc.avcc_payload_len,
                                     {}, tr.avcc.ancestors, pi.moov_box.start);
            }
        }
        plan.finalize();
        if (!plan.apply(pi.moov_buf, norm)) return false;

        for (const auto& tr : pi.tracks) {
            if (tr.is_avc && tr.avcc.valid && !tr.avcc.unsupported &&
                tr.const_sample_size == 0u && !tr.has_stz2 && tr.sample_count > 0u) {
                const uint64_t off = plan.shift(tr.stsz_entries_rel);
                const uint64_t len = static_cast<uint64_t>(tr.sample_count) * 4u;
                if (off + len > norm.size()) return false;
                std::memset(norm.data() + off, 0, static_cast<std::size_t>(len));
                if (tr.avcc.has_btrt) {
                    const uint64_t boff = plan.shift(tr.avcc.btrt_payload_rel);
                    if (boff + 12u > norm.size()) return false;
                    // bufferSizeDB (+0..+3) must match verbatim; maxBitrate & avgBitrate (+4..+11) update on transcode
                    std::memset(norm.data() + boff + 4u, 0, 8u);
                }
            }
            if (!tr.chunk_offsets.empty()) {
                const uint64_t off = plan.shift(tr.stco_entries_rel);
                const uint64_t len = static_cast<uint64_t>(tr.chunk_offsets.size()) * (tr.co64 ? 8u : 4u);
                if (off + len > norm.size()) return false;
                std::memset(norm.data() + off, 0, static_cast<std::size_t>(len));
            }
        }
        return true;
    };

    ParsedIso pa, pb;
    if (!load(a, pa) || !load(b, pb)) {
        msg.report(MessageLevel::error, "verify_equal: failed to parse ISOBMFF files");
        return false;
    }

    std::vector<char> ba(kStreamBufBytes), bb(kStreamBufBytes);
    if (pa.file_size == pb.file_size &&
        stream_compare_range(pa.in, 0, pb.in, 0, pa.file_size, ba, bb)) {
        return true;
    }

    if (pa.unsafe.any() || pb.unsafe.any()) {
        const auto& uf = pa.unsafe.any() ? pa.unsafe : pb.unsafe;
        msg.report(MessageLevel::error,
                   "verify_equal: modified file contains " + describe_unsafe_flags(uf));
        return false;
    }
    if (pa.tracks.size() != pb.tracks.size() || pa.mdats.size() != pb.mdats.size()) return false;

    std::vector<std::size_t> top_a, top_b;
    for (std::size_t i = 0; i < pa.top.size(); ++i) {
        if (!is_zero_padding_stream(pa.in, pa.top[i], ba)) top_a.push_back(i);
    }
    for (std::size_t i = 0; i < pb.top.size(); ++i) {
        if (!is_zero_padding_stream(pb.in, pb.top[i], bb)) top_b.push_back(i);
    }
    if (top_a.size() != top_b.size()) {
        msg.report(MessageLevel::error, "verify_equal: non-zero top-level box mismatch");
        return false;
    }
    for (std::size_t i = 0; i < top_a.size(); ++i) {
        const Box& bxa = pa.top[top_a[i]];
        const Box& bxb = pb.top[top_b[i]];
        if (std::memcmp(bxa.fourcc, bxb.fourcc, 4) != 0) return false;
        if (bxa.is("moov") || bxa.is("mdat")) continue;
        if (bxa.payload_size() != bxb.payload_size()) return false;
        if (!stream_compare_range(pa.in, bxa.payload_start(),
                                  pb.in, bxb.payload_start(),
                                  bxa.payload_size(), ba, bb)) {
            return false;
        }
    }

    std::vector<uint8_t> norm_a, norm_b;
    if (!normalize_moov(pa, norm_a) || !normalize_moov(pb, norm_b) || norm_a != norm_b) {
        msg.report(MessageLevel::error, "verify_equal: normalized moov mismatch");
        return false;
    }

    bool has_hint = false;
    for (const auto& tr : pa.tracks) if (tr.is_hint) has_hint = true;
    for (const auto& tr : pb.tracks) if (tr.is_hint) has_hint = true;

    // compare unreferenced gap bytes inside every mdat
    std::vector<std::vector<std::size_t>> mdat_chunks_a(pa.mdats.size());
    std::vector<std::vector<std::size_t>> mdat_chunks_b(pb.mdats.size());
    for (std::size_t i = 0; i < pa.chunks.size(); ++i) mdat_chunks_a[pa.chunks[i].mdat_idx].push_back(i);
    for (std::size_t i = 0; i < pb.chunks.size(); ++i) mdat_chunks_b[pb.chunks[i].mdat_idx].push_back(i);
    for (std::size_t mi = 0; mi < pa.mdats.size(); ++mi) {
        const auto& mca = mdat_chunks_a[mi];
        const auto& mcb = mdat_chunks_b[mi];
        if (mca.size() != mcb.size()) return false;
        uint64_t pos_a = pa.mdats[mi].payload_start();
        uint64_t pos_b = pb.mdats[mi].payload_start();
        for (std::size_t k = 0; k < mca.size(); ++k) {
            const auto& ca = pa.chunks[mca[k]];
            const auto& cb = pb.chunks[mcb[k]];
            if (ca.track_idx != cb.track_idx || ca.chunk_idx != cb.chunk_idx) return false;
            const uint64_t gap_a = ca.orig_offset - pos_a;
            const uint64_t gap_b = cb.orig_offset - pos_b;
            if (gap_a != gap_b) return false;
            if (gap_a > 0u && !stream_compare_range(pa.in, pos_a, pb.in, pos_b, gap_a, ba, bb)) {
                return false;
            }
            pos_a = ca.orig_offset + ca.orig_size;
            pos_b = cb.orig_offset + cb.orig_size;
        }
        const uint64_t tail_a = pa.mdats[mi].end() - pos_a;
        const uint64_t tail_b = pb.mdats[mi].end() - pos_b;
        if (tail_a != tail_b) return false;
        if (tail_a > 0u && !stream_compare_range(pa.in, pos_a, pb.in, pos_b, tail_a, ba, bb)) {
            return false;
        }
    }

    auto canonicalize_empty_avc3_header = [](std::vector<uint8_t>& avcc) {
        if (avcc.size() < 4u) return;
        uint8_t prof = avcc[1];
        uint8_t cons = avcc[2];
        if (prof == 66u || prof == 88u) prof = 77u;
        cons = static_cast<uint8_t>(static_cast<uint32_t>(cons) & ~(0x80u | 0x20u));
        if (prof == 77u) cons = static_cast<uint8_t>(cons & 0x50u);
        avcc[1] = prof;
        avcc[2] = cons;
    };

    Config local_cfg;
    local_cfg.max_threads = 1u;
    const Config& run_cfg = cfg ? *cfg : local_cfg;
    std::string err;

    for (std::size_t ti = 0; ti < pa.tracks.size(); ++ti) {
        const auto& ta = pa.tracks[ti];
        const auto& tb = pb.tracks[ti];
        if (ta.is_avc != tb.is_avc || ta.co64 != tb.co64 ||
            ta.sample_count != tb.sample_count ||
            ta.chunk_offsets.size() != tb.chunk_offsets.size()) {
            return false;
        }
        if ((has_hint || ta.has_subs || tb.has_subs) && ta.sample_sizes != tb.sample_sizes) {
            return false;
        }

        const bool avc_compare = ta.is_avc && ta.avcc.valid && !ta.avcc.unsupported &&
                                 tb.avcc.valid && !tb.avcc.unsupported &&
                                 ta.const_sample_size == 0u && !ta.has_stz2;

        if (avc_compare) {
            // verify avcC matches bit-for-bit after canonicalizing CAVLC -> CABAC
            auto raw_avcc_a = std::vector<uint8_t>(
                pa.moov_buf.begin() + static_cast<std::ptrdiff_t>(ta.avcc.avcc_payload_rel),
                pa.moov_buf.begin() + static_cast<std::ptrdiff_t>(ta.avcc.avcc_payload_rel + ta.avcc.avcc_payload_len));
            auto raw_avcc_b = std::vector<uint8_t>(
                pb.moov_buf.begin() + static_cast<std::ptrdiff_t>(tb.avcc.avcc_payload_rel),
                pb.moov_buf.begin() + static_cast<std::ptrdiff_t>(tb.avcc.avcc_payload_rel + tb.avcc.avcc_payload_len));
            if (ta.avcc.is_avc3 && !ta.avcc.has_avcc_params && !tb.avcc.has_avcc_params) {
                canonicalize_empty_avc3_header(raw_avcc_a);
                canonicalize_empty_avc3_header(raw_avcc_b);
                if (raw_avcc_a != raw_avcc_b) {
                    msg.report(MessageLevel::error, "verify_equal: avc3 empty avcC header mismatch");
                    return false;
                }
            } else {
                const auto& canon_a = ta.avcc.convertible ? ta.avcc.rewritten_payload : raw_avcc_a;
                const auto& canon_b = tb.avcc.convertible ? tb.avcc.rewritten_payload : raw_avcc_b;
                if (canon_a != canon_b) {
                    msg.report(MessageLevel::error, "verify_equal: avcC parameter sets mismatch");
                    return false;
                }
            }
        }

        std::vector<const ChunkRef*> ca(ta.chunk_offsets.size(), nullptr);
        std::vector<const ChunkRef*> cb(tb.chunk_offsets.size(), nullptr);
        for (const auto& c : pa.chunks) if (c.track_idx == ti) ca[c.chunk_idx] = &c;
        for (const auto& c : pb.chunks) if (c.track_idx == ti) cb[c.chunk_idx] = &c;

        std::array<Sps, 32> sps_a = ta.avcc.sps_tab;
        std::array<Pps, 256> pps_a = ta.avcc.pps_tab;
        std::array<Sps, 32> sps_b = tb.avcc.sps_tab;
        std::array<Pps, 256> pps_b = tb.avcc.pps_tab;

        struct VerifyJob {
            uint32_t sidx = 0;
            std::vector<uint8_t> sa;
            std::vector<uint8_t> sb;
            std::array<Sps, 32> sps_a{};
            std::array<Pps, 256> pps_a{};
            std::array<Sps, 32> sps_b{};
            std::array<Pps, 256> pps_b{};
        };
        std::vector<VerifyJob> vbatch;
        uint64_t vbatch_bytes = 0;

        auto flush_vbatch = [&]() -> bool {
            if (vbatch.empty()) return true;
            std::vector<uint8_t> ok_flags(vbatch.size(), 0u);
            std::vector<std::string> errs(vbatch.size());
            std::atomic<std::size_t> first_fail{vbatch.size()};
            auto note_fail = [&](std::size_t idx) {
                std::size_t prev = first_fail.load(std::memory_order_relaxed);
                while (idx < prev &&
                       !first_fail.compare_exchange_weak(prev, idx, std::memory_order_relaxed)) {}
            };
            run_parallel(vbatch.size(), run_cfg, [&](std::size_t j) {
                if (j >= first_fail.load(std::memory_order_relaxed)) return;
                auto& vj = vbatch[j];
                std::vector<SliceData> slices_a, slices_b;
                std::vector<uint8_t> nv_a, nv_b;
                std::string lerr;
                if (!decode_avcc_sample_slices(vj.sa.data(), vj.sa.size(), ta.avcc.nal_length_size,
                                               vj.sps_a, vj.pps_a, slices_a, nv_a, lerr) ||
                    !decode_avcc_sample_slices(vj.sb.data(), vj.sb.size(), tb.avcc.nal_length_size,
                                               vj.sps_b, vj.pps_b, slices_b, nv_b, lerr)) {
                    errs[j] = "verify_equal: AVCC sample decode error: " + lerr;
                    note_fail(j);
                    return;
                }
                if (nv_a != nv_b || slices_a.size() != slices_b.size()) {
                    errs[j] = "verify_equal: non-VCL or slice count mismatch in sample #" + std::to_string(vj.sidx);
                    note_fail(j);
                    return;
                }
                for (std::size_t si = 0; si < slices_a.size(); ++si) {
                    if (!slices_equal(slices_a[si], slices_b[si])) {
                        errs[j] = "verify_equal: symbol mismatch in sample #" + std::to_string(vj.sidx);
                        note_fail(j);
                        return;
                    }
                }
                ok_flags[j] = 1u;
            });
            for (std::size_t j = 0; j < vbatch.size(); ++j) {
                if (!ok_flags[j]) {
                    msg.report(MessageLevel::error, errs[j]);
                    return false;
                }
            }
            vbatch.clear();
            vbatch_bytes = 0;
            return true;
        };

        for (std::size_t ci = 0; ci < ca.size(); ++ci) {
            if (!ca[ci] || !cb[ci] || ca[ci]->sample_count != cb[ci]->sample_count) return false;
            if (!avc_compare) {
                if (ca[ci]->orig_size != cb[ci]->orig_size) return false;
                if (!stream_compare_range(pa.in, ca[ci]->orig_offset, pb.in, cb[ci]->orig_offset,
                                          ca[ci]->orig_size, ba, bb)) {
                    return false;
                }
            } else {
                uint64_t oa = ca[ci]->orig_offset;
                uint64_t ob = cb[ci]->orig_offset;
                for (uint32_t k = 0; k < ca[ci]->sample_count; ++k) {
                    const uint32_t sidx = ca[ci]->first_sample + k;
                    const uint32_t sza = ta.sample_sizes[sidx];
                    const uint32_t szb = tb.sample_sizes[sidx];
                    VerifyJob vj;
                    vj.sidx = sidx;
                    vj.sa.resize(sza);
                    vj.sb.resize(szb);
                    if (sza > 0u) {
                        pa.in.seekg(static_cast<std::streamoff>(oa));
                        pa.in.read(reinterpret_cast<char*>(vj.sa.data()), static_cast<std::streamsize>(sza));
                    }
                    if (szb > 0u) {
                        pb.in.seekg(static_cast<std::streamoff>(ob));
                        pb.in.read(reinterpret_cast<char*>(vj.sb.data()), static_cast<std::streamsize>(szb));
                    }
                    if (!pa.in || !pb.in) return false;

                    vj.sps_a = sps_a;
                    vj.pps_a = pps_a;
                    vj.sps_b = sps_b;
                    vj.pps_b = pps_b;
                    bool dummy_hrd = false;
                    if ((sza > 0u && !prescan_avcc_sample_params(vj.sa.data(), sza, ta.avcc.nal_length_size,
                                                                 sps_a, pps_a, dummy_hrd, err)) ||
                        (szb > 0u && !prescan_avcc_sample_params(vj.sb.data(), szb, tb.avcc.nal_length_size,
                                                                 sps_b, pps_b, dummy_hrd, err))) {
                        msg.report(MessageLevel::error, "verify_equal: in-band parameter error: " + err);
                        return false;
                    }
                    vbatch_bytes += static_cast<uint64_t>(sza) + szb;
                    vbatch.push_back(std::move(vj));
                    if (vbatch.size() >= kVideoBatchMaxSamples || vbatch_bytes >= kVideoBatchTargetBytes) {
                        if (!flush_vbatch()) return false;
                    }
                    oa += sza;
                    ob += szb;
                }
            }
        }
        if (!flush_vbatch()) return false;
    }
    return true;
}

} // namespace cavlc2cabac::detail
