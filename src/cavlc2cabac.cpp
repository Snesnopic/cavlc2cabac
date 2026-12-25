#include "cavlc2cabac.hpp"
#include "annexb.hpp"
#include "bitstream.hpp"
#include "isobmff.hpp"
#include "messages.hpp"

#include <cstring>
#include <fstream>
#include <utility>

namespace cavlc2cabac {

namespace {

bool looks_like_isobmff_box(const uint8_t* hdr, std::size_t n) {
    if (n < 8u) return false;
    const uint32_t sz = detail::read_be32(hdr);
    if (sz != 0u && sz != 1u && sz < 8u) return false;
    const char* t = reinterpret_cast<const char*>(hdr + 4);
    return std::memcmp(t, "ftyp", 4) == 0 ||
           std::memcmp(t, "moov", 4) == 0 ||
           std::memcmp(t, "mdat", 4) == 0 ||
           std::memcmp(t, "free", 4) == 0 ||
           std::memcmp(t, "skip", 4) == 0 ||
           std::memcmp(t, "wide", 4) == 0 ||
           std::memcmp(t, "styp", 4) == 0 ||
           std::memcmp(t, "pdin", 4) == 0;
}

bool looks_like_annexb(const uint8_t* hdr, std::size_t n) {
    std::size_t i = 0;
    while (i < n && hdr[i] == 0u) ++i;
    return i >= 2u && i + 1u < n && hdr[i] == 1u && ((hdr[i + 1u] & 0x80u) == 0u);
}

} // namespace

ContainerFormat detect_format(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return ContainerFormat::unknown;
    uint8_t hdr[32]{};
    in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    const std::size_t n = static_cast<std::size_t>(in.gcount());
    if (n < 4u) return ContainerFormat::unknown;
    if (looks_like_annexb(hdr, n)) return ContainerFormat::annexb;
    if (looks_like_isobmff_box(hdr, n)) return ContainerFormat::isobmff;
    return ContainerFormat::unknown;
}

bool convert_annexb_buffer(const uint8_t* data, std::size_t size,
                           std::vector<uint8_t>& out,
                           const Config& cfg, Stats* out_stats) {
    Stats st;
    detail::Messages msg(cfg.on_message, cfg.verbose);
    const bool ok = detail::process_annexb_buffer(data, size, out, cfg, st, msg);
    msg.flush();
    if (out_stats) *out_stats = st;
    return ok;
}

bool verify_annexb_equal(const uint8_t* a, std::size_t a_size,
                         const uint8_t* b, std::size_t b_size,
                         const Config& cfg) {
    detail::Messages msg(cfg.on_message, cfg.verbose);
    const bool ok = detail::verify_annexb_buffers(a, a_size, b, b_size, msg, &cfg);
    msg.flush();
    return ok;
}

bool verify_annexb_equal(const uint8_t* a, std::size_t a_size,
                         const uint8_t* b, std::size_t b_size,
                         MessageSink on_message) {
    Config cfg;
    cfg.on_message = std::move(on_message);
    return verify_annexb_equal(a, a_size, b, b_size, cfg);
}

bool convert_file(const std::filesystem::path& input,
                  const std::filesystem::path& output,
                  const Config& cfg, Stats* out_stats) {
    Stats st;
    detail::Messages msg(cfg.on_message, cfg.verbose);
    std::string safe_err;
    if (!detail::check_replace_target_safe(input, output, safe_err)) {
        msg.report(MessageLevel::error, safe_err + ": " + output.u8string());
        msg.flush();
        if (out_stats) *out_stats = st;
        return false;
    }
    const ContainerFormat fmt = detect_format(input);
    bool ok = false;
    if (fmt == ContainerFormat::annexb) {
        ok = detail::process_annexb_file(input, output, cfg, st, msg);
    } else if (fmt == ContainerFormat::isobmff) {
        ok = detail::process_isobmff_file(input, output, cfg, st, msg);
    } else {
        msg.report(MessageLevel::error, "unrecognized input format: " + input.u8string());
        ok = false;
    }
    msg.flush();
    if (out_stats) *out_stats = st;
    return ok;
}

bool verify_equal(const std::filesystem::path& a,
                  const std::filesystem::path& b,
                  const Config& cfg) {
    detail::Messages msg(cfg.on_message, cfg.verbose);
    const ContainerFormat fa = detect_format(a);
    const ContainerFormat fb = detect_format(b);
    if (fa == ContainerFormat::unknown || fa != fb) {
        msg.report(MessageLevel::error, "container formats do not match or are unknown");
        msg.flush();
        return false;
    }
    const bool ok = (fa == ContainerFormat::annexb)
                  ? detail::verify_annexb_files(a, b, msg, &cfg)
                  : detail::verify_isobmff_files(a, b, msg, &cfg);
    msg.flush();
    return ok;
}

bool verify_equal(const std::filesystem::path& a,
                  const std::filesystem::path& b,
                  MessageSink on_message) {
    Config cfg;
    cfg.on_message = std::move(on_message);
    return verify_equal(a, b, cfg);
}

} // namespace cavlc2cabac
