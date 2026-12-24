#include "cavlc2cabac.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

void fuzz_check(bool cond) {
    if (!cond) std::abort();
}

bool looks_like_isobmff(const uint8_t* data, std::size_t size) {
    if (size < 8u) return false;
    static constexpr const char* kBoxes[] = {
        "ftyp", "moov", "mdat", "free", "skip", "wide", "pdin", "meta", "uuid", "styp"
    };
    for (const char* b : kBoxes) {
        if (std::memcmp(data + 4, b, 4) == 0) return true;
    }
    return false;
}

unsigned long get_pid() {
#ifdef _WIN32
    return static_cast<unsigned long>(_getpid());
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

std::filesystem::path fuzz_work_dir() {
    static const std::filesystem::path dir = []() {
        auto d = std::filesystem::temp_directory_path() /
                 ("c2c_fuzz_" + std::to_string(get_pid()));
        std::error_code ec;
        std::filesystem::create_directories(d, ec);
        return d;
    }();
    return dir;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    if (size == 0u || size > 512u * 1024u) return 0;

    cavlc2cabac::Config cfg;
    cfg.max_threads = 1;
    cfg.only_if_smaller = false;
    cfg.verify = true;
    cfg.on_message = [](cavlc2cabac::MessageLevel, std::string_view) {};

    // 1. Annex-B buffer fuzzing with semantic verification & idempotence assertions
    {
        std::vector<uint8_t> out;
        cavlc2cabac::Stats st;
        if (cavlc2cabac::convert_annexb_buffer(data, size, out, cfg, &st)) {
            if (st.modified) {
                fuzz_check(cavlc2cabac::verify_annexb_equal(
                    data, size, out.data(), out.size(), cfg.on_message));
                std::vector<uint8_t> out2;
                cavlc2cabac::Stats st2;
                fuzz_check(cavlc2cabac::convert_annexb_buffer(
                    out.data(), out.size(), out2, cfg, &st2));
                fuzz_check(!st2.modified);
                fuzz_check(out2 == out);
            }
        }
    }

    // 2. ISOBMFF file fuzzing when input starts with an ISOBMFF top-level box
    if (looks_like_isobmff(data, size)) {
        static std::atomic<uint64_t> seq{0};
        const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
        const auto dir = fuzz_work_dir();
        const auto p_in = dir / ("in_" + std::to_string(id & 7u) + ".bin");
        const auto p_out = dir / ("out_" + std::to_string(id & 7u) + ".bin");
        {
            std::ofstream ofs(p_in, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
        }
        if (cavlc2cabac::detect_format(p_in) == cavlc2cabac::ContainerFormat::isobmff) {
            cavlc2cabac::Stats st;
            if (cavlc2cabac::convert_file(p_in, p_out, cfg, &st)) {
                if (st.modified) {
                    fuzz_check(cavlc2cabac::verify_equal(p_in, p_out, cfg.on_message));
                    const auto p_out2 = dir / ("out2_" + std::to_string(id & 7u) + ".bin");
                    cavlc2cabac::Stats st2;
                    fuzz_check(cavlc2cabac::convert_file(p_out, p_out2, cfg, &st2));
                    fuzz_check(!st2.modified);
                    std::error_code ec;
                    std::filesystem::remove(p_out2, ec);
                }
            }
        }
        std::error_code ec;
        std::filesystem::remove(p_in, ec);
        std::filesystem::remove(p_out, ec);
    }

    return 0;
}
