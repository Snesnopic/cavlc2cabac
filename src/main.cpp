#include "cavlc2cabac.hpp"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

#ifndef CAVLC2CABAC_VERSION
#define CAVLC2CABAC_VERSION "1.0.0"
#endif

namespace {

void print_help() {
    std::fprintf(stderr,
        "Usage: cavlc2cabac [options] <input> [output]\n"
        "       cavlc2cabac --verify <file_a> <file_b>\n\n"
        "Losslessly transcodes H.264 CAVLC bitstreams to CABAC in Annex-B (.h264/.264)\n"
        "and ISOBMFF (.mp4/.mov/.m4v) containers without touching pixel data.\n"
        "If [output] is omitted, converts <input> atomically in place.\n\n"
        "Options:\n"
        "  -t, --threads <N>          worker threads (0 = auto)\n"
        "  -v, --verbose              print conversion statistics\n"
        "      --fast                 use cabac_init_idc=0 without trying 0/1/2\n"
        "      --cabac-init <0|1|2>   force a specific cabac_init_idc for P/B slices\n"
        "      --only-if-smaller      leave input untouched if not smaller (default)\n"
        "      --allow-larger         write CABAC output even if larger than input\n"
        "      --no-strip-mp4-padding keep empty/zero free/skip/wide boxes in MP4/MOV\n"
        "      --no-verify            skip built-in canonical symbol verification\n"
        "      --verify <A> <B>       check lossless equivalence of two files\n"
        "  -h, --help                 show this help and exit\n"
        "      --version              print version and exit\n");
}

bool to_ascii_flag(const std::filesystem::path& p, std::string& out) {
#ifdef _WIN32
    const std::wstring& w = p.native();
    out.clear();
    out.reserve(w.size());
    for (wchar_t ch : w) {
        if (static_cast<unsigned int>(ch) > 0x7Fu) return false;
        out.push_back(static_cast<char>(ch));
    }
    return true;
#else
    out = p.native();
    return true;
#endif
}

int run_cli(const std::vector<std::filesystem::path>& args) {
    if (args.empty()) {
        print_help();
        return EXIT_SUCCESS;
    }
    cavlc2cabac::Config cfg;
    bool verify_mode = false;
    std::vector<std::filesystem::path> pos;

    for (std::size_t i = 0; i < args.size(); ++i) {
        std::string arg;
        const bool ascii = to_ascii_flag(args[i], arg);
        if (ascii && (arg == "-h" || arg == "--help")) {
            print_help();
            return EXIT_SUCCESS;
        }
        if (ascii && arg == "--version") {
            std::printf("cavlc2cabac %s\n", CAVLC2CABAC_VERSION);
            return EXIT_SUCCESS;
        }
        if (ascii && (arg == "-v" || arg == "--verbose")) {
            cfg.verbose = true;
        } else if (ascii && arg == "--fast") {
            cfg.optimize_cabac_init = false;
        } else if (ascii && arg == "--only-if-smaller") {
            cfg.only_if_smaller = true;
        } else if (ascii && arg == "--allow-larger") {
            cfg.only_if_smaller = false;
        } else if (ascii && arg == "--no-strip-mp4-padding") {
            cfg.strip_mp4_padding = false;
        } else if (ascii && arg == "--no-verify") {
            cfg.verify = false;
        } else if (ascii && arg == "--verify") {
            verify_mode = true;
        } else if (ascii && arg == "--cabac-init") {
            if (i + 1u >= args.size()) {
                std::fprintf(stderr, "Error: --cabac-init requires 0, 1, or 2\n");
                return EXIT_FAILURE;
            }
            std::string val_str;
            if (!to_ascii_flag(args[++i], val_str)) {
                std::fprintf(stderr, "Error: invalid cabac_init_idc\n");
                return EXIT_FAILURE;
            }
            char* end = nullptr;
            const long v = std::strtol(val_str.c_str(), &end, 10);
            if (!end || *end != '\0' || v < 0 || v > 2) {
                std::fprintf(stderr, "Error: --cabac-init must be 0, 1, or 2\n");
                return EXIT_FAILURE;
            }
            cfg.forced_cabac_init_idc = static_cast<int>(v);
        } else if (ascii && (arg == "-t" || arg == "--threads")) {
            if (i + 1u >= args.size()) {
                std::fprintf(stderr, "Error: %s requires an argument\n", arg.c_str());
                return EXIT_FAILURE;
            }
            std::string val_str;
            if (!to_ascii_flag(args[++i], val_str)) {
                std::fprintf(stderr, "Error: invalid thread count\n");
                return EXIT_FAILURE;
            }
            char* end = nullptr;
            const long v = std::strtol(val_str.c_str(), &end, 10);
            if (!end || *end != '\0' || v < 0 || v > 1024) {
                std::fprintf(stderr, "Error: invalid thread count\n");
                return EXIT_FAILURE;
            }
            cfg.max_threads = static_cast<unsigned>(v);
        } else if (ascii && !arg.empty() && arg[0] == '-') {
            std::fprintf(stderr, "Error: unknown option '%s'\n", arg.c_str());
            return EXIT_FAILURE;
        } else {
            pos.push_back(args[i]);
        }
    }

    if (verify_mode) {
        if (pos.size() != 2u) {
            std::fprintf(stderr, "Error: --verify requires two file paths\n");
            return EXIT_FAILURE;
        }
        const bool ok = cavlc2cabac::verify_equal(pos[0], pos[1], cfg);
        if (cfg.verbose) std::printf("%s\n", ok ? "OK" : "MISMATCH");
        return ok ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    if (pos.empty() || pos.size() > 2u) {
        print_help();
        return EXIT_FAILURE;
    }

    const std::filesystem::path& input = pos[0];
    const std::filesystem::path& output = (pos.size() == 2u) ? pos[1] : input;

    cavlc2cabac::Stats st;
    if (!cavlc2cabac::convert_file(input, output, cfg, &st)) {
        return EXIT_FAILURE;
    }

    if (cfg.verbose) {
        const double pct = st.input_bytes
            ? 100.0 * static_cast<double>(static_cast<int64_t>(st.input_bytes) -
                                          static_cast<int64_t>(st.output_bytes)) /
              static_cast<double>(st.input_bytes)
            : 0.0;
        const char* fmt = (st.format == cavlc2cabac::ContainerFormat::annexb) ? "ANNEX-B"
                        : (st.format == cavlc2cabac::ContainerFormat::isobmff) ? "ISOBMFF" : "UNKNOWN";
        const std::string fname = input.filename().u8string();
        std::printf("%s [%s]: %llu -> %llu bytes (%.2f%%) | slices=%llu/%llu (I=%llu P=%llu B=%llu) init=[%llu,%llu,%llu]\n",
                    fname.c_str(),
                    fmt,
                    static_cast<unsigned long long>(st.input_bytes),
                    static_cast<unsigned long long>(st.output_bytes),
                    -pct,
                    static_cast<unsigned long long>(st.slices_converted),
                    static_cast<unsigned long long>(st.slices_total),
                    static_cast<unsigned long long>(st.slices_i),
                    static_cast<unsigned long long>(st.slices_p),
                    static_cast<unsigned long long>(st.slices_b),
                    static_cast<unsigned long long>(st.cabac_init_picked[0]),
                    static_cast<unsigned long long>(st.cabac_init_picked[1]),
                    static_cast<unsigned long long>(st.cabac_init_picked[2]));
    }
    return EXIT_SUCCESS;
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    try {
        std::vector<std::filesystem::path> args;
        args.reserve(argc > 1 ? static_cast<std::size_t>(argc - 1) : 0u);
        for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
        return run_cli(args);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return EXIT_FAILURE;
    } catch (...) {
        std::fprintf(stderr, "Error: unknown exception\n");
        return EXIT_FAILURE;
    }
}
#else
int main(int argc, char** argv) {
    try {
        std::vector<std::filesystem::path> args;
        args.reserve(argc > 1 ? static_cast<std::size_t>(argc - 1) : 0u);
        for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
        return run_cli(args);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return EXIT_FAILURE;
    } catch (...) {
        std::fprintf(stderr, "Error: unknown exception\n");
        return EXIT_FAILURE;
    }
}
#endif
