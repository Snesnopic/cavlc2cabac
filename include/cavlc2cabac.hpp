#ifndef CAVLC2CABAC_HPP
#define CAVLC2CABAC_HPP

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string_view>
#include <vector>

namespace cavlc2cabac {

enum class MessageLevel : uint8_t { info, warning, error };

using MessageSink = std::function<void(MessageLevel, std::string_view)>;
using ParallelFor = std::function<void(std::size_t, const std::function<void(std::size_t)>&)>;

enum class ContainerFormat : uint8_t { unknown, annexb, isobmff };

struct Config {
    unsigned max_threads = 0;
    ParallelFor parallel_for;
    MessageSink on_message;

    bool optimize_cabac_init = true;
    int forced_cabac_init_idc = -1; // -1 = auto (0..2 if optimize_cabac_init, else 0)
    bool strip_mp4_padding = true;
    bool only_if_smaller = true;
    bool verify = true;
    bool verbose = false;
};

struct Stats {
    ContainerFormat format = ContainerFormat::unknown;
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    uint64_t video_tracks = 0;
    uint64_t video_tracks_converted = 0;
    uint64_t slices_total = 0;
    uint64_t slices_converted = 0;
    uint64_t slices_i = 0;
    uint64_t slices_p = 0;
    uint64_t slices_b = 0;
    uint64_t cabac_init_picked[3] = {0, 0, 0};
    uint64_t mp4_padding_saved_bytes = 0;
    bool modified = false;
};

ContainerFormat detect_format(const std::filesystem::path& path);

bool convert_annexb_buffer(const uint8_t* data, std::size_t size,
                           std::vector<uint8_t>& out,
                           const Config& cfg = {},
                           Stats* out_stats = nullptr);

bool verify_annexb_equal(const uint8_t* a, std::size_t a_size,
                         const uint8_t* b, std::size_t b_size,
                         const Config& cfg = {});

bool verify_annexb_equal(const uint8_t* a, std::size_t a_size,
                         const uint8_t* b, std::size_t b_size,
                         MessageSink on_message);

bool convert_file(const std::filesystem::path& input,
                  const std::filesystem::path& output,
                  const Config& cfg = {},
                  Stats* out_stats = nullptr);

bool verify_equal(const std::filesystem::path& a,
                  const std::filesystem::path& b,
                  const Config& cfg = {});

bool verify_equal(const std::filesystem::path& a,
                  const std::filesystem::path& b,
                  MessageSink on_message);

} // namespace cavlc2cabac

#endif // CAVLC2CABAC_HPP
