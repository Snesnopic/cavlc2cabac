#ifndef CAVLC2CABAC_ANNEXB_HPP
#define CAVLC2CABAC_ANNEXB_HPP

#include "cavlc2cabac.hpp"
#include "messages.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace cavlc2cabac::detail {

bool process_annexb_buffer(const uint8_t* data, std::size_t size,
                           std::vector<uint8_t>& out,
                           const Config& cfg, Stats& stats, Messages& msg);

bool process_annexb_file(const std::filesystem::path& input,
                         const std::filesystem::path& output,
                         const Config& cfg, Stats& stats, Messages& msg);

bool verify_annexb_buffers(const uint8_t* a, std::size_t a_size,
                           const uint8_t* b, std::size_t b_size,
                           Messages& msg, const Config* cfg = nullptr);

bool verify_annexb_files(const std::filesystem::path& a,
                         const std::filesystem::path& b,
                         Messages& msg, const Config* cfg = nullptr);

} // namespace cavlc2cabac::detail

#endif // CAVLC2CABAC_ANNEXB_HPP
