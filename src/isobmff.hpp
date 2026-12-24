#ifndef CAVLC2CABAC_ISOBMFF_HPP
#define CAVLC2CABAC_ISOBMFF_HPP

#include "cavlc2cabac.hpp"
#include "messages.hpp"

#include <filesystem>

namespace cavlc2cabac::detail {

bool process_isobmff_file(const std::filesystem::path& input,
                          const std::filesystem::path& output,
                          const Config& cfg, Stats& stats, Messages& msg);

bool verify_isobmff_files(const std::filesystem::path& a,
                          const std::filesystem::path& b,
                          Messages& msg, const Config* cfg = nullptr);

} // namespace cavlc2cabac::detail

#endif // CAVLC2CABAC_ISOBMFF_HPP
