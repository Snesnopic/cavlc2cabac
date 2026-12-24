#ifndef CAVLC2CABAC_MESSAGES_HPP
#define CAVLC2CABAC_MESSAGES_HPP

#include "cavlc2cabac.hpp"

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cavlc2cabac::detail {

class Messages {
public:
    explicit Messages(MessageSink sink = {}, bool verbose = false);
    Messages(const Messages&) = delete;
    Messages& operator=(const Messages&) = delete;

    void report(MessageLevel level, std::string text);
    void flush();

private:
    MessageSink sink_;
    bool verbose_ = false;
    std::thread::id owner_;
    std::mutex mutex_;
    std::vector<std::pair<MessageLevel, std::string>> pending_;
};

void run_parallel(std::size_t count, const Config& cfg,
                  const std::function<void(std::size_t)>& body);

// refuse in-place overwrite of hard-linked or read-only files (and existing read-only targets)
bool check_replace_target_safe(const std::filesystem::path& input,
                               const std::filesystem::path& output,
                               std::string& err);

class TempFile {
public:
    TempFile() = default;
    ~TempFile();
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;

    bool create(const std::filesystem::path& target, std::string& err);
    bool write(const void* data, std::size_t len);
    bool write_at(uint64_t offset, const void* data, std::size_t len);
    bool finish_writing(std::string& err);
    bool commit(std::string& err);
    [[nodiscard]] const std::filesystem::path& path() const { return tmp_; }

private:
    void cleanup();
    std::filesystem::path tmp_;
    std::filesystem::path target_;
    std::FILE* fp_ = nullptr;
};

} // namespace cavlc2cabac::detail

#endif // CAVLC2CABAC_MESSAGES_HPP
