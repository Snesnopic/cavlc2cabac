#include "messages.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <copyfile.h>
#elif defined(__linux__)
#include <sys/xattr.h>
#endif
#endif

namespace cavlc2cabac::detail {

Messages::Messages(MessageSink sink, bool verbose)
    : sink_(std::move(sink)), verbose_(verbose), owner_(std::this_thread::get_id()) {}

void Messages::report(MessageLevel level, std::string text) {
    if (!sink_) {
        if (level == MessageLevel::info && !verbose_) return;
        const std::scoped_lock lock(mutex_);
        std::FILE* out = (level == MessageLevel::info) ? stdout : stderr;
        const char* prefix = (level == MessageLevel::error) ? "Error: "
                           : (level == MessageLevel::warning) ? "Warning: " : "";
        std::fprintf(out, "%s%s\n", prefix, text.c_str());
        return;
    }
    if (std::this_thread::get_id() == owner_) {
        sink_(level, text);
        return;
    }
    const std::scoped_lock lock(mutex_);
    pending_.emplace_back(level, std::move(text));
}

void Messages::flush() {
    if (!sink_) return;
    std::vector<std::pair<MessageLevel, std::string>> queued;
    {
        const std::scoped_lock lock(mutex_);
        queued.swap(pending_);
    }
    for (const auto& [level, text] : queued) {
        sink_(level, text);
    }
}

void run_parallel(std::size_t count, const Config& cfg,
                  const std::function<void(std::size_t)>& body) {
    if (count == 0) return;
    if (cfg.parallel_for) {
        cfg.parallel_for(count, body);
        return;
    }
    unsigned threads = cfg.max_threads;
    if (threads == 0) threads = std::thread::hardware_concurrency();
    if (threads <= 1 || count <= 1) {
        for (std::size_t i = 0; i < count; ++i) body(i);
        return;
    }
    threads = static_cast<unsigned>(std::min<std::size_t>(threads, count));

    std::atomic<std::size_t> next{0};
    std::mutex exc_mu;
    std::exception_ptr first_exc;
    std::vector<std::thread> workers;
    workers.reserve(threads - 1);

    auto worker = [&]() {
        try {
            while (true) {
                const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                body(i);
            }
        } catch (...) {
            const std::scoped_lock lock(exc_mu);
            if (!first_exc) first_exc = std::current_exception();
        }
    };

    for (unsigned t = 1; t < threads; ++t) workers.emplace_back(worker);
    worker();
    for (auto& w : workers) w.join();
    if (first_exc) std::rethrow_exception(first_exc);
}

namespace {

std::filesystem::path resolve_replace_target(const std::filesystem::path& target) {
    std::error_code ec;
    if (std::filesystem::is_symlink(target, ec) && !ec) {
        std::filesystem::path resolved = std::filesystem::canonical(target, ec);
        if (!ec && !resolved.empty()) return resolved;
    }
    return target;
}

uint64_t random_u64() {
    try {
        std::random_device rd;
        const uint64_t hi = static_cast<uint64_t>(rd());
        const uint64_t lo = static_cast<uint64_t>(rd());
        return (hi << 32u) ^ lo;
    } catch (...) {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        return static_cast<uint64_t>(now) * 6364136223846793005ULL + 1442695040888963407ULL;
    }
}

unsigned long current_pid() {
#ifdef _WIN32
    return static_cast<unsigned long>(_getpid());
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

void copy_file_metadata(const std::filesystem::path& src, const std::filesystem::path& dst) {
    std::error_code ec;
    const auto st = std::filesystem::status(src, ec);
    if (ec || !std::filesystem::is_regular_file(st)) return;

    std::filesystem::permissions(dst, st.permissions(), std::filesystem::perm_options::replace, ec);

#if defined(__APPLE__)
    (void)copyfile(src.c_str(), dst.c_str(), nullptr, COPYFILE_XATTR);
#elif defined(__linux__)
    const ssize_t list_len = listxattr(src.c_str(), nullptr, 0);
    if (list_len > 0) {
        std::vector<char> names(static_cast<std::size_t>(list_len));
        const ssize_t got = listxattr(src.c_str(), names.data(), names.size());
        if (got > 0) {
            std::size_t off = 0;
            const std::size_t end = static_cast<std::size_t>(got);
            std::vector<char> val;
            while (off < end) {
                const char* key = names.data() + off;
                const std::size_t klen = std::char_traits<char>::length(key);
                off += klen + 1u;
                if (klen == 0) continue;
                const ssize_t vlen = getxattr(src.c_str(), key, nullptr, 0);
                if (vlen < 0) continue;
                val.resize(static_cast<std::size_t>(vlen));
                if (vlen == 0 || getxattr(src.c_str(), key, val.data(), val.size()) == vlen) {
                    (void)setxattr(dst.c_str(), key, val.data(), val.size(), 0);
                }
            }
        }
    }
#endif
}

bool atomic_replace_file(const std::filesystem::path& tmp,
                         const std::filesystem::path& target,
                         std::string& err) {
    copy_file_metadata(target, tmp);
#ifdef _WIN32
    if (!MoveFileExW(tmp.c_str(), target.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        err = "atomic replace failed";
        return false;
    }
    return true;
#else
    std::error_code ec;
    std::filesystem::rename(tmp, target, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        err = "atomic rename failed";
        return false;
    }
    return true;
#endif
}

} // namespace

bool check_replace_target_safe(const std::filesystem::path& input,
                               const std::filesystem::path& output,
                               std::string& err) {
    std::error_code ec;
    const bool out_exists = std::filesystem::exists(output, ec) && !ec;
    if (!out_exists) return true;

    const bool same_path = (input == output) ||
                           (std::filesystem::equivalent(input, output, ec) && !ec);
    const std::filesystem::path resolved = resolve_replace_target(output);

#ifdef _WIN32
    const DWORD attrs = GetFileAttributesW(resolved.c_str());
    if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_READONLY) != 0) {
        err = same_path ? "refusing in-place conversion of read-only file"
                        : "refusing to overwrite read-only file";
        return false;
    }
    if (same_path) {
        HANDLE h = CreateFileW(resolved.c_str(), 0,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            BY_HANDLE_FILE_INFORMATION info{};
            const BOOL ok = GetFileInformationByHandle(h, &info);
            CloseHandle(h);
            if (ok && info.nNumberOfLinks > 1) {
                err = "refusing in-place conversion of file with multiple hard links";
                return false;
            }
        }
    }
#else
    struct stat st{};
    if (::stat(resolved.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
        if (same_path && st.st_nlink > 1) {
            err = "refusing in-place conversion of file with multiple hard links";
            return false;
        }
        const unsigned mode = static_cast<unsigned>(st.st_mode);
        const unsigned write_bits = static_cast<unsigned>(S_IWUSR) |
                                    static_cast<unsigned>(S_IWGRP) |
                                    static_cast<unsigned>(S_IWOTH);
        if ((mode & write_bits) == 0u ||
            ::access(resolved.c_str(), W_OK) != 0) {
            err = same_path ? "refusing in-place conversion of read-only file"
                            : "refusing to overwrite read-only file";
            return false;
        }
    }
#endif
    return true;
}

TempFile::~TempFile() {
    cleanup();
}

void TempFile::cleanup() {
    if (fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
    }
    if (!tmp_.empty()) {
        std::error_code ec;
        std::filesystem::remove(tmp_, ec);
        tmp_.clear();
    }
}

bool TempFile::create(const std::filesystem::path& target, std::string& err) {
    cleanup();
    target_ = resolve_replace_target(target);
    const std::filesystem::path parent = target_.parent_path();
    const unsigned long pid = current_pid();
    static std::atomic<uint64_t> counter{0};
#ifndef _WIN32
    // keep existing overwrites private (0600) until metadata is copied; let umask govern new files
    std::error_code ex_ec;
    const mode_t create_mode = std::filesystem::exists(target_, ex_ec) ? 0600 : 0666;
#endif

    for (int attempt = 0; attempt < 64; ++attempt) {
        const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
        const uint64_t rnd = random_u64();
        char name[80];
        std::snprintf(name, sizeof(name), ".c2c-%lu-%016llx-%llu.tmp",
                      pid,
                      static_cast<unsigned long long>(rnd),
                      static_cast<unsigned long long>(seq));
        std::filesystem::path cand = parent / name;

#ifdef _WIN32
        HANDLE h = CreateFileW(cand.c_str(), GENERIC_WRITE, 0, nullptr,
                               CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            if (GetLastError() == ERROR_FILE_EXISTS) continue;
            err = "cannot create temporary file";
            return false;
        }
        const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h), _O_WRONLY | _O_BINARY);
        if (fd < 0) {
            CloseHandle(h);
            std::error_code ec;
            std::filesystem::remove(cand, ec);
            err = "cannot open temporary file handle";
            return false;
        }
        std::FILE* f = _fdopen(fd, "wb");
        if (!f) {
            _close(fd);
            std::error_code ec;
            std::filesystem::remove(cand, ec);
            err = "cannot wrap temporary file stream";
            return false;
        }
#else
        const int fd = ::open(cand.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, create_mode);
        if (fd < 0) {
            if (errno == EEXIST) continue;
            err = "cannot create temporary file";
            return false;
        }
        std::FILE* f = ::fdopen(fd, "wb");
        if (!f) {
            ::close(fd);
            std::error_code ec;
            std::filesystem::remove(cand, ec);
            err = "cannot wrap temporary file stream";
            return false;
        }
#endif
        tmp_ = std::move(cand);
        fp_ = f;
        return true;
    }

    err = "cannot allocate unique temporary file";
    return false;
}

bool TempFile::write(const void* data, std::size_t len) {
    if (len == 0) return true;
    return fp_ != nullptr && std::fwrite(data, 1, len, fp_) == len;
}

bool TempFile::write_at(uint64_t offset, const void* data, std::size_t len) {
    if (!fp_) return false;
#ifdef _WIN32
    if (_fseeki64(fp_, static_cast<__int64>(offset), SEEK_SET) != 0) return false;
#else
    if (fseeko(fp_, static_cast<off_t>(offset), SEEK_SET) != 0) return false;
#endif
    if (len == 0u) return true;
    return std::fwrite(data, 1, len, fp_) == len;
}

bool TempFile::finish_writing(std::string& err) {
    if (!fp_ || tmp_.empty()) {
        err = "temporary file not open";
        return false;
    }
    const bool flush_ok = std::fflush(fp_) == 0;
    const bool close_ok = std::fclose(fp_) == 0;
    fp_ = nullptr;
    if (!flush_ok || !close_ok) {
        cleanup();
        err = "write failed";
        return false;
    }
    return true;
}

bool TempFile::commit(std::string& err) {
    if (tmp_.empty()) {
        err = "temporary file not open";
        return false;
    }
    if (fp_ && !finish_writing(err)) {
        return false;
    }
    std::filesystem::path tmp = std::move(tmp_);
    tmp_.clear();
    return atomic_replace_file(tmp, target_, err);
}

} // namespace cavlc2cabac::detail
