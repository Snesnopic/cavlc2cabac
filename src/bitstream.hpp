#ifndef CAVLC2CABAC_BITSTREAM_HPP
#define CAVLC2CABAC_BITSTREAM_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cavlc2cabac::detail {

inline uint16_t read_be16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint32_t>(p[0]) << 8u) |
                                 static_cast<uint32_t>(p[1]));
}

inline uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24u) |
           (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u) |
           static_cast<uint32_t>(p[3]);
}

inline uint64_t read_be64(const uint8_t* p) {
    return (static_cast<uint64_t>(read_be32(p)) << 32u) |
           static_cast<uint64_t>(read_be32(p + 4));
}

inline void write_be16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>((static_cast<uint32_t>(v) >> 8u) & 0xFFu);
    p[1] = static_cast<uint8_t>(static_cast<uint32_t>(v) & 0xFFu);
}

inline void write_be32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[3] = static_cast<uint8_t>(v & 0xFFu);
}

inline void write_be64(uint8_t* p, uint64_t v) {
    write_be32(p, static_cast<uint32_t>(v >> 32u));
    write_be32(p + 4, static_cast<uint32_t>(v & 0xFFFFFFFFu));
}

// floor division by 16 for signed integers (portable equivalent of arithmetic >> 4)
constexpr int floor_div16(int x) {
    return (x >= 0) ? (x / 16) : -(((-x) + 15) / 16);
}

struct BitReader {
    const uint8_t* data = nullptr;
    std::size_t size = 0;
    std::size_t total_bits = 0;
    std::size_t bit_pos = 0;
    std::size_t rbsp_stop_bit = 0; // position of rbsp_stop_one_bit (for more_rbsp_data)
    bool has_stop_bit = false;
    bool error = false;

    BitReader() = default;
    BitReader(const uint8_t* p, std::size_t len)
        : data(p), size(len), total_bits(len * 8u) {
        init_stop_bit();
    }

    void init_stop_bit() {
        has_stop_bit = false;
        rbsp_stop_bit = 0;
        for (std::size_t i = size; i > 0; --i) {
            const uint8_t b = data[i - 1u];
            if (b != 0u) {
                // find lowest set bit (lsb)
                int lsb = 0;
                while (((static_cast<uint32_t>(b) >> static_cast<unsigned>(lsb)) & 1u) == 0u) ++lsb;
                rbsp_stop_bit = (i - 1u) * 8u + static_cast<std::size_t>(7 - lsb);
                has_stop_bit = true;
                return;
            }
        }
    }

    [[nodiscard]] std::size_t bits_left() const {
        return (bit_pos < total_bits) ? (total_bits - bit_pos) : 0u;
    }

    [[nodiscard]] bool byte_aligned() const {
        return (bit_pos & 7u) == 0u;
    }

    [[nodiscard]] bool more_rbsp_data() const {
        return !error && has_stop_bit && bit_pos < rbsp_stop_bit;
    }

    uint32_t read1() {
        if (bit_pos >= total_bits) {
            error = true;
            return 0u;
        }
        const uint8_t byte = data[bit_pos >> 3u];
        const unsigned shift = 7u - static_cast<unsigned>(bit_pos & 7u);
        ++bit_pos;
        return (static_cast<uint32_t>(byte) >> shift) & 1u;
    }

    uint32_t read(int n) {
        if (n <= 0) return 0u;
        if (n > 32 || static_cast<std::size_t>(n) > bits_left()) {
            error = true;
            bit_pos = total_bits;
            return 0u;
        }
        uint32_t v = 0u;
        int rem = n;
        while (rem > 0) {
            const std::size_t byte_idx = bit_pos >> 3u;
            const int bit_off = static_cast<int>(bit_pos & 7u);
            const int avail = 8 - bit_off;
            const int take = (rem < avail) ? rem : avail;
            const uint32_t mask = (1u << static_cast<unsigned>(take)) - 1u;
            const uint32_t chunk = (static_cast<uint32_t>(data[byte_idx]) >>
                                    static_cast<unsigned>(avail - take)) & mask;
            v = (v << static_cast<unsigned>(take)) | chunk;
            bit_pos += static_cast<std::size_t>(take);
            rem -= take;
        }
        return v;
    }

    uint32_t peek(int n) const {
        if (n <= 0 || n > 32) return 0u;
        uint32_t v = 0u;
        std::size_t pos = bit_pos;
        for (int i = 0; i < n; ++i) {
            v <<= 1u;
            if (pos < total_bits) {
                const uint8_t byte = data[pos >> 3u];
                const unsigned shift = 7u - static_cast<unsigned>(pos & 7u);
                v |= (static_cast<uint32_t>(byte) >> shift) & 1u;
                ++pos;
            }
        }
        return v;
    }

    void skip(std::size_t n) {
        if (n > bits_left()) {
            error = true;
            bit_pos = total_bits;
            return;
        }
        bit_pos += n;
    }

    // unsigned exp-golomb ue(v), capped at 31 leading zeros to prevent overflow
    uint32_t read_ue() {
        int zeros = 0;
        while (bit_pos < total_bits && read1() == 0u) {
            ++zeros;
            if (zeros > 31) {
                error = true;
                return 0u;
            }
        }
        if (error) return 0u;
        if (zeros == 0) return 0u;
        if (zeros == 31) {
            const uint32_t suf = read(31);
            if (error || suf != 0u) {
                // only 0x7FFFFFFF fits cleanly without overflow, guard >= 2^31-1
                error = true;
                return 0u;
            }
            return 0x7FFFFFFFu;
        }
        const uint32_t suf = read(zeros);
        if (error) return 0u;
        return ((1u << static_cast<unsigned>(zeros)) - 1u) + suf;
    }

    // signed exp-golomb se(v)
    int32_t read_se() {
        const uint32_t code = read_ue();
        if (error) return 0;
        if (code == 0u) return 0;
        const uint32_t mag = (code + 1u) >> 1u;
        if ((code & 1u) != 0u) {
            return static_cast<int32_t>(mag);
        }
        return -static_cast<int32_t>(mag);
    }

    // truncated exp-golomb te(v)
    uint32_t read_te(uint32_t range_max) {
        if (range_max == 0u) return 0u;
        if (range_max == 1u) {
            return 1u - read1();
        }
        return read_ue();
    }

    bool skip_trailing_bits_check() {
        if (error) return false;
        if (read1() != 1u) {
            error = true;
            return false;
        }
        while (!byte_aligned()) {
            if (read1() != 0u) {
                error = true;
                return false;
            }
        }
        // any remaining trailing zero bytes are permitted only if all zero
        while (bit_pos < total_bits) {
            if (read(8) != 0u) {
                error = true;
                return false;
            }
        }
        return !error;
    }
};

struct BitWriter {
    std::vector<uint8_t> buf;
    uint8_t cur = 0u;
    int bit_count = 0; // bits currently buffered in cur (0..7)

    void reserve(std::size_t bytes) {
        buf.reserve(bytes);
    }

    void write1(uint32_t bit) {
        cur = static_cast<uint8_t>((static_cast<uint32_t>(cur) << 1u) | (bit & 1u));
        ++bit_count;
        if (bit_count == 8) {
            buf.push_back(cur);
            cur = 0u;
            bit_count = 0;
        }
    }

    void write(uint32_t val, int n) {
        for (int i = n - 1; i >= 0; --i) {
            write1((val >> static_cast<unsigned>(i)) & 1u);
        }
    }

    void write_ue(uint32_t val) {
        const uint64_t v = static_cast<uint64_t>(val) + 1u;
        int bits = 0;
        uint64_t tmp = v;
        while (tmp > 1u) {
            tmp >>= 1u;
            ++bits;
        }
        for (int i = 0; i < bits; ++i) write1(0u);
        write1(1u);
        for (int i = bits - 1; i >= 0; --i) {
            write1(static_cast<uint32_t>((v >> static_cast<unsigned>(i)) & 1u));
        }
    }

    void copy_bits(const uint8_t* src, std::size_t start_bit, std::size_t num_bits) {
        for (std::size_t i = 0; i < num_bits; ++i) {
            const std::size_t pos = start_bit + i;
            const uint8_t b = src[pos >> 3u];
            const unsigned shift = 7u - static_cast<unsigned>(pos & 7u);
            write1((static_cast<uint32_t>(b) >> shift) & 1u);
        }
    }

    void align_with_ones() {
        while (bit_count != 0) write1(1u);
    }

    void align_with_zeros() {
        while (bit_count != 0) write1(0u);
    }

    void write_byte_aligned(uint8_t b) {
        if (bit_count == 0) {
            buf.push_back(b);
        } else {
            write(b, 8);
        }
    }
};

} // namespace cavlc2cabac::detail

#endif // CAVLC2CABAC_BITSTREAM_HPP
