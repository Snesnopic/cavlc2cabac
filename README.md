# cavlc2cabac

Lossless, pixel bit-exact H.264 entropy transcoder from **CAVLC** (`entropy_coding_mode_flag = 0`) to **CABAC** (`entropy_coding_mode_flag = 1`) for raw Annex-B (`.h264`, `.264`) and ISOBMFF (`.mp4`, `.mov`, `.m4v`) containers, written in C++17 with zero external dependencies.

Part of the [chisel](https://github.com/Snesnopic/chisel) ecosystem.

## What it does

Without ever running IDCT, deblocking, or lossy re-encoding, `cavlc2cabac` parses CAVLC syntax down to macroblock symbols (`mb_type`, intra/inter predictions, reference indices, MVDs, CBP, `mb_qp_delta`, quantized DCT coefficients, and `I_PCM` raw samples) and re-encodes the exact same symbols with the ITU-T H.264 §9.3 CABAC arithmetic coder:

- **Per-slice `cabac_init_idc` optimization**: tries `cabac_init_idc` `0`, `1`, and `2` on every P and B slice and picks the smallest output (or uses `0` directly with `--fast`).
- **Coherent SPS/PPS rewriting**: updates Baseline/Extended (`profile_idc` `66`/`88`) to Main (`77`) and keeps Main (`77`) / High (`100`) intact, clears incompatible `constraint_set0`/`constraint_set2` flags while preserving `constraint_set3` (Level 1b), `level_idc`, VUI/SAR/colorimetry/cropping, and custom quantization matrices verbatim; sets `entropy_coding_mode_flag = 1` and drops trailing zero-padding bytes from NAL units cleanly.
- **Single-pass streaming ISOBMFF**: updates `avcC` (including `avc3` with in-band SPS/PPS and empty `avcC`, QuickTime `.mov` 4-byte zero-terminated sample entries, and out-of-order chunk layouts), `mdat` (including 64-bit `largesize`), `stsz`, `stco`/`co64`, and `btrt` bitrates with bounded memory and $O(N \log N)$ chunk lookups; strips only empty or all-zero `free`/`skip`/`wide` padding boxes (preserving camera GPS logs and metadata in non-zero boxes), and keeps all audio/subtitle/metadata tracks and timestamps verbatim.
- **Built-in end-to-end verification**: before replacing the output atomically, decodes every converted CABAC slice back into canonical macroblock symbols and verifies full container/stream equivalence (`verify_equal`) against the input; leaves the original untouched on any mismatch or when the CABAC output is not smaller (default `--only-if-smaller`; pass `--allow-larger` to force conversion).
- **Strict scope & safety guards**: leaves already-CABAC streams untouched, refuses in-place overwrites of hard-linked (`st_nlink > 1`) or read-only files, and cleanly rejects out-of-scope streams without modifying the input.

> **Profile compatibility note:** Converting H.264 Baseline or Extended (`profile_idc` `66`/`88`, e.g. `avc1.42E0xx` / `avc1.42C0xx`) to CABAC upgrades the bitstream profile to **Main** (`profile_idc` `77`, `avc1.4D40xx`), because Baseline does not permit CABAC. Very old Baseline-only decoders and external playlists/web pages (HLS/DASH/HTML) that hardcode `avc1.42...` codec strings may reject the converted stream. If SPS VUI HRD parameters are present, a warning is emitted because original HRD bitrate/CPB fields are kept unchanged.

## Supported scope (v0.1)

- Progressive H.264 I, P, and B slices (`frame_mbs_only_flag == 1`, no MBAFF/PAFF)
- 4:2:0 8-bit (`chroma_format_idc == 1`, `bit_depth_luma/chroma_minus8 == 0`)
- No FMO/ASO (`num_slice_groups_minus1 == 0`, strictly increasing `first_mb_in_slice` starting from MB 0 per picture), no `redundant_pic_cnt`, no `weighted_pred_flag`, no explicit `weighted_bipred_idc == 1`, no `transform_8x8_mode_flag`, no slice data partitions or SVC/MVC extensions
- Non-fragmented ISOBMFF (`moof`, `iloc` including inside QuickTime zero-terminated `udta`, camera `gps ` offset tables, `subs`, `sidx`/`ssix`/`mfra`, C2PA/JUMBF manifests, `hint` tracks, DRM `encv`/`sinf`/`saio`, and external `dref` are cleanly rejected)

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Binary: `build/bin/cavlc2cabac`  
Static library target: `cavlc2cabac_lib`

CMake options:
- `CAVLC2CABAC_BUILD_CLI` (default `ON` at top level, `OFF` as a subdirectory)
- `CAVLC2CABAC_BUILD_TESTS` (default `ON` at top level, `OFF` as a subdirectory)
- `CAVLC2CABAC_BUILD_FUZZER` (default `OFF`, Clang with libFuzzer)

## CLI usage

```bash
cavlc2cabac input.mp4 output.mp4          # convert to output
cavlc2cabac input.h264                    # atomic in-place conversion
cavlc2cabac -v -t 8 input.mp4 out.mp4     # verbose stats, 8 threads
cavlc2cabac --fast input.mp4 out.mp4      # faster (cabac_init_idc=0 only)
cavlc2cabac --verify input.mp4 out.mp4    # canonical lossless check
```

Options: `-t`/`--threads <N>`, `-v`/`--verbose`, `--fast`, `--cabac-init <0|1|2>`, `--only-if-smaller` (default), `--allow-larger`, `--no-strip-mp4-padding`, `--no-verify`, `--verify <A> <B>`, `-h`/`--help`, `--version`.

## Library usage

```cpp
#include <cavlc2cabac.hpp>

cavlc2cabac::Config cfg;
cfg.parallel_for = [&](std::size_t n, const std::function<void(std::size_t)>& body) {
    pool.parallel_for(n, body);
};
cfg.on_message = [&](cavlc2cabac::MessageLevel level, std::string_view text) {
    // always invoked on the thread that called convert_file()
};

cavlc2cabac::Stats stats;
bool ok = cavlc2cabac::convert_file("input.mp4", "output.mp4", cfg, &stats);
bool eq = cavlc2cabac::verify_equal("input.mp4", "output.mp4", cfg);
```

## License

MIT
