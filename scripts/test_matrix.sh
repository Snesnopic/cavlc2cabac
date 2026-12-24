#!/usr/bin/env bash
set -euo pipefail

BIN="${1:-build/bin/cavlc2cabac}"
OH_ENC="${OH_ENC:-}"
OH_DEC="${OH_DEC:-}"
PCM_SAMPLE="${PCM_SAMPLE:-}"

if [ ! -x "$BIN" ]; then
    echo "Error: binary not found or not executable: $BIN" >&2
    exit 1
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/cavlc2cabac_matrix.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0

# Generate rich source YUV (motion + edges + noise burst + gradients)
ffmpeg -y -v error \
    -f lavfi -i "testsrc2=s=320x240:r=25:d=2" \
    -f lavfi -i "nullsrc=s=320x240:r=25:d=2,geq=random(1)*255:random(2)*255:random(3)*255" \
    -filter_complex "[0:v]format=yuv420p[a];[1:v]format=yuv420p[n];[a][n]overlay=x=0:y=0:enable='between(t,0.4,0.6)'[v]" \
    -map "[v]" -t 2 -pix_fmt yuv420p "$TMP/src.yuv"

check_case() {
    local name="$1"
    local in="$2"
    local flags="$3"
    local check_oh="${4:-0}"
    local ext="${in##*.}"
    local out="$TMP/${name}_out.${ext}"

    "$BIN" -t 4 $flags "$in" "$out"
    "$BIN" --verify "$in" "$out"

    # Determinism (-t 1 == -t 4)
    "$BIN" -t 1 $flags "$in" "$TMP/${name}_t1.${ext}"
    "$BIN" -t 4 $flags "$in" "$TMP/${name}_t4.${ext}"
    cmp "$TMP/${name}_t1.${ext}" "$TMP/${name}_t4.${ext}"

    # Idempotency (second run on CABAC output produces identical bytes)
    "$BIN" -t 4 $flags "$out" "$TMP/${name}_idem.${ext}"
    cmp "$out" "$TMP/${name}_idem.${ext}"

    # FFmpeg strict decode (video + audio + PTS/DTS)
    ffmpeg -y -v error -err_detect explode -i "$in" -map 0 -f framemd5 "$TMP/${name}_in.md5"
    ffmpeg -y -v error -err_detect explode -i "$out" -map 0 -f framemd5 "$TMP/${name}_out.md5"
    diff -u "$TMP/${name}_in.md5" "$TMP/${name}_out.md5"

    # Optional OpenH264 independent decoder (Annex-B Baseline/Main I+P)
    local oh_note=""
    if [ "$check_oh" = "1" ] && [ -n "$OH_DEC" ] && [ -x "$OH_DEC" ]; then
        "$OH_DEC" "$in" "$TMP/${name}_oh_in.yuv" >/dev/null 2>&1
        "$OH_DEC" "$out" "$TMP/${name}_oh_out.yuv" >/dev/null 2>&1
        cmp "$TMP/${name}_oh_in.yuv" "$TMP/${name}_oh_out.yuv"
        oh_note=" +openh264"
    fi

    local sz_in sz_out
    sz_in=$(wc -c < "$in" | tr -d ' ')
    sz_out=$(wc -c < "$out" | tr -d ' ')
    printf "  [PASS] %-28s %8s -> %8s B (ffmpeg+verify+det+idem%s)\n" "$name" "$sz_in" "$sz_out" "$oh_note"
    PASS=$((PASS + 1))
}

check_reject() {
    local name="$1"
    local in="$2"
    cp "$in" "$TMP/${name}_copy"
    if "$BIN" "$TMP/${name}_copy" >/dev/null 2>&1; then
        echo "  [FAIL] $name was unexpectedly accepted" >&2
        FAIL=$((FAIL + 1))
        return 1
    fi
    cmp "$in" "$TMP/${name}_copy"
    printf "  [PASS] %-28s rejected cleanly, original untouched\n" "$name"
    PASS=$((PASS + 1))
}

echo "=== Annex-B cases ==="

ffmpeg -y -v error -f rawvideo -pix_fmt yuv420p -s 320x240 -r 25 -i "$TMP/src.yuv" \
    -c:v libx264 -profile:v baseline -g 1 -crf 20 -x264-params "aq-mode=2:partitions=all" -f h264 "$TMP/base_i.h264"
check_case "annexb_base_i" "$TMP/base_i.h264" "" 1

ffmpeg -y -v error -f rawvideo -pix_fmt yuv420p -s 320x240 -r 25 -i "$TMP/src.yuv" \
    -c:v libx264 -profile:v baseline -g 20 -crf 22 -x264-params "ref=4:partitions=all:subme=7:slices=4:aq-mode=2" -f h264 "$TMP/base_ip_ms.h264"
check_case "annexb_base_ip_ms" "$TMP/base_ip_ms.h264" "" 1
check_case "annexb_base_init0" "$TMP/base_ip_ms.h264" "--cabac-init 0" 1
check_case "annexb_base_init1" "$TMP/base_ip_ms.h264" "--cabac-init 1" 1
check_case "annexb_base_init2" "$TMP/base_ip_ms.h264" "--cabac-init 2" 1
check_case "annexb_base_fast"  "$TMP/base_ip_ms.h264" "--fast" 1

ffmpeg -y -v error -f rawvideo -pix_fmt yuv420p -s 320x240 -r 25 -i "$TMP/src.yuv" \
    -c:v libx264 -profile:v baseline -g 10 -qp 1 -x264-params "ref=3:partitions=all" -f h264 "$TMP/base_qp1.h264"
# Default (--only-if-smaller) leaves growing QP=1 noise untouched; --allow-larger exercises cabac_zero_word
"$BIN" -t 4 "$TMP/base_qp1.h264" "$TMP/base_qp1_default.h264"
cmp "$TMP/base_qp1.h264" "$TMP/base_qp1_default.h264"
printf "  [PASS] %-28s left byte-identical (default only-if-smaller)\n" "annexb_qp1_only_if_smaller"
PASS=$((PASS + 1))
check_case "annexb_base_qp1_czw" "$TMP/base_qp1.h264" "--allow-larger" 1

ffmpeg -y -v error -f rawvideo -pix_fmt yuv420p -s 320x240 -r 25 -i "$TMP/src.yuv" \
    -c:v libx264 -profile:v baseline -g 15 -qp 48 -x264-params "ref=2:partitions=all" -f h264 "$TMP/base_qp48.h264"
check_case "annexb_base_qp48" "$TMP/base_qp48.h264" "" 1

ffmpeg -y -v error -f rawvideo -pix_fmt yuv420p -s 320x240 -r 25 -i "$TMP/src.yuv" \
    -c:v libx264 -profile:v main -g 20 -bf 3 -crf 22 -x264-params "cabac=0:weightp=0:ref=4:partitions=all:b-pyramid=normal:direct=spatial" -f h264 "$TMP/main_ipb.h264"
check_case "annexb_main_ipb" "$TMP/main_ipb.h264" "" 0
check_case "annexb_main_ipb_init0" "$TMP/main_ipb.h264" "--cabac-init 0" 0
check_case "annexb_main_ipb_init1" "$TMP/main_ipb.h264" "--cabac-init 1" 0
check_case "annexb_main_ipb_init2" "$TMP/main_ipb.h264" "--cabac-init 2" 0

ffmpeg -y -v error -f lavfi -i "testsrc2=s=318x178:r=24:d=1.5,setsar=16/15" -pix_fmt yuv420p \
    -c:v libx264 -profile:v high -bf 2 -crf 20 -x264-params "cabac=0:8x8dct=0:weightp=0:cqm=jvt:colorprim=bt709:transfer=bt709:colormatrix=bt709:ref=3:partitions=all:direct=temporal:constrained-intra=1" -f h264 "$TMP/high_cqm_vui.h264"
check_case "annexb_high_cqm_vui" "$TMP/high_cqm_vui.h264" "" 0

ffmpeg -y -v error -f lavfi -i "color=c=0x306090:s=320x240:r=25:d=1" -pix_fmt yuv420p \
    -c:v libx264 -profile:v baseline -crf 28 -f h264 "$TMP/skip_heavy.h264"
check_case "annexb_skip_heavy" "$TMP/skip_heavy.h264" "" 1

if [ -n "$OH_ENC" ] && [ -x "$OH_ENC" ]; then
    "$OH_ENC" -org "$TMP/src.yuv" -bf "$TMP/oh_base.h264" -sw 320 -sh 240 -dw 0 320 -dh 0 240 -frout 0 25 -numl 1 -rc 1 -tarb 800 -iper 25 -cabac 0 >/dev/null
    check_case "annexb_openh264" "$TMP/oh_base.h264" "" 1
    "$OH_ENC" -org "$TMP/src.yuv" -bf "$TMP/oh_ms.h264" -sw 320 -sh 240 -dw 0 320 -dh 0 240 -frout 0 25 -numl 1 -rc 1 -tarb 800 -iper 25 -cabac 0 -slcmd 0 1 -slcnum 0 4 >/dev/null
    check_case "annexb_openh264_ms" "$TMP/oh_ms.h264" "" 1
fi

if [ -n "$PCM_SAMPLE" ] && [ -f "$PCM_SAMPLE" ]; then
    cp "$PCM_SAMPLE" "$TMP/pcm_p8x8ref0.264"
    check_case "annexb_pcm_p8x8ref0" "$TMP/pcm_p8x8ref0.264" "" 1
fi

echo "=== ISOBMFF cases (.mp4 / .mov / .m4v) ==="

ffmpeg -y -v error -f lavfi -i "testsrc2=s=640x360:r=30:d=1.5,setsar=16/15" \
    -f lavfi -i "sine=f=440:r=48000:d=1.5" -pix_fmt yuv420p \
    -c:v libx264 -profile:v baseline -crf 22 -x264-params "ref=3:partitions=all:colorprim=bt709:transfer=bt709:colormatrix=bt709" \
    -c:a aac -b:a 128k -metadata title="Matrix" -movflags +faststart "$TMP/mp4_faststart.mp4"
check_case "mp4_base_faststart_aac" "$TMP/mp4_faststart.mp4" "" 0
check_case "mp4_keep_padding"       "$TMP/mp4_faststart.mp4" "--no-strip-mp4-padding" 0

ffmpeg -y -v error -f lavfi -i "testsrc2=s=320x240:r=25:d=1.5" \
    -f lavfi -i "sine=f=880:r=44100:d=1.5" -pix_fmt yuv420p \
    -c:v libx264 -profile:v main -bf 3 -crf 22 -x264-params "cabac=0:weightp=0:ref=4:partitions=all" \
    -c:a aac -b:a 96k "$TMP/mp4_ipb_mdatfirst.mp4"
check_case "mp4_main_ipb_mdatfirst" "$TMP/mp4_ipb_mdatfirst.mp4" "" 0

ffmpeg -y -v error -f lavfi -i "testsrc2=s=320x240:r=24:d=1.5" \
    -f lavfi -i "sine=f=330:r=48000:d=1.5" -pix_fmt yuv420p \
    -c:v libx264 -profile:v baseline -crf 20 -x264-params "slices=3:ref=3:partitions=all" \
    -c:a alac -movflags +faststart "$TMP/qt_base.mov"
check_case "mov_base_ms_alac" "$TMP/qt_base.mov" "" 0

ffmpeg -y -v error -f lavfi -i "testsrc2=s=318x178:r=25:d=1.5" -pix_fmt yuv420p \
    -c:v libx264 -profile:v high -bf 2 -crf 21 -x264-params "cabac=0:8x8dct=0:weightp=0:cqm=jvt:ref=3:partitions=all" \
    -movflags +faststart "$TMP/high_cavlc.m4v"
check_case "m4v_high_cqm_ipb" "$TMP/high_cavlc.m4v" "" 0

# Already-CABAC MP4 left untouched
ffmpeg -y -v error -f lavfi -i "testsrc2=s=160x120:r=25:d=0.5" -pix_fmt yuv420p \
    -c:v libx264 -profile:v main -crf 23 -movflags +faststart "$TMP/already_cabac.mp4"
cp "$TMP/already_cabac.mp4" "$TMP/already_cabac_in.mp4"
"$BIN" "$TMP/already_cabac_in.mp4"
cmp "$TMP/already_cabac.mp4" "$TMP/already_cabac_in.mp4"
printf "  [PASS] %-28s left byte-identical\n" "mp4_already_cabac"
PASS=$((PASS + 1))

echo "=== Negative out-of-scope guards ==="

ffmpeg -y -v error -f lavfi -i "testsrc2=s=160x120:r=25:d=0.5" -pix_fmt yuv420p \
    -c:v libx264 -profile:v baseline -movflags +frag_keyframe+empty_moov "$TMP/neg_moof.mp4"
check_reject "reject_moof" "$TMP/neg_moof.mp4"

ffmpeg -y -v error -f lavfi -i "testsrc2=s=160x120:r=25:d=0.5" -pix_fmt yuv420p10le \
    -c:v libx264 -x264-params "cabac=0" -f h264 "$TMP/neg_10bit.h264"
check_reject "reject_10bit" "$TMP/neg_10bit.h264"

ffmpeg -y -v error -f lavfi -i "testsrc2=s=160x120:r=25:d=0.5" -pix_fmt yuv422p \
    -c:v libx264 -x264-params "cabac=0" -f h264 "$TMP/neg_422.h264"
check_reject "reject_422" "$TMP/neg_422.h264"

ffmpeg -y -v error -f lavfi -i "testsrc2=s=160x120:r=25:d=0.5" -pix_fmt yuv444p \
    -c:v libx264 -x264-params "cabac=0" -f h264 "$TMP/neg_444.h264"
check_reject "reject_444" "$TMP/neg_444.h264"

ffmpeg -y -v error -f lavfi -i "testsrc2=s=160x120:r=25:d=0.5" -pix_fmt yuv420p \
    -c:v libx264 -profile:v main -x264-params "cabac=0:interlaced=1:weightp=0" -f h264 "$TMP/neg_interlaced.h264"
check_reject "reject_interlaced" "$TMP/neg_interlaced.h264"

ffmpeg -y -v error -f lavfi -i "testsrc2=s=160x120:r=25:d=0.5" -pix_fmt yuv420p \
    -c:v libx264 -profile:v high -x264-params "cabac=0:8x8dct=1:weightp=0" -f h264 "$TMP/neg_8x8dct.h264"
check_reject "reject_8x8dct" "$TMP/neg_8x8dct.h264"

ffmpeg -y -v error -f lavfi -i "testsrc2=s=160x120:r=25:d=0.5" -pix_fmt yuv420p \
    -c:v libx264 -profile:v main -x264-params "cabac=0:weightp=2" -f h264 "$TMP/neg_weightp.h264"
check_reject "reject_weightp" "$TMP/neg_weightp.h264"

echo "=== Matrix Summary: $PASS passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
