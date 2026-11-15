#!/usr/bin/env bash
# One command: build llama.cpp, download Qwen3.8-27B and serve it with the fastest settings
# measured in this repo for the cards in this machine.
#
#   ./run.sh              build (first run), choose and download a model (first run), serve on
#                         http://127.0.0.1:8080
#   ./run.sh --choose     show the model list again and switch to another file
#   ./run.sh --dry-run    print the plan and the llama-server command, change nothing
#
# The first run lists five quantizations of Qwen3.8-27B with their download size and the
# context that fits this machine's VRAM, marks the recommended one and asks which to use.
# The choice is remembered in MODEL_DIR/.run-choice.
#
# Cards (docs/tensor_split.md, docs/depth.md, docs/conclusions.md):
#   two cards, 46 GiB or more in total   both, -sm tensor, stock llama.cpp
#   otherwise                            the largest card, both RDNA4 kernel patches
# Every setup: MTP drafting, q8_0 KV cache, the largest context up to 128K that fits.
# Measured on an RX 9070 XT (16 GB) + Radeon AI PRO R9700 (32 GB) with ROCm 7.2: UD-Q6_K on
# both cards, on the R9700 alone, and UD-IQ4_XS on 16 GB. Other combinations are estimates.
#
# Settings (environment variables):
#   PORT=8080  HOST=127.0.0.1      where to listen (HOST=0.0.0.0 to serve the network)
#   QUANT=UD-Q6_K  CTX=131072      pick the file without the question / override the context
#   THINK=1                        thinking on (budget 1024 tokens); default is off
#   PATCHES=0|1                    force the kernel patches off / on
#   TS=2,3                         -ts for the tensor split, in llama.cpp device order
#   MODEL_DIR=cache/models         where the GGUF goes (an existing file is reused)
#   LLAMA_DIR=cache/llama.cpp      where llama.cpp is cloned and built
#   LLAMA_BIN=/path/llama-server   use an existing build: no clone, no patches
#   GPU_TARGET=gfx1201             ROCm target (gfx1201 = RDNA4; gfx1100 = RX 7900)
#   CMAKE_ARGS="-DGGML_CUDA=ON"    replace the ROCm backend flags (other backends: not tested)
#   HIP_VISIBLE_DEVICES=1          ROCm's own variable: use only that card (add PATCHES=1)
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
REPO=$PWD

LLAMA_REPO=https://github.com/ggml-org/llama.cpp
LLAMA_COMMIT=4b77dee05                 # b12164+1, the build behind docs/depth.md and later
HF_REPO=unsloth/Qwen3.8-27B-GGUF
# The files offered, smallest first. Download link: https://huggingface.co/$HF_REPO/resolve/main/Qwen3.8-27B-<quant>.gguf
# All five carry the MTP head. Sizes are the uploads of 2026-11-12.
M_QUANT=(UD-IQ4_XS   UD-Q4_K_XL  UD-Q5_K_M   UD-Q6_K     Q8_0)
M_BYTES=(14352911264 17659407264 19870878624 21980441504 29047086048)
M_NOTE=("smallest; the 16 GB choice"
        "KLD 0.0062 vs Q8_0; faster than Q6_K"
        "between Q4_K_XL and Q6_K"
        "near-lossless, KLD 0.0018 vs Q8_0"
        "reference quality; slowest")
PORT=${PORT:-8080}
HOST=${HOST:-127.0.0.1}
MODEL_DIR=${MODEL_DIR:-$REPO/cache/models}
LLAMA_DIR=${LLAMA_DIR:-$REPO/cache/llama.cpp}
GPU_TARGET=${GPU_TARGET:-gfx1201}
ROCM_PATH=${ROCM_PATH:-/opt/rocm}
DRY=0 ASK=0
[[ ${1:-} == --dry-run ]] && DRY=1
[[ ${1:-} == --choose ]] && ASK=1
[[ ${1:-} == -h || ${1:-} == --help ]] && { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0; }

say()  { printf '==> %s\n' "$*"; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null || die "'$1' is not installed."; }

# ---- 1. How many discrete cards (sysfs; decides whether the kernel patches go in) ----------
n_sysfs=0
for f in /sys/class/drm/card*/device/mem_info_vram_total; do
  [[ -r $f ]] && (( $(<"$f") >= 8 * 1024**3 )) && n_sysfs=$((n_sysfs + 1))
done
# The patches are measured on one card and on the two-card layer split. The two-card default
# here is the tensor split, whose checks (tool calls, 118K session) ran on stock llama.cpp.
if [[ -z ${PATCHES:-} ]]; then
  if (( n_sysfs >= 2 )); then PATCHES=0; else PATCHES=1; fi
fi

# ---- 2. llama.cpp ---------------------------------------------------------------------------
if [[ -n ${LLAMA_BIN:-} ]]; then
  [[ -x $LLAMA_BIN ]] || die "LLAMA_BIN=$LLAMA_BIN is not executable."
  BIN=$LLAMA_BIN
else
  BIN=$LLAMA_DIR/build/bin/llama-server
  STAMP=$LLAMA_DIR/build/.dense-moe-build
  WANT="$LLAMA_COMMIT patches=$PATCHES ${CMAKE_ARGS:-hip:$GPU_TARGET}"
  if [[ ! -x $BIN || $(cat "$STAMP" 2>/dev/null) != "$WANT" ]]; then
    if (( DRY )); then
      say "would build llama.cpp $LLAMA_COMMIT (patches=$PATCHES) in $LLAMA_DIR"
    else
      need git; need cmake
      if [[ -z ${CMAKE_ARGS:-} ]]; then
        [[ -x $ROCM_PATH/lib/llvm/bin/clang ]] || die "ROCm not found at $ROCM_PATH. Install ROCm 7.x, set ROCM_PATH, or set CMAKE_ARGS for another backend."
        CMAKE_ARGS="-DGGML_HIP=ON -DAMDGPU_TARGETS=$GPU_TARGET -DCMAKE_HIP_COMPILER_ROCM_ROOT=$ROCM_PATH -DCMAKE_HIP_FLAGS=--rocm-path=$ROCM_PATH"
      fi
      if [[ ! -d $LLAMA_DIR/.git ]]; then
        say "Cloning llama.cpp into $LLAMA_DIR"
        mkdir -p "$(dirname "$LLAMA_DIR")"
        git clone --quiet "$LLAMA_REPO" "$LLAMA_DIR"
      fi
      git -C "$LLAMA_DIR" cat-file -e "$LLAMA_COMMIT^{commit}" 2>/dev/null || git -C "$LLAMA_DIR" fetch --quiet origin
      git -C "$LLAMA_DIR" checkout --quiet --force --detach "$LLAMA_COMMIT"
      if (( PATCHES )); then
        for p in llama.cpp-rdna4-mmvq-multicol.patch llama.cpp-rdna4-fattn-q8-tile.patch; do
          say "Applying patches/$p"
          git -C "$LLAMA_DIR" apply "$REPO/patches/$p"
        done
      fi
      say "Building llama-server (several minutes the first time)"
      # shellcheck disable=SC2086
      cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF $CMAKE_ARGS >"$LLAMA_DIR/build-configure.log" 2>&1 \
        || die "cmake configure failed, see $LLAMA_DIR/build-configure.log"
      cmake --build "$LLAMA_DIR/build" -j --target llama-server >"$LLAMA_DIR/build.log" 2>&1 \
        || die "build failed, see $LLAMA_DIR/build.log"
      echo "$WANT" >"$STAMP"
    fi
  fi
fi

# ---- 3. Cards, in llama.cpp's own order -----------------------------------------------------
# An integrated GPU shows up under ROCm with the CPU's name and has to stay out: the tensor
# split takes it as a third device otherwise.
names=() sizes=()
if [[ -x $BIN ]]; then
  while IFS=$'\t' read -r name mib; do
    names+=("$name"); sizes+=("$mib")
  done < <("$BIN" --list-devices 2>/dev/null |
           sed -nE 's/^ +([A-Za-z]+[0-9]+): (.*) \(([0-9]+) MiB, [0-9]+ MiB free\)$/\1\t\3\t\2/p' |
           awk -F'\t' '$2 >= 8000 && $3 !~ /Processor/ {print $1 "\t" $2}')
  (( ${#names[@]} )) || die "llama-server lists no GPU with 8 GiB or more ($BIN --list-devices)."
elif (( DRY )); then
  say "llama.cpp is not built yet, so the cards cannot be listed; run without --dry-run"
  exit 0
fi

big=0
for i in "${!sizes[@]}"; do (( sizes[i] > sizes[big] )) && big=$i; done
small=-1                                # second largest card
for i in "${!sizes[@]}"; do
  (( i == big )) && continue
  (( small < 0 || sizes[i] > sizes[small] )) && small=$i
done

GPU_ARGS=()
if (( small >= 0 && sizes[big] + sizes[small] >= 46000 )); then
  a=$big b=$small; (( a > b )) && { a=$small; b=$big; }      # keep device order
  if [[ -z ${TS:-} ]]; then
    # 2,3 with the smaller card first is the measured split for 16 + 32 GB: an even split
    # leaves 0.6 GiB on the 16 GB card at 128K.
    if   (( sizes[a] == sizes[b] )); then TS=1,1
    elif (( sizes[a] <  sizes[b] )); then TS=2,3
    else                                  TS=3,2; fi
  fi
  GPU_ARGS=(--split-mode tensor --device "${names[a]},${names[b]}" --tensor-split "$TS")
  layout="${names[a]} + ${names[b]} (${sizes[a]} + ${sizes[b]} MiB), tensor split $TS"
  usable=$(( sizes[a] + sizes[b] - 1500 ))
else
  GPU_ARGS=(--device "${names[big]}")
  layout="${names[big]} (${sizes[big]} MiB)"
  usable=$(( sizes[big] - 500 ))
fi
say "Cards:    $layout"

# ---- 4. Model: recommend by VRAM, let the user choose, download ------------------------------
# VRAM needed = file + KV cache (34,816 bytes per token at q8_0) + 1.7 GiB for the MTP draft
# context and compute buffers. Checked against the measured 26.3 GiB for UD-Q6_K at 131K.
need_mib() { echo $(( $1 / 1048576 + $2 * 34816 / 1048576 + 1700 )); }   # <file bytes> <ctx>
best_ctx() {                                                               # <file bytes>
  local c
  for c in 131072 65536 32768 16384 8192; do
    (( $(need_mib "$1" "$c") <= usable )) && { echo "$c"; return; }
  done
  echo 0
}
# Recommendation: the highest quality up to UD-Q6_K that still leaves 32K of context, else the
# highest that fits at all. Q8_0 is never recommended: it is slower than UD-Q6_K (50 against
# 56 tok/s) and no quality difference was found between them.
rec=-1
for want in 32768 8192; do
  for i in 3 2 1 0; do
    (( $(best_ctx "${M_BYTES[i]}") >= want )) && { rec=$i; break 2; }
  done
done
(( rec >= 0 )) || die "No 27B file fits in $usable MiB. docs/conclusions.md lists what to run on less (Qwen3.5-9B)."

pick=""
CHOICE=$MODEL_DIR/.run-choice
if [[ -n ${QUANT:-} ]]; then
  for i in "${!M_QUANT[@]}"; do [[ ${M_QUANT[i]} == "$QUANT" ]] && pick=$i; done
  [[ -n $pick ]] || die "QUANT=$QUANT is not one of: ${M_QUANT[*]}"
elif (( ! ASK )) && [[ -r $CHOICE ]]; then
  for i in "${!M_QUANT[@]}"; do [[ ${M_QUANT[i]} == "$(<"$CHOICE")" ]] && pick=$i; done
fi
if [[ -z $pick ]]; then
  echo
  echo "Qwen3.8-27B files (https://huggingface.co/$HF_REPO), for $usable MiB of usable VRAM:"
  for i in "${!M_QUANT[@]}"; do
    c=$(best_ctx "${M_BYTES[i]}")
    fit="does not fit"; (( c )) && fit="fits with $((c / 1024))K context"
    tag=""; (( i == rec )) && tag="  <- recommended"
    [[ -f $MODEL_DIR/Qwen3.8-27B-${M_QUANT[i]}.gguf ]] && tag="$tag  [downloaded]"
    printf '  %d) %-10s %5.1f GB  %-24s %s%s\n' $((i + 1)) "${M_QUANT[i]}" \
      "$(echo "${M_BYTES[i]}" | awk '{print $1 / 1e9}')" "$fit" "${M_NOTE[i]}" "$tag"
  done
  if [[ -t 0 ]]; then
    while :; do
      read -rp "Choose 1-${#M_QUANT[@]} [$((rec + 1))]: " ans
      ans=${ans:-$((rec + 1))}
      [[ $ans =~ ^[1-9]$ ]] && (( ans <= ${#M_QUANT[@]} )) && { pick=$((ans - 1)); break; }
    done
  else
    pick=$rec; say "Not interactive: taking the recommended ${M_QUANT[rec]}"
  fi
  echo
fi
quant=${M_QUANT[pick]}
ctx=${CTX:-$(best_ctx "${M_BYTES[pick]}")}
if (( ctx == 0 )); then
  ctx=8192
  say "WARNING: $quant needs $(need_mib "${M_BYTES[pick]}" 8192) MiB at 8K context, more than the $usable MiB usable. Loading may fail."
fi

file=Qwen3.8-27B-$quant.gguf
model=$MODEL_DIR/$file
url=https://huggingface.co/$HF_REPO/resolve/main/$file
if [[ ! -f $model ]]; then
  if (( DRY )); then
    say "would download $url to $model"
  else
    need curl
    say "Downloading $url (resumes if interrupted)"
    mkdir -p "$MODEL_DIR"
    curl --fail --location --continue-at - --retry 5 --progress-bar -o "$model.part" "$url" \
      || die "download failed; run again to resume"
    [[ $(stat -c %s "$model.part") == "${M_BYTES[pick]}" ]] \
      || say "WARNING: $file is not the ${M_BYTES[pick]} bytes expected (the upload may have changed)."
    mv "$model.part" "$model"
  fi
fi
(( DRY )) || { mkdir -p "$MODEL_DIR"; echo "$quant" >"$CHOICE"; }

# ---- 5. Serve -------------------------------------------------------------------------------
budget=0; [[ ${THINK:-0} == 1 ]] && budget=1024
cmd=("$BIN" --model "$model" --ctx-size "$ctx" --n-gpu-layers 99 --parallel 1
     "${GPU_ARGS[@]}"
     --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0
     --ubatch-size 512 --batch-size 2048
     --spec-type draft-mtp
     --load-mode dio --ctx-checkpoints 4
     --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
     --reasoning-budget "$budget"
     --host "$HOST" --port "$PORT")

say "Model:    $file, context $ctx, MTP drafting, thinking $( ((budget)) && echo "on (budget $budget)" || echo off)"
say "Build:    $BIN$( [[ -z ${LLAMA_BIN:-} ]] && echo " (kernel patches: $( ((PATCHES)) && echo on || echo off))")"
say "Endpoint: http://$HOST:$PORT  (web UI at that address; OpenAI API at /v1, Anthropic API at /v1/messages)"
if (( DRY )); then
  printf '%q ' "${cmd[@]}"; echo
  exit 0
fi
say "Loading. Ctrl-C stops the server."
exec "${cmd[@]}"
