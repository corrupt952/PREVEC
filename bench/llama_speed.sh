#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export LC_ALL=C

usage() {
  cat >&2 <<EOF
Usage: $0 [-p 32,512,4096] [-n 128] [-o folder] <model>...
       $0 -f prompt.txt [-n 128] [-c 4096] [-d draft.gguf] [-k 4] [-s|-m] [-o folder] <model>...
  Without -f: llama-bench, with the prompt lengths of -p and -n generated tokens
  With -f:    llama-cli, which answers the text of the file with -n tokens
    -d  every model drafts with this model
    -k  every .pvx is also measured with self-speculation of K tokens
    -s  every .pvx reads the delta from the SSD
    -m  every .pvx keeps the delta in memory, also when it hardly fits
EOF
  exit 1
}
die() { echo "$*" >&2; exit 1; }

command_line="$(printf '%q ' "$0" "$@")"
prompts=32,512,4096 tokens=128 text="" ctx=4096 draft="" k="" ssd="" out=""
while getopts p:n:f:c:d:k:smo: option; do
  case "$option" in
    p) prompts="$OPTARG" ;;
    n) tokens="$OPTARG" ;;
    f) text="$OPTARG" ;;
    c) ctx="$OPTARG" ;;
    d) draft="$OPTARG" ;;
    k) k="$OPTARG" ;;
    s) ssd=1 ;;
    m) ssd=0 ;;
    o) out="$OPTARG" ;;
    *) usage ;;
  esac
done
shift $((OPTIND - 1))
(( $# )) || usage
[[ "$prompts" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || die "-p takes token counts separated by commas, got: $prompts"
for number in "$tokens" "$ctx" "${k:-1}"; do
  [[ "$number" =~ ^[1-9][0-9]*$ ]] || die "-n, -c and -k take a whole number above 0, got: $number"
done
[[ -n "$text" || -z "$draft$k$ssd" ]] || die "-d, -k, -s and -m need -f"
for file in "$@" ${text:+"$text"} ${draft:+"$draft"}; do
  [[ -f "$file" ]] || die "not found: $file"
done

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bin="$root/third_party/llama.cpp/build/bin"
[[ -x "$bin/llama-bench" && -x "$bin/llama-cli" ]] || die "llama.cpp is missing: run make llama first"
command -v jq > /dev/null || die "jq is missing"
unset "${!LLAMA_@}" "${!GGML_@}"

labels=() models=() ks=()
for model in "$@"; do
  name="$(basename "${model%.*}")"
  labels+=("$name${draft:+_draft}")
  models+=("$model")
  ks+=("")
  if [[ -n "$k" && "$model" == *.pvx ]]; then
    labels+=("${name}_k$k")
    models+=("$model")
    ks+=("$k")
  fi
done
twice="$(printf '%s\n' "${labels[@]}" | sort | uniq -d)"
[[ -z "$twice" ]] || die "two models have the name $twice"

child=""
run() {
  local status=0
  "$@" &
  child=$!
  wait "$child" || status=$?
  child=""
  return "$status"
}
# /usr/bin/time does not pass a signal on to the program it measures
stop() {
  if [[ -n "$child" ]]; then
    pkill -P "$child" || kill "$child" 2> /dev/null || true
    wait "$child" 2> /dev/null || true
  fi
}
trap stop EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP QUIT

need_full_power() {
  [[ "$(pmset -g batt)" == *"'AC Power'"* ]] || die "connect the charger: the Mac is slower on battery"
  if pmset -g | awk '/^ *(lowpowermode|powermode) / && $2 == 1 { low = 1 } END { exit !low }'; then die "turn off the low power mode"; fi
}

other_load() {
  ioreg -r -d 1 -w0 -c IOAccelerator | awk -F '"Device Utilization %"=' '
    NF > 1 && $2 + 0 > most { most = $2 + 0 }
    END { if (most >= 15) printf "the GPU is %d%% busy\n", most }'
  ps -Ao pid=,ppid=,pcpu=,comm= | awk -v me=$$ '
    { pid = $1; parent[pid] = $2; cpu[pid] = $3; sub(/^ *[0-9]+ +[0-9]+ +[0-9.]+ +/, ""); sub(/.*\//, ""); name[pid] = $0 }
    END {
      for (p = me; p in parent; p = parent[p]) mine[p] = 1
      # the GPU check covers WindowServer
      for (p in cpu) if (cpu[p] >= 30 && !(p in mine) && name[p] != "WindowServer") printf "%s uses %d%% of a CPU core\n", name[p], cpu[p]
    }'
}

wait_until_quiet() {
  local load said=""
  while true; do
    need_full_power
    load="$(other_load)"
    if [[ -z "$load" ]]; then return; fi
    if [[ "${load//[0-9]/}" != "$said" ]]; then echo "waiting: ${load//$'\n'/, }" >&2; fi
    said="${load//[0-9]/}"
    run sleep 5
  done
}

bench_times() {
  jq -r '.[] | [(if .n_prompt > 0 then "pp\(.n_prompt)" else "tg\(.n_gen)" end),
                .avg_ns / 1e6, (.samples_ns | min / 1e6), (.samples_ns | max / 1e6), .avg_ts] | @tsv' "$1"
}

cli_times() {
  awk -v OFS='\t' '
    /eval time =/ {
      test = /prompt eval time/ ? "pp" : "tg"
      sub(/.*eval time = */, "")
      speed = $0
      sub(/.*, */, "", speed)
      row[test] = test $4 OFS $1 OFS $1 OFS $1 OFS speed + 0
    }
    END { if ("pp" in row && "tg" in row) print row["pp"] "\n" row["tg"] }' "$1"
}

measure() {
  local i="$1" round="$2" log program args settings=(LC_ALL=C) times test ms low high speed memory size
  log="$out/${labels[i]}_r$round"
  echo "$(date +%H:%M:%S) ${labels[i]}, round $round of 2" >&2
  if [[ -n "$ssd" && "${models[i]}" == *.pvx ]]; then settings+=(LLAMA_PREVEC_COLD_SSD="$ssd"); fi
  if [[ -n "${ks[i]}" ]]; then settings+=(LLAMA_PREVEC_SELF_SPEC="${ks[i]}"); fi
  if [[ -z "$text" ]]; then
    program="$bin/llama-bench"
    args=(-m "${models[i]}" -p "$prompts" -n "$tokens" -b 2048 -ub 512 -r 3 --delay 10 -o json)
  else
    program="$bin/llama-cli"
    args=(-m "${models[i]}" -ngl 99 -c "$ctx" --temp 0 --seed 42 --single-turn --verbose -p "$(cat "$text")" -n "$tokens")
    if [[ -n "$draft" && -z "${ks[i]}" ]]; then args+=(-md "$draft" -ngld 99 --spec-type draft-simple --spec-draft-n-max 4); fi
  fi

  # the GPU gets slower when it is hot
  run sleep 90
  wait_until_quiet
  run /usr/bin/time -l -o "$log.time.txt" env "${settings[@]}" "$program" "${args[@]}" > "$log.out.txt" 2> "$log.err.txt" || die "${labels[i]} failed, see $log.err.txt"

  if [[ -z "$text" ]]; then times="$(bench_times "$log.out.txt")"; else times="$(cli_times "$log.err.txt")"; fi
  [[ -n "$times" ]] || die "${labels[i]} printed no times, see $log.err.txt"
  memory="$(awk '/maximum resident set size/ { print $1 / 1e9 }' "$log.time.txt")"
  size="$(stat -L -f %z "${models[i]}" | awk '{ print $1 / 1e9 }')"
  while IFS=$'\t' read -r test ms low high speed; do
    printf '%s,%s,%s,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n' "${labels[i]}" "$round" "$test" "$ms" "$low" "$high" "$speed" "$memory" "$size" >> "$csv"
  done <<< "$times"
}

summary() {
  awk -F, '
    NR > 1 {
      key = $1 "," $3
      if (!(key in runs)) { order[++count] = key; low[key] = $5 }
      runs[key]++
      ms[key] += $4
      speed[key] += $7
      if ($5 < low[key]) low[key] = $5
      if ($6 > high[key]) high[key] = $6
      if ($8 > memory[key]) memory[key] = $8
      size[key] = $9
    }
    END {
      print "model,test,ms,tokens/s,spread,memory GB,file GB"
      for (i = 1; i <= count; i++) {
        key = order[i]
        printf "%s,%.2f,%.2f,%.1f%%,%.2f,%.2f\n", key, ms[key] / runs[key], speed[key] / runs[key], (high[key] / low[key] - 1) * 100, memory[key], size[key]
      }
    }' "$csv" | column -s, -t
}

need_full_power
out="${out:-$root/tmp/results/speed_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$out"
[[ -z "$(ls -A "$out")" ]] || die "$out is not empty"
csv="$out/speed.csv"
echo "$command_line" > "$out/command.txt"
echo "model,round,test,ms,ms_min,ms_max,tokens_per_s,memory_gb,file_gb" > "$csv"

# the second round runs backwards, so that a drift hits all models equally
for ((i = 0; i < ${#labels[@]}; i++)); do measure "$i" 1; done
for ((i = ${#labels[@]} - 1; i >= 0; i--)); do measure "$i" 2; done
summary
echo "saved to $out"
