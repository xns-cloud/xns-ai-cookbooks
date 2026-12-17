#!/usr/bin/env bash
# Run the same commands through s5cmd and xns against your Relayer and compare the output.
#
#   export XNS_ENDPOINT=https://<your Relayer>:9443
#   export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...
#   ./compare.sh my-prefix
#
# Makes two buckets, <prefix>-s5cmd and <prefix>-xns, runs each step through both tools,
# masks the bucket name, and prints PASS when both exit 0 and print the same thing.
# Empties both buckets at the end. Needs s5cmd and xns on PATH (or S5CMD= / XNS= set).
set -uo pipefail

PREFIX=${1:?usage: compare.sh <bucket-prefix>}
: "${XNS_ENDPOINT:?set XNS_ENDPOINT to your Relayer address}"
S5=${S5CMD:-s5cmd}
XNS=${XNS:-xns}
W=$(mktemp -d)
trap 'rm -rf -- "$W"' EXIT
mkdir -p "$W/s5cmd" "$W/xns" "$W/src/nested/deeper" "$W/src/with space"

echo "s5cmd: $("$S5" version | head -1)"
echo "xns:   $("$XNS" version | head -1)"

head -c $((64 * 1024 * 1024)) /dev/urandom > "$W/src/big.bin"
for i in $(seq 1 50); do head -c $((RANDOM + 1)) /dev/urandom > "$W/src/nested/deeper/f$i.dat"; done
: > "$W/src/empty.txt"
echo "space" > "$W/src/with space/a file.txt"

fail=0
tool() { if [ "$1" = s5cmd ]; then echo "$S5"; else echo "$XNS"; fi; }
bucket() { echo "$PREFIX-$1"; }

# run <tool> <step> <args...>: output with bucket, folder, dates and tool name masked, sorted
run() {
  local t=$1 s=$2; shift 2
  "$(tool "$t")" --endpoint-url "$XNS_ENDPOINT" "$@" > "$W/$t/$s.raw" 2>&1
  echo $? > "$W/$t/$s.rc"
  sed -e "s/$(bucket "$t")/BUCKET/g" -e "s#$W/$t#OUT#g" \
      -e 's/[0-9]\{4\}\/[0-9/]* [0-9:]\{8\}/DATE/g' \
      -e 's/"last_modified":"[^"]*"/"last_modified":"DATE"/g' \
      -e 's/\bs5cmd\b/TOOL/g' -e 's/\bxns\b/TOOL/g' "$W/$t/$s.raw" | sort > "$W/$t/$s.out"
}

# both <step> <args>: BKT becomes the tool's bucket, OUT the tool's own folder
both() {
  local s=$1; shift
  for t in s5cmd xns; do
    local a=()
    for x in "$@"; do x=${x//BKT/$(bucket "$t")}; a+=("${x//OUT/$W/$t}"); done
    run "$t" "$s" "${a[@]}"
  done
  local r1 r2
  r1=$(cat "$W/s5cmd/$s.rc"); r2=$(cat "$W/xns/$s.rc")
  if [ "$r1" = 0 ] && [ "$r2" = 0 ] && diff -q "$W/s5cmd/$s.out" "$W/xns/$s.out" > /dev/null; then
    printf 'PASS  %-15s same output (%s lines)\n' "$s" "$(wc -l < "$W/xns/$s.out")"
  else
    fail=1
    printf 'FAIL  %-15s exit s5cmd=%s xns=%s\n' "$s" "$r1" "$r2"
    diff "$W/s5cmd/$s.out" "$W/xns/$s.out" | head -5
  fi
}

for t in s5cmd xns; do "$(tool "$t")" --endpoint-url "$XNS_ENDPOINT" mb "s3://$(bucket "$t")" > /dev/null 2>&1; done
for t in s5cmd xns; do
  printf 'cp "%s" s3://%s/run/a.txt\ncp "%s" s3://%s/run/b.txt\n' \
    "$W/src/empty.txt" "$(bucket "$t")" "$W/src/with space/a file.txt" "$(bucket "$t")" > "$W/$t/cmds.txt"
done

both cp-upload      cp "$W/src/" s3://BKT/data/
both ls             ls "s3://BKT/data/*"
both du             du "s3://BKT/data/*"
both cat            cat "s3://BKT/data/with space/a file.txt"
both head-json      --json head s3://BKT/data/empty.txt
for t in s5cmd xns; do echo piped | "$(tool "$t")" --endpoint-url "$XNS_ENDPOINT" pipe "s3://$(bucket "$t")/piped.txt" > /dev/null 2>&1; done
both pipe-then-cat  cat s3://BKT/piped.txt
both mv             mv s3://BKT/piped.txt s3://BKT/moved.txt
both cp-server-side cp s3://BKT/data/big.bin s3://BKT/copy/big.bin
both sync           sync "$W/src/" s3://BKT/sync/
both sync-again     sync "$W/src/" s3://BKT/sync/
both run-file       run OUT/cmds.txt
both cp-download    cp "s3://BKT/data/*" OUT/down/
both rm-wildcard    rm "s3://BKT/data/nested/deeper/*"
both ls-after-rm    ls "s3://BKT/data/*"

for t in s5cmd xns; do
  if diff -r "$W/src" "$W/$t/down" > /dev/null; then
    printf 'PASS  %-15s downloaded files match the source\n' "bytes-$t"
  else
    fail=1; printf 'FAIL  %-15s downloaded files differ\n' "bytes-$t"
  fi
  url=$("$(tool "$t")" --endpoint-url "$XNS_ENDPOINT" presign --expire 5m "s3://$(bucket "$t")/data/big.bin" 2>/dev/null)
  if [ "$(curl -s "$url" | sha256sum | cut -d' ' -f1)" = "$(sha256sum < "$W/src/big.bin" | cut -d' ' -f1)" ]; then
    printf 'PASS  %-15s presigned URL returns the same bytes\n' "presign-$t"
  else
    fail=1; printf 'FAIL  %-15s presigned URL\n' "presign-$t"
  fi
done

for t in s5cmd xns; do "$(tool "$t")" --endpoint-url "$XNS_ENDPOINT" rm "s3://$(bucket "$t")/*" > /dev/null 2>&1; done
[ "$fail" = 0 ] && echo "All steps: same output from s5cmd and xns."
exit "$fail"
