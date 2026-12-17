#!/usr/bin/env bash
# ==============================================================================
# offload.sh —— 小电脑（NUC）侧的素材回传助手，由本机（Windows）远程调用。
#
# 子命令：
#   status   打印是否已满 30 分钟额度、有多少场次、占多少字节
#   prepare  把 captures/ 下的场次目录打成 .offload.tar.gz，输出 sha256 与大小
#   cleanup  校验 tar 的 sha256 与本机给的一致后，删除场次目录 + tar + 额度文件
#            → 额度清零，下一次录制才被允许
#
# 用法：
#   bash scripts/offload.sh status  [--root ~/dart_vision]
#   bash scripts/offload.sh prepare [--root ~/dart_vision]
#   bash scripts/offload.sh cleanup [--root ~/dart_vision] --sha <sha256>
#
# 设计要点：cleanup 必须带正确的 sha256 才动手，防止“传了一半就删原始素材”。
# ==============================================================================
set -u

ROOT="${DART_ROOT:-$HOME/dart_vision}"
ACTION=""
SHA=""

while [ $# -gt 0 ]; do
  case "$1" in
    status|prepare|cleanup) ACTION="$1"; shift ;;
    --root) ROOT="$2"; shift 2 ;;
    --sha)  SHA="$2"; shift 2 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[ -n "$ACTION" ] || { echo "usage: offload.sh {status|prepare|cleanup} [--root DIR] [--sha HASH]" >&2; exit 2; }

CAP="$ROOT/captures"
BUDGET_FILE="$CAP/.record_budget_seconds"
TAR="$CAP/.offload.tar.gz"
LIMIT_SECONDS="${DART_LIMIT_SECONDS:-1800}"

budget_seconds() {
  if [ -r "$BUDGET_FILE" ]; then
    awk '{v=$1+0; if (v<0) v=0; printf "%.0f", v}' "$BUDGET_FILE"
  else
    echo 0
  fi
}

# captures 下的一级子目录 = 一场录制的产物。
# 只认记录器实际生成的命名：YYYYMMDD_HHMMSS[_tag]，避免把 armor_debug 之类的目录
# 也当作素材打包甚至删除。
session_dirs() {
  [ -d "$CAP" ] || return 0
  find "$CAP" -mindepth 1 -maxdepth 1 -type d \
       -regextype posix-extended -regex '.*/[0-9]{8}_[0-9]{6}(_[^/]*)?' \
       -printf '%f\n' 2>/dev/null | sort
}

session_count() {
  local n
  n="$(session_dirs | wc -l | tr -d ' ')"
  echo "${n:-0}"
}

session_bytes() {
  local total=0 d sz
  while IFS= read -r d; do
    [ -n "$d" ] || continue
    sz="$(du -sb "$CAP/$d" 2>/dev/null | awk '{print $1}')"
    total=$((total + ${sz:-0}))
  done <<EOF
$(session_dirs)
EOF
  echo "$total"
}

do_status() {
  local b n
  b="$(budget_seconds)"
  n="$(session_count)"
  echo "STATE=$([ "$n" -gt 0 ] && echo PENDING || echo EMPTY)"
  echo "BUDGET_SECONDS=$b"
  echo "LIMIT_SECONDS=$LIMIT_SECONDS"
  echo "REACHED_LIMIT=$([ "$b" -ge "$LIMIT_SECONDS" ] && echo 1 || echo 0)"
  echo "SESSIONS=$n"
  echo "BYTES=$(session_bytes)"
  echo "CAPTURES_DIR=$CAP"
}

do_prepare() {
  local n b
  n="$(session_count)"
  b="$(budget_seconds)"
  if [ "$n" -eq 0 ]; then
    echo "STATE=NOTHING"
    echo "BUDGET_SECONDS=$b"
    return 0
  fi

  : >"$TAR.tmp" || { echo "STATE=ERROR REASON=cannot_write_tar" ; return 3; }
  # shellcheck disable=SC2046
  if ! tar -czf "$TAR.tmp" -C "$CAP" $(session_dirs); then
    rm -f "$TAR.tmp"
    echo "STATE=ERROR REASON=tar_failed"
    return 3
  fi
  mv -f "$TAR.tmp" "$TAR"

  local sha size
  sha="$(sha256sum "$TAR" | awk '{print $1}')"
  size="$(stat -c %s "$TAR" 2>/dev/null || wc -c <"$TAR")"
  echo "STATE=READY"
  echo "TAR=$TAR"
  echo "SHA256=$sha"
  echo "BYTES=$size"
  echo "SESSIONS=$n"
  echo "BUDGET_SECONDS=$b"
}

do_cleanup() {
  [ -n "$SHA" ] || { echo "STATE=ERROR REASON=missing_sha"; return 2; }
  [ -f "$TAR" ] || { echo "STATE=ERROR REASON=no_tar"; return 3; }

  local sha
  sha="$(sha256sum "$TAR" | awk '{print $1}')"
  if [ "$sha" != "$SHA" ]; then
    echo "STATE=ERROR REASON=sha_mismatch actual=$sha"
    return 3
  fi

  local d
  while IFS= read -r d; do
    [ -n "$d" ] || continue
    rm -rf "${CAP:?}/$d"
  done <<EOF
$(session_dirs)
EOF

  rm -f "$TAR" "$BUDGET_FILE"
  echo "STATE=CLEANED"
  echo "REMAINING_SESSIONS=$(session_count)"
}

case "$ACTION" in
  status)  do_status ;;
  prepare) do_prepare ;;
  cleanup) do_cleanup ;;
esac