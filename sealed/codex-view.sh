#!/bin/bash
# Run codex with a private view of the disk: its own login and program, this call's folder, and nothing else of the PC.
# Used by desk.py as: unshare -Urm --kill-child bash codex-view.sh CALL_FOLDER codex-arguments...
# The login stays where it is and is not opened here. No project, drive, earlier session, earlier picture, skill or instruction file is in view.
set -e
call=$(readlink -f "$1"); shift
home=$HOME; codex=$home/.codex
program=$(readlink -f "$(command -v codex)")
package=${program%/node_modules/*}/node_modules/@openai
sessions=$(readlink -f "$codex/sessions")
stage=${XDG_RUNTIME_DIR:-/run/user/$SEALED_UID}
mkdir -p "$call/sessions" "$call/generated"
: > "$call/empty"
mount -t tmpfs tmpfs "$stage"
mkdir "$stage/codex" "$stage/package" "$stage/call"
mount --bind "$codex" "$stage/codex"
mount --bind "$package" "$stage/package"
mount --bind "$call" "$stage/call"
names=$(readlink -f /etc/resolv.conf)                    # on WSL this file lives under /mnt
cp "$names" "$stage/names"
for place in /mnt /home /tmp /srv /media /workspace; do [ -d "$place" ] && mount -t tmpfs tmpfs "$place"; done
mkdir -p "$codex" "$package" /mnt/desk "$sessions"
[ -e "$names" ] || { mkdir -p "$(dirname "$names")"; cp "$stage/names" "$names"; }
mount --bind "$stage/codex" "$codex"
mount --bind "$stage/package" "$package"
mount --bind "$stage/call" /mnt/desk
mount --bind "$stage/call/sessions" "$sessions"
mount --bind "$stage/call/generated" "$codex/generated_images"
for hidden in plugins rules shell_snapshots cache; do [ -d "$codex/$hidden" ] && mount -t tmpfs tmpfs "$codex/$hidden"; done
for hidden in hooks.json history.jsonl session_index.jsonl config.toml; do [ -f "$codex/$hidden" ] && mount --bind /mnt/desk/empty "$codex/$hidden"; done
clock=$(readlink -f /etc/localtime)
[ -f "$clock" ] && [ -f /usr/share/zoneinfo/Etc/UTC ] && mount --bind /usr/share/zoneinfo/Etc/UTC "$clock"
mount -t tmpfs tmpfs "$stage"
cd /mnt/desk
exec env -i PATH=/usr/local/bin:/usr/bin:/bin HOME="$home" USER=editor LANG=C.UTF-8 TZ=UTC node "$program" "$@"
