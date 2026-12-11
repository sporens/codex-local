#!/bin/sh
set -eu

usage() {
    printf 'Usage: %s [--] [install-directory]\n' "$0"
}

launcher_version() {
    # Older launchers can open the model menu when called with --version.
    LC_ALL=C sed -nE -e 's/^LAUNCHER_VERSION = "([0-9]+\.[0-9]+\.[0-9]+)"$/\1/p' -e '64q' -- "$1"
}

case "${1-}" in
    -h|--help) usage; exit 0 ;;
    --) shift ;;
    -*) usage >&2; exit 2 ;;
esac
[ "$#" -le 1 ] || { usage >&2; exit 2; }

if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))'; then
    printf 'codex-local requires Python 3.9 or later on PATH.\n' >&2
    exit 1
fi
if ! command -v codex >/dev/null 2>&1; then
    printf 'The launcher requires the Linux Codex CLI on PATH to start a session.\n' >&2
fi

# CDPATH= is an intentional one-shot environment assignment; plain "cd"
# must not follow CDPATH.
# shellcheck disable=SC1007
source_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
destination=${1:-"${HOME:?Set HOME or supply an install directory.}/.local/bin"}
install -d -- "$destination"
# shellcheck disable=SC1007
destination=$(CDPATH= cd -- "$destination" && pwd -P)
if [ "$destination" = "$source_dir" ]; then
    printf 'Choose an install directory outside the source directory.\n' >&2
    exit 1
fi

temporary=$(mktemp -- "$destination/.codex-local.XXXXXX")
trap 'rm -f -- "$temporary"' EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
install -m 755 -- "$source_dir/codex-local.py" "$temporary"
incoming_version=$(launcher_version "$temporary")
if [ -z "$incoming_version" ] || [ "$(python3 -I "$temporary" --version)" != "codex-local $incoming_version" ]; then
    printf 'Could not verify the staged codex-local version.\n' >&2
    exit 1
fi

target="$destination/codex-local"
if [ ! -e "$target" ] && [ ! -L "$target" ]; then
    result="Installed codex-local $incoming_version"
else
    installed_version=
    if [ -f "$target" ]; then
        installed_version=$(launcher_version "$target" 2>/dev/null || :)
    fi
    if [ -z "$installed_version" ]; then
        result="Replaced an unversioned codex-local installation with $incoming_version"
    elif [ "$installed_version" = "$incoming_version" ]; then
        if cmp -s -- "$temporary" "$target"; then
            result="Reinstalled codex-local $incoming_version"
        else
            result="Replaced codex-local $incoming_version with a different build of the same version"
        fi
    elif [ "$(printf '%s\n' "$installed_version" "$incoming_version" | LC_ALL=C sort -V | head -n 1)" = "$installed_version" ]; then
        result="Upgraded codex-local from $installed_version to $incoming_version"
    else
        result="Downgraded codex-local from $installed_version to $incoming_version"
    fi
fi
mv -fT -- "$temporary" "$target"
printf '%s at %s\n' "$result" "$target"

case ":${PATH-}:" in
    *":$destination:"*) ;;
    *) printf 'Add %s to PATH to run codex-local by name.\n' "$destination" ;;
esac
