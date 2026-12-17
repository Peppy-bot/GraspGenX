#!/bin/sh
# Fails when a file under the given folders is still a Git LFS pointer, the
# small text file that git keeps in place of the real file before
# `git lfs pull` (at most 1024 bytes). The image build runs it on each
# folder that holds LFS files.
set -eu

for folder in "$@"; do
    if [ ! -d "$folder" ]; then
        echo "error: $folder is not a folder" >&2
        exit 1
    fi
done
pointers=$(find "$@" -type f -size -1025c -exec grep -l -m 1 '^version https://git-lfs' {} +) || true
if [ -n "$pointers" ]; then
    echo "error: these files are Git LFS pointers, not the real files." >&2
    echo "Run 'git lfs pull' in the source of the files, then build again:" >&2
    echo "$pointers" >&2
    exit 1
fi
