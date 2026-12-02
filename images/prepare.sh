#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
name=sglang-0.5.18-dtk26041-sf_b075-461f8146292d.tar.gz
source_archive=${1:-/public/share/rogon_admin/KVServe_DCU_Release/images/$name}
if [[ ! -f "$here/$name" ]]; then
  # Reuse the immutable archive on the same filesystem; otherwise copy it.
  ln -- "$source_archive" "$here/$name" 2>/dev/null || cp --reflink=auto --no-clobber -- "$source_archive" "$here/$name"
fi
(cd -- "$here" && sha256sum -c SHA256SUMS)
