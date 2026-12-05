#!/usr/bin/env bash
# Installs the ThinkTrim engine on a rented Linux GPU machine. Run from ~/thinktrim, which holds src/ (copied by the app).
set -euo pipefail
cd "$(dirname "$0")/../.."          # ~/thinktrim
tag=b12843

python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "Python 3.11 or newer is needed on this machine")'
echo "== creating the Python environment"
python3 -m venv venv
py="$PWD/venv/bin/python"
"$py" -m pip install --upgrade pip
echo "== installing PyTorch and the engine"
"$py" -m pip install torch
"$py" -m pip install -e "src[data]"
for p in reasoning-gym bitsandbytes; do
  "$py" -m pip install "$p" || echo "optional package $p could not be installed; continuing without it"
done

echo "== getting llama.cpp $tag (converter)"
mkdir -p src/.tools/llama-src
if ! ls -d src/.tools/llama-src/llama.cpp-* >/dev/null 2>&1; then
  "$py" - "$tag" <<'EOF'
import io, sys, tarfile, urllib.request
data = urllib.request.urlopen(f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{sys.argv[1]}.tar.gz", timeout=300).read()
tarfile.open(fileobj=io.BytesIO(data)).extractall("src/.tools/llama-src", filter="data")
EOF
fi
echo "$tag" > ready.txt
echo "== finished"
