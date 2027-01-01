#!/usr/bin/env bash
# Run inside a fresh Debian 12 Render Sandbox. Retrieve packages/ before stopping.
set -euo pipefail
revision=${1:?expected full Git revision}
tree=${2:?expected Git tree}
[[ "$revision" =~ ^[0-9a-f]{40}$ && "$tree" =~ ^[0-9a-f]{40}$ ]]
export DEBIAN_FRONTEND=noninteractive
root=/root/raptor-native
mkdir "$root"
mkdir "$root"/{repo,empty,arch}
cd "$root/repo"
git init --quiet
git remote add origin https://github.com/pwoodman/RaptorLLM.git
git fetch --quiet --depth=1 origin "$revision"
git checkout --quiet --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$revision"
test "$(git rev-parse 'HEAD^{tree}')" = "$tree"
version=$(cat drive/version.txt)

apt-get update -qq
apt-get install -y --no-install-recommends python3-venv libvulkan-dev libgl1-mesa-dri libegl1 \
  libxkbcommon0 libxkbcommon-x11-0 libx11-xcb1 libxcursor1 libxi6 xvfb xauth desktop-file-utils \
  unzip clang-19 llvm-19 lld-19
export PATH="/usr/lib/llvm-19/bin:$PATH"
# Debian 12 images can predate tarfile's safe extraction filter. Keep the
# filter enabled and use an isolated interpreter when the host lacks it.
if python3 -c 'from tarfile import data_filter' 2>/dev/null; then
  python3 -m venv "$root/venv"
else
  python3 -m venv "$root/bootstrap"
  "$root/bootstrap/bin/pip" --disable-pip-version-check -q install uv==0.14.0
  "$root/bootstrap/bin/uv" venv --seed --python 3.12.16 "$root/venv"
fi
"$root/venv/bin/python" -c 'from tarfile import data_filter'
"$root/venv/bin/pip" --disable-pip-version-check -q install -r ci/render-requirements.txt
"$root/venv/bin/python" ci/render_build.py --revision "$revision" --packages "$root/packages" | tee "$root/build-metadata.log"
deb="$root/packages/raptorllm_${version}-1_amd64.deb"
arch="$root/packages/raptorllm-${version}-1-x86_64.pkg.tar.gz"
test "$(dpkg-deb -f "$deb" Version)" = "$version-1"
dpkg-deb -x "$deb" "$root/ubuntu"
tar -xzf "$arch" -C "$root/arch"
grep -Fx "pkgver = $version-1" "$root/arch/.PKGINFO"
for folder in "$root/ubuntu" "$root/arch"; do
  desktop-file-validate "$folder/usr/share/applications/raptorllm.desktop"
  test -s "$folder/usr/share/doc/raptorllm/blood/LICENSE"
  for program in RaptorLLM raptor-cli raptor-server; do
    cmp "$root/arch/usr/bin/$program" "$folder/usr/bin/$program"
    test -x "$folder/usr/bin/$program"
  done
  "$folder/usr/bin/raptor-cli" --version | grep -F "$revision"
  "$folder/usr/bin/raptor-cli" hw
  RAPTORLLM_STATE_DIR="$root/empty" timeout 60 xvfb-run -a "$folder/usr/bin/RaptorLLM" \
    --models-dir "$root/empty" --smoke-report "$folder/report.json"
  grep -F '"error":""' "$folder/report.json"
done
cd "$root/packages"
sha256sum -- *.deb *.pkg.tar.gz | tee SHA256SUMS
