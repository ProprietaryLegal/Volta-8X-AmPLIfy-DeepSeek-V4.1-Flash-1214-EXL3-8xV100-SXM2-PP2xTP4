#!/usr/bin/env bash
# toolchain.sh: NVIDIA's compiler, CUDA 12.8, 12.6 and 12.4, into BUILD_DIR. No root, nothing outside BUILD_DIR, no driver.
# Each archive comes from NVIDIA and is checked against the sha256 in config/toolchain.txt before it is unpacked. About 1.9 GB.
source "$(dirname "$0")/common.sh"
need_commands curl tar xz sha256sum
[ "$(uname -m)" = x86_64 ] || die "this build is for x86_64, this machine is $(uname -m)"
downloads=$BUILD_DIR/downloads; mkdir -p "$downloads"
for release in 12.8 12.6 12.4; do
  home=$BUILD_DIR/cuda-$release
  if [ -e "$home" ]; then say "CUDA $release is there: $home"; continue; fi
  need_space "$BUILD_DIR" 8 "the compiler"
  part=$home.part; rm -rf "$part"; mkdir "$part"
  while read -r toolkit sum bytes path; do
    [ "$toolkit" = "$release" ] || continue
    file=$downloads/$(basename "$path")
    if ! [ -f "$file" ]; then
      say "download $(basename "$path"), $((bytes / 1000000)) MB"
      curl -fL --no-progress-meter --connect-timeout 60 --speed-limit 1000 --speed-time 120 -C - -o "$file.part" "https://developer.download.nvidia.com/compute/cuda/redist/$path"
      echo "$sum  $file.part" | sha256sum --quiet -c - || { rm "$file.part"; die "$(basename "$path") is not the file NVIDIA published; removed, start again"; }
      mv "$file.part" "$file"
    fi
    tar -xJf "$file" -C "$part" --strip-components=1
  done < "$ROOT/config/toolchain.txt"
  rm -f "$part/LICENSE"
  if [ "$release" = 12.6 ]; then
    # torch's headers name NVIDIA's maths libraries. They only declare them, so 12.8's do; 12.6's own would be another 1 GB.
    for header in "$BUILD_DIR"/cuda-12.8/include/*; do [ -e "$part/include/$(basename "$header")" ] || ln -s "../../cuda-12.8/include/$(basename "$header")" "$part/include/"; done
  fi
  # Programs that look for a full toolkit expect the headers and libraries below targets/ too.
  mkdir -p "$part/targets/x86_64-linux"; ln -s ../../include "$part/targets/x86_64-linux/include"; ln -s ../../lib "$part/targets/x86_64-linux/lib"
  [ -e "$part/lib64" ] || ln -s lib "$part/lib64"
  "$part/bin/nvcc" --version | grep -q "release $release," || die "the unpacked compiler is not CUDA $release"
  mv "$part" "$home"; say "CUDA $release: $home"
done
