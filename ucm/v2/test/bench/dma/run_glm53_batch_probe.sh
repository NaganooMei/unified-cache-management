#!/usr/bin/env bash
# Standalone CANN test. Usage: bash run_glm53_batch_probe.sh [logical_device_id]
# Requires a CANN development environment with aclrtMemcpyBatchAsyncV2.
set -eo pipefail
device=${1:-0}
if [[ $# -gt 1 || ! $device =~ ^[0-9]+$ ]]; then
    echo "Usage: bash $0 [logical_device_id]" >&2
    exit 1
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
out=$(mktemp -d "$PWD/glm53-batch.XXXXXXXX")
echo "Results: $out"
exec > >(tee "$out/run.log") 2>&1
git -C "$here" rev-parse HEAD 2>/dev/null || true
if command -v npu-smi >/dev/null; then
    npu-smi info || echo "Warning: npu-smi failed. Check the container device mapping."
else
    echo "Warning: npu-smi missing. aclrtSetDevice will check device access."
fi
cxx=${CXX:-g++}
if ! command -v "$cxx" >/dev/null; then
    echo "Install gcc-c++ on openEuler or g++ on Ubuntu, then retry."
    exit 1
fi

# Respect the selected installation first. Only source the vendor environment
# when the container has not selected a toolkit.
if [[ -z ${ASCEND_HOME_PATH:-} && -z ${ASCEND_CANN_PACKAGE_PATH:-} && -z ${ASCEND_TOOLKIT_HOME:-} ]]; then
    for envfile in /usr/local/Ascend/{cann,ascend-toolkit}/set_env.sh \
                   "$HOME"/Ascend/{cann,ascend-toolkit}/set_env.sh; do
        if [[ -f $envfile ]]; then
            source "$envfile" || exit 1
            break
        fi
    done
fi
cann=
for root in "${ASCEND_HOME_PATH:-}" "${ASCEND_CANN_PACKAGE_PATH:-}" "${ASCEND_TOOLKIT_HOME:-}" \
            /usr/local/Ascend/{cann,ascend-toolkit}/latest "$HOME"/Ascend/{cann,ascend-toolkit}/latest; do
    if [[ -n $root && -f $root/include/acl/acl_rt.h && -f $root/lib64/libacl_rt.so ]]; then
        cann=$root
        break
    fi
done
if [[ -z $cann ]]; then
    echo "Missing acl/acl_rt.h or libacl_rt.so. Load the CANN toolkit set_env.sh or set ASCEND_HOME_PATH."
    exit 1
fi
export LD_LIBRARY_PATH="$cann/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo "CANN=$cann device=$device"
"$cxx" --version | head -n 1
bin="$out/probe"
"$cxx" -std=c++17 -O2 "$here/a5_glm53_batch_probe.cc" -I"$cann/include" \
    -L"$cann/lib64" -lacl_rt -o "$bin"

# Keep failures isolated. A rejected D2D direction must not skip the H2D test.
d2d_rc=0
"$bin" d2d "$device" > "$out/d2d.log" 2>&1 || d2d_rc=$?
cat "$out/d2d.log"
echo "d2d_exit=$d2d_rc"
layer_rc=0
for repeat in 1 2 3; do
    echo "layer repeat=$repeat warmup=5 rounds=20"
    rc=0
    "$bin" layer "$device" > "$out/layer-$repeat.log" 2>&1 || rc=$?
    cat "$out/layer-$repeat.log"
    echo "layer_exit=$rc"
    if ((rc != 0)); then
        layer_rc=$rc
        break
    fi
done
echo "Summary: d2d_exit=$d2d_rc layer_exit=$layer_rc logs=$out"
echo "0=verified 1=setup/runtime error 2=submit/sync error 3=verification error"
if ((layer_rc != 0)); then exit "$layer_rc"; fi
exit "$d2d_rc"
