# SPDX-License-Identifier: Apache-2.0
"""Run on Suzhou 22's Docker host. Only the node 3 HugeTLB counter needs elevated access."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import subprocess
import sys

POOL = Path("/sys/devices/system/node/node3/hugepages/hugepages-2048kB")
CONTAINER = "lzx-a5-staging-22"
TARGET = 2048  # 4 GiB free, at most 4 GiB added
SCRIPT = "ucm/v2/test/bench/dma/run_glm53_followup.py"


def set_count(path, count):
    if os.access(path, os.W_OK):
        path.write_text(f"{count}\n")
    else:
        subprocess.run(
            ["sudo", "-n", "tee", str(path)],
            input=f"{count}\n",
            text=True,
            stdout=subprocess.DEVNULL,
            check=True,
        )


@contextmanager
def temporary_pool(pool=POOL, writer=set_count):
    total, free = pool / "nr_hugepages", pool / "free_hugepages"
    if not total.exists() or not free.exists():
        print("HugeTLB node 3 counters unavailable", flush=True)
        yield
        return
    old = int(total.read_text())
    available = int(free.read_text())
    print(f"before path={total} nr={old} free={available}", flush=True)
    if available >= TARGET:
        yield
        return
    requested = old + TARGET - available
    after = None
    try:
        try:
            writer(total, requested)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"HugeTLB resize failed: {exc}", file=sys.stderr, flush=True)
        after = int(total.read_text())
        print(f"reserved requested={requested} actual={after} free={free.read_text().strip()}", flush=True)
        yield
    finally:
        current = int(total.read_text())
        if current != old:
            if current != after or not old < current <= requested:
                raise RuntimeError(f"HugeTLB changed externally, check {total}: before={old} now={current}")
            writer(total, old)
        restored = int(total.read_text())
        print(f"restored nr={restored} expected={old} free={free.read_text().strip()}", flush=True)
        if restored != old:
            raise RuntimeError("node 3 HugeTLB restoration incomplete")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workdir", help="absolute checkout path inside lzx-a5-staging-22")
    p.add_argument("--queues", action="store_true", help="only UB DMA and David queues on 2 MiB pages")
    p.add_argument("--dma-v2", action="store_true", help="Topic A (David A1/A2/A3) + Topic B (UB DMA CQE + MT)")
    p.add_argument("--dma-v3", action="store_true", help="Topic A (David A3 multi-SQ 1/2/4/8) + Topic B (UB 64blk MT 1/4/8)")
    p.add_argument("--ultimate", action="store_true", help="Ultimate 7x2 symmetric Whole+Layerwise suite with unified v4 timing")
    p.add_argument("--david-nb", action="store_true", help="Fast 4-case retest: David aggregated 4/8 SQ with non-blocking CQE polling")
    p.add_argument("--peer-device", type=int)
    p.add_argument("--io-dir", default="/mnt/fs_ucm")
    p.add_argument("--set-env", default="/usr/local/Ascend/cann-9.3.0.P257/set_env.sh")
    p.add_argument("--temporary-4g", action="store_true", help="temporarily top up node 3's 2 MiB pool")
    a = p.parse_args()
    if (
        not a.temporary_4g
        or not a.workdir.startswith("/")
        or (a.peer_device is not None and a.peer_device <= 0)
    ):
        p.error("use --temporary-4g, an absolute container path and a peer distinct from device 0")
    if sum(bool(x) for x in (a.queues, a.dma_v2, a.dma_v3, a.ultimate, a.david_nb)) > 1:
        p.error("--queues, --dma-v2, --dma-v3, --ultimate and --david-nb are mutually exclusive")
    if (a.queues or a.dma_v2 or a.dma_v3 or a.ultimate or a.david_nb) and a.peer_device is not None:
        p.error("single-device suite does not accept --peer-device")
    if a.ultimate or a.david_nb:
        script = SCRIPT.replace("followup", "ultimate")
    elif a.dma_v3:
        script = SCRIPT.replace("followup", "dma_v3")
    elif a.dma_v2:
        script = SCRIPT.replace("followup", "dma_v2")
    elif a.queues:
        script = SCRIPT.replace("followup", "queues")
    else:
        script = SCRIPT
    cmd = ["docker", "exec", "-w", a.workdir, CONTAINER]
    subprocess.run(
        cmd
        + ["bash", "-c", 'test -r "$1" && test -r "$2" && git rev-parse HEAD', "check", a.set_env, script],
        check=True,
    )
    args = ["python3", "-u", script]
    if a.david_nb:
        args += ["--david-nb-retest"]
    elif not (a.queues or a.dma_v2 or a.dma_v3 or a.ultimate):
        args += ["--suite", "matrix", "--device", "0", "--cpu", "288", "--numa-node", "3", "--io-dir", a.io_dir]
    if a.peer_device is not None:
        args += ["--peer-device", str(a.peer_device)]

    # Avoid dropping a live pool if the SSH terminal disconnects or the host wrapper is interrupted.
    # docker exec can outlive a killed client. Wait for the container command before restoring.
    def defer(signum, frame):
        print(f"signal {signum} deferred until matrix finishes and pages are restored", flush=True)

    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, defer)
    with temporary_pool():
        result = subprocess.run(
            cmd + ["bash", "-c", 'source "$1" && shift && exec "$@"', "matrix", a.set_env, *args],
            start_new_session=True,
        )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
