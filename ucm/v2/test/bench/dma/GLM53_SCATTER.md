# GLM-5.3 whole-block scatter experiments on A5

From the repository root, load the CANN development environment and run

```bash
source /usr/local/Ascend/cann-9.3.0.P257/set_env.sh   # adapt to the installation
python3 ucm/v2/test/bench/dma/run_glm53_scatter.py --device 0
```

The runner builds a C++17 shared library against libacl_rt with g++. It does
not install UCM. Use the container's matching torch, torch_npu and Triton
Ascend packages. `--suite native` requires only Python, CANN and g++.
`--suite triton` reruns just the kernel cases. A failed case produces a
nonzero final exit code. The other cases keep their own results.

| Case | Submit threads | Streams | Scatter calls per round |
| --- | ---: | ---: | ---: |
| async-bounce | 1 | 4 | 61,440 D2D |
| async-pipe-1t | 1 | 4+4 | 61,440 D2D |
| async-pipe-2t | 2 | 4+4 | 61,440 D2D |
| async-pipe-4t | 4 | 4+4 | 61,440 D2D |
| triton-bounce | 1 | 4 | 512 kernel launches |
| triton-pipe | 1 | 4+4 | 512 kernel launches |

All cases copy 512 blocks of 6,904,320 useful bytes each. Host memory uses
aclrtMallocHost with a 6,905,856-byte stride. Allow about 3.30 GiB of pinned
host memory and 3.35 GiB of device memory plus runtime and framework overhead.
Each block has one H2D followed by 120 tensor writes into a disjoint
`[tensor][block]` layout. Only the 3,535,011,840 useful bytes count toward GB/s.

Each of four lanes owns one staging slot in bounce mode or two in pipeline
mode. Lane b mod 4 always runs on the same CPU thread. In pipeline mode the
next H2D is queued before the current scatter. The consumer waits for the
slot's ready event and reuse waits for its previous done event. All cases
drain one terminal event per block after the submitters finish.

Triton launches one program per tensor, adapted from the
[vLLM-Ascend byte-copy kernel](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/ops/triton/batch_memcpy.py).
The driver sets TASK_QUEUE_ENABLE=0 only in its test subprocesses so native
ACL events and Triton launches can share the same streams. Python callbacks
and stream selection are timed. JIT compilation and the one-time preparation
and upload of fixed device pointer tables are outside timing. Changing KV
destinations on every serving request would add metadata costs.

## Reading results

Each repeat runs in a fresh process. Each process runs a baseline and a
separately instrumented pass, each with 5 warmups and 20 timed rounds.
Verification reads every byte before warmup and after measurement. Input and
output are reseeded outside timing between warmup and measurement.

* `summary.csv` has one row per successful repeat. `means.csv` averages the
  three repeat rows for each complete case. Individual logs and round CSVs
  are in the same new `glm53-scatter-*` directory.
* GB/s uses useful bytes divided by mean baseline round time. Total, submit
  and final wait are separate baseline medians and need not sum exactly.
* CPU times sum CLOCK_THREAD_CPUTIME_ID across the submitting threads.
  They can exceed elapsed time. The maximum per-worker scatter wall time
  is the largest accumulated time inside the scatter calls on any submitter.
  Neither metric measures device execution time.
* Compare async-pipe-2t and -4t with async-pipe-1t for CPU scaling.
  Compare each Triton case with its corresponding async control.
  Compare triton-pipe with triton-bounce for the net pipeline benefit.
  Only a device timeline can establish actual H2D and kernel overlap.
