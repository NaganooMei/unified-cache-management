# MemFabric A5 test adapter

Based on [Ascend/memfabric_hybrid at 004d9317](https://github.com/Ascend/memfabric_hybrid/tree/004d9317289fe99bd6bf13def0500b3fa3795ccc/src/hybm/csrc), under [Mulan PSL v2](LICENSE). Copyright notices are retained in the individual files.

- `dl_hal_api_def.h` and `hybm_task.h` are the upstream HAL and SQE definitions.
- `probe_hal.h` uses the signatures from `under_api/dl_hal_api.h` and resolves only required symbols at runtime. IPC authorizes only the importing peer.
- `hybm_stream.{h,cpp}` adapt `ts_engine/hybm_stream.*` to a standalone Ascend 950 process. They keep the internal stream, SQ and CQ allocation, 2,048-entry queue, one SQE per send, completion checks and queue backpressure. The probe removes unrelated dependencies, tracing and verbose SQE dumps, writes the task ID through the David member, counts driver submissions and queries, and propagates CQ query errors.
- `david.h` adapts `data_operation/host/hybm_data_op_sdma.cpp::InitG2GStreamTaskV2` to use the probe's internal stream. The benchmark applies the same two-sided coalescing rule as `BatchCopyG2G`. No external ACL stream is passed to this transfer path.
- `../../glm53_sweep_host.h` follows the Ascend 950 Host DDR allocation in `mm/hybm_vmm_based_segment.cpp`. It reserves a local VA, maps the Host allocation and grants device access. IPC uses a Fabric handle with a single peer on the same server. The experiment does not implement distributed GVA coordination, a network service, or the full MemCache stack.

These are isolated microbenchmarks using version-sensitive driver APIs. Each test is its own process. Missing symbols, queue errors, invalid mappings and readback mismatches are failures. No ACL fallback is allowed for a David or UB DMA timing.
