# Test environment (affected machine)

Captured 2026-07-11 from the machine all `5070-*` evidence files were produced on.

| Component | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 (Blackwell), PCI device `0x2F04`, 12,227 MiB VRAM |
| NVIDIA driver | 610.62 (`nvidia-smi`; KMD 610.62, CUDA UMD 13.3, WDDM) |
| D3D12 driver version | 32.0.16.1062 (`chrome://gpu` DRIVER_VERSION) |
| OS | Windows 11, build NT 10.0.26200.8655 (kernel32 10.0.26100.8521) |
| Browser | Chrome 150.0.7871.101, stable channel, no flags (`--flag-switches-begin --flag-switches-end` empty) |
| WebGPU backend | Dawn D3D12 on the discrete GPU (D3D 12.2 feature level) |
| Shader toolchain | Dawn toggles `use_dxc` and `d3d12_use_hlsl_2021` enabled, so the compile path is Tint WGSL to HLSL 2021 to DXC to DXIL to the NVIDIA driver |
| WebGPU adapter | `vendor nvidia, architecture blackwell, subgroupMinSize 32, subgroupMaxSize 128`; features include `subgroups`, `shader-f16`, `timestamp-query` |
| Display stack | ANGLE D3D11 for WebGL (irrelevant to WebGPU, listed for completeness) |

Control machine (all `m1-*` files): Apple M1, 16 GB, macOS, Chrome 149.0.0.0, Metal
backend, adapter `subgroupMinSize 32, subgroupMaxSize 32`.

The full `chrome://gpu` dump and `nvidia-smi` output are preserved in the project
records and can be provided on request.
