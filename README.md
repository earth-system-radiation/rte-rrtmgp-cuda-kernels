# CUDA kernels for RTE+RRTMGP

A CUDA implementation of the [RTE+RRTMGP](https://github.com/earth-system-radiation/rte-rrtmgp)
kernel API. rte-rrtmgp is built with its own CMake in `RTE_KERNEL_MODE=extern`, and
these kernels are plugged in, so the Fortran frontend, examples and tests run
unchanged on top of them.

All 45 bind(C) routines of `rte/kernels/api` and `rrtmgp/kernels/api` are
implemented, plus the two plain Fortran externals of the API
(`get_layer_number`, `interp_tlev_from_tlay`).

## Building

Requirements: rte-rrtmgp v1.10 (commit `c12cc19`) or later, CMake ≥ 3.19, the
NVIDIA HPC SDK (nvfortran with OpenACC, nvcc), and netCDF-Fortran for the tests.
The tests use the rrtmgp-data version that rte-rrtmgp pins (v1.9.3 for v1.10):
rte-rrtmgp downloads it, or pass a checkout with `-DRRTMGP_DATA=...`.

```sh
cmake -S path/to/rte-rrtmgp -B build \
      -DCMAKE_PROJECT_rte-rrtmgp_INCLUDE=$PWD/cmake/rte-rrtmgp-cuda-kernels.cmake \
      -DCMAKE_Fortran_COMPILER=nvfortran \
      -DCMAKE_Fortran_FLAGS="-O2 -acc=gpu -gpu=cc80" \
      -DCMAKE_CUDA_ARCHITECTURES=80 \
      -DRTE_BUILD_TESTING=ON
cmake --build build
ctest --test-dir build
```

`CMAKE_PROJECT_rte-rrtmgp_INCLUDE` makes CMake read
`cmake/rte-rrtmgp-cuda-kernels.cmake` right after rte-rrtmgp's `project()`.
That file sets `RTE_KERNEL_MODE=extern`, enables CUDA, and adds the CUDA sources
to rte-rrtmgp's kernel object libraries, so `librte` and `librrtmgp` contain the
CUDA kernels. All rte-rrtmgp options (`RTE_ENABLE_SP`, `RTE_BUILD_SHARED_LIBS`,
`RRTMGP_DATA`, ...) work as usual.

Options: `CMAKE_CUDA_ARCHITECTURES` (default `native`),
`RTE_RRTMGP_CUDA_DEBUG_SYNC=ON` to synchronize and check after every kernel, and
`RTE_RRTMGP_CUDA_OPENACC_FRONTEND` (detected from `CMAKE_Fortran_FLAGS`).

The DDQ gas optics kernels are not part of the extern API; rte-rrtmgp builds its
CPU version of them in extern mode. Because the DDQ frontend keeps its data on
the GPU with OpenACC, that combination produces zero fluxes, so with an OpenACC
frontend the plug-in substitutes rte-rrtmgp's OpenACC DDQ kernels.
The environment variable `RTE_RRTMGP_CUDA_SCRATCH_MB` (default 1024) bounds
the scratch memory of one solver call; larger problems are processed in chunks
of g-points.

## Tests

`ctest` runs rte-rrtmgp's complete test suite on the CUDA kernels, plus a
differential test from this repository (`tests/kernel_test.F90`). That test
calls every kernel with randomized inputs, built once against rte-rrtmgp's
Fortran CPU kernels (reference) and once against the CUDA kernels. It covers
options the upstream tests barely exercise: multi-angle and rescaled longwave
transport, Jacobians, broadband integration, diffuse boundary conditions, both
vertical orientations, sun-below-horizon columns, n-stream increments, subsets,
and run-time physical constants. Agreement is at machine precision, except in
the longwave two-stream source function: its formula (Toon et al. 1989) loses
about epsilon/tau to cancellation in nearly transparent layers, in any
implementation. The test therefore compares it at tau ≥ 1e-3.

Status (rte-rrtmgp v1.10, rrtmgp-data v1.9.3, NVHPC 25.3, CUDA 12.8, RTX A4500):
57/57 tests pass in double and in single precision, with the frontend built with
OpenACC and without it.

## Design

- **Data.** Arrays arrive as host addresses. If the OpenACC frontend has an
  array on the device it is used in place; otherwise it is copied in and out,
  following the `copyin`/`copyout` semantics of rte-rrtmgp's accel kernels.
  Arrays that a call doesn't use (decoys, switched-off options) are never
  touched. Without OpenACC every array is copied: correct, but slow.
- **Ordering.** All work is enqueued on the CUDA stream of the OpenACC
  synchronous queue, so it is ordered with the frontend's OpenACC work without
  extra synchronization.
- **Parallelization.** One thread per (column, layer, band) in gas optics, with
  the Fortran's loop over a band's g-points inside, so interpolation weights,
  Planck functions and minor-gas scaling are computed once per band. One thread
  per (column, g-point) in the solvers, sweeping through the vertical. The column
  index is fastest everywhere, so memory access is coalesced. 2D/3D launch grids
  avoid integer division in the kernels.
- **Determinism and accuracy.** No atomics: sums over g-points run in a fixed
  order with compensated summation. The shortwave solver is computed for unit
  incident flux and scaled once, so fluxes are linear in the incident flux to
  within one rounding (rte-rrtmgp checks this by changing the TSI: 4 ulp versus
  8 ulp for the accel kernels).
- **Memory.** The longwave solvers need no scratch memory in their default
  configuration; intermediate per-layer quantities are recomputed. On GPUs with
  slow double precision (`cudaDevAttrSingleToDoublePrecisionPerfRatio` > 4),
  the transmittance is kept from the downward sweep, in the not yet used upward
  flux array.
- **Logicals.** Fortran `logical(c_bool)` is read as "lowest bit set" and written
  with the compiler's value of `.true.` (nvfortran uses 0xFF), never as C++ `bool`.

## Performance

All-sky example, 4096 columns × 72 layers, double precision, fastest of 10
iterations on an RTX A4500. This consumer-class GPU is slow at double precision;
on A100/H100 the balance between computation and memory traffic differs.

|                             | CUDA kernels | rte-rrtmgp accel (OpenACC) |
|-----------------------------|-------------:|---------------------------:|
| longwave (256 g-points)     |      62 ms   |      67 ms                 |
| shortwave (224 g-points)    |      68 ms   |     119 ms                 |

Host–device transfers are identical to the accel build: data stays on the GPU.

## Source layout

| file | contents |
|------|----------|
| `src/rte_rrtmgp_cuda.h`, `src/rte_rrtmgp_cuda_runtime.cu` | types, device mapping, stream, scratch memory, launch helpers |
| `src/rte_solver.cu` | LW/SW solvers |
| `src/rte_optical_props.cu` | delta scaling, increments, subsets |
| `src/rte_fluxes_broadband.cu`, `src/rte_util_array.cu` | reductions, array initialization |
| `src/rte_gas_optics_utils.cu`, `src/rte_gas_optics_utils_shim.F90` | Planck function by wavenumber, layer number, level temperatures |
| `src/rrtmgp_gas_optics.cu`, `src/rrtmgp_cloud_optics.cu` | RRTMGP gas and cloud optics |
| `cmake/rte-rrtmgp-cuda-kernels.cmake` | the CMake plug-in |
| `tests/kernel_test.F90` | differential kernel test |
