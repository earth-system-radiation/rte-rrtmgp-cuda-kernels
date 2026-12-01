# Running rte-rrtmgp on the CUDA kernels

rte-rrtmgp separates its frontend (the Fortran classes you call) from its
kernels (the number crunching). This repository provides CUDA kernels that can
replace rte-rrtmgp's own. Your code does not change: you rebuild rte-rrtmgp
with one extra CMake option and link it as before.

## What you need

- rte-rrtmgp v1.10 or later
- The NVIDIA HPC SDK (nvfortran and nvcc) and an NVIDIA GPU
- CMake 3.19 or later
- A copy of this repository

## Build rte-rrtmgp with the CUDA kernels

Configure rte-rrtmgp as usual, and add `CMAKE_PROJECT_rte-rrtmgp_INCLUDE`
pointing to `cmake/rte-rrtmgp-cuda-kernels.cmake` in this repository:

```sh
cmake -S rte-rrtmgp -B build \
      -DCMAKE_PROJECT_rte-rrtmgp_INCLUDE=/path/to/rte-rrtmgp-cuda-kernels/cmake/rte-rrtmgp-cuda-kernels.cmake \
      -DCMAKE_Fortran_COMPILER=nvfortran \
      -DCMAKE_Fortran_FLAGS="-O2 -acc=gpu -gpu=cc80" \
      -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build
cmake --install build --prefix /where/you/want/it
```

This sets `RTE_KERNEL_MODE=extern` for you; do not set it to anything else. All
other rte-rrtmgp options work as usual, for example `-DRTE_ENABLE_SP=ON` for
single precision. Set the GPU architecture to match your GPU (`80` for A100,
`90` for H100); without `CMAKE_CUDA_ARCHITECTURES` the GPU of the build machine
is used.

## Use it

Link your model against the installed `rte` and `rrtmgp` libraries exactly as
before; the CUDA kernels are inside them.

Compile your own code with OpenACC (`-acc`) and keep your rte-rrtmgp data on
the GPU (`!$acc data` regions around the radiation calls), as you would for
rte-rrtmgp's OpenACC kernels. The CUDA kernels then work on that data in place.
Without OpenACC the kernels still give correct results, but every array is
copied to the GPU and back on every call, which is slow.

## Check that it works

Add `-DRTE_BUILD_TESTING=ON` (requires netCDF-Fortran and Python with numpy,
xarray and netCDF4) and run

```sh
ctest --test-dir build
```

This runs rte-rrtmgp's complete test suite on the CUDA kernels, and compares
every kernel with rte-rrtmgp's CPU kernels.

## Good to know

- Results agree with rte-rrtmgp's own kernels to within rounding, and are
  bit-for-bit reproducible from run to run.
- The kernels use the CUDA stream of OpenACC's default queue, so they are
  ordered with your OpenACC work without extra synchronization.
- One solver call may use up to 1 GiB of scratch GPU memory; set the environment
  variable `RTE_RRTMGP_CUDA_SCRATCH_MB` to change that limit. Larger problems are
  processed in parts, not refused.
- The DDQ gas optics has no CUDA kernels; with an OpenACC build, rte-rrtmgp's
  OpenACC version is used automatically.

See [README.md](README.md) for the design and for developing the kernels.

## Performance

Fastest of 10 iterations of rte-rrtmgp's all-sky example (gas, cloud and aerosol
optics plus the solver), 72 layers, rte-rrtmgp v1.10. "OpenACC" is rte-rrtmgp's
own `RTE_KERNEL_MODE=accel` build with the same compiler and flags. Times are in
milliseconds, as reported by the example (1 ms resolution); speed-up is
OpenACC time / CUDA time.

| Precision | Columns | Band | OpenACC (ms) | CUDA (ms) | Speed-up |
|-----------|--------:|------|-------------:|----------:|---------:|
| double    |    1024 | LW   |           18 |        15 |     1.2× |
| double    |    1024 | SW   |           30 |        22 |     1.4× |
| double    |    4096 | LW   |           66 |        62 |     1.1× |
| double    |    4096 | SW   |          117 |        62 |     1.9× |
| single    |    1024 | LW   |            7 |         5 |     1.4× |
| single    |    1024 | SW   |            8 |         9 |     0.9× |
| single    |    4096 | LW   |           26 |        19 |     1.4× |
| single    |    4096 | SW   |           31 |        30 |     1.0× |

Measured on an NVIDIA RTX A4500 with NVHPC 25.3 (CUDA 12.8). This GPU computes
in double precision at 1/32 of its single-precision rate, unlike data-centre
GPUs such as the A100 and H100; expect different numbers there.
