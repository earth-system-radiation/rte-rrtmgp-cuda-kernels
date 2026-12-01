// This code is part of the CUDA kernels for RTE+RRTMGP.
//
// Common infrastructure shared by all kernel files:
//   - the Float / Bool types matching mo_rte_kind (wp, wl),
//   - error checking,
//   - the CUDA stream all work is enqueued on,
//   - mapping of Fortran (host) arrays onto device memory with OpenACC
//     present-or-copy semantics,
//   - stream-ordered scratch allocations,
//   - small launch helpers.
//
// Calling convention: the Fortran API (rte-rrtmgp/*/kernels/api/*.F90) declares
// every kernel bind(C) without the VALUE attribute, so all arguments, including
// scalars, arrive as references. Arrays arrive as the *host* address of their
// first element. If the caller has the array on the device (an OpenACC data
// region), it is used in place. Otherwise it is copied in and/or out, exactly
// as the accel kernels' "copyin/copyout" clauses do.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <cuda_runtime.h>

#ifdef RTE_USE_SP
using Float = float;
#else
using Float = double;
#endif

// Fortran logical(c_bool). Never use C++ bool for these: nvfortran stores .true.
// as 0xFF and only looks at the lowest bit, so read with is_true() and write
// with fortran_logical().
using Bool = std::uint8_t;

#ifndef RTE_RRTMGP_CUDA_LOGICAL_TRUE
#define RTE_RRTMGP_CUDA_LOGICAL_TRUE 1
#endif

__host__ __device__ __forceinline__ bool is_true(const Bool b) { return (b & 1) != 0; }
__host__ __device__ __forceinline__ Bool fortran_logical(const bool b)
{
    return b ? Bool(RTE_RRTMGP_CUDA_LOGICAL_TRUE) : Bool(0);
}

namespace rrc
{
    // Numerical constants, matching the Fortran intrinsics on wp.
    #ifdef RTE_USE_SP
    constexpr Float epsilon = FLT_EPSILON; // epsilon(1._wp)
    constexpr Float tiny    = FLT_MIN;     // tiny(1._wp)
    #else
    constexpr Float epsilon = DBL_EPSILON;
    constexpr Float tiny    = DBL_MIN;
    #endif
    constexpr Float pi = Float(3.141592653589793238462643383279502884);

    // Error handling: a failing CUDA call aborts with a message; there is no way
    // to report errors back through the Fortran kernel API.
    [[noreturn]] void fail(const char* what, const char* file, int line);
    void check(cudaError_t err, const char* file, int line);

    #define RRC_CHECK(call) ::rrc::check((call), __FILE__, __LINE__)
    #define RRC_CHECK_LAUNCH() ::rrc::check_launch(__FILE__, __LINE__)
    void check_launch(const char* file, int line);

    // The stream of the OpenACC synchronous queue: all kernels, copies and
    // scratch allocations go here, so they are ordered with the OpenACC work of
    // the Fortran frontend without explicit synchronization.
    cudaStream_t stream();

    // True on GPUs with low double-precision throughput (most non-HPC GPUs),
    // where some kernels store intermediate results rather than recompute them.
    bool fp64_is_slow();

    // ---------------------------------------------------------------------
    // Mapping of a host array onto the device.
    //   in:    present ? use : copy in,  delete on exit
    //   out:   present ? use : create,   copy out on exit
    //   inout: present ? use : copy in,  copy out on exit
    // Arrays the kernel won't touch (decoys, flags switched off) should be mapped
    // with active=false; they then cost nothing and map to nullptr.
    // ---------------------------------------------------------------------
    enum class Intent { in, out, inout };

    class Mapping
    {
        public:
            Mapping(const void* host, std::size_t bytes, Intent intent, bool active);
            ~Mapping();
            Mapping(const Mapping&) = delete;
            Mapping& operator=(const Mapping&) = delete;

            void* device() const { return dev_; }

        private:
            void* host_;
            void* dev_;
            std::size_t bytes_;
            Intent intent_;
            bool created_; // true if we allocated the device copy ourselves
    };

    template<typename T>
    class Dev
    {
        public:
            Dev(T* host, std::size_t n, Intent intent, bool active=true) :
                m_(host, n*sizeof(T), intent, active) {}
            T* get() const { return static_cast<T*>(m_.device()); }
            operator T*() const { return get(); }
        private:
            Mapping m_;
    };

    // Convenience factories, so call sites read like the Fortran intents.
    template<typename T> Dev<const T> in   (const T* p, std::size_t n, bool active=true) { return Dev<const T>(p, n, Intent::in,    active); }
    template<typename T> Dev<T>       out  (T* p,       std::size_t n, bool active=true) { return Dev<T>      (p, n, Intent::out,   active); }
    template<typename T> Dev<T>       inout(T* p,       std::size_t n, bool active=true) { return Dev<T>      (p, n, Intent::inout, active); }

    // ---------------------------------------------------------------------
    // Stream-ordered scratch memory, freed when it goes out of scope.
    // ---------------------------------------------------------------------
    void* scratch_alloc(std::size_t bytes);
    void  scratch_free(void* ptr);

    template<typename T>
    class Scratch
    {
        public:
            explicit Scratch(std::size_t n) :
                ptr_(n > 0 ? static_cast<T*>(scratch_alloc(n*sizeof(T))) : nullptr) {}
            ~Scratch() { if (ptr_) scratch_free(ptr_); }
            Scratch(const Scratch&) = delete;
            Scratch& operator=(const Scratch&) = delete;
            T* get() const { return ptr_; }
            operator T*() const { return ptr_; }
        private:
            T* ptr_;
    };

    // Upper bound on scratch memory a single kernel call may use for arrays
    // that scale with the number of g-points; larger problems are processed in
    // chunks of g-points. Default 1 GiB, override with the environment variable
    // RTE_RRTMGP_CUDA_SCRATCH_MB.
    std::size_t scratch_budget();

    // Number of g-points per chunk such that chunk*bytes_per_gpt <= budget.
    int gpt_chunk(int ngpt, std::size_t bytes_per_gpt);

    // ---------------------------------------------------------------------
    // Compensated (Kahan) summation, used for all sums over g-points. A plain
    // sequential sum over ~250 g-points accumulates several ulps of rounding
    // error; this keeps it at about one ulp, independent of the number of
    // terms, while staying deterministic. (nvcc does not reassociate
    // floating-point arithmetic, so the compensation is not optimized away.)
    // ---------------------------------------------------------------------
    struct Kahan_sum
    {
        Float sum, comp;
        __host__ __device__ explicit Kahan_sum(const Float init=Float(0)) : sum(init), comp(Float(0)) {}
        __host__ __device__ Kahan_sum& operator+=(const Float x)
        {
            const Float y = x - comp;
            const Float t = sum + y;
            comp = (t - sum) - y;
            sum = t;
            return *this;
        }
        __host__ __device__ Float value() const { return sum; }
    };

    // ---------------------------------------------------------------------
    // Launch helpers.
    // ---------------------------------------------------------------------
    constexpr int block_1d = 256;

    inline unsigned int grid_1d(const std::size_t n, const int block=block_1d)
    {
        const std::size_t g = (n + block - 1) / block;
        // Kernels use grid-stride loops, so the grid may be capped.
        return static_cast<unsigned int>(g < 65535u*64u ? (g > 0 ? g : 1) : 65535u*64u);
    }

    inline std::size_t sz(const int a) { return a > 0 ? static_cast<std::size_t>(a) : 0; }

    // 2D/3D launches: x is the fast (contiguous, usually column) index, y and z
    // the slow ones (layer, g-point, band, ...). Using grid dimensions instead
    // of a flat index avoids 64-bit integer division in the kernels, which the
    // GPU emulates in software. Blocks have 128 threads; when nx is small the
    // block is narrower in x and spans several y indices, so few threads idle.
    // Kernels loop with RRC_FOR_2D/RRC_FOR_3D, so the grid may be capped at the
    // hardware limits.
    struct Launch { dim3 grid, block; };

    inline Launch launch_3d(const int nx, const int ny, const int nz)
    {
        constexpr int threads = 128;
        int bx = nx >= threads ? threads : ((nx + 31)/32)*32;
        if (bx < 32) bx = 32;
        const int by = threads/bx;
        auto cdiv = [](const int a, const int b) { return a > 0 ? (a + b - 1)/b : 1; };
        auto cap  = [](const int a) { return static_cast<unsigned int>(a < 65535 ? a : 65535); };
        Launch l;
        l.block = dim3(bx, by, 1);
        l.grid  = dim3(static_cast<unsigned int>(cdiv(nx, bx)), cap(cdiv(ny, by)), cap(nz > 0 ? nz : 1));
        return l;
    }

    inline Launch launch_2d(const int nx, const int ny) { return launch_3d(nx, ny, 1); }
}

#define RRC_LAUNCH_2D(nx, ny)     ::rrc::launch_2d((nx), (ny)).grid, ::rrc::launch_2d((nx), (ny)).block
#define RRC_LAUNCH_3D(nx, ny, nz) ::rrc::launch_3d((nx), (ny), (nz)).grid, ::rrc::launch_3d((nx), (ny), (nz)).block

// Grid-stride loop over a flat index range (no index arithmetic inside).
#define RRC_FOR_EACH(idx, n) \
    for (std::size_t idx = blockIdx.x*std::size_t(blockDim.x) + threadIdx.x; \
         idx < (n); idx += std::size_t(blockDim.x)*gridDim.x)

#define RRC_FOR_2D(ix, nx, iy, ny) \
    for (int iy = blockIdx.y*blockDim.y + threadIdx.y; iy < (ny); iy += blockDim.y*gridDim.y) \
        for (int ix = blockIdx.x*blockDim.x + threadIdx.x; ix < (nx); ix += blockDim.x*gridDim.x)

#define RRC_FOR_3D(ix, nx, iy, ny, iz, nz) \
    for (int iz = blockIdx.z; iz < (nz); iz += gridDim.z) \
        RRC_FOR_2D(ix, nx, iy, ny)
