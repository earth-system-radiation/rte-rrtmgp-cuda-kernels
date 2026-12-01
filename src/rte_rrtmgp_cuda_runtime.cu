// This code is part of the CUDA kernels for RTE+RRTMGP.
//
// Runtime support: error checking, stream selection, host->device mapping and
// scratch memory. See rte_rrtmgp_cuda.h.
#include "rte_rrtmgp_cuda.h"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <mutex>

// OpenACC runtime (NVHPC). Declared here rather than via <openacc.h> so that the
// CUDA sources compile with plain nvcc. The symbols are weak, so the kernels
// also work when the Fortran frontend is not built with OpenACC: arrays are then
// always copied through plain CUDA allocations (see have_openacc()).
extern "C"
{
    void* acc_copyin(void* hostptr, unsigned long long bytes) __attribute__((weak));
    void* acc_create(void* hostptr, unsigned long long bytes) __attribute__((weak));
    void  acc_copyout(void* hostptr, unsigned long long bytes) __attribute__((weak));
    void  acc_delete(void* hostptr, unsigned long long bytes) __attribute__((weak));
    void* acc_deviceptr(void* hostptr) __attribute__((weak));
    int   acc_is_present(void* hostptr, unsigned long long bytes) __attribute__((weak));
    void* acc_get_cuda_stream(long long async) __attribute__((weak));
    int   acc_get_num_devices(int device_type) __attribute__((weak));
}

namespace
{
    // NVHPC's values of acc_async_sync and acc_device_nvidia.
    constexpr long long acc_async_sync_nvhpc = -1;
    constexpr int acc_device_nvidia_nvhpc = 4;

    // True if the program runs with an OpenACC runtime that manages NVIDIA GPU
    // memory. The NVHPC C runtime (libnvc) exports host-only stubs of the
    // OpenACC API even when nothing is compiled with -acc; those report every
    // host array as present and return host addresses, so the symbols alone
    // are not enough: the runtime must also see a GPU.
    bool have_openacc()
    {
        static const bool have = []()
        {
            if (!(acc_copyin && acc_create && acc_copyout && acc_delete && acc_deviceptr &&
                  acc_is_present && acc_get_cuda_stream && acc_get_num_devices))
                return false;
            return acc_get_num_devices(acc_device_nvidia_nvhpc) > 0;
        }();
        return have;
    }

    void init_mempool()
    {
        // Keep freed scratch memory in the pool instead of returning it to the
        // driver after every synchronization; kernels are called repeatedly with
        // the same sizes.
        int device;
        RRC_CHECK(cudaGetDevice(&device));
        cudaMemPool_t pool;
        RRC_CHECK(cudaDeviceGetDefaultMemPool(&pool, device));
        std::uint64_t threshold = UINT64_MAX;
        RRC_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
    }
}

namespace rrc
{
    void fail(const char* what, const char* file, int line)
    {
        std::fprintf(stderr, "rte-rrtmgp-cuda: %s (%s:%d)\n", what, file, line);
        std::fflush(stderr);
        std::abort();
    }

    void check(cudaError_t err, const char* file, int line)
    {
        if (err != cudaSuccess)
            fail(cudaGetErrorString(err), file, line);
    }

    void check_launch(const char* file, int line)
    {
        check(cudaGetLastError(), file, line);
        #ifdef RTE_RRTMGP_CUDA_DEBUG_SYNC
        check(cudaStreamSynchronize(stream()), file, line);
        #endif
    }

    cudaStream_t stream()
    {
        if (have_openacc())
            return static_cast<cudaStream_t>(acc_get_cuda_stream(acc_async_sync_nvhpc));
        return cudaStreamLegacy;
    }

    bool fp64_is_slow()
    {
        static const bool slow = []()
        {
            int device, ratio = 1;
            RRC_CHECK(cudaGetDevice(&device));
            RRC_CHECK(cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, device));
            return ratio > 4; // HPC GPUs: 2; consumer and workstation GPUs: 32 or 64
        }();
        return slow;
    }

    Mapping::Mapping(const void* host, std::size_t bytes, Intent intent, bool active) :
        host_(const_cast<void*>(host)), dev_(nullptr), bytes_(bytes), intent_(intent), created_(false)
    {
        if (!active || host_ == nullptr || bytes_ == 0)
        {
            host_ = nullptr;
            return;
        }

        if (have_openacc())
        {
            if (acc_is_present(host_, bytes_))
            {
                dev_ = acc_deviceptr(host_);
            }
            else
            {
                created_ = true;
                dev_ = (intent_ == Intent::out) ? acc_create(host_, bytes_) : acc_copyin(host_, bytes_);
            }
        }
        else
        {
            created_ = true;
            dev_ = scratch_alloc(bytes_);
            if (intent_ != Intent::out)
                RRC_CHECK(cudaMemcpyAsync(dev_, host_, bytes_, cudaMemcpyHostToDevice, stream()));
        }

        if (dev_ == nullptr)
            fail("could not map host array to the device", __FILE__, __LINE__);
    }

    Mapping::~Mapping()
    {
        if (!created_)
            return;

        // We own this device copy: the kernels using it must be finished
        // before it is copied back or released.
        RRC_CHECK(cudaStreamSynchronize(stream()));

        if (have_openacc())
        {
            if (intent_ == Intent::in)
                acc_delete(host_, bytes_);
            else
                acc_copyout(host_, bytes_);
        }
        else
        {
            if (intent_ != Intent::in)
                RRC_CHECK(cudaMemcpyAsync(host_, dev_, bytes_, cudaMemcpyDeviceToHost, stream()));
            scratch_free(dev_);
            RRC_CHECK(cudaStreamSynchronize(stream()));
        }
    }

    void* scratch_alloc(std::size_t bytes)
    {
        static std::once_flag flag;
        std::call_once(flag, init_mempool);

        void* ptr = nullptr;
        RRC_CHECK(cudaMallocAsync(&ptr, bytes, stream()));
        return ptr;
    }

    void scratch_free(void* ptr)
    {
        RRC_CHECK(cudaFreeAsync(ptr, stream()));
    }

    std::size_t scratch_budget()
    {
        static const std::size_t budget = []()
        {
            std::size_t mb = 1024;
            if (const char* env = std::getenv("RTE_RRTMGP_CUDA_SCRATCH_MB"))
            {
                const long long v = std::atoll(env);
                if (v > 0)
                    mb = static_cast<std::size_t>(v);
            }
            return mb*1024*1024;
        }();
        return budget;
    }

    int gpt_chunk(int ngpt, std::size_t bytes_per_gpt)
    {
        if (ngpt <= 0)
            return 1;
        if (bytes_per_gpt == 0)
            return ngpt;
        const std::size_t n = scratch_budget() / bytes_per_gpt;
        if (n < 1)
            return 1;
        return n < static_cast<std::size_t>(ngpt) ? static_cast<int>(n) : ngpt;
    }
}
