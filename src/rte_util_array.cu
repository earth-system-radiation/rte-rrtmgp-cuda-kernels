// This code is part of the CUDA kernels for RTE+RRTMGP.
//
// Array initialization: implements rte/kernels/api/mo_rte_util_array.F90
//   zero_array_[1-4]D, set_to_scalar_[1-4]D
#include "rte_rrtmgp_cuda.h"

namespace
{
    __global__ void fill_kernel(const std::size_t n, const Float value, Float* __restrict__ array)
    {
        RRC_FOR_EACH(i, n)
            array[i] = value;
    }

    void fill(const std::size_t n, Float* array, const Float value)
    {
        if (n == 0)
            return;
        auto a = rrc::out(array, n);
        fill_kernel<<<rrc::grid_1d(n), rrc::block_1d, 0, rrc::stream()>>>(n, value, a);
        RRC_CHECK_LAUNCH();
    }

    using rrc::sz;
}

extern "C"
{
    void set_to_scalar_1D(const int& ni, Float* array, const Float& value)
    { fill(sz(ni), array, value); }

    void set_to_scalar_2D(const int& ni, const int& nj, Float* array, const Float& value)
    { fill(sz(ni)*sz(nj), array, value); }

    void set_to_scalar_3D(const int& ni, const int& nj, const int& nk, Float* array, const Float& value)
    { fill(sz(ni)*sz(nj)*sz(nk), array, value); }

    void set_to_scalar_4D(const int& ni, const int& nj, const int& nk, const int& nl, Float* array, const Float& value)
    { fill(sz(ni)*sz(nj)*sz(nk)*sz(nl), array, value); }

    void zero_array_1D(const int& ni, Float* array)
    { fill(sz(ni), array, Float(0)); }

    void zero_array_2D(const int& ni, const int& nj, Float* array)
    { fill(sz(ni)*sz(nj), array, Float(0)); }

    void zero_array_3D(const int& ni, const int& nj, const int& nk, Float* array)
    { fill(sz(ni)*sz(nj)*sz(nk), array, Float(0)); }

    void zero_array_4D(const int& ni, const int& nj, const int& nk, const int& nl, Float* array)
    { fill(sz(ni)*sz(nj)*sz(nk)*sz(nl), array, Float(0)); }
}
