/*
** Copyright 2024,2025 INRIA
**
** Contributors :
** Thierry Gautier, thierry.gautier@inrialpes.fr
** Romain PEREIRA, romain.pereira@inria.fr + rpereira@anl.gov
**
** This software is a computer program whose purpose is to execute
** blas subroutines on multi-GPUs system.
**
** This software is governed by the CeCILL-C license under French law and
** abiding by the rules of distribution of free software.  You can  use,
** modify and/ or redistribute the software under the terms of the CeCILL-C
** license as circulated by CEA, CNRS and INRIA at the following URL
** "http://www.cecill.info".

** As a counterpart to the access to the source code and  rights to copy,
** modify and redistribute granted by the license, users are provided only
** with a limited warranty  and the software's author,  the holder of the
** economic rights,  and the successive licensors  have only  limited
** liability.

** In this respect, the user's attention is drawn to the risks associated
** with loading,  using,  modifying and/or developing or reproducing the
** software by the user in light of its specific status of free software,
** that may mean  that it is complicated to manipulate,  and  that  also
** therefore means  that it is reserved for developers  and  experienced
** professionals having in-depth computer knowledge. Users are therefore
** encouraged to load and test the software's suitability as regards their
** requirements in conditions enabling the security of their systems and/or
** data to be ensured and,  more generally, to use and operate it in the
** same conditions as regards security.

** The fact that you are presently reading this means that you have had
** knowledge of the CeCILL-C license and that you accept its terms.
**/

/**
 *
 * @file £copyscale.cu
 *
 * @copyright ???
 *
 ***
 *
 * @brief £copyscale cuda kernels and wrappers
 *
 * @version 1.0.0
 * @comment ...
 * @author Pierre-Etienne Polet
 * @date 2024-01-24
 * @precisions normal z -> s d c
 */
#include <stdio.h>

#include <cooperative_groups.h>
#include <cuComplex.h>

# define PRECISION_£

# define MIN(X, Y) (((X) < (Y)) ? (X) : (Y))

__global__ void kernel_£copyscale_1x1( 
		int m, int n, int should_copy, 
		const CU_TYPE* D, int ldd, 
		CU_TYPE* L, int ldl,
		CU_TYPE* U, int ldu )
{	// Expect squared Blocks
	extern __shared__ CU_TYPE shm_ptr[];
	CU_TYPE* shm_L = shm_ptr;
	CU_TYPE* shm_X = shm_ptr + blockDim.x * blockDim.y;
	cooperative_groups::thread_block block_group = cooperative_groups::this_thread_block();

	int idx_x = blockDim.x * blockIdx.x + threadIdx.x;
	int idx_y = blockDim.y * blockIdx.y + threadIdx.y;

	int col_count = MIN( blockDim.x * (blockIdx.x + 1), n ) - blockDim.x * blockIdx.x;
	int row_count = MIN( blockDim.y * (blockIdx.y + 1), m ) - blockDim.y * blockIdx.y;

	// Load L in shared
	if( threadIdx.x < col_count && threadIdx.y < row_count )
	{ // TODO deal with bank conflict (cf nvidia blog)
		size_t s_pos = threadIdx.x + threadIdx.y * blockDim.x;
		size_t l_pos = idx_x + idx_y * ldl;
		shm_L[ s_pos ] = L[ l_pos ];
	}
	block_group.sync(); // Wait L loaded in shared

	// Transpose in U
	if( should_copy && threadIdx.x < row_count && threadIdx.y < col_count )
	{
		size_t pos_block_u = (blockDim.x * blockIdx.x) * ldu + (blockDim.y * blockIdx.y);
		size_t s_pos = threadIdx.x * blockDim.x + threadIdx.y;
		size_t u_pos = pos_block_u + threadIdx.x + threadIdx.y * ldu;

		U[ u_pos ] = shm_L[ s_pos ];
	}

	// Update L
	if( threadIdx.y == 0 && idx_x < n )
	{
		CU_TYPE Dxx = D[ idx_x + idx_x * ldd ];
		CU_TYPE X;
#if defined(PRECISION_s) || defined(PRECISION_d)
		X = 1/Dxx;
#elif defined(PRECISION_c) || defined(PRECISION_z)
		X.x = +Dxx.x / ( Dxx.x*Dxx.x + Dxx.y*Dxx.y );
		X.y = -Dxx.y / ( Dxx.x*Dxx.x + Dxx.y*Dxx.y );
#else
# error "Unknown precision"
#endif
		shm_X[threadIdx.x] = X;
	}
	block_group.sync(); // Wait D loaded in shared

	if( threadIdx.x < col_count && threadIdx.y < row_count )
	{
		CU_TYPE V = shm_L[ threadIdx.x + threadIdx.y * blockDim.x ];
		CU_TYPE	X = shm_X[ threadIdx.x ];
		CU_TYPE ret;

#if defined(PRECISION_s) || defined(PRECISION_d)
		ret = V * X;
#elif defined(PRECISION_c) || defined(PRECISION_z)
		ret.x = V.x * X.x - V.y * X.y;
		ret.y = V.x * X.y + V.y * X.x;
#else
# error "Unknown precision"
#endif
		L[ idx_x + idx_y * ldl ] = ret;
	}
}

__global__ void kernel_£copyscale_1x1_check( 
		int m, int n, int should_copy, 
		const CU_TYPE* D, int ldd, 
		CU_TYPE* L, int ldl,
		CU_TYPE* U, int ldu,
    double uu, int offset_pivot_id, int* max_valid_pivot )
{	// Expect squared Blocks
	extern __shared__ CU_TYPE shm_ptr[];
	CU_TYPE* shm_L = shm_ptr;
	CU_TYPE* shm_X = shm_ptr + blockDim.x * blockDim.y;
	cooperative_groups::thread_block block_group = cooperative_groups::this_thread_block();

	int idx_x = blockDim.x * blockIdx.x + threadIdx.x;
	int idx_y = blockDim.y * blockIdx.y + threadIdx.y;

	int col_count = MIN( blockDim.x * (blockIdx.x + 1), n ) - blockDim.x * blockIdx.x;
	int row_count = MIN( blockDim.y * (blockIdx.y + 1), m ) - blockDim.y * blockIdx.y;

	// Load L in shared
	if( threadIdx.x < col_count && threadIdx.y < row_count )
	{ // TODO deal with bank conflict (cf nvidia blog)
		size_t s_pos = threadIdx.x + threadIdx.y * blockDim.x;
		size_t l_pos = idx_x + idx_y * ldl;
		shm_L[ s_pos ] = L[ l_pos ];
	}
	block_group.sync(); // Wait L loaded in shared

	// Transpose in U
	if( should_copy && threadIdx.x < row_count && threadIdx.y < col_count )
	{
		size_t pos_block_u = (blockDim.x * blockIdx.x) * ldu + (blockDim.y * blockIdx.y);
		size_t s_pos = threadIdx.x * blockDim.x + threadIdx.y;
		size_t u_pos = pos_block_u + threadIdx.x + threadIdx.y * ldu;

		U[ u_pos ] = shm_L[ s_pos ];
	}

	// Update L
	if( threadIdx.y == 0 && idx_x < n )
	{
		CU_TYPE Dxx = D[ idx_x + idx_x * ldd ];
		CU_TYPE X;
#if defined(PRECISION_s) || defined(PRECISION_d)
		X = 1/Dxx;
#elif defined(PRECISION_c) || defined(PRECISION_z)
		X.x = +Dxx.x / ( Dxx.x*Dxx.x + Dxx.y*Dxx.y );
		X.y = -Dxx.y / ( Dxx.x*Dxx.x + Dxx.y*Dxx.y );
#else
# error "Unknown precision"
#endif
		shm_X[threadIdx.x] = X;
	}
	block_group.sync(); // Wait D loaded in shared

	if( threadIdx.x < col_count && threadIdx.y < row_count )
	{
		CU_TYPE V = shm_L[ threadIdx.x + threadIdx.y * blockDim.x ];
		CU_TYPE	X = shm_X[ threadIdx.x ];
		CU_TYPE ret;

    double abs_ret;
#if defined(PRECISION_s) || defined(PRECISION_d)
		ret = V * X;
    abs_ret = abs( ret );
#elif defined(PRECISION_c) || defined(PRECISION_z)
		ret.x = V.x * X.x - V.y * X.y;
		ret.y = V.x * X.y + V.y * X.x;
    abs_ret = sqrt( ret.x * ret.x + ret.y * ret.y );
#else
# error "Unknown precision"
#endif
    if( abs_ret > uu )
    {
      atomicMin( max_valid_pivot, idx_x + offset_pivot_id );
    }

		L[ idx_x + idx_y * ldl ] = ret;
	}
}

// Define fuctions as extern C so they can be linked with a C linker
extern "C"
int
cuda_£copyscale(
	cudaStream_t cuda_queue,
    int m, int n,
    int should_copy, int* IW,
	const CU_TYPE * D, int ldd,
          CU_TYPE * L, int ldl,
          CU_TYPE * U, int ldu
) {

	/* First setup:
	 *	- Bloc of size 32x32 (1024 threads)
	 *	- Each block work on a 32x32 submatrice of L
	 *	- Load L in shared
	 *	- Compute D-1 in shared
	 *	- ...
	 */

	dim3 T = { (unsigned int) n, (unsigned int) m, 1 }; // How many threads we need
	dim3 B = { 32, 32, 1 }; // Bloc shape
	dim3 G = { (T.x + B.x - 1)/B.x,  (T.y + B.y - 1)/B.y, (T.z + B.z - 1)/B.z }; // Grid

	// We will store L and D-1 (as a vector)
	int element_in_shared = B.x*B.y + 1*B.x;
	size_t shared_size = sizeof(CU_TYPE) * element_in_shared; // ~16ko, all cuda GPU have 48ko available
	//printf("Start copyscale %d %d \n", m, n);
	kernel_£copyscale_1x1<<<G,B,shared_size,cuda_queue>>>( m, n, should_copy, D, ldd, L, ldl, U, ldu );
	//printf("End copyscale\n");

    // TODO : return errors
    return 0;
}

extern "C"
int
cuda_£copyscale_check(
	cudaStream_t cuda_queue,
    int m, int n,
    int should_copy, int* IW,
	const CU_TYPE * D, int ldd,
          CU_TYPE * L, int ldl,
          CU_TYPE * U, int ldu,
    double uu, int offset_pivot_id, int* max_valid_pivot
) {
	dim3 T = { (unsigned int) n, (unsigned int) m, 1 }; // How many threads we need
	dim3 B = { 32, 32, 1 }; // Bloc shape
	dim3 G = { (T.x + B.x - 1)/B.x,  (T.y + B.y - 1)/B.y, (T.z + B.z - 1)/B.z }; // Grid

	// We will store L and D-1 (as a vector)
	int element_in_shared = B.x*B.y + 1*B.x;
	size_t shared_size = sizeof(CU_TYPE) * element_in_shared; // ~16ko, all cuda GPU have 48ko available
	kernel_£copyscale_1x1_check<<<G,B,shared_size,cuda_queue>>>( m, n, should_copy, D, ldd, L, ldl, U, ldu, uu, offset_pivot_id, max_valid_pivot );
  return 0;
}


