/**
 *
 * @file zcopyscale.cu
 *
 * @copyright ???
 *
 ***
 *
 * @brief zcopyscale cuda kernels and wrappers
 *
 * @version 1.0.0
 * @comment ...
 * @author Pierre-Etienne Polet
 * @date 2024-01-24
 * @precisions normal z -> s d c
 */
#include <cooperative_groups.h>
#include <cuComplex.h>
#include <stdbool.h>
#include <stdio.h>

#include<ztask_internal.h>
#include <cublas_v2.h>

// Define fuctions as extern C so they can be linked with a C linker
extern "C" {
void cuda_zcopyscale ( cudaStream_t, size_t, size_t, bool, bool, int*,
								const cuDoubleComplex*, size_t, cuDoubleComplex*, size_t, cuDoubleComplex*, size_t );

void cuda_zcopyscale_check( 
	cudaStream_t cuda_stream, size_t m, size_t n, bool should_copy,
	const cuDoubleComplex* D, size_t ldd,
	cuDoubleComplex* L, size_t ldl,
	cuDoubleComplex* U, size_t ldu,
  double uu, int offset_pivot_id, int* max_valid_pivot );

void cuda_zcopyscale2( cudaStream_t, size_t, size_t, bool, bool, int*,
								const cuDoubleComplex*, size_t, const cuDoubleComplex*, size_t, const cuDoubleComplex*, size_t,
								cuDoubleComplex*, size_t, cuDoubleComplex*, size_t, cuDoubleComplex*, size_t, cuDoubleComplex*, size_t );
}

__global__ void kernel_zcopyscale_2x2(
		int m, int n, bool should_copy, int* IW, bool has_prev,
		const cuDoubleComplex* D, size_t ldd,
		      cuDoubleComplex* L, size_t ldl,
		      cuDoubleComplex* U, size_t ldu )
{ // Expect squared blocks for the transpose
	extern __shared__ cuDoubleComplex shm_ptr[];
	cuDoubleComplex* shm_L = shm_ptr;
	cooperative_groups::thread_block block_group = cooperative_groups::this_thread_block();

	int fr = blockDim.y * blockIdx.y;
  int lr = min( blockDim.y * (blockIdx.y+1), m ) - 1;
	int fc = blockDim.x * blockIdx.x;
  int lc = min( blockDim.x * (blockIdx.x+1), n ) - 1;
	if( IW[lc] <= 0 )
	{ // We have to handle the next col because of 2x2
		lc++;
	}
	if( (blockIdx.x == 0 && has_prev) || (blockIdx.x > 0 && IW[fc-1] <= 0) )
	{ // First column is handled by previous block
		fc++;
	}

	//int idxx = threadIdx.x + blockIdx.x * blockDim.x;
	//int idxy = threadIdx.y + blockIdx.y * blockDim.y;

	int row_count = lr - fr + 1;
	int col_count = lc - fc + 1;

	if( col_count == 1 )
	{ // We can't handle with 2x2 pivots
		if( threadIdx.x == 0 && threadIdx.y < row_count )
		{
			cuDoubleComplex Lvalue = L[fc+fr*ldl + threadIdx.y*ldl];
			U[fc*ldu+fr + threadIdx.y ] = Lvalue;

			cuDoubleComplex A11 = D[ fc + (fc)*ldd ];
			cuDoubleComplex res;
#if (PRECISION_s == 1) || (PRECISION_d == 1)
			res = Lvalue/A11;
#else
			res.x = (Lvalue.x*A11.x + Lvalue.y*A11.y) / (A11.x*A11.x+A11.y*A11.y);
			res.y = (Lvalue.y*A11.x - Lvalue.x*A11.y) / (A11.x*A11.x+A11.y*A11.y);
#endif
			L[fc+fr*ldl + threadIdx.y*ldl] = res;

		}
	}
	else
	{

	// Load in shared
	if( threadIdx.y < row_count )
	{

		for( int col_id = threadIdx.x; col_id < col_count; col_id += blockDim.x )
		{
			shm_L[col_id+threadIdx.y*(blockDim.x+1)] = L[fc+fr*ldl + col_id+threadIdx.y*ldl];
		}
	}
	block_group.sync(); // Wait L loaded in shared

	// Store U
	if( threadIdx.x < row_count )
	{
		for( int col_id = threadIdx.y; col_id < col_count; col_id += blockDim.y )
		{
			U[fc*ldu+fr + col_id*ldu+threadIdx.x ] = shm_L[col_id+threadIdx.x*(blockDim.x+1)];
		}
	}
	block_group.sync(); // Wait L loaded in shared

	// Update shared (compute)
	if( threadIdx.y < row_count )
	{
		for( int col_id = threadIdx.x; col_id < col_count; col_id += blockDim.x )
		{
			cuDoubleComplex A11; // Diag value on the updated column
			cuDoubleComplex A22; // Diag value on the other column of the 2x2
		        cuDoubleComplex	A12; // Non-diag value of the 2x2
			A11 = D[ fc+col_id + (fc+col_id)*ldd ];
#if (PRECISION_s == 1) || (PRECISION_d == 1)
			A12 = 0;
#else
			A12.x = 0.; A12.y = 0.;
#endif
			int shift = 0; // Invalid comment // Default, assume we are at the beginning of 2x2 bloc
			if( IW[ col_id + fc ] <= 0 )
			{ // Start of 2x2 block
				A12 = D[ fc+col_id+1 + (fc+col_id)*ldd ];
				shift=+1;
			}
			else if( (col_id+fc>0 && IW[ col_id + fc - 1] <= 0) )
			{ // End of 2x2 block
				A12 = D[ fc+col_id + (fc+col_id-1)*ldd ];
				shift=-1;
			}
			A22 = D[fc+col_id+shift + (fc+col_id+shift)*ldd ];

			cuDoubleComplex detpiv;
#if (PRECISION_s == 1) || (PRECISION_d == 1)
			detpiv = A11*A22-A12*A12;
#else
			detpiv.x = A11.x*A22.x - A11.y*A22.y + A12.x*A12.x - A12.y*A12.y;
			detpiv.y = A11.x*A22.y + A11.y*A22.x + 2*A12.x*A12.y;
#endif
			// Update A11 A12
			cuDoubleComplex A11p, A12p;
#if (PRECISION_s == 1) || (PRECISION_d == 1)
			A11p = +A22/detpiv;
			A12p = -A12/detpiv;
#else
			A11p.x =   (A22.x*detpiv.x + A22.y*detpiv.y) / (detpiv.x*detpiv.x+detpiv.y*detpiv.y);
			A11p.y =   (A22.y*detpiv.x - A22.x*detpiv.y) / (detpiv.x*detpiv.x+detpiv.y*detpiv.y);
			A12p.x = - (A12.x*detpiv.x + A12.y*detpiv.y) / (detpiv.x*detpiv.x+detpiv.y*detpiv.y);
			A12p.y =   (A12.y*detpiv.x - A12.x*detpiv.y) / (detpiv.x*detpiv.x+detpiv.y*detpiv.y);
#endif

			cuDoubleComplex res;
			cuDoubleComplex L1 = shm_L[ col_id + threadIdx.y*(blockDim.x+1) ];
			cuDoubleComplex L2 = shm_L[ col_id+shift + threadIdx.y*(blockDim.x+1) ];

#if (PRECISION_s == 1) || (PRECISION_d == 1)
			res = A11p * L1 + A12p * L2;
#else
			res.x = A11p.x * L1.x - A11p.y * L1.y + A12p.x * L2.x - A12p.y * L2.y;
			res.y = A11p.x * L1.y + A11p.x * L1.x + A12p.x * L2.y + A12p.y * L2.x;
#endif
			L[fc+fr*ldl + col_id+threadIdx.y*ldl] = res; //shm_L[col_id+threadIdx.y*(blockDim.x+1)];
		}
	}
	}
}

__global__ void kernel_zcopyscale_2x2_2(
		int m, int n, bool should_copy, int* IW, bool has_prev,
		const cuDoubleComplex* D, size_t ldd,
		const cuDoubleComplex* D2, size_t ldd2,
		const cuDoubleComplex* D3, size_t ldd3,
		      cuDoubleComplex* L, size_t ldl,
		      cuDoubleComplex* L2t, size_t ldl2,
		      cuDoubleComplex* U, size_t ldu,
		      cuDoubleComplex* U2, size_t ldu2 )
{ // Expect squared blocks for the transpose
	extern __shared__ cuDoubleComplex shm_ptr[];
	cuDoubleComplex* shm_L = shm_ptr;
	cooperative_groups::thread_block block_group = cooperative_groups::this_thread_block();

	int fr = blockDim.y * blockIdx.y;
	int lr = min( blockDim.y * (blockIdx.y+1), m ) - 1;
	int fc = blockDim.x * blockIdx.x;
	int lc = min( blockDim.x * (blockIdx.x+1), n ) - 1;
	if( IW[lc] <= 0 )
	{ // We have to handle the next col because of 2x2
		lc++;
	}
	if( (blockIdx.x == 0 && has_prev) || (blockIdx.x > 0 && IW[fc-1] <= 0) )
	{ // First column is handled by previous block
		fc++;
	}

	//int idxx = threadIdx.x + blockIdx.x * blockDim.x;
	//int idxy = threadIdx.y + blockIdx.y * blockDim.y;

	int row_count = lr - fr + 1;
	int col_count = lc - fc + 1;

	if( col_count == 1 ) // This should not happen has we process a 2x2 pivot crossing last col
	{ // We can't handle with 2x2 pivots
	}
	else
	{
		// Load in shared
		if( threadIdx.y < row_count )
		{

			for( int col_id = threadIdx.x; col_id < col_count; col_id += blockDim.x )
			{
				if( fc + col_id == n )
				{ // Data from next tile we only take the first column
					shm_L[col_id+threadIdx.y*(blockDim.x+1)] = L2t[ fr*ldl2 + threadIdx.y*ldl2 /* just deal with row */];
				}
				else
				{
					shm_L[col_id+threadIdx.y*(blockDim.x+1)] = L[fc+fr*ldl + col_id+threadIdx.y*ldl];
				}
			}
		}
		block_group.sync(); // Wait L loaded in shared

		// Store U
		if( threadIdx.x < row_count )
		{
			for( int col_id = threadIdx.y; col_id < col_count; col_id += blockDim.y )
			{
				if( fc + col_id == n )
				{ // TODO double check this
					U2[ fr + threadIdx.x /* just deal with row */  ] = shm_L[col_id+threadIdx.x*(blockDim.x+1)];
				}
				else
				{
					U[fc*ldu+fr + col_id*ldu+threadIdx.x ] = shm_L[col_id+threadIdx.x*(blockDim.x+1)];
				}
			}
		}
		block_group.sync(); // Wait L loaded in shared

		// Update shared (compute)
		if( threadIdx.y < row_count )
		{
			for( int col_id = threadIdx.x; col_id < col_count; col_id += blockDim.x )
			{
				cuDoubleComplex A11; // Diag value on the updated column
				cuDoubleComplex A22; // Diag value on the other column of the 2x2
				cuDoubleComplex	A12; // Non-diag value of the 2x2

				if( col_id + fc == n )
				{ // We deal with the column in next tile
					A11 = D3[0];
				}
				else
				{
					A11 = D[ fc+col_id + (fc+col_id)*ldd ];
				}

#if (PRECISION_s == 1) || (PRECISION_d == 1)
				A12 = 0;
#else
				A12.x = 0.; A12.y = 0.;
#endif
				int shift = 0; // Invalid comment // Default, assume we are at the beginning of 2x2 bloc
				if( IW[ col_id + fc ] <= 0 )
				{ // Start of 2x2 block
					if( col_id + fc >= n-1 )
					{ // We deal with pivot on the edge
						A12 = D2[ (fc+col_id)*ldd2 /* this target row */ ];
					}
					else
					{
					A12 = D[ fc+col_id+1 + (fc+col_id)*ldd ];
					}
					shift=+1;
				}
				else if( (col_id+fc>0 && IW[ col_id + fc - 1] <= 0) )
				{ // End of 2x2 block
					if( col_id + fc == n )
					{ // We deal with the column of next block
						A12 = D2[ (fc+col_id-1)*ldd2 /* this target row */ ];
					}
					else
					{
						A12 = D[ fc+col_id + (fc+col_id-1)*ldd ];
					}
					shift=-1;
				}
				if( col_id + fc == n-1 )
				{ // We deal with the column just before next tile
					A22 = D3[0];
				}
				else
				{
					A22 = D[fc+col_id+shift + (fc+col_id+shift)*ldd ];
				}
				cuDoubleComplex detpiv;
#if (PRECISION_s == 1) || (PRECISION_d == 1)
				detpiv = A11*A22-A12*A12;
#else
				detpiv.x = A11.x*A22.x - A11.y*A22.y + A12.x*A12.x - A12.y*A12.y;
				detpiv.y = A11.x*A22.y + A11.y*A22.x + 2*A12.x*A12.y;
#endif
				// Update A11 A12
				cuDoubleComplex A11p, A12p;
#if (PRECISION_s == 1) || (PRECISION_d == 1)
				A11p = +A22/detpiv;
				A12p = -A12/detpiv;
#else
				A11p.x =   (A22.x*detpiv.x + A22.y*detpiv.y) / (detpiv.x*detpiv.x+detpiv.y*detpiv.y);
				A11p.y =   (A22.y*detpiv.x - A22.x*detpiv.y) / (detpiv.x*detpiv.x+detpiv.y*detpiv.y);
				A12p.x = - (A12.x*detpiv.x + A12.y*detpiv.y) / (detpiv.x*detpiv.x+detpiv.y*detpiv.y);
				A12p.y =   (A12.y*detpiv.x - A12.x*detpiv.y) / (detpiv.x*detpiv.x+detpiv.y*detpiv.y);
#endif

				cuDoubleComplex res;
				cuDoubleComplex L1 = shm_L[ col_id + threadIdx.y*(blockDim.x+1) ];
				cuDoubleComplex L2 = shm_L[ col_id+shift + threadIdx.y*(blockDim.x+1) ];

#if (PRECISION_s == 1) || (PRECISION_d == 1)
				res = A11p * L1 + A12p * L2;
#else
				res.x = A11p.x * L1.x - A11p.y * L1.y + A12p.x * L2.x - A12p.y * L2.y;
				res.y = A11p.x * L1.y + A11p.x * L1.x + A12p.x * L2.y + A12p.y * L2.x;
#endif
				if( col_id + fc == n )
				{ // We deal with the column in next tile
					L2t[fr*ldl + threadIdx.y*ldl /* just deal with row */  ] = res;
				}
				else
				{
					L[fc+fr*ldl + col_id+threadIdx.y*ldl] = res; //shm_L[col_id+threadIdx.y*(blockDim.x+1)];
				}
			}
		}
	}
}

__global__ void kernel_zcopyscale_1x1( 
		int m, int n, bool should_copy, 
		const cuDoubleComplex* D, size_t ldd, 
		cuDoubleComplex* L, size_t ldl,
		cuDoubleComplex* U, size_t ldu )
{	// Expect squared Blocks
	extern __shared__ cuDoubleComplex shm_ptr[];
	cuDoubleComplex* shm_L = shm_ptr;
	cuDoubleComplex* shm_X = shm_ptr + blockDim.x * blockDim.y;
	cooperative_groups::thread_block block_group = cooperative_groups::this_thread_block();

	int idx_x = blockDim.x * blockIdx.x + threadIdx.x;
	int idx_y = blockDim.y * blockIdx.y + threadIdx.y;

	int col_count = min( blockDim.x * (blockIdx.x + 1), n ) - blockDim.x * blockIdx.x;
	int row_count = min( blockDim.y * (blockIdx.y + 1), m ) - blockDim.y * blockIdx.y;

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
		cuDoubleComplex Dxx = D[ idx_x + idx_x * ldd ];
		cuDoubleComplex X;
#if (PRECISION_s == 1) || (PRECISION_d == 1)
		X = 1/Dxx;
#else
		X.x = +Dxx.x / ( Dxx.x*Dxx.x + Dxx.y*Dxx.y );
		X.y = -Dxx.y / ( Dxx.x*Dxx.x + Dxx.y*Dxx.y );
#endif
		shm_X[threadIdx.x] = X;
	}
	block_group.sync(); // Wait D loaded in shared

	if( threadIdx.x < col_count && threadIdx.y < row_count )
	{
		cuDoubleComplex V = shm_L[ threadIdx.x + threadIdx.y * blockDim.x ];
		cuDoubleComplex	X = shm_X[ threadIdx.x ];
		cuDoubleComplex ret;

#if (PRECISION_s == 1) || (PRECISION_d == 1)
		ret = V * X;
#else
		ret.x = V.x * X.x - V.y * X.y;
		ret.y = V.x * X.y + V.y * X.x;
#endif
		L[ idx_x + idx_y * ldl ] = ret;
	}
}

__global__ void kernel_zcopyscale_check_1x1( 
		int m, int n, bool should_copy, 
		const cuDoubleComplex* D, size_t ldd, 
		cuDoubleComplex* L, size_t ldl,
		cuDoubleComplex* U, size_t ldu,
    double uu, int offset_pivot_id, int* max_valid_pivot )
{	// Expect squared Blocks
	extern __shared__ cuDoubleComplex shm_ptr[];
	cuDoubleComplex* shm_L = shm_ptr;
	cuDoubleComplex* shm_X = shm_ptr + blockDim.x * blockDim.y;
	cooperative_groups::thread_block block_group = cooperative_groups::this_thread_block();

	int idx_x = blockDim.x * blockIdx.x + threadIdx.x;
	int idx_y = blockDim.y * blockIdx.y + threadIdx.y;

	int col_count = min( blockDim.x * (blockIdx.x + 1), n ) - blockDim.x * blockIdx.x;
	int row_count = min( blockDim.y * (blockIdx.y + 1), m ) - blockDim.y * blockIdx.y;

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
		cuDoubleComplex Dxx = D[ idx_x + idx_x * ldd ];
		cuDoubleComplex X;
#if (PRECISION_s == 1) || (PRECISION_d == 1)
		X = 1/Dxx;
#else
		X.x = +Dxx.x / ( Dxx.x*Dxx.x + Dxx.y*Dxx.y );
		X.y = -Dxx.y / ( Dxx.x*Dxx.x + Dxx.y*Dxx.y );
#endif
		shm_X[threadIdx.x] = X;
	}
	block_group.sync(); // Wait D loaded in shared

	if( threadIdx.x < col_count && threadIdx.y < row_count )
	{
		cuDoubleComplex V = shm_L[ threadIdx.x + threadIdx.y * blockDim.x ];
		cuDoubleComplex	X = shm_X[ threadIdx.x ];
		cuDoubleComplex ret;

    double abs_ret;
#if (PRECISION_s == 1) || (PRECISION_d == 1)
		ret = V * X;
    abs_ret = abs(ret);
#else
		ret.x = V.x * X.x - V.y * X.y;
		ret.y = V.x * X.y + V.y * X.x;
    abs_ret = sqrt( ret.x * ret.x + ret.y * ret.y );
#endif
    if( abs_ret > 1/uu )
    {
      atomicMin( max_valid_pivot, idx_x + offset_pivot_id );
    }
		L[ idx_x + idx_y * ldl ] = ret;
	}
}

void cuda_zcopyscale_check( 
	cudaStream_t cuda_stream, size_t m, size_t n, bool should_copy,
	const cuDoubleComplex* D, size_t ldd,
	cuDoubleComplex* L, size_t ldl,
	cuDoubleComplex* U, size_t ldu,
  double uu, int offset_pivot_id, int* max_valid_pivot )
{
	int minGridSize = 0;
	int blockSize = 0;
	cudaOccupancyMaxPotentialBlockSize(
		&minGridSize,
		&blockSize,
		kernel_zcopyscale_check_1x1,
		0, 0 );

	unsigned int bs = floor(sqrt(blockSize)); 
	bs |= bs >> 1;
	bs |= bs >> 2;
	bs |= bs >> 4;
	bs |= bs >> 8;
	bs |= bs >> 16;
	bs &= ~(bs >> 1);
	
	dim3 T = { (unsigned int) n, (unsigned int) m, 1 }; // How many threads we need
	dim3 B = { bs, bs, 1 }; // Bloc shape
	dim3 G = { (T.x + B.x - 1)/B.x,  (T.y + B.y - 1)/B.y, (T.z + B.z - 1)/B.z }; // Grid
	int element_in_shared= B.x*(B.y+1);
	size_t shared_size = sizeof(cuDoubleComplex) * element_in_shared;	// ~16kB, all cuda GPU have 48kB available
	kernel_zcopyscale_check_1x1<<<G,B,shared_size,cuda_stream>>>( m, n, should_copy, D, ldd, L, ldl, U, ldu, uu, offset_pivot_id, max_valid_pivot );	
		
	cudaError_t err;
	err = cudaGetLastError();
	if( err != cudaSuccess )
	{
		printf("Status after copyscale launch: %d %s\n", err, cudaGetErrorName(err));
		abort();
	}
}


void cuda_zcopyscale( 
	cudaStream_t cuda_stream, size_t m, size_t n, bool should_copy, bool has_prev,
  int* IW,
	const cuDoubleComplex* D, size_t ldd,
	cuDoubleComplex* L, size_t ldl,
	cuDoubleComplex* U, size_t ldu )
{
#if 0
#if (PRECISION_d == 1)
	double* Dc = (double*) malloc( n * ldd * sizeof(double) );
	double* Uc = (double*) malloc( n * ldu * sizeof(double) );
	double* Lc = (double*) malloc( m * ldl * sizeof(double) );
	double* Li = (double*) malloc( m * ldl * sizeof(double) );
	memset( Uc, 0, n * ldu * sizeof(double) );
	memcpy( Lc, L, m * ldl * sizeof(double) );
	memcpy( Li, L, m * ldl * sizeof(double) );
	memcpy( Dc, D, n * ldd * sizeof(double) );

	// This code is valid:
	for( int i = 0; i < n; i++ )
	{
		bool PIVOT_2X2 = false;
		if( IW[i] <= 0 )
			PIVOT_2X2 = true;
		else
			if( i > 0 )
				if( IW[i-1] <= 0 )
					continue;
		
		size_t DPOS = (i)*(ldd) + (i);
		if( !PIVOT_2X2 )
		{
			double A11 = 1/D[DPOS];
			if( should_copy )
			{
				for( int J = 0; J < m; J++ )
				{
					U[i*(ldu)+(J)] = L[i+J*(ldl)];
				}
			}
			for( int J = 0; J < m; J++ )
			{
				L[i+J*(ldl)] *= A11;
			}
		}
		else
		{
			size_t POSPV1 = DPOS;
			size_t POSPV2 = DPOS + (ldd) + 1;
			size_t OFFDAG = POSPV1 + 1;
			double A11 = D[POSPV1];
			double A22 = D[POSPV2];
			double A12 = D[OFFDAG];
			double DETPIV = A11*A22 - A12*A12;

			double A11p = A22/DETPIV;
			double A22p = A11/DETPIV;
			double A12p = -A12/DETPIV;

			for( int J = 0; J < m; J++ )
			{
				double MULT1 = A11p*L[J*(ldl) + i] 
					     + A12p*L[J*(ldl) + i + 1];	
				double MULT2 = A12p*L[J*(ldl) + i] 
					     + A22p*L[J*(ldl) + i + 1];	
			
				if( should_copy )
				{
					U[i*(ldu)+J] = L[J*(ldl)+i];
					U[(i+1)*(ldu)+J] = L[J*(ldl)+i+1];
				}
				
				L[J*(ldl)+i] = MULT1;
				L[J*(ldl)+i+1] = MULT2;	
			}
		}
	}

	dim3 T = { (unsigned int) n, (unsigned int) m, 1 }; // How many threads we need
	dim3 B = { 4, 4, 1 }; // Bloc shape
	dim3 G = { (T.x + B.x - 1)/B.x,  (T.y + B.y - 1)/B.y, (T.z + B.z - 1)/B.z }; // Grid
	int element_in_shared= B.x*(B.y+1);
	size_t shared_size = sizeof(cuDoubleComplex) * element_in_shared;	// ~16kB, all cuda GPU have 48kB available
	
	printf("Launch with param G(%d,%d,%d) B(%d,%d,%d), shared %ld B\n", G.x, G.y, G.z, B.x, B.y, B.z, shared_size);
	//kernel_zcopyscale_2x2<<<G,B,shared_size,cuda_stream>>>( m, n, should_copy, IW, false, Dc, ldd, Lc, ldl, Uc, ldu );	
	kernel_zcopyscale_2x2<<<G,B,shared_size,cuda_stream>>>( m, n, should_copy, IW, false, Dc, ldd, Lc, ldl, Uc, ldu );	
	cudaError_t err;
	err = cudaGetLastError();
	printf("Status after copyscale launch: %d %s\n", err, cudaGetErrorName(err));
	err = cudaDeviceSynchronize();
	printf("Status after copyscale sync: %d %s\n", err, cudaGetErrorName(err));

	// Check validity
	// U
	for( int i = 0; i < n; i++ )
	{
		for( int j = 0; j < m; j++ )
		{
			double delta = U[ i * ldu + j ] - Uc[ i * ldu + j ];
			if( delta * delta > 0.0000001 || delta != 0 && Uc[i*ldu+j]==0.)
			{
				printf("Invalid values on U[%d][%d] %E vs %E delta %E\n", i, j, U[i*ldu+j], Uc[i*ldu+j], delta);
				printf("L[%d][%d] is %E -> %E vs %E\n", j, i, Li[j*ldl+i], L[j*ldl+i], Lc[j*ldl+i]);
				abort();
			}
			else
			{
				//printf("Valid values on U[%d][%d] %E vs %E delta %E\n", i, j, U[i*ldu+j], Uc[i*ldu+j], delta);
			}
		}
	}

	free( Li );
	free( Lc );
	free( Uc );
	free( Dc );
	// L

#endif
#else
	/* First setup:
	 *	- Bloc of size 32x32 (1024 threads)
	 *	- Each block work on a 32x32 submatrice of L
	 *	- Load L in shared
	 *	- Compute D-1 in shared
	 *	- ...
	 */
#if 0 // 1x1
	for( int i = 0; i < n; i++ )
	{
		//printf("%d ", IW[i]);
	  if( IW[i] <= 0 )
		{
			printf("IW[%d] = 0 --- abort\n", i);
			abort();
		}
	}

	dim3 T = { (unsigned int) n, (unsigned int) m, 1 }; // How many threads we need
	dim3 B = { 32, 32, 1 }; // Bloc shape
	dim3 G = { (T.x + B.x - 1)/B.x,  (T.y + B.y - 1)/B.y, (T.z + B.z - 1)/B.z }; // Grid

	// We will store L and D-1 (as a vector)
	int element_in_shared = B.x*B.y + 1*B.x;
	size_t shared_size = sizeof(cuDoubleComplex) * element_in_shared; // ~16ko, all cuda GPU have 48ko available
	//printf("Start copyscale %d %d \n", m, n);
	kernel_zcopyscale_1x1<<<G,B,shared_size,cuda_stream>>>( m, n, should_copy, D, ldd, L, ldl, U, ldu );
	//printf("End copyscale\n");
#else
	//printf("cp1 has_prev %d\n", has_prev);
	if( IW[n-1] <= 0 )
	{
		printf("IW[%ld] = 0 --- abort (last of block)\n", n-1);
		abort();
	}


	int minGridSize = 0;
	int blockSize = 0;
	cudaOccupancyMaxPotentialBlockSize(
		&minGridSize,
		&blockSize,
		kernel_zcopyscale_2x2,
		0, 0 );


	unsigned int bs = floor(sqrt(blockSize)); 
	bs |= bs >> 1;
	bs |= bs >> 2;
	bs |= bs >> 4;
	bs |= bs >> 8;
	bs |= bs >> 16;
	bs &= ~(bs >> 1);
	
	//printf("GS %d, BS %d bs %d\n", minGridSize, blockSize, bs);

	dim3 T = { (unsigned int) n, (unsigned int) m, 1 }; // How many threads we need
	dim3 B = { bs, bs, 1 }; // Bloc shape
	dim3 G = { (T.x + B.x - 1)/B.x,  (T.y + B.y - 1)/B.y, (T.z + B.z - 1)/B.z }; // Grid
	int element_in_shared= B.x*(B.y+1);
	size_t shared_size = sizeof(cuDoubleComplex) * element_in_shared;	// ~16kB, all cuda GPU have 48kB available
	kernel_zcopyscale_2x2<<<G,B,shared_size,cuda_stream>>>( m, n, should_copy, IW, has_prev, D, ldd, L, ldl, U, ldu );	
		
	cudaError_t err;
	err = cudaGetLastError();
	if( err != cudaSuccess )
	{
		printf("Status after copyscale launch: %d %s\n", err, cudaGetErrorName(err));
		abort();
	}

	//err = cudaDeviceSynchronize();
	//printf("Status after copyscale sync: %d %s\n", err, cudaGetErrorName(err));
#endif
#endif
}

void cuda_zcopyscale2( 
	cudaStream_t cuda_stream, size_t m, size_t n, bool should_copy, bool has_prev,
  int* IW,
	const cuDoubleComplex* D , size_t ldd ,
	const cuDoubleComplex* D2, size_t ldd2,
	const cuDoubleComplex* D3, size_t ldd3,
	cuDoubleComplex* L , size_t ldl ,
	cuDoubleComplex* L2, size_t ldl2,
	cuDoubleComplex* U , size_t ldu ,
	cuDoubleComplex* U2, size_t ldu2 )
{
#if 0
#if (PRECISION_d == 1)
	n = n+1;
	/*
	const double* Dc = D;
	double* Uc = U;
	double* Lc = L;
	*/

	double* Dc = (double*) malloc( (n+1) * ldd * sizeof(double) );
	double* Uc = (double*) malloc( (n+1) * ldu * sizeof(double) );
	double* Lc = (double*) malloc( m * ldl * sizeof(double) );
	double* Li = (double*) malloc( m * ldl * sizeof(double) );
	memset( Uc, 0, (n+1) * ldu * sizeof(double) );
	memcpy( Lc, L, m * ldl * sizeof(double) );
	memcpy( Li, L, m * ldl * sizeof(double) );
	memcpy( Dc, D, (n+1) * ldd * sizeof(double) );

	// This code is valid:
	for( int i = 0; i < n; i++ )
	{
		bool PIVOT_2X2 = false;
		if( IW[i] <= 0 )
			PIVOT_2X2 = true;
		else
			if( i > 0 )
				if( IW[i-1] <= 0 )
					continue;
		
		size_t DPOS = (i)*(ldd) + (i);
		if( !PIVOT_2X2 )
		{
			double A11 = 1/Dc[DPOS];
			if( should_copy )
			{
				for( int J = 0; J < m; J++ )
				{
					Uc[i*(ldu)+(J)] = Lc[i+J*(ldl)];
				}
			}
			for( int J = 0; J < m; J++ )
			{
				Lc[i+J*(ldl)] *= A11;
			}
		}
		else
		{
			size_t POSPV1 = DPOS;
			size_t POSPV2 = DPOS + (ldd) + 1;
			size_t OFFDAG = POSPV1 + 1;
			double A11 = Dc[POSPV1];
			double A22 = Dc[POSPV2];
			double A12 = Dc[OFFDAG];
			double DETPIV = A11*A22 - A12*A12;

			double A11p = A22/DETPIV;
			double A22p = A11/DETPIV;
			double A12p = -A12/DETPIV;

			for( int J = 0; J < m; J++ )
			{
				double MULT1 = A11p*Lc[J*(ldl) + i] 
					     + A12p*Lc[J*(ldl) + i + 1];	
				double MULT2 = A12p*Lc[J*(ldl) + i] 
					     + A22p*Lc[J*(ldl) + i + 1];	
			
				if( should_copy )
				{
					Uc[i*(ldu)+J] = Lc[J*(ldl)+i];
					Uc[(i+1)*(ldu)+J] = Lc[J*(ldl)+i+1];
				}
				
				Lc[J*(ldl)+i] = MULT1;
				Lc[J*(ldl)+i+1] = MULT2;	
			}
		}
	}

	n = n-1;

	int minGridSize = 0;
	int blockSize = 0;
	cudaOccupancyMaxPotentialBlockSize(
		&minGridSize,
		&blockSize,
		kernel_zcopyscale_2x2_2,
		0, 0 );
	
	unsigned int bs = floor(sqrt(blockSize)); 
	bs |= bs >> 1;
	bs |= bs >> 2;
	bs |= bs >> 4;
	bs |= bs >> 8;
	bs |= bs >> 16;
	bs &= ~(bs >> 1);


	for( int i = 0; i < n+1; i++ )
	{
		for( int j = 0; j < m; j++ )
		{
				U[ i * ldu + j ] = 0;
		}
	}
	
	//printf("GS %d, BS %d bs %d\n", minGridSize, blockSize, bs);
	dim3 T = { (unsigned int) n, (unsigned int) m, 1 }; // How many threads we need
	dim3 B = { bs, bs, 1 }; // Bloc shape
	dim3 G = { (T.x + B.x - 1)/B.x,  (T.y + B.y - 1)/B.y, (T.z + B.z - 1)/B.z }; // Grid
	int element_in_shared= B.x*(B.y+1);
	size_t shared_size = sizeof(cuDoubleComplex) * element_in_shared;	// ~16kB, all cuda GPU have 48kB available
	kernel_zcopyscale_2x2_2<<<G,B,shared_size,cuda_stream>>>( m, n, should_copy, IW, has_prev, D, ldd, D2, ldd2, D3, ldd3, L, ldl, L2, ldl2, U, ldu, U2, ldu2 );	
	

	cudaError_t err;
	err = cudaGetLastError();
	if( err != cudaSuccess )
	{
		printf("Status after copyscale launch: %d %s\n", err, cudaGetErrorName(err));
		abort();
	}
	//err = cudaDeviceSynchronize();
	//printf("status after copyscale sync: %d %s\n", err, cudageterrorname(err));

	// Check validity
	// U
	bool error = false;
	for( int i = 0; i < n+1; i++ )
	{
		for( int j = 0; j < m; j++ )
		{
			double delta = U[ i * ldu + j ] - Uc[ i * ldu + j ];
			double deltaL = L[ j*ldl + i ] - Lc[ j*ldl + i ];
			if( delta * delta > 0.000000001 || delta != 0 && Uc[i*ldu+j]==0.)
			{
				printf("Invalid values on U[%d][%d] %E vs %E delta %E\n", i, j, U[i*ldu+j], Uc[i*ldu+j], delta);
				printf("L[%d][%d] is %E -> %E vs %E\n", j, i, Li[j*ldl+i], L[j*ldl+i], Lc[j*ldl+i]);
				error = true;
				//abort();
			}
			else if( deltaL * deltaL > 0.0000001 )
			{
				printf("Invalid values on L[%d][%d] %E vs %E delta %E\n", j, i, L[j*ldl+i], Lc[j*ldu+i], delta);	
			}
			else
			{
				//printf("Valid values on U[%d][%d] %E vs %E delta %E\n", i, j, U[i*ldu+j], Uc[i*ldu+j], delta);
			}
		}
	}

	if( error )
	{
					printf("ran with G (%d,%d) and B (%d,%d)\n", G.x, G.y, B.x, B.y);
					abort();
	}

	free( Li );
	free( Lc );
	free( Uc );
	free( Dc );
	// L

#endif
#else
	int minGridSize = 0;
	int blockSize = 0;
	cudaOccupancyMaxPotentialBlockSize(
		&minGridSize,
		&blockSize,
		kernel_zcopyscale_2x2_2,
		0, 0 );
	
	unsigned int bs = floor(sqrt(blockSize)); 
	bs |= bs >> 1;
	bs |= bs >> 2;
	bs |= bs >> 4;
	bs |= bs >> 8;
	bs |= bs >> 16;
	bs &= ~(bs >> 1);
	
	/*
	//printf("GS %d, BS %d bs %d\n", minGridSize, blockSize, bs);
	printf("IW = [");
	for( int i = 0; i < n; i++ )
	{
		printf("%d ", IW[i]);
	}
	printf("]\n");
	*/
	// WARNING
	
	/*
#if (PRECISION_d == 1)
	for( int i = 0; i < n+1; i++ )
	{
		for( int j = 0; j < m; j++ )
		{
				U[ i * ldu + j ] = NAN;
		}
	}
#endif
	*/
  

	dim3 T = { (unsigned int) n, (unsigned int) m, 1 }; // How many threads we need
	dim3 B = { bs, bs, 1 }; // Bloc shape
	dim3 G = { (T.x + B.x - 1)/B.x,  (T.y + B.y - 1)/B.y, (T.z + B.z - 1)/B.z }; // Grid
	int element_in_shared= B.x*(B.y+1);
	size_t shared_size = sizeof(cuDoubleComplex) * element_in_shared;	// ~16kB, all cuda GPU have 48kB available
	kernel_zcopyscale_2x2_2<<<G,B,shared_size,cuda_stream>>>( m, n, should_copy, IW, has_prev, D, ldd, D2, ldd2, D3, ldd3, L, ldl, L2, ldl2, U, ldu, U2, ldu2 );	
		
	cudaError_t err;
	err = cudaGetLastError();
	if( err != cudaSuccess )
	{
		printf("Status after copyscale launch: %d %s\n", err, cudaGetErrorName(err));
		abort();
	}

	//err = cudaDeviceSynchronize();
	//printf("status after copyscale sync: %d %s in thread %p\n", err, cudaGetErrorName(err), pthread_self());
#endif
}


#define CUDACHECK(call) { cudaError_t err = call; if(err!=cudaSuccess){ printf("[XKBLAS] cuda error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); exit(1); }}

