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
#include <cublas_v2.h>
#include <cuComplex.h>
#include <stdbool.h>
#include <stdio.h>

#include<ztask_internal.h>

int _zpfacldlt_kernel_max_width = 32;
int _zpfacldlt_kernel_max_height = 1024;

// Define fuctions as extern C so they can be linked with a C linker
extern "C" {
void cuda_zpfacldlt_check( cublasHandle_t, size_t, size_t, size_t,
    cuDoubleComplex*, size_t,
    double, int, int* );
void cuda_zcopyscale_check( 
	cudaStream_t cuda_stream, size_t m, size_t n, bool should_copy,
	const cuDoubleComplex* D, size_t ldd,
	cuDoubleComplex* L, size_t ldl,
	cuDoubleComplex* U, size_t ldu,
  double uu, int offset_pivot_id, int* max_valid_pivot );
}

__global__ void kernel_zpfacldlt_check(
    int m, int n, int k,
    cuDoubleComplex* A, int lda,
    double uu, int offset_pivot_id, int* max_valid_pivot );

void cuda_zpfacldlt_check_cols( cublasHandle_t handle,
    size_t m, size_t n, size_t k,
    cuDoubleComplex* A, size_t lda,
    double uu, int offset_pivot_id, int* max_valid_pivot )
{
  cudaStream_t stream;
  cublasGetStream( handle, &stream );

  dim3 Bdim = {32,32,1};
  dim3 Gdim = { (unsigned int)  (m+Bdim.x+1)/Bdim.x,1,1};
  void* args[] = {&m, &n, &k, &A, &lda, &uu, &offset_pivot_id, &max_valid_pivot};

  //printf("m %d, n %d, k %d\n", m, n, k);
  //printf("Gdim %u %u %u\n", Gdim.x, Gdim.y, Gdim.z);
  //printf("offset_pivot_id %d, max_valid_pivot %p\n", offset_pivot_id, max_valid_pivot);
  //printf("Last error: %s\n", cudaGetErrorString(cudaPeekAtLastError()));

  cudaError_t err = cudaLaunchCooperativeKernel( (void*) kernel_zpfacldlt_check,
      Gdim, Bdim, (void**) args, 0, stream );
  if( err != cudaSuccess )
  {
    printf("Failed to launh cuda_zpfacldlt_check cooperative kernel\n");
    printf("With error: %s\n", cudaGetErrorString(err));
  }
  /*
  err = cudaDeviceSynchronize();
  if( err != cudaSuccess )
  {
    printf("sync error: %s\n", cudaGetErrorString(err));
    abort();
  }
  */

}

void cuda_zpfacldlt_check_full( cublasHandle_t handle,
    size_t m, size_t n, size_t k,
    cuDoubleComplex* A, size_t lda,
    double uu, int offset_pivot_id, int* max_valid_pivot )
{
  size_t b_size = _zpfacldlt_kernel_max_width; // Hardcoded now but can be good to adapt
  for( size_t b_start = 0; b_start < n; b_start += b_size )
  {
    cuDoubleComplex* D = A + b_start * (lda+1);
    size_t m_loc = m - b_start;
    size_t n_loc = min( b_size, n - b_start );
    size_t k_loc = min( n_loc, k - b_start );

    cuda_zpfacldlt_check_cols( handle, 
        m_loc, n_loc, k_loc, 
        D, lda, uu, offset_pivot_id+b_start, max_valid_pivot );
    if( b_start + b_size < k )
    {
      cuDoubleComplex* U = D + b_size;
      cuDoubleComplex* L = D + b_size * lda;
      cuDoubleComplex* S = D + b_size * (lda+1);
      cuDoubleComplex alpha, beta;
#if (PRECISION_s==1) || (PRECISION_d==1)
      alpha = -1.0;
      beta  = +1.0;
#else
      alpha = {-1.0, 0.0};
      beta  = {+1.0, 0.0};
#endif
      size_t _m_gemm = m - b_start - b_size;
      size_t _n_gemm = k - b_start - b_size;
      size_t _k_gemm = b_size;
      cublasZgemm( handle, CUBLAS_OP_N, CUBLAS_OP_N,
        _n_gemm, _m_gemm, _k_gemm,
        &alpha,
        U, lda,
        L, lda,
        &beta,
        S, lda );
    }
  }

  /*
  cudaError_t err = cudaDeviceSynchronize();
  if( err != cudaSuccess )
  {
    printf("Error detected %s\n", cudaGetErrorString(err));
    abort();
  }
  */
}

void cuda_zpfacldlt_check( cublasHandle_t handle,
    size_t m, size_t n, size_t k,
    cuDoubleComplex* A, size_t lda,
    double uu, int offset_pivot_id, int* max_valid_pivot )
{
  //printf("%s(%ld, %ld, %ld, %p, %ld, %lf, %d, %p=%d)\n", __func__, m, n, k, A, lda, uu, offset_pivot_id, max_valid_pivot, *max_valid_pivot);
  size_t b_size = _zpfacldlt_kernel_max_height;
  for( size_t b_start = 0; b_start < n; b_start += b_size )
  {
    cuDoubleComplex* D = A + b_start * (lda+1);
    size_t m_loc = min( b_size, m - b_start );
    size_t n_loc = min( b_size, n - b_start );
    size_t k_loc = min( n_loc, k - b_start );
    cuda_zpfacldlt_check_full( handle, m_loc, n_loc, k_loc, D, lda,
        uu, offset_pivot_id + b_start, max_valid_pivot );

    if( b_start + b_size < m )
    {
      cuDoubleComplex* L = D + b_size * lda;
      cuDoubleComplex* U = D + b_size;
      cuDoubleComplex* S = D + b_size * (lda+1);

      {
        size_t m_trsm = n_loc; //m - (b_start + b_size);
        size_t n_trsm = m - (b_start + b_size); //n_loc;
        cuDoubleComplex alpha_trsm;
#if (PRECISION_s==1) || (PRECISION_d==1)
        alpha_trsm = +1.0;
#else
        alpha_trsm = {+1.0, 0.0};
#endif
        cublasZtrsm( handle,
            CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
            CUBLAS_OP_T, CUBLAS_DIAG_UNIT,
            m_trsm, n_trsm,
            &alpha_trsm, D, lda, L, lda );
        // res == CUBLAS_STATUS_SUCCESS );
        // TODO check cublas errors

        cudaStream_t stream;
        cublasGetStream( handle, &stream );
        cuda_zcopyscale_check( stream, n_trsm, m_trsm, true,
            D, lda,
            L, lda,
            U, lda,
            uu, offset_pivot_id + b_start, max_valid_pivot );
      }

      if( b_start + b_size < k )
      {
        size_t gemm_m = m - (b_start + b_size);
        size_t gemm_n = k - (b_start + b_size);
        size_t gemm_k = n_loc;
        cuDoubleComplex alpha_gemm, beta_gemm;
#if (PRECISION_s==1) || (PRECISION_d==1)
        alpha_gemm = -1.0;
        beta_gemm  = +1.0;
#else
        alpha_gemm = {-1.0, 0.0};
        beta_gemm  = {+1.0, 0.0};
#endif
        cublasZgemm( handle, CUBLAS_OP_N, CUBLAS_OP_N,
            gemm_m, gemm_n, gemm_k,
            &alpha_gemm, U, lda,
                         L, lda,
            &beta_gemm,  S, lda);
      }
    }
  }
}

__global__ void kernel_zpfacldlt_check(
    int m, int n, int k,
    cuDoubleComplex* A, int lda,
    double uu, int offset_pivot_id, int* max_valid_pivot )
{
  int id_x = threadIdx.x;
  int id_y = threadIdx.y + blockIdx.x * blockDim.y;
  cooperative_groups::grid_group g = cooperative_groups::this_grid();
  __shared__ cuDoubleComplex L[32];

  bool active = (id_x <= id_y) && (id_y < m) && (id_x < k);

  cuDoubleComplex val;
  if(active)
    val = A[id_x + id_y * lda];

  for( int i = 0; i < n; i++ )
  {
    // Save pivot
    if( id_x == i && id_y == i && active )
    {
      A[ id_x + id_y * lda ] = val;
      active = false;
    }
    g.sync();

    // Update L (and store U)
    if( id_x == i && id_y > i && active )
    {
      A[ id_y + id_x * lda ] = val; // save transpose
#if (PRECISION_s==1) || (PRECISION_d==1)
      val *= 1/A[i+i*lda]; // save value
#elif (PRECISION_c==1)
      val = cuCmulf(val, cuCdivf( make_cuDoubleComplex(1.0,0.0), A[i+i*lda] ));
#elif (PRECISION_z==1)
      val = cuCmul(val, cuCdiv( make_cuDoubleComplex(1.0,0.0), A[i+i*lda] ));
#endif
  
      double abs_ret;
#if (PRECISION_s==1) || (PRECISION_d==1)
      abs_ret = abs(val);
#else
      abs_ret = sqrt( val.x * val.x + val.y * val.y );
#endif
      if( abs_ret > 1/uu )
      {
        atomicMin( max_valid_pivot, id_x + offset_pivot_id );
      }
      L[threadIdx.y] = val; // Store scared value in shared
    }
    g.sync();

    // Update others
    if( id_x > i && id_y > i && active )
    {
#if (PRECISION_s==1) || (PRECISION_d==1)
      val -= A[ id_x + i * lda ] * L[threadIdx.y];
#elif (PRECISION_c==1)
      val = cuCsubf(val, cuCmulf(A[id_x + i * lda], L[threadIdx.y]));
#elif (PRECISION_z==1)
      val = cuCsub(val, cuCmul(A[id_x + i * lda], L[threadIdx.y]));
#endif
    }
  }

  if(active)
    A[id_x + id_y * lda] = val;
}

#define CUDACHECK(call) { cudaError_t err = call; if(err!=cudaSuccess){ printf("[XKBLAS] cuda error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); exit(1); }}
