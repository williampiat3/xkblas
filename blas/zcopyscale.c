/**
 *
 * @file zgemm.c
 *
 * @copyright 2009-2014 The University of Tennessee and The University of
 *                      Tennessee Research Foundation. All rights reserved.
 * @copyright 2012-2018 Bordeaux INP, CNRS (LaBRI UMR 5800), Inria,
 *                      Univ. Bordeaux. All rights reserved.
 *
 ***
 *
 * @brief Chameleon zgemm wrappers
 *
 * @version 1.0.0
 * @comment This file has been automatically generated
 *          from Plasma 2.5.0 for CHAMELEON 1.0.0
 * @author Mathieu Faverge
 * @author Emmanuel Agullo
 * @author Cedric Castagnede
 * @author Thierry Gautier, add zgemmt
 * @author Pierre-Etienne Polet
 * @date 2024-01-24
 * @precisions normal z -> s d c
 * This file was merged from pzgemm and zgemm from Chameleon by Thierry Gautier
 * for Kaapi that support natively 2D memory view.
 */
#include "common.h"
#include "ztask.h"
#include "ztask_internal.h"
#include <string.h>

#define D(m, n) D##h,  m,  n
#define L(m, n) L##h,  m,  n
#define U(m, n) U##h,  m,  n

#define MIN(a,b) (((a) < (b)) ? (a) : (b))
extern int xkblas_zcopyscale_native(
	size_t m, size_t n, bool should_copy,
	int* IW,
	Complex64_t* D, size_t ldd,
	Complex64_t* L, size_t ldl,
	Complex64_t* U, size_t ldu);

extern
int xkblas_zcopyscale_check_async(
	size_t M, size_t N, bool should_copy,
	Complex64_t* D, size_t ldd,
	Complex64_t* L, size_t ldl,
	Complex64_t* U, size_t ldu,
  double uu, int* max_valid_pivot);

extern
int xkblas_zpfacldlt_check_async(
  size_t m, size_t n, size_t k,
  Complex64_t* A, size_t lda,
  double uu, int* max_valid_pivot)
{
  NVTX_PUSH
  //printf("[XKBLAS][CALL] %s( %ld, %ld, %ld, %p, %ld, %lf, %p=%d )\n", __func__, m, n, k, A, lda, uu, max_valid_pivot, *max_valid_pivot);

  // TODO check params validity
  xkblas_context_t* xkctxt = xkblas_context_get();
	size_t NB = xkblas_auto_tilesize(xkctxt, KERN_COPYSCALE,m,n,n); // Target tile size (TODO implement something correct)

  // This implementation assume that the matrices are not already tiled
  // Multiple cases to handle
  if( m <= NB )
  { // TODO: we can process everything in one pfacldlt call
    xkblas_matrix_descr_t* Ah = xkblas_find(A);
    int Astatus = xkblas_matrix_descr_isinit(Ah);
    if( Astatus )
    {
      kaapi_error("zpfacldlt_check", "A is already handled, not supported\n");
      NVTX_POP
      return -1;
    }
    xkblas_init_matrix_handle(Ah, (void*)A, m, m, lda, sizeof(Complex64_t), NB, NB);
    kaapi_assert_debug( 0 == xkblas_dbg_setname_with_flags( "A", Ah, 0 ) );

    xkblas_auto_map( xkctxt, KERN_COPYSCALE, Ah );

    INSERT_TASK_zpfacldlt_check( m, n, k, Ah, 0, 0, lda, uu, 0, max_valid_pivot );
  }
  else
  { // We need to tile
    // 0     b_s              n          k     m
    // '     '                '          '     '
    // +-----+-----+----------+----------+-----+
    // |     |                |                |
    // |     |                |                |
    // +-----+-----+          +                |
    // |     |pfac |          |                |
    // |     |     |          |                |
    // +-----+-----+----------+                |
    // |     |trsm |gemmt     |                |
    // |     |+    |          |                |
    // |     |copy |          |                |
    // |     |     |          |                |
    // +-----+-----+----------+----------+-----|
    // |     |trsm_async      |gmt_async |     |
    // |     |+               |          |     |
    // |     |copy_async      |          |     |
    // |     |                |          |     |
    // |     |                |          |     |
    // |     |                |          |     |
    // |     |                |          |     |
    // +-----+---------------------------+-----+
    Complex64_t* D = A;
    Complex64_t* L = D + n * lda;
    Complex64_t* U = D + n;
    Complex64_t* S = D + (n + 1) * lda;
    xkblas_matrix_descr_t* Dh = xkblas_find(D);
    
    // TODO init the matrice D
	  int Dstatus = xkblas_matrix_descr_isinit(Dh);
		if( !Dstatus )
    {
      xkblas_init_matrix_handle(Dh, (void*)D, n, n, lda, sizeof(Complex64_t), NB, NB);
      kaapi_assert_debug( 0 == xkblas_dbg_setname_with_flags( "D", Dh, 0 ) );
    }
    else
    {
      // Do not handle case where D is already initialized (yet)
      kaapi_error("zpfacldlt_check", "A is already handled, not supported\n");
      NVTX_POP
      return -1;
    }
    xkblas_auto_map( xkctxt, KERN_COPYSCALE, Dh );
    // No need to init others matrices (they will be handled by others async functions)
    //xkblas_matrix_descr_t* Lh = xkblas_find(L);
    //xkblas_matrix_descr_t* Uh = xkblas_find(U);
    //xkblas_matrix_descr_t* Sh = xkblas_find(S);

    size_t b_size = NB;
    for( size_t id_block_pivot = 0; id_block_pivot * b_size < n; id_block_pivot++ )
    { // This loop deal with D
      size_t m_pfac = MIN( b_size, n - (b_size * id_block_pivot) );
      size_t n_pfac = m_pfac;
      size_t k_pfac = MIN( n_pfac, k - (b_size * id_block_pivot) ); 
    
      INSERT_TASK_zpfacldlt_check( m_pfac, n_pfac, k_pfac,
		    Dh, id_block_pivot, id_block_pivot, lda,
		    uu, id_block_pivot * b_size, max_valid_pivot );

      // TRSM + COPY
      size_t id_block_trsm_x = id_block_pivot; 
      for( size_t id_block_trsm_y = id_block_pivot + 1; id_block_trsm_y * b_size < n; id_block_trsm_y++ )
      {
        size_t m_trsm = MIN( b_size, n - (id_block_trsm_y*b_size) );
        size_t n_trsm = MIN( b_size, n - (id_block_trsm_x*b_size) );
        Complex64_t alpha_trsm;
#if (PRECISION_d == 1 || PRECISION_s == 1)
        alpha_trsm = 1.0;
#else
        alpha_trsm = CMPLX(1.0,0.0);
#endif

        INSERT_TASK_ztrsm( CblasLeft, CblasUpper, CblasTrans, CblasUnit,
          n_trsm, m_trsm,
          alpha_trsm,
          Dh, id_block_trsm_x, id_block_trsm_x, lda,  // D
          Dh, id_block_trsm_x, id_block_trsm_y, lda );// L
        INSERT_TASK_zcopyscale_check( m_trsm, n_trsm, true,
          Dh,  id_block_pivot,  id_block_pivot, lda, // D
          Dh, id_block_trsm_x, id_block_trsm_y, lda, // L
          Dh, id_block_trsm_y, id_block_trsm_x, lda, // U
          uu, id_block_pivot * b_size, max_valid_pivot);
      }

      // GEMMT
      for( size_t id_block_gemm_x = id_block_pivot + 1; id_block_gemm_x * b_size < n; id_block_gemm_x++ )
      {
        size_t n_gemm = MIN( b_size, n - (id_block_gemm_x*b_size) );
        for( size_t id_block_gemm_y = id_block_pivot + 1; id_block_gemm_y * b_size < n; id_block_gemm_y++ )
        {
          if( id_block_gemm_y > id_block_gemm_x )
            continue;

          size_t m_gemm = MIN( b_size, n - (id_block_gemm_y*b_size) );
          size_t k_gemm = b_size;
          Complex64_t alpha_gemm;
          Complex64_t beta_gemm;
#if (PRECISION_d == 1 || PRECISION_s == 1)
          alpha_gemm = -1.0;
          beta_gemm  = +1.0;
#else
          alpha_gemm = CMPLX(-1.0,0.0);
          beta_gemm  = CMPLX(+1.0,0.0);
#endif
          INSERT_TASK_zgemm( CblasNoTrans, CblasNoTrans,
            m_gemm, n_gemm, k_gemm,
            alpha_gemm, 
                        Dh, id_block_gemm_y, id_block_pivot , lda,  // U
                        Dh, id_block_pivot , id_block_gemm_x, lda,  // L
            beta_gemm , Dh, id_block_gemm_y, id_block_gemm_x, lda); // S
        }
      }
      //return 0;
    }

    if( m > n )
    {
     // trsm + copyscale
     size_t m_trsm = m - n;
     size_t n_trsm = n;
     Complex64_t alpha_trsm;
#if (PRECISION_d == 1 || PRECISION_s == 1)
     alpha_trsm = 1.0;
#else
     alpha_trsm = CMPLX(1.0,0.0);
#endif
     xkblas_ztrsm_async( CblasLeft, CblasUpper, CblasTrans, CblasUnit,
	      n_trsm, m_trsm,
	      &alpha_trsm, D, lda,
	               L, lda);
     xkblas_zcopyscale_check_async( m_trsm, n_trsm, true,
    	  D, lda,
    	  L, lda,
    	  U, lda,
    	  uu, max_valid_pivot );
    }
    if( k > n )
    {
     // gemm (pas de gemmt possible...)
     size_t m_gemm = m - n;
     size_t n_gemm = k - n;
     size_t k_gemm = n;
     Complex64_t alpha_gemm;
     Complex64_t beta_gemm ;
#if (PRECISION_d == 1 || PRECISION_s == 1)
     alpha_gemm = -1.0;
     beta_gemm  = +1.0;
#else
     alpha_gemm = CMPLX(-1.0,0.0);
     beta_gemm  = CMPLX(+1.0,0.0);
#endif
     xkblas_zgemm_async( CblasNoTrans, CblasNoTrans,
        m_gemm, n_gemm, k_gemm,
        &alpha_gemm, U, lda,
                     L, lda,
        &beta_gemm , S, lda );
    }

  }

  NVTX_POP
}

int xkblas_zcopyscale_check_async(
	size_t M, size_t N, bool should_copy,
	Complex64_t* D, size_t ldd,
	Complex64_t* L, size_t ldl,
	Complex64_t* U, size_t ldu,
  double uu, int* max_valid_pivot)
{
  // Check does not deal with pivoting (=> no IW)
  // TODO put IW in release so we can have it for later
  NVTX_PUSH
	// TODO Check input args
	// TODO check if something to do ... n_cols > 0 

  xkblas_context_t* xkctxt = xkblas_context_get();
	xkblas_matrix_descr_t* Dh = xkblas_find(D);	
	xkblas_matrix_descr_t* Lh = xkblas_find(L);
	xkblas_matrix_descr_t* Uh = xkblas_find(U);

	int Dstatus = xkblas_matrix_descr_isinit(Dh);
	int Lstatus = xkblas_matrix_descr_isinit(Lh);
	int Ustatus = xkblas_matrix_descr_isinit(Uh);

	int n_block = 0;
	int m_block = 0;
	{
		// Try to define common NB and MB size
		if( Dstatus )
		{
			kaapi_assert_debug_m( Dh->nb == Dh->mb, "copyscale error: unsupported D splitting" );
			n_block = Dh->nb;
		}

		if( Lstatus )
		{
			if( n_block == 0 )
							n_block = Lh->mb;
			m_block = Lh->nb;
			kaapi_assert_debug_m( n_block == Lh->mb, "copyscale error: L and D splitting are incompatible" );
		}

		if( Ustatus )
		{
			if( m_block == 0 )
				m_block = Uh->mb;
			if( n_block == 0 )
				n_block = Uh->nb;
			kaapi_assert_debug_m( (n_block == Uh->nb) && (m_block == Uh->mb), "copyscale error: U splitting incompatible with L and D"  );
		}

	  xkblas_context_t* xkctxt = xkblas_context_get();
		size_t NB = xkblas_auto_tilesize(xkctxt, KERN_COPYSCALE,M,N,N); // TODO define the case for KERN_COPYSCALE
		if( n_block == 0 )
						n_block = NB;
		if( m_block == 0 )
						m_block = NB;

#if 0
		printf("[XKBLAS] cpyscale mb %d, nb %d, M %d, N %d\n", m_block, n_block, M, N);
#endif
		// init unitialised matrices
		if( !Dstatus )
			xkblas_init_matrix_handle(Dh, (void*)D, N, N, ldd, sizeof(Complex64_t), n_block, n_block);
		if( !Lstatus )
			xkblas_init_matrix_handle(Lh, (void*)L, N, M, ldl, sizeof(Complex64_t), n_block, m_block);
		if( !Ustatus )
			xkblas_init_matrix_handle(Uh, (void*)U, M, N, ldu, sizeof(Complex64_t), m_block, n_block);
	}
	kaapi_assert_debug_m( (Dh->ld == ldd) && (Dh->M == N) && (Dh->N == N), "Invalid matrice D" );
	kaapi_assert_debug_m( (Lh->ld == ldl) && (Lh->M == N) && (Lh->N == M), "Invalid matrice L" );
	kaapi_assert_debug_m( (Uh->ld == ldu) && (Uh->M == M) && (Uh->N == N), "Invalid matrice U" );

  kaapi_assert_debug( 0 == xkblas_dbg_setname_with_flags( "D", Dh, 0 ) );
  kaapi_assert_debug( 0 == xkblas_dbg_setname_with_flags( "L", Lh, 0 ) );
  kaapi_assert_debug( 0 == xkblas_dbg_setname_with_flags( "U", Uh, 0 ) );

	/* map output of A on ressources */
	xkblas_auto_map( xkctxt, KERN_COPYSCALE, Lh );

#if KAAPI_USE_TRACELIB==1
	kaapi_context_t* ctxt = xkctxt->kctxt;
	kaapi_event_t* evt = KAAPI_EVENT_GET(&ctxt->kproc, KAAPI_EVT_CALL, 0 );
	if(evt)
	{
		strncpy(evt->u.s.d0.c8,"zcpys",8);
		evt->u.s.d1.u = M;
		evt->u.s.d2.u = N;
		KAAPI_EVENT_PUSH(&ctxt->kproc, KAAPI_EVT_CALL);
	}
#endif

	for( int blockIdx_m = 0; blockIdx_m < Lh->nt; blockIdx_m++ )
	{
		int m = MIN(M - blockIdx_m * Lh->nb, Lh->nb);
		for( int blockIdx_n = 0; blockIdx_n < Lh->mt; blockIdx_n++ )
		{
			int n = MIN(N - blockIdx_n * Lh->mb, Lh->mb);

			INSERT_TASK_zcopyscale_check(m,n,should_copy,
				D(blockIdx_n, blockIdx_n), ldd,
				L(blockIdx_n, blockIdx_m), ldl,
				U(blockIdx_m, blockIdx_n), ldu,
        uu, blockIdx_n * Lh->mb, max_valid_pivot );
		}
	}
	NVTX_POP
#if 0
#if (PRECISION_d == 1)
  xkblas_sync();
	bool error = false;
	for( int i = 0; i < n; i++ )
	{
		for( int j = 0; j < m; j++ )
		{
			double delta = U[ i * ldu + j ] - Uc[ i * ldu + j ];
			double deltaL = L[ j*ldl + i ] - Lc[ j*ldl + i ];
      double abs_deltaL = (deltaL < 0) ? -deltaL : deltaL;
      double abs_Lc = (Lc[j*ldl+i] < 0) ? -Lc[j*ldl+i] : Lc[j*ldl+i];
      /*
      if( U[i*ldu+j] != Uc[i*ldu+j] )
      {
        printf("Error on U[%d,%d], %E vs %E\n", i, j, U[i*ldu+j], Uc[i*ldu+j]);
        error = true;
      }
      if( L[j*ldl+i] != Uc[j*ldl+i] )
      {
        printf("Error on L[%d,%d], %E vs %E\n", j, i, L[j*ldu+i], Lc[j*ldu+i]);
        error = true;
      }
      */
			if( delta * delta > 0.00000000001 || delta != 0 && Uc[i*ldu+j]==0.)
			{
				printf("Invalid values on U[%d][%d] %E vs %E delta %E\n", i, j, U[i*ldu+j], Uc[i*ldu+j], delta);
				printf("L[%d][%d] is %E -> %E vs %E\n", j, i, Li[j*ldl+i], L[j*ldl+i], Lc[j*ldl+i]);
				error = true;
				//abort();
			}
			else if( deltaL * deltaL > 1e-13 )
			{
				printf("Invalid values on L[%d][%d] %E vs %E delta %E\n", j, i, L[j*ldl+i], Lc[j*ldu+i], delta);	
        error = true;
      }
      else if( abs_Lc != 0 && abs_deltaL/abs_Lc > 5*1e-11 )
      {
				printf("Invalid values on (scaled) L[%d][%d] %E vs %E delta %E sd %E\n", j, i, L[j*ldl+i], Lc[j*ldu+i], delta, abs_deltaL/abs_Lc);	
        error = true;
      }
			else
			{
				//printf("Valid values on U[%d][%d] %E vs %E delta %E\n", i, j, U[i*ldu+j], Uc[i*ldu+j], delta);
			}
		}
	}

	if( error )
	{
					//printf("ran with G (%d,%d) and B (%d,%d)\n", G.x, G.y, B.x, B.y);
			printf("ran copyscale M %d N %d\n", M, N);		
      abort();
	}

	free( Li );
	free( Lc );
	free( Uc );
	free( Dc );
#endif
#endif
  return 0;
}

int xkblas_zcopyscale_async(
	size_t M, size_t N, bool should_copy,
	int* IW,
	Complex64_t* D, size_t ldd,
	Complex64_t* L, size_t ldl,
	Complex64_t* U, size_t ldu)
{
	NVTX_PUSH
#if 0
	printf("[XKBLAS] copyscale M %d, N %d, D %p, ldd %d, L %p, ldl %d, U %p, ldu %d\n",
									M, N, D, ldd, L, ldl, U, ldu );
#endif
	// TODO Check input args
	if( ldd < N )
	{
		kaapi_error("zcopyscale", "Invalid value for ldd\n");
	NVTX_POP
		return -5;
	}
	if( ldl < N )
	{
		kaapi_error("zcopyscale", "Invalid value for ldl\n");
	NVTX_POP
		return -7;
	}
	if( ldu < M )
	{
		kaapi_error("zcopyscale", "Invalid value for ldu\n");
	NVTX_POP
		return -9;
	}
	
	// TODO check if something to do ... n_cols > 0 
  xkblas_context_t* xkctxt = xkblas_context_get();

	// get default tile size and initialize internal descriptor if not yet	
	xkblas_matrix_descr_t* Dh = xkblas_find(D);	
	xkblas_matrix_descr_t* Lh = xkblas_find(L);
	xkblas_matrix_descr_t* Uh = xkblas_find(U);
	// TODO IW handle add desc

	int Dstatus = xkblas_matrix_descr_isinit(Dh);
	int Lstatus = xkblas_matrix_descr_isinit(Lh);
	int Ustatus = xkblas_matrix_descr_isinit(Uh);

	int n_block = 0;
	int m_block = 0;
	{
		// Try to define common NB and MB size
		if( Dstatus )
		{
			kaapi_assert_debug_m( Dh->nb == Dh->mb, "copyscale error: unsupported D splitting" );
			n_block = Dh->nb;
		}

		if( Lstatus )
		{
			if( n_block == 0 )
							n_block = Lh->mb;
			m_block = Lh->nb;
			kaapi_assert_debug_m( n_block == Lh->mb, "copyscale error: L and D splitting are incompatible" );
		}

		if( Ustatus )
		{
			if( m_block == 0 )
				m_block = Uh->mb;
			if( n_block == 0 )
				n_block = Uh->nb;
			kaapi_assert_debug_m( (n_block == Uh->nb) && (m_block == Uh->mb), "copyscale error: U splitting incompatible with L and D"  );
		}

	  xkblas_context_t* xkctxt = xkblas_context_get();
		size_t NB = xkblas_auto_tilesize(xkctxt, KERN_COPYSCALE,M,N,N); // TODO define the case for KERN_COPYSCALE
		if( n_block == 0 )
						n_block = NB;
		if( m_block == 0 )
						m_block = NB;

#if 0
		printf("[XKBLAS] cpyscale mb %d, nb %d, M %d, N %d\n", m_block, n_block, M, N);
#endif
		// init unitialised matrices
		if( !Dstatus )
			xkblas_init_matrix_handle(Dh, (void*)D, N, N, ldd, sizeof(Complex64_t), n_block, n_block);
		if( !Lstatus )
			xkblas_init_matrix_handle(Lh, (void*)L, N, M, ldl, sizeof(Complex64_t), n_block, m_block);
		if( !Ustatus )
			xkblas_init_matrix_handle(Uh, (void*)U, M, N, ldu, sizeof(Complex64_t), m_block, n_block);
	}
	kaapi_assert_debug_m( (Dh->ld == ldd) && (Dh->M == N) && (Dh->N == N), "Invalid matrice D" );
	kaapi_assert_debug_m( (Lh->ld == ldl) && (Lh->M == N) && (Lh->N == M), "Invalid matrice L" );
	kaapi_assert_debug_m( (Uh->ld == ldu) && (Uh->M == M) && (Uh->N == N), "Invalid matrice U" );

  kaapi_assert_debug( 0 == xkblas_dbg_setname_with_flags( "D", Dh, 0 ) );
  kaapi_assert_debug( 0 == xkblas_dbg_setname_with_flags( "L", Lh, 0 ) );
  kaapi_assert_debug( 0 == xkblas_dbg_setname_with_flags( "U", Uh, 0 ) );

	/* map output of A on ressources */
	xkblas_auto_map( xkctxt, KERN_COPYSCALE, Lh );

#if KAAPI_USE_TRACELIB==1
	kaapi_context_t* ctxt = xkctxt->kctxt;
	kaapi_event_t* evt = KAAPI_EVENT_GET(&ctxt->kproc, KAAPI_EVT_CALL, 0 );
	if(evt)
	{
		strncpy(evt->u.s.d0.c8,"zcpys",8);
		evt->u.s.d1.u = M;
		evt->u.s.d2.u = N;
		KAAPI_EVENT_PUSH(&ctxt->kproc, KAAPI_EVT_CALL);
	}
#endif

  //for( int i = 0; i < N; i++ )
  //{
  //  if( IW[i] <= 0 )
  //  {
  //    printf("IW[%d] <= 0\n", i);
  //  }
  //}



  // CHECK
#if 0
#if (PRECISION_d == 1)
  xkblas_sync();
	int n = N;
  int m = M;
	/*
	const double* Dc = D;
	double* Uc = U;
	double* Lc = L;
	*/

	double* Dc = (double*) malloc( N * ldd * sizeof(double) );
	double* Uc = (double*) malloc( N * ldu * sizeof(double) );
	double* Lc = (double*) malloc( M * ldl * sizeof(double) );
	double* Li = (double*) malloc( M * ldl * sizeof(double) );
	memset( Uc, 0, N * ldu * sizeof(double) );
	memcpy( Lc, L, M * ldl * sizeof(double) );
	memcpy( Li, L, M * ldl * sizeof(double) );
	memcpy( Dc, D, N * ldd * sizeof(double) );
	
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
#endif
#endif


	for( int blockIdx_m = 0; blockIdx_m < Lh->nt; blockIdx_m++ )
	{
		int m = MIN(M - blockIdx_m * Lh->nb, Lh->nb);
		bool has_prev = false;
		for( int blockIdx_n = 0; blockIdx_n < Lh->mt; blockIdx_n++ )
		{
			int n = MIN(N - blockIdx_n * Lh->mb, Lh->mb);

			if( IW[ blockIdx_n * Lh->mb + n - 1 ] <= 0 )
			{
        printf("2x2\n");
				int n2 = MIN(N - (blockIdx_n+1) * Lh->mb, Lh->mb);
				INSERT_TASK_zcopyscale2(m,n,n2,should_copy, has_prev,
					IW + (blockIdx_n * Lh->mb),
          D(blockIdx_n  , blockIdx_n  ), ldd,
          D(blockIdx_n+1, blockIdx_n  ), ldd,
          D(blockIdx_n+1, blockIdx_n+1), ldd,
          L(blockIdx_n  , blockIdx_m  ), ldl,
          L(blockIdx_n+1, blockIdx_m  ), ldl,
          U(blockIdx_m  , blockIdx_n  ), ldu,
          U(blockIdx_m  , blockIdx_n+1), ldu );
        has_prev = true;
			}
			else
			{
				INSERT_TASK_zcopyscale(m,n,should_copy, has_prev,
					IW + (blockIdx_n * Lh->mb),
					D(blockIdx_n, blockIdx_n), ldd,
					L(blockIdx_n, blockIdx_m), ldl,
					U(blockIdx_m, blockIdx_n), ldu );
				has_prev = false;
			}
		}
	}
	NVTX_POP
#if 0
#if (PRECISION_d == 1)
  xkblas_sync();
	bool error = false;
	for( int i = 0; i < n; i++ )
	{
		for( int j = 0; j < m; j++ )
		{
			double delta = U[ i * ldu + j ] - Uc[ i * ldu + j ];
			double deltaL = L[ j*ldl + i ] - Lc[ j*ldl + i ];
      double abs_deltaL = (deltaL < 0) ? -deltaL : deltaL;
      double abs_Lc = (Lc[j*ldl+i] < 0) ? -Lc[j*ldl+i] : Lc[j*ldl+i];
      /*
      if( U[i*ldu+j] != Uc[i*ldu+j] )
      {
        printf("Error on U[%d,%d], %E vs %E\n", i, j, U[i*ldu+j], Uc[i*ldu+j]);
        error = true;
      }
      if( L[j*ldl+i] != Uc[j*ldl+i] )
      {
        printf("Error on L[%d,%d], %E vs %E\n", j, i, L[j*ldu+i], Lc[j*ldu+i]);
        error = true;
      }
      */
			if( delta * delta > 0.00000000001 || delta != 0 && Uc[i*ldu+j]==0.)
			{
				printf("Invalid values on U[%d][%d] %E vs %E delta %E\n", i, j, U[i*ldu+j], Uc[i*ldu+j], delta);
				printf("L[%d][%d] is %E -> %E vs %E\n", j, i, Li[j*ldl+i], L[j*ldl+i], Lc[j*ldl+i]);
				error = true;
				//abort();
			}
			else if( deltaL * deltaL > 1e-13 )
			{
				printf("Invalid values on L[%d][%d] %E vs %E delta %E\n", j, i, L[j*ldl+i], Lc[j*ldu+i], delta);	
        error = true;
      }
      else if( abs_Lc != 0 && abs_deltaL/abs_Lc > 5*1e-11 )
      {
				printf("Invalid values on (scaled) L[%d][%d] %E vs %E delta %E sd %E\n", j, i, L[j*ldl+i], Lc[j*ldu+i], delta, abs_deltaL/abs_Lc);	
        error = true;
      }
			else
			{
				//printf("Valid values on U[%d][%d] %E vs %E delta %E\n", i, j, U[i*ldu+j], Uc[i*ldu+j], delta);
			}
		}
	}

	if( error )
	{
					//printf("ran with G (%d,%d) and B (%d,%d)\n", G.x, G.y, B.x, B.y);
			printf("ran copyscale M %d N %d\n", M, N);		
      abort();
	}

	free( Li );
	free( Lc );
	free( Uc );
	free( Dc );
#endif
#endif
  return 0;
}

/* CPU driver */
extern int xkblas_zcopyscale_native(
	size_t m, size_t n, bool should_copy,
	int* IW,
	Complex64_t* D, size_t ldd,
	Complex64_t* L, size_t ldl,
	Complex64_t* U, size_t ldu)
{
#if (PRECISION_d == 1)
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
#endif
	return 0;
}

int xkblas_zniv12_sync(
	int nrows,
	int nass1, int nelim,
	int* IW,
	Complex64_t* A, int nfront,
	Complex64_t* A_SON, int ncols, int cb_compressed)
{
				// c'est sale
#if KAAPI_USE_CUDA
	kaapi_driver_t* driver = kaapi_offload_driver_bytype( KAAPI_PROC_TYPE_CUDA );
#endif
#if KAAPI_USE_HIP
	kaapi_driver_t* driver = kaapi_offload_driver_bytype( KAAPI_PROC_TYPE_HIP );
#endif
	driver->f_zniv12_sync( nrows, nass1, nelim, IW, A, nfront, A_SON, ncols, cb_compressed );
	return 0;
}
