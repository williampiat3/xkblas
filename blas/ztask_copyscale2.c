/**
 *
 * @file codelet_zgemm.c
 *
 * @copyright 2009-2014 The University of Tennessee and The University of
 *                      Tennessee Research Foundation. All rights reserved.
 * @copyright 2012-2016 Bordeaux INP, CNRS (LaBRI UMR 5800), Inria,
 *                      Univ. Bordeaux. All rights reserved.
 *
 ***
 *
 * @brief Chameleon zgemm StarPU codelet
 *
 * @version 1.0.0
 * @comment This file has been automatically generated
 *          from Plasma 2.5.0 for CHAMELEON 1.0.0
 * @author Hatem Ltaief
 * @author Jakub Kurzak
 * @author Mathieu Faverge
 * @author Emmanuel Agullo
 * @author Cedric Castagnede
 * @author Philippe Virouleau
 * @author Thierry Gautier, add zgemmt based on zgemm
 * @author Pierre-Etienne Polet
 * @date 2024-01-24
 * @precisions normal z -> c d s
 *
 */
#include "common.h"
#include "xkblas.h"
#include "ztask.h"
#include "ztask_internal.h"

#define ROWDIM(v,m,n) ((v) == CblasNoTrans ? m : n)
#define COLDIM(v,m,n) ((v) == CblasNoTrans ? n : m)

#define STR_EXPAND(tok) #tok
#define TASK_NAME zcopyscale2
#define STRNAME  "zcopyscale2"
#define NAME(x) x##_##zcopyscale2
#define PNAME(x) zcopyscale2##_##x
#define SIZE_NPARAM 7
#define NPARAM 7
#define MODE_PARAM {KAAPI_ACCESS_MODE_R,KAAPI_ACCESS_MODE_R,KAAPI_ACCESS_MODE_R,KAAPI_ACCESS_MODE_RW,KAAPI_ACCESS_MODE_RW,arg->has_prev ? KAAPI_ACCESS_MODE_RW:KAAPI_ACCESS_MODE_W,arg->has_prev ? KAAPI_ACCESS_MODE_RW:KAAPI_ACCESS_MODE_W}
#define ADDR_PARAM {&arg->D, &arg->D2, &arg->D3, &arg->L, &arg->L2, &arg->U, &arg->U2}
#define VIEW_PARAM {\
    { &arg->n , &arg->n , &arg->ldd }, \
    { &arg->n , &arg->n2, &arg->ldd2}, \
    { &arg->n2, &arg->n2, &arg->ldd3}, \
    { &arg->n , &arg->m , &arg->ldl }, \
    { &arg->n2, &arg->m , &arg->ldl2}, \
    { &arg->m , &arg->n , &arg->ldu }, \
    { &arg->m , &arg->n2, &arg->ldu2}}
//    { &arg->n, &__one, &arg->n }, IW
#define FORMAT_TYPE kaapi_dcplx_format
#define SIZEOF_TYPE sizeof(Complex64_t)
#define DOT_COLOR "peachpuff2"
#define TASK_FLOPS FLOPS_ZCOPYSCALE(arg->n,arg->m)
#define TASK_DATA  DATA_ZCOPYSCALE(arg->n,arg->m)
// TODO redefine task FLOP and TASK DATA

/**
 *
 * @ingroup CORE_Complex64_t
 *
 */
 typedef struct {
	size_t m;
	size_t n;
	size_t n2;
	bool should_copy;
	bool has_prev;
	int* IW_loc;
//	kaapi_access_t IW;
	kaapi_access_t D;
	size_t ldd;
	kaapi_access_t D2;
	size_t ldd2;
	kaapi_access_t D3;
	size_t ldd3;
	kaapi_access_t L;
	size_t ldl;
	kaapi_access_t L2;
	size_t ldl2;
	kaapi_access_t U;
	size_t ldu;
	kaapi_access_t U2;
	size_t ldu2;
} NAME(Arg);

static kaapi_format_id_t NAME(task_fmtid) = 0;

void INSERT_TASK_zcopyscale2(
	size_t m, size_t n, size_t n2, bool should_copy, bool has_prev,
	int* IW_loc,
//	xkblas_matrix_descr_t *IWh, size_t IWm, size_t IWn,
	xkblas_matrix_descr_t *Dh , size_t Dm , size_t Dn , size_t ldd ,
	xkblas_matrix_descr_t *Dh2, size_t Dm2, size_t Dn2, size_t ldd2,
	xkblas_matrix_descr_t *Dh3, size_t Dm3, size_t Dn3, size_t ldd3,
	xkblas_matrix_descr_t *Lh , size_t Lm , size_t Ln , size_t ldl ,
	xkblas_matrix_descr_t *Lh2, size_t Lm2, size_t Ln2, size_t ldl2,
	xkblas_matrix_descr_t *Uh , size_t Um , size_t Un , size_t ldu ,
	xkblas_matrix_descr_t *Uh2, size_t Um2, size_t Un2, size_t ldu2 )
{
		// Common for all tasks
	kaapi_task_t* task;
	xkblas_context_t* ctxt = xkblas_context_get();
	kaapi_thread_t* thread = ctxt->kthread;
	size_t tasksize = sizeof(NAME(Arg)) + sizeof(kaapi_task_withperfcnt_t);
	task = kaapi_task_alloc( thread, NAME(task_fmtid), tasksize );
	NAME(Arg)* taskarg = kaapi_task_getargst((kaapi_task_withperfcnt_t*)task,NAME(Arg));

		// Init args
		// 2x2 Args
#if 0
	printf("2x2 access:\n");
	printf("D1 %p %d %d - %p\n", Dh, Dm, Dn   , xkblas_get_handle(Dh, Dm, Dn));
	printf("D2 %p %d %d - %p\n", Dh2, Dm2, Dn2, xkblas_get_handle(Dh2, Dm2, Dn2));
	printf("D3 %p %d %d - %p\n", Dh3, Dm3, Dn3, xkblas_get_handle(Dh3, Dm3, Dn3));
	printf("L1 %p %d %d - %p\n", Lh, Lm, Ln   , xkblas_get_handle(Lh, Lm, Ln));
	printf("L2 %p %d %d - %p\n", Lh2, Lm2, Ln2, xkblas_get_handle(Lh2, Lm2, Ln2));
	printf("U1 %p %d %d - %p\n", Uh, Um, Un   , xkblas_get_handle(Uh, Um, Un));
	printf("U2 %p %d %d - %p\n", Uh2, Um2, Un2, xkblas_get_handle(Uh2, Um2, Un2));
#endif
	
	taskarg->n2 = n2; // Should be equal to Dm3 and Dn3
	kaapi_update_dependencies( thread, &taskarg->D2, task, KAAPI_ACCESS_MODE_R, xkblas_get_handle(Dh2, Dm2, Dn2) );
	kaapi_update_dependencies( thread, &taskarg->D3, task, KAAPI_ACCESS_MODE_R, xkblas_get_handle(Dh3, Dm3, Dn3) );
	taskarg->ldd2 = ldd2;
	taskarg->ldd3 = ldd3;
	kaapi_update_dependencies( thread, &taskarg->L2, task, KAAPI_ACCESS_MODE_RW, xkblas_get_handle(Lh2, Lm2, Ln2) );
	taskarg->ldl2 = ldl2;
	kaapi_update_dependencies( thread, &taskarg->U2, task, KAAPI_ACCESS_MODE_W, xkblas_get_handle(Uh2, Um2, Un2) );
	taskarg->ldu2 = ldu2;

		// Default args
	taskarg->m = m;
	taskarg->n = n;
	taskarg->should_copy = should_copy;
	taskarg->has_prev = has_prev;
	kaapi_update_dependencies( thread, &taskarg->D, task,
		KAAPI_ACCESS_MODE_R, xkblas_get_handle(Dh, Dm, Dn) );	
	//printf("Dh %p, Dm %d/%d, Dn %d/%d %p - %p\n", Dh, Dm, Dh->mt, Dn, Dh->nt, &taskarg->D, xkblas_get_handle(Dh, Dm, Dn) );
	taskarg->ldd = ldd;

	kaapi_update_dependencies( thread, &taskarg->L, task,
		KAAPI_ACCESS_MODE_RW, xkblas_get_handle(Lh, Lm, Ln) );	
	//printf("Lh %p, Lm %d/%d, Ln %d/%d %p - %p\n", Lh, Lm, Lh->mt, Ln, Lh->nt, &taskarg->L, xkblas_get_handle(Lh, Lm, Ln));
	taskarg->ldl = ldl;
	
	kaapi_update_dependencies( thread, &taskarg->U, task,
		KAAPI_ACCESS_MODE_W, xkblas_get_handle(Uh, Um, Un) );	
	//printf("Uh %p, Um %d/%d, Un %d/%d %p - %p\n", Uh, Um, Uh->mt, Un, Uh->nt, &taskarg->U, xkblas_get_handle(Uh, Um, Un));

	taskarg->ldu = ldu;

	taskarg->IW_loc = IW_loc;

	//kaapi_update_dependencies( thread, &taskarg->IW, task, KAAPI_ACCESS_MODE_R, xkblas_get_handle(IWh, IWm, IWn) );	

	// ????
#if KAAPI_USE_OCR
    		// OCR on the L (because RW) -> maybe U -> R, L -> W
	kaapi_task_set_ld(task, KAAPI_TASK_OCR_PARAM, 3);
#else
	uint16_t ldid = xkblas_get_ld(Lh, Lm, Ln);
	kaapi_task_set_ld(task, KAAPI_TASK_LD_BOUND, ldid);
#endif
    
	kaapi_taskflag_set(task, KAAPI_TASK_PERFCNT);
	kaapi_task_commit( thread, task );	
}


static void NAME(task_body_cpu)( kaapi_task_t* task, kaapi_thread_t* thread )
{
	/*
  NAME(Arg)* arg = (NAME(Arg)*)kaapi_task_getargs(task);
  
  xkblas_zcopyscale_native(
      arg->m, arg->n, arg->should_copy,
      NULL,
//    arg->IW.data, 
      arg->D.data, arg->ldd,
      arg->L.data, arg->ldl,
      arg->U.data, arg->ldu
  );
	*/
}

#if KAAPI_USE_CUDA||KAAPI_USE_HIP
extern void cuda_zcopyscale2( 
	cudaStream_t cuda_stream, size_t m, size_t n, bool should_copy, bool has_prev,
        int* IW,
	const cuDoubleComplex* D, size_t ldd,
	const cuDoubleComplex* D2, size_t ldd2,
	const cuDoubleComplex* D3, size_t ldd3,
	cuDoubleComplex* L, size_t ldl,
	cuDoubleComplex* L2, size_t ldl2,
	cuDoubleComplex* U, size_t ldu,
	cuDoubleComplex* U2, size_t ldu2 );

static void NAME(task_body_gpu)( kaapi_task_t* task, kaapi_thread_t* thread, void* handle )
{
	NAME(Arg)* arg = (NAME(Arg)*)kaapi_task_getargs(task);
#if 0 // KAAPI_DEBUG
	printf("%x:: task:%p %s: D[%p/%p](%i,%i) L[%p/%p](%i,%i) U[%p/%p](%i,%i)\n", pthread_self(), task, __func__,
		arg->D_host_ptr, arg->D.data, arg->Dm, arg->Dn,
		arg->L_host_ptr, arg->L.data, arg->Lm, arg->Ln,
		arg->U_host_ptr, arg->U.data, arg->Um, arg->Un);
#endif
	
	cudaStream_t cuda_stream;
	cublasGetStream( (cublasHandle_t) handle, &cuda_stream ); // TODO check error
	cuda_zcopyscale2( cuda_stream, arg->m, arg->n, arg->should_copy, arg->has_prev,
			arg->IW_loc, //(int*) arg->IW.data, 
			(const cuDoubleComplex*) arg->D.data, arg->ldd, 
			(const cuDoubleComplex*) arg->D2.data, arg->ldd2, 
			(const cuDoubleComplex*) arg->D3.data, arg->ldd3, 
			(cuDoubleComplex*) arg->L.data, arg->ldl, 
			(cuDoubleComplex*) arg->L2.data, arg->ldl2, 
			(cuDoubleComplex*) arg->U.data, arg->ldu,
			(cuDoubleComplex*) arg->U2.data, arg->ldu2 );
}

#endif


#include "task_format.h"

