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
 * @comment ...
 * @author Pierre-Etienne Polet
 * @date 2025-12-12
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
#define TASK_NAME zpfacldlt_check
#define STRNAME  "zpfacldlt_check"
#define NAME(x) x##_##zpfacldlt_check
#define PNAME(x) zpfacldlt_check##_##x
#define SIZE_NPARAM 1
#define NPARAM 1
#define MODE_PARAM {KAAPI_ACCESS_MODE_RW}
#define ADDR_PARAM {&arg->A}
#define VIEW_PARAM {\
    { &arg->m, &arg->m, &arg->lda}}
#define FORMAT_TYPE kaapi_dcplx_format
#define SIZEOF_TYPE sizeof(Complex64_t)
#define DOT_COLOR "peachpuff2"
#define TASK_FLOPS FLOPS_ZPFACLDLT(arg->n,arg->m,arg->k)
#define TASK_DATA  DATA_ZPFACLDLT(arg->n,arg->m,arg->k)
// TODO redefine task FLOP and TASK DATA

/**
 *
 * @ingroup CORE_Complex64_t
 *
 */
 typedef struct {
	size_t m;
	size_t n;
  size_t k;
	kaapi_access_t A;
	size_t lda;
  double uu;
  int offset_pivot;
  int *max_valid_pivot;
#if KAAPI_DEBUG
	void* A_host_ptr;
	size_t Am;
	size_t An;
#endif
} NAME(Arg);

static kaapi_format_id_t NAME(task_fmtid) = 0;

void INSERT_TASK_zpfacldlt_check(
	size_t m, size_t n, size_t k,
	xkblas_matrix_descr_t *Ah, size_t Am, size_t An, size_t lda,
  double uu, int offset_pivot, int* max_valid_pivot )
{
  //printf("%s(%ld, %ld, %ld, %p %ld %ld, %ld, %lf, %p=%d)\n", __func__, m, n, k, Ah, Am, An, lda, uu, max_valid_pivot, *max_valid_pivot);
		// Common for all tasks
	kaapi_task_t* task;
	xkblas_context_t* ctxt = xkblas_context_get();
	kaapi_thread_t* thread = ctxt->kthread;
	size_t tasksize = sizeof(NAME(Arg)) + sizeof(kaapi_task_withperfcnt_t);
	task = kaapi_task_alloc( thread, NAME(task_fmtid), tasksize );
	NAME(Arg)* taskarg = kaapi_task_getargst((kaapi_task_withperfcnt_t*)task,NAME(Arg));

		// Init args
	taskarg->m = m;
	taskarg->n = n;
	taskarg->k = k;
	taskarg->uu = uu;
  taskarg->offset_pivot = offset_pivot;
  taskarg->max_valid_pivot = max_valid_pivot;
  kaapi_update_dependencies( thread, &taskarg->A, task,
		KAAPI_ACCESS_MODE_RW, xkblas_get_handle(Ah, Am, An) );	
	//printf("Dh %p, Dm %d/%d, Dn %d/%d %p - %p\n", Dh, Dm, Dh->mt, Dn, Dh->nt, &taskarg->D, xkblas_get_handle(Dh, Dm, Dn) );
	taskarg->lda = lda;
#if KAAPI_DEBUG
	taskarg->A_host_ptr = taskarg->A.data;
	taskarg->Am = Am;
	taskarg->An = An;
#endif

	// ????
#if KAAPI_USE_OCR
    		// OCR on the L (because RW) -> maybe U -> R, L -> W
	kaapi_task_set_ld(task, KAAPI_TASK_OCR_PARAM, 0);
#else
	uint16_t ldid = xkblas_get_ld(Ah, Am, An);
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
extern void cuda_zpfacldlt_check( 
	cublasHandle_t handle, size_t m, size_t n, size_t k,
	const cuDoubleComplex* A, size_t lda,
  double uu, int offset_pivot, int* max_valid_pivot );

static void NAME(task_body_gpu)( kaapi_task_t* task, kaapi_thread_t* thread, void* handle )
{
	NAME(Arg)* args = (NAME(Arg)*)kaapi_task_getargs(task);
#if 0 // KAAPI_DEBUG
	printf("%x:: task:%p %s: D[%p/%p](%i,%i) L[%p/%p](%i,%i) U[%p/%p](%i,%i)\n", pthread_self(), task, __func__,
		arg->D_host_ptr, arg->D.data, arg->Dm, arg->Dn,
		arg->L_host_ptr, arg->L.data, arg->Lm, arg->Ln,
		arg->U_host_ptr, arg->U.data, arg->Um, arg->Un);
#endif
	cuda_zpfacldlt_check( (cublasHandle_t) handle, args->m, args->n, args->k,
			(cuDoubleComplex*) args->A.data, args->lda, 
      args->uu, args->offset_pivot, args->max_valid_pivot );
}

#endif


#include "task_format.h"

