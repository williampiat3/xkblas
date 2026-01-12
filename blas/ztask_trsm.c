/**
 *
 * @file quark/codelet_ztrsm.c
 *
 * @copyright 2009-2014 The University of Tennessee and The University of
 *                      Tennessee Research Foundation. All rights reserved.
 * @copyright 2012-2018 Bordeaux INP, CNRS (LaBRI UMR 5800), Inria,
 *                      Univ. Bordeaux. All rights reserved.
 *
 ***
 *
 * @brief Chameleon ztrsm Quark codelet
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
 * @author Thierry Gautier
 * @date 2018-11-20
 * @precisions normal z -> c d s
 *
 */
#include "common.h"
#include "xkblas.h"
#include "ztask.h"
#include "ztask_internal.h"

// for TRSM
#define ROWDIM(v,m,n) ((v) == CblasLeft ? m : n)
#define COLDIM(v,m,n) ((v) == CblasLeft ? m : n)

#define STR_EXPAND(tok) #tok
#define TASK_NAME ztrsm
#define STRNAME  "ztrsm"
#define NAME2(x,s) x##_##s
#define NAME(x) NAME2(x,ztrsm)
#define PNAME(x) ztrsm##_##x
#define SIZE_NPARAM 2
#define NPARAM 2
#define MODE_PARAM {KAAPI_ACCESS_MODE_R,KAAPI_ACCESS_MODE_RW }
#define ADDR_PARAM {&arg->A, &arg->B}
#define VIEW_PARAM {\
    {ROWDIM(arg->side, &arg->m, &arg->n), COLDIM(arg->side, &arg->m, &arg->n), &arg->lda}, \
    {&arg->m, &arg->n, &arg->ldb}}
#define FORMAT_TYPE kaapi_dcplx_format
#define SIZEOF_TYPE sizeof(Complex64_t)
#define DOT_COLOR "darkorchid2"
#define TASK_FLOPS FLOPS_ZTRSM(arg->side,arg->m,arg->n)
#define TASK_DATA  DATA_ZTRSM(arg->side,arg->m,arg->n)

/**
 *
 * @ingroup CORE_Complex64_t
 *
 */
 typedef struct {
  int side;
  int uplo;
  int transA;
  int diag;
  size_t m;
  size_t n;
  Complex64_t alpha;
  kaapi_access_t A;
  size_t lda;
  kaapi_access_t B;
  size_t ldb;
#if KAAPI_DEBUG
  /* debug */
	void* A_host_ptr;
	void* B_host_ptr;
  size_t Am;
  size_t An;
  size_t Bm;
  size_t Bn;
#endif
  xkblas_mode_math_t mm;
} NAME(Arg);

static kaapi_format_id_t NAME(task_fmtid) = 0;

void INSERT_TASK_ztrsm(
    int side, int uplo, int transA, int diag,
    size_t m, size_t n, 
    Complex64_t alpha, xkblas_matrix_descr_t *Ah, size_t Am, size_t An, size_t lda,
    xkblas_matrix_descr_t *Bh, size_t Bm, size_t Bn, size_t ldb)
{
    //printf("%s(%d, %d, %d, %d, %ld, %ld, %p %ld %ld, %ld, %p %ld %ld, %ld)\n",
    //    __func__, side, uplo, transA, diag, m, n, Ah, Am, An, lda, Bh, Bm, Bn, ldb);
    kaapi_task_t* task;
    xkblas_context_t* ctxt = xkblas_context_get();
    kaapi_thread_t* thread = ctxt->kthread;
    size_t tasksize = sizeof(NAME(Arg)) + sizeof(kaapi_task_withperfcnt_t);
    task = kaapi_task_alloc( thread, NAME(task_fmtid), tasksize );
    NAME(Arg)* taskarg = kaapi_task_getargst((kaapi_task_withperfcnt_t*)task,NAME(Arg));

    taskarg->side = side;
    taskarg->uplo = uplo;
    taskarg->transA = transA;
    taskarg->diag = diag;
    taskarg->m = m;
    taskarg->n = n;
#if BUG_2022_03_18 && defined(PRECISION_d)
{
  double* A = Ah->addr;
  double* B = Bh->addr;
printf("%p:: %30.30s: thread: %p, task: %p, READ(%p,%i,%i)/handle: %p, READWRITE(%p,%i,%i)/handle: %p\n", 
   pthread_self(), __FUNCTION__, thread, task, 
   A, Am, An, xkblas_get_handle(Ah, Am, An),
   B, Bm, Bn, xkblas_get_handle(Bh, Bm, Bn)); 
}
#endif
    taskarg->alpha = alpha;
    kaapi_update_dependencies(thread, &taskarg->A, task,
        KAAPI_ACCESS_MODE_R, xkblas_get_handle(Ah, Am, An));
    taskarg->lda = lda;
    kaapi_update_dependencies(thread, &taskarg->B, task,
        KAAPI_ACCESS_MODE_RW, xkblas_get_handle(Bh, Bm, Bn));
    taskarg->ldb = ldb;
    taskarg->mm = xkblas_get_modemath();
#if KAAPI_DEBUG
		taskarg->A_host_ptr = taskarg->A.data;
		taskarg->B_host_ptr = taskarg->B.data;
    taskarg->Am = Am;
    taskarg->An = An;
    taskarg->Bm = Bm;
    taskarg->Bn = Bn;
#endif
#if KAAPI_USE_OCR 
    /* OCR on the second parameter */
    kaapi_task_set_ld(task, KAAPI_TASK_OCR_PARAM, 1);
#else
    uint16_t ldid = xkblas_get_ld(Bh, Bm, Bn);
    kaapi_task_set_ld(task, KAAPI_TASK_LD_BOUND, ldid);
#endif
    kaapi_taskflag_set(task, KAAPI_TASK_PERFCNT);
    kaapi_task_commit( thread, task );
}


static void NAME(task_body_cpu)( kaapi_task_t* task, kaapi_thread_t* thread )
{
  NAME(Arg)* arg = (NAME(Arg)*)kaapi_task_getargs(task);
#if 0//KAAPI_DEBUG
  printf("%s: %s x = %s \n",__func__,
      kaapi_dbg_get_name(arg->A.data),
      kaapi_dbg_get_name(arg->B.data)
  );
#endif
  xkblas_ztrsm_async(
      arg->side, arg->uplo, arg->transA, arg->diag,
      arg->m, arg->n,
      &arg->alpha, arg->A.data, arg->lda,
      arg->B.data, arg->ldb
  );
}

#if KAAPI_USE_CUDA||KAAPI_USE_HIP
static void NAME(task_body_gpu)( kaapi_task_t* task, kaapi_thread_t* thread, void* handle )
{
  NAME(Arg)* arg = (NAME(Arg)*)kaapi_task_getargs(task);
#if 0//KAAPI_DEBUG
  printf("%s[%d,%d]: A[%p](%i,%i) X = B[%p](%i,%i)\n",__func__,
      arg->m, arg->n, arg->A_host_ptr, arg->Am, arg->An, arg->B_host_ptr, arg->Bm, arg->Bn
  );
#endif

  cublasStatus_t res;
  res = cublasZtrsm((cublasHandle_t)handle,
        cblas2cublas_side(arg->side), cblas2cublas_uplo(arg->uplo),
        cblas2cublas_op(arg->transA), cblas2cublas_diag(arg->diag),
        arg->m, arg->n,
        (const cuDoubleComplex*)&arg->alpha,
        arg->A.data, arg->lda,
        arg->B.data, arg->ldb);
  kaapi_assert(res == CUBLAS_STATUS_SUCCESS);
}
#endif

#include "task_format.h"
