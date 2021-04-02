/**
 *
 * @file task_zswap.c
 *
 * @copyright 2021 - INRIA
 *
 * @author Thierry Gautier
 * @precisions normal z -> c d s
 *
 */
#include "common.h"
#include "xkblas.h"
#include "task_z.h"
#include "task_z_internal.h"

#define ROWDIM(v,m,n) ((v) == CblasLeft ? m : n)
#define COLDIM(v,m,n) ((v) == CblasLeft ? n : m)

/* In the following macro arg is of type of the task argument structure */
#define STR_EXPAND(tok) #tok
#define TASK_NAME zswap
#define STRNAME  STR_EXPAND(TASK_NAME)
#define NAME(x) x##_##zswap
#define PNAME(x) zswap##_##x
#define NPARAM 1
#define MODE_PARAM {KAAPI_ACCESS_MODE_RW}
#define ADDR_PARAM {&arg->C}
#define VIEW_PARAM {\
  { &arg->M, &arg->N, &arg->LDC}\
}
#define FORMAT_TYPE kaapi_dcplx_format
#define SIZEOF_TYPE sizeof(Complex64_t)
#define DOT_COLOR "chartreuse1"
#define TASK_FLOPS arg->N
#define TASK_DATA  arg->N

/**
 * Task data structure for its arguments
 *
 */
 typedef struct {
  size_t M;
  size_t N;
  size_t i;
  size_t j;
  kaapi_access_t C;
  size_t ldc;
} NAME(Arg);

/* Internal Kaapi task format for the structure:
   - reuse macro definition juste above to instanciate the right fields
*/
static kaapi_format_id_t NAME(task_fmtid) = 0;

/* Create a new task
*/
void INSERT_TASK_zswap(
    size_t M, size_t N, size_t i, size_t j,
    xkblas_matrix_descr_t *Ch, int Cm, int Cn, int ldc)
{
    kaapi_task_t* task;
    xkblas_context_t* ctxt = xkblas_context_get();
    kaapi_thread_t* thread = ctxt->kthread;
    size_t tasksize = sizeof(NAME(Arg)) + sizeof(kaapi_task_withperfcnt_t);
    task = kaapi_task_alloc( thread, NAME(task_fmtid), tasksize );
    NAME(Arg)* taskarg = kaapi_task_getargst((kaapi_task_withperfcnt_t*)task,NAME(Arg));

    taskarg->M = M;
    taskarg->N = N;
    taskarg->i = i;
    taskarg->j = j;
    kaapi_update_dependencies(thread, &taskarg->C, task,
        KAAPI_ACCESS_MODE_RW, xkblas_get_handle(Ch, Cm, Cn));
    taskarg->ldc = ldc;
#if KAAPI_USE_OCR
    /* OCR on the third parameter */
    kaapi_task_set_ld(task, KAAPI_TASK_OCR_PARAM, 2);
#else
    uint16_t ldid = xkblas_get_ld(Ch, Cm, Cn);
    kaapi_task_set_ld(task, KAAPI_TASK_LD_BOUND, ldid);
#endif
    kaapi_taskflag_set(task, KAAPI_TASK_PERFCNT);
    kaapi_task_commit( thread, task );
}


static void NAME(task_body_cpu)( kaapi_task_t* task, kaapi_thread_t* thread )
{
  NAME(Arg)* arg = (NAME(Arg)*)kaapi_task_getargs(task);
  xkblas_zswap_native(
      arg->M, arg->N,
      arg->j, arg->i,
      (Complex64_t*)arg->C.data, arg->ldc
  );
}

#if KAAPI_USE_CUDA
static void NAME(task_body_gpu)( kaapi_task_t* task, kaapi_thread_t* thread, void* handle )
{
  NAME(Arg)* arg = (NAME(Arg)*)kaapi_task_getargs(task);
  cublasZswap((cublasHandle_t)handle,
      arg->M,
      arg->i*arg->ldC+(cuDoubleComplex*)arg->C.data, 1,
      arg->j*arg->ldC+(cuDoubleComplex*)arg->C.data, 1
  );
}
#endif

#include "task_format.h"

