/*
** Copyright 2009-2013,2018,2019 INRIA
**
** Contributors :
**
** thierry.gautier@inrialpes.fr
** joao.lima@inf.ufsm.br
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

/*
 * XKaapi interface for Offload plugins. Each plugin can load several devices.
 *
 * Based on the GCC libgomp plugins (2014) and clang offloading for Intel.
 * Extended to allow highly asynchronous communication between devices & host
 */

#ifndef _KAAPI_OFFLOAD_H_
#define _KAAPI_OFFLOAD_H_

#define KAAPI_PLUGIN_PREFIX_NAME "KAAPI_PLUGIN_"
#define KAAPI_PLUGIN_ENTRYPOINT_NAME( func_name ) KAAPI_PLUGIN_PREFIX_NAME #func_name
#define KAAPI_PLUGIN_ENTRYPOINT( func_name ) KAAPI_PLUGIN_ ## func_name

#include "kaapi_offload_dbg.h" 

#if !defined(KAAPI_USE_OFFLOAD)
/* exported function even if OFFLOAD is disable */
static inline unsigned int kaapi_offload_get_num_devices(void)
{ return 0; }

#else

struct kaapi_driver;

typedef enum {
  KAAPI_DEVICE_STATE_CREATE,
  KAAPI_DEVICE_STATE_INIT,
  KAAPI_DEVICE_STATE_COMMIT,
  KAAPI_DEVICE_STATE_DOSTART,
  KAAPI_DEVICE_STATE_START,
  KAAPI_DEVICE_STATE_STOP,
  KAAPI_DEVICE_STATE_STOPPED,
  KAAPI_DEVICE_STATE_FINALISE,
  KAAPI_DEVICE_STATE_FINALIZED,
  KAAPI_DEVICE_STATE_DESTROY,
  KAAPI_DEVICE_STATE_DESTROYED
} kaapi_device_state_t;

typedef enum {
  KAAPI_DEVICEOP_NOP =0,
  KAAPI_DEVICEOP_REPLY,
  KAAPI_DEVICEOP_WRITEBACK,
  KAAPI_DEVICEOP_WRITEBACK_WAIT,
  KAAPI_DEVICEOP_MEMSYNC,
  KAAPI_DEVICEOP_INVALIDATE_CACHES
} kaapi_device_op_t;


/* perfcounter of task performed by device
*/
typedef struct  {
  uint64_t        spawn;          /*  */
  double          time;           /*  */
  double          flops;          /*  */
  double          ai;             /*  */
} kaapi_offloadtask_perfcounter_t;

typedef struct  {
  kaapi_offloadtask_perfcounter_t task[KAAPI_FORMAT_MAX];
} kaapi_offload_perfcounter_t;

/* Online perf counter */
enum {
  COM_COUNTER_CNT_H2D =0,
  COM_COUNTER_SIZE_H2D,
  COM_COUNTER_CNT_D2H,
  COM_COUNTER_SIZE_D2H,
  COM_COUNTER_CNT_D2D,
  COM_COUNTER_SIZE_D2D,
  COM_COUNTER_TASK,
  COM_COUNTER_TIME_TASK,
  COM_COUNTER_MAX
};
#define COUNTER_CNT_H2D(device)   ((device)->perf_counter[COM_COUNTER_CNT_H2D])
#define COUNTER_SIZE_H2D(device)  ((device)->perf_counter[COM_COUNTER_SIZE_H2D])
#define COUNTER_CNT_D2H(device)   ((device)->perf_counter[COM_COUNTER_CNT_D2H])
#define COUNTER_SIZE_D2H(device)  ((device)->perf_counter[COM_COUNTER_SIZE_D2H])
#define COUNTER_CNT_D2D(device)   ((device)->perf_counter[COM_COUNTER_CNT_D2D])
#define COUNTER_SIZE_D2D(device)  ((device)->perf_counter[COM_COUNTER_SIZE_D2D])
#define COUNTER_TASK(device)      ((device)->perf_counter[COM_COUNTER_TASK])
#define COUNTER_TIME_TASK(device) ((device)->perf_counter[COM_COUNTER_TIME_TASK])



/* A device virtualize a ressource with its one address space and
   a communication stream between host and the ressource
*/
struct kaapi_device {
    kaapi_memory_device_t       memdev;            /* casted to kaapi_device */
    int                         use_unified;       /* set to 1 if UVM is activated for the device */
    kaapi_offload_stream_t      stream;            /* communication streams host<->device */
    kaapi_localitydomain_t*     ld;                /* the device locality domain */
    kaapi_context_t*            ctxt;              /* running thread */
    kaapi_atomic_t              cnt_push;          /* number of times the ressource is pushed */
    unsigned int                device_id;         /* Internal id for a specific device type (ordering) */
    pthread_t                   tid;
    struct kaapi_driver*        driver;
    uint64_t                    spawn_count;       /* number of tasks */
    uint64_t                    exec_count;        /* number of tasks completed */
    int volatile                finalize;          /* true iff driver stop device */
    volatile kaapi_device_state_t state;           /* True if driver is initialized */
  
    double                      time_tasks;        /* cumulative time for all executed tasks */
    uint64_t                    exectasks;         /* #tasks executed */
    double                      flops_exectasks;   /* cumulative flops for all executed tasks */
    double                      data_exectasks;    /* cumulative data for all executed tasks */
    uint64_t                    submittasks;       /* #tasks (between prepare data and end of execution) */
    double                      flops_submittasks; /* idem for pending tasks (between prepare data and end of execution) */
    double                      data_submittasks;  /* idem for pending tasks */
    const char*                 name;              /* Device name */

    size_t                      mem_limit;
    size_t                      mem_total;

    pthread_mutex_t             lock;              /* used to synchronize device thread */
    pthread_cond_t              cond;              /* and cpu threads if any */
    pthread_cond_t              cond_sleep;        /* and cpu threads if any */
    int                         issleeping;        /* */
    struct {
      kaapi_device_op_t      op;                   /* op request for a device */
      uintptr_t              arg;
      kaapi_atomic64_t*      counter;              /* for MEMSYNC or WRITEBACK request */
      int                    err;                  /* error returned by the request */
    } request;
  
#if KAAPI_PIPELINE_GPUTASK
    /* pipline: a way to enforce execution order of kernel to device */
    pthread_mutex_t             pipe_lock __attribute__((aligned(KAAPI_CACHE_LINE_SIZE)));
    uint64_t                    pipe_size;
    kaapi_task_t**              pipeline;          /* circular buffer to store pipeline of task to run on the device */
    uint64_t                    p_write;           /* next position in the pipeline to write a new task */
    uint64_t                    p_ready;           /* position of the first ready task submitted to stream but not yet tested finish */
    uint64_t                    p_finish;          /* position in the stream of the next task to finish */
#endif
    size_t                      free_mem;
    size_t                      size_alloc;
    size_t                      size_free;
    size_t                      perf_counter[COM_COUNTER_MAX];
#if KAAPI_USE_PERFCOUNTER
    uint32_t                    cnt_task;
    float                       sum_cpudelay;
    float                       sum_gpudelay;
    float                       max_cpudelay;
    float                       min_cpudelay;
    float                       sum_comdelay;
    float                       sum_bwd;
    size_t                      size_com;
    size_t                      cnt_com;
    kaapi_offload_perfcounter_t perfcnt;           /* per task */
#define KAAPI_LOG_DELAY 0 // to debug perf
#if KAAPI_LOG_DELAY
    FILE*                       flog_delay;
#endif
#endif
  
    kaapi_atomic16_t            cnt_pending;       /* number of tasks waiting for data (not too much) */
    kaapi_atomic16_t            cnt_ready;         /* number of ready tasks inserted into device stream  (not too much) */
    kaapi_atomic32_t            cnt_exec;          /* number of tasks executed */
};

# include <complex.h>
typedef float complex Complex32_t;
typedef double complex Complex64_t;
typedef double CFloat64_t;

/* Kaapi driver.
   Each remote computing ressource is currently view as a device on the local host
   Kaapi_device here is both the device pluging and serves as instance of device...
*/
typedef struct kaapi_driver {
    const char*              name;          /* name of the drvier */
    unsigned int             flags;	        /* Device flags */
    kaapi_atomic_t           ndevices;      /* number of devices managed by this driver */
    kaapi_atomic_t           ndevices_commit;/* number of devices committed (ready to run)*/

    void*                    handle;        /* plugin handle */

    /* Function handlers: accessor to meta data */
    const char   *(*f_get_name)(void); /* name of the plugin */
    unsigned int (*f_get_flags)(void); /* flags: not really used */
    unsigned int (*f_get_type)(void);  /* type of ressource CPU,GPU etc */
    unsigned int (*f_get_number)(void);/* number of devices managed by the driver */
    unsigned int (*f_get_ndevices)(void);/* return the number of devices available to the driver */
    int (*f_get_devices_info)( int* arch, int* has_unified); /* see kaapi_offload_properties */

    /* life cycle functions for the driver of devices (1 device == 1 ressource) */
    int (*f_init)(void);
    void (*f_finalize)(void);

    /* driver specific functions for all devices managed by the driver */
    /* Memory registration of host memory */
    uint64_t (*f_host_register)(
        void* ptr, size_t,
        kaapi_io_cbk_fnc_t cbk,
        void* arg0, void* arg1, void* arg2
    );

    /* test completion of asynchronous host_register operation.
       Argument is the handle returned by host_register (if != -1).
       If flag == 0, then the operation is a non blocking test that allows
       to test progression of pinning.
       If flag == 1, then the operation blocks the caller until the request
       has been completed.
       If flag == 2, then the operation blocks the caller until all previous
       requests have been completed.
       Return values are:
        - 0 non error or the test operation complets
        - EINVAL: invalid handle
        - EINPROGESS: request not yet completed
     */
    int  (*f_host_register_testwait)(
        uint64_t handle,
        int flag
    );

    /* Memory unregistration of host memory: asynchronous version */
    uint64_t  (*f_host_unregister)(
        void* ptr, size_t sz,
        kaapi_io_cbk_fnc_t cbk,
        void* arg0, void* arg1, void* arg2
    );

    /* Set the cpuset of the attr for creating the thread that will manage the device dev */
    int (*f_device_set_cpuset)(cpu_set_t*, int);
    /* create device object and initialize device_id field with argument */
    kaapi_device_t* (*f_device_create)(struct kaapi_driver*, int);
    int (*f_device_destroy)(kaapi_device_t*);
    /* initialize device fields, especially with virtual functions */
    const char* (*f_device_info)(kaapi_device_t*);
    int (*f_device_init)(kaapi_device_t*);
    int (*f_device_commit)(kaapi_device_t*);
    void (*f_device_finalize)(kaapi_device_t*);
    /* consider device as the current device */
    int (*f_device_attach)(kaapi_device_t*);
    /* consider device as the current device */
    int (*f_device_detach)(kaapi_device_t*);

    /* GPU blas support */
    void* (*f_get_gpublas_handle)(kaapi_device_t*);

#if defined(KAAPI_UNIFIED)
		void (*f_malloc_unified)(void**,size_t);
		void (*f_free_unified)(void*);
#endif //defined(KAAPI_UNIFIED)

    int (*f_hostalloc)(void**,size_t);
    int (*f_freehost)(void*);

#if defined(KAAPI_DIRECT_MEMORY_MANAGEMENT)
    /* direct access to some specific functions */
    void (*f_memset)(void*,int,size_t);
    void (*f_memcpy)(void*,void*,size_t);
    void (*f_advise_gpu)(void*,size_t);
    void (*f_advise_cpu)(void*,size_t);
    void (*f_host_register_direct)(void*,size_t);
    void (*f_host_unregister_direct)(void*);
#endif
#if 0
// TODO clean this, temporary
		void (*f_sniv12_sync)(int,int,int,int*,float*,int,float*,int,int);
		void (*f_dniv12_sync)(int,int,int,int*,double*,int,double*,int,int);
		void (*f_cniv12_sync)(int,int,int,int*,Complex32_t*,int,Complex32_t*,int,int);
		void (*f_zniv12_sync)(int,int,int,int*,Complex64_t*,int,Complex64_t*,int,int);
#endif

    /* linked list of all drivers */
    struct kaapi_driver* next;

    /* global static for all devices managed by the driver */
#if KAAPI_USE_PERFCOUNTER
    size_t                      size_alloc;
    size_t                      size_free;
    uint32_t                    cnt_task;
    float                       sum_cpudelay;
    float                       sum_gpudelay;
    float                       max_cpudelay;
    float                       min_cpudelay;
    float                       sum_comdelay;
    float                       sum_bwd;
    size_t                      size_com;
    size_t                      cnt_com;
    size_t                      perf_counter[COM_COUNTER_MAX];
    kaapi_offload_perfcounter_t perfcnt;           /* per task */
#endif

} kaapi_driver_t;


/* API methods */
extern kaapi_device_t* kaapi_offload_get_host_device(void);


/*
*/
extern int kaapi_offload_device_execute_task(
     kaapi_device_t* const device,
     kaapi_task_t* task,   /* task was pushed in the context of 'frame' */
     void* handle
);

/** \ingroup Offload
 Search for xkaapi plugins in KAAPI_PLUGIN_PATH and initilize then.
 Return 0 in case of success, else return the error code.
*/
extern int kaapi_offload_init(int flag);

/** \ingroup Offload
  Start offload module. Start thread (if any) on each device.
*/
extern int kaapi_offload_start(void);

/** \ingroup Offload
 Free allocated memory on each device
 */
extern int kaapi_offload_free_memory(void);

/** \ingroup Offload
 Finalize all devices from plugins
 */
extern int kaapi_offload_finalize(void);

/** \ingroup Offload
  Return a descriptor of the current offload device.
 \retval 0 if the current thread is not a device.
 \retval a pointer to the current offload device.
 */
extern kaapi_device_t* kaapi_offload_self_device(void);

/*
*/
static inline kaapi_address_space_id_t kaapi_offload_self_device_get_asid(void)
{
    kaapi_assert_debug(kaapi_offload_self_device() != NULL);
    return kaapi_offload_self_device()->memdev.asid;
}


/** \ingroup Offload
  It inits a device and attaches to the current thread.
  Called by the thread that manages the device.
*/
extern int kaapi_offload_device_init(kaapi_device_t* const device, kaapi_localitydomain_t* ld);

/** \ingroup Offload
  It commits a device.
  Called after all inits have been call on each devices
  Called by the thread that manages the device.
*/
extern int kaapi_offload_device_commit(kaapi_device_t* const device);


/** \ingroup Offload
  Gets info for the device
 */
extern const char* kaapi_offload_device_info(kaapi_device_t* const device);

/** \ingroup Offload
  Stop the device thread (if any) before calling the finalize function to destroy
  allocated ressources.
 */
extern void kaapi_offload_device_stop(kaapi_device_t* const device);

/** \ingroup Offload
 Force device attached thread to wakeup
*/
extern void kaapi_offload_device_wakeup(kaapi_device_t* const device);

/** \ingroup Offload
 Force device attached thread to sleep
*/
extern void kaapi_offload_device_sleep(kaapi_device_t* const device);

/** \ingroup Offload
  Free allocated memory on the device
 */
extern void kaapi_offload_device_free_memory(kaapi_device_t* const device);


/** \ingroup Offload
 */
extern void kaapi_offload_device_finalize(kaapi_device_t* const device);


/** \ingroup Offload
 */
typedef struct {
  kaapi_driver_t* driver;
  int device_id;
  int global_device_id;
  kaapi_localitydomain_t* ld;
  pthread_t tid;
} kaapi_driver_thread_arg_t;
extern void* kaapi_offload_device_thread( void* arg );


/** \ingroup Offload
 */
extern kaapi_device_t* kaapi_offload_device_push(kaapi_device_t* const device);

/** \ingroup Offload
     device is the device returned by push
 */
extern void kaapi_offload_device_pop(kaapi_device_t* const device);


/** \ingroup Offload
 */
extern unsigned int kaapi_offload_get_num_devices(void);

/** \ingroup Offload
 */
extern kaapi_device_t* kaapi_offload_device(int devid);

/** \ingroup Offload
 */
extern kaapi_driver_t* kaapi_offload_driver_bytype( unsigned int type );


/** \ingroup Offload
 */
extern void kaapi_offload_register_node(kaapi_device_t* device);

static inline bool kaapi_offload_is_active(void){
  if(kaapi_offload_get_num_devices() > 0)
    return true;
  else
    return false;
}


/** \ingroup Offload
 * invalidate all caches
 */
extern int kaapi_offload_invalidate_caches(void);

/** \ingroup Offload
 * Synchronize all devices: wait until all spawned and pending operations have been completed
 */
extern int kaapi_offload_synchronize(void);

/** \ingroup Offload
 * Synchronize one specific device
 */
extern int kaapi_offload_synchronize_device(kaapi_device_t* device);

/** \ingroup Offload
 * Return total memory size (physical memory).
 */
extern size_t  kaapi_offload_get_mem_info( kaapi_device_t* device, size_t* mem_total, size_t* mem_limit);


/** \ingroup Offload
 * Poll IO for the specific device.
 * Returns 0 in case of success
 */
extern int kaapi_offload_poll_device(kaapi_device_t*);


/** \ingroup Offload
 * Poll IO for the all devices.
 * Returns 0 in case of success
 */
extern int kaapi_offload_poll_devices(void);


/** \ingroup Offload
 * Set the device dev to be the current device
 */
extern void kaapi_offload_set_current_device( kaapi_device_t* device);

/* Return 1 iff device may accept new runing offloaded task
 */
static inline int kaapi_offload_device_accept_new_task( kaapi_device_t* device )
{
#if KAAPI_PIPELINE_GPUTASK
  if (device !=0)
    return  ((device->p_write - device->p_finish) < device->pipe_size)
         && ((device->p_write - device->p_ready) < (1+kaapi_default_param.cuda_conc_kernel)/2);
#else
  return (KAAPI_ATOMIC_READ(&device->cnt_pending)) <= kaapi_default_param.cuda_conc_kernel;
#endif
  return 0;
}


/*
*/
#define KAAPI_IMAX 4
extern int _kaapi_compute_load_device(
    float* pmin,
    float* pmax,
    float* pavrg,
    float* pdelta,
    int* imax,  /* of size at least KAAPI_IMAX */
    int*   pcntzero,
    int*   izero,
    float* pload
);


/*
*/
extern void _kaapi_offload_config_data_field_device(kaapi_driver_t* driver, kaapi_device_t* device);

#endif // #if defined(KAAPI_USE_OFFLOAD)


#endif /* _KAAPI_OFFLOAD_H_ */
