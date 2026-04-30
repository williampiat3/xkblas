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

#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <assert.h>
#include <stdarg.h>

#define KAAPI_USE_PERSTREAM_BLASHANDLE  1

/* There is 2 ways to compile kaapi_pluging_cuda.c:
  - the historical implementation based on the driver API
  - the new implementation based only on the runtime API in order to make
  Kaapi more portable.
  Please do selection of the API in make.inc
*/
#if (KAAPI_USE_CUDA_DRIVER_API!=0)
#  error "KAAPI_USE_CUDA_DRIVER_API is no more supported, please use the CUDA_RUNTIME_API"
#endif
#if (KAAPI_USE_CUDA_RUNTIME_API ==0)
#  error "KAAPI_USE_CUDA_RUNTIME_API is not defined. Please defined CUDA Runtime API on the command line for cmake."
#endif

#include <cuda_runtime.h>
#include <cublas_v2.h>


#if KAAPI_HAVE_IO_THREADS
#error "Not supported"
#endif

/* Set to 1 for using tensor core */
#define KAAPI_USE_TC 0

/* Unactivate GPU allocator: set to 0. 1 to enable it */
#define KAAPI_CUDA_CACHE 0

/* use peer communication */
#define CONFIG_USE_P2P  1

/* use nvlink related function to get topology */
#define KAAPI_CUDA_USE_NVLINK_TOPO 1

/* for debuging: 0 device thread, 1 IO helper thread */
static __thread int thread_type = 0;


/* HWLOC (tested with 2.x) is used to get the cpuset where to bind
   device thread with high affinity (the cpuset of the package hwloc object)
   that contains the card.
   It does not seems to introduce or not gain on grunch machine (two fat memory hierarchy ?)
*/
#if KAAPI_USE_HWLOC
#include "hwloc.h"
#include "hwloc/cuda.h"
#include "hwloc/cudart.h"
#include "hwloc/glibc-sched.h"
#endif

#include "kaapi_impl.h"
#include "kaapi_trace.h"
#include "kaapi_offload.h"

/*
*/
#define _PLUGIN_NAME   "cuda"
#define _PLUGIN_DEBUG   0

#define KAAPI_CLASS_ENTRYPOINT static

#include "kaapi_plugin.h"

/* to use event for synchronisation */
#define CONFIG_USE_EVENT 1

/* make all call synchronous -debug- */
#define CONFIG_SYNCHRONOUS 0

#if CONFIG_SYNCHRONOUS
#  define CONFIG_SYNCHRONOUS_COPY 1
#  define CONFIG_SYNCHRONOUS_KERNEL 1
#else 
#  define CONFIG_SYNCHRONOUS_COPY 0
#  define CONFIG_SYNCHRONOUS_KERNEL 0
#endif

// Debug: force redefinition
//#  undef CONFIG_SYNCHRONOUS_COPY
//#  define CONFIG_SYNCHRONOUS_COPY 1

//#  undef CONFIG_SYNCHRONOUS_KERNEL 
//#  define CONFIG_SYNCHRONOUS_KERNEL 1

/* counters */

#if KAAPI_CUDA_CACHE
typedef struct cuda_cache_blk cuda_cache_blk_t;
struct cuda_cache_blk {
  uintptr_t ptr;
  size_t size;
  cuda_cache_blk_t* next;
};

typedef struct cuda_cache cuda_cache_t;
struct cuda_cache {
  uintptr_t base;
  size_t size;
  cuda_cache_blk_t* freelist;
};
#endif

typedef struct {
  kaapi_device_t inherited;
  int            save_device_id;
  uint64_t*      affinity; /* of size cuda_count_perfrank -1 */

  /* device properties (from NVIDIA website) */
  struct {
    int pciBusID;
    int pciDeviceID;
    bool overlap;      /* if the device can concurrently copy memory between host and device while executing a kernel */
    bool integrated;   /* if the device is integrated with the memory subsystem */
    bool map;          /* if the device can map host memory into the CUDA address space */
    bool concurrent;   /* if the device supports executing multiple kernels within the same context simultaneously */
    int async_engines; /* Number of asynchronous engines */
    char name[64];     /* GPU name */
  } prop;
#if KAAPI_HAVE_IO_THREADS
  pthread_t tidio[2];
#endif
#if KAAPI_CUDA_CACHE
  cuda_cache_t* cache;
#endif
#if KAAPI_USE_PERSTREAM_BLASHANDLE==0
  cublasHandle_t    handle;
#endif
} kaapi_device_cuda_t;

/* IO stream with specific field for CUDA
   If event is configured on, then one event is insert just after each asynchronous
   operations (memcpy, kernel launch). Then the runtime can wait or test specific event.
   Each Kaapi IOstream represents count CUDA stream. Currently only kernel stream may
   represents multiple CUDA streams. And because IOstream does not preserve order, the
   kernels are dispatch to a different stream at each time.

   Synchronizations between Kaapi IOstream uses Event.
 */
typedef struct kaapi_cuda_io_stream_t {
  kaapi_io_stream_t inherited;
  cudaStream_t      stream;
  cudaStream_t      stream_low;
#if CONFIG_USE_EVENT
  cudaEvent_t*      end_events;               /* size: capacity */
#  if KAAPI_USE_PERFCOUNTER || KAAPI_USE_TRACELIB
  cudaEvent_t*      start_events;             /* size: capacity */
#  endif
#endif
#if KAAPI_USE_PERSTREAM_BLASHANDLE
  cublasHandle_t    handle;
#endif
} kaapi_cuda_io_stream_t;

/* number of used device for this run */
static int kaapi_device_count = 0;

/* list of devices */
static kaapi_device_cuda_t** kaapi_device_list = 0;

/* array of the device id to used */
static int* kaapi_device_ids = 0;

static bool plugin_initialized = false;
static pthread_mutex_t kaapi_cuda_lock = PTHREAD_MUTEX_INITIALIZER;

static size_t cuda_get_free_mem(kaapi_memory_device_t* dev);

/* Thread for registering array
*/
static void* kaapi_cuda_register_thread(void*);

#if KAAPI_USE_HWLOC
static hwloc_topology_t topology;
#endif


/*
*/
static void __cudaCheckError( cudaError_t err,  char *file, const int line )
{
    extern void kaapi_memory_cache_print_all(void);
    static char msg[256];
    const char* tmp ="";
    if ( cudaSuccess != err )
    {
      tmp = cudaGetErrorName( err );
      snprintf( msg, 256, "cuCheckError() error:%i, failed at %s:%i : %s\n",
                 err, file, line, tmp );
      kaapi_memory_cache_print_all();
      kaapi_abort( line, file, msg );
    }
    return;
}
#define CudaCheckError(cerr)    __cudaCheckError( cerr, __FILE__, __LINE__ )
#define CudaCheckErrorWithDump(cerr,instr)  if ((cerr) != CUDA_SUCCESS) { instr; __cudaCheckError( cerr, __FILE__, __LINE__ ); }



#if KAAPI_CUDA_USE_NVLINK_TOPO
/* cuda_perf_topo[device1,device2] returns the perfRank of the communication link between
   device.
   cuda_perf_device[d][i] for i=0,..,cuda_count_perfrank-1 is the mask of device
   for which the device d has link with performance i.
*/
static int cuda_device_count = 0;    
static int* cuda_perf_topo = 0;    
static int cuda_count_perfrank = 0;
static uint64_t* cuda_perf_device = 0;
static int* cuda_routing_table = 0;

/* buffer must be at least device_count */
static void _print_mask( char* buffer, ssize_t sz, uint64_t v )
{
  int device_count;
  for (int i=0; i<sz; ++i)
  {
     if ( v & (1ULL<<i)) buffer[sz-1-i]='1';
     else buffer[sz-1-i]='0';
  }
}


/* */
static void _kaapi_get_gpu_topo(void)
{
  cudaError_t res;
  int min_perf= 0; /* min_perf >= max_perf */
  int max_perf= 0;
  int device_count;
  CudaCheckError(cudaGetDeviceCount(&device_count));

  if (device_count ==0) return;
  cuda_device_count = device_count;
  cuda_perf_topo = (int*)malloc(sizeof(int)*device_count*device_count);

  // Enumerates Device <-> Device links and store perfRank
  for (int device1 = 0; device1 < device_count; device1++)
  {
    for (int device2 = 0; device2 < device_count; device2++)
    {
      if (device1 == device2) 
        cuda_perf_topo[device1*device_count+device2] = 0;
      else 
      {
        int perfRank = 0;
        int accessSupported = 0;

        CudaCheckError(
          cudaDeviceGetP2PAttribute(&accessSupported, cudaDevP2PAttrAccessSupported,
            device1, device2));
        if (accessSupported)
        {
          CudaCheckError(
            cudaDeviceGetP2PAttribute(&perfRank, cudaDevP2PAttrPerformanceRank,
              device1, device2));
          /* max perf if 0 with cudaDevP2PAttrPerformanceRank */
          if (perfRank < max_perf)
            max_perf= perfRank;
          if (perfRank > min_perf)
            min_perf= perfRank;
          cuda_perf_topo[device1*device_count+device2] = 1+perfRank;
        }
        else
          cuda_perf_topo[device1*device_count+device2] = -1; /* should be higher than previous value: computed after */
      }
    }
  }

  /* number of performance links: max_perf-min_perf+3  
     - max_perf-min_perf+1 if GPUs peer access is enable
     - +1 if GPU peer access is not enable
     - +1 for local inter access
  */
  min_perf++;
  cuda_count_perfrank= min_perf-max_perf+2;
  int perfrank_nolink= min_perf-max_perf+1;
  int rank;
  for (int device = 0; device < device_count*device_count; device++)
    if (cuda_perf_topo[device] == -1) cuda_perf_topo[device] = min_perf+1;
  size_t size = device_count*cuda_count_perfrank*sizeof(uint64_t);
  cuda_perf_device = malloc( size );
  for (int i=0; i<device_count*cuda_count_perfrank; ++i)
    cuda_perf_device[i] = 0;
  /* GCC bug in warning about memset: memset(cuda_perf_device, 0, size ); */
  for (int device1 = 0; device1 < device_count; device1++)
  {
    for (int device2 = 0; device2 < device_count; device2++)
    {
      rank = cuda_perf_topo[device1*device_count+device2]; 
      kaapi_assert( 0<= device1*device_count+ rank );
      kaapi_assert( device1*cuda_count_perfrank+ rank <= device_count*cuda_count_perfrank);
      cuda_perf_device[device1*cuda_count_perfrank+ rank] |= (1UL<<device2);
    }
  }

#if KAAPI_DEBUG
  if (kaapi_default_param.verbose)
  {
    char buffer[device_count+1];
    buffer[device_count] = 0;
    printf("Connection between GPU, #perf rank: %i.\nLowest values means best performance interconnection.\n", cuda_count_perfrank );
    printf("Local performance rank:0, Link perf. perf rank from %i (max perf) to %i (perf)\n", max_perf+1, min_perf+1);
    printf("%10s:", "src\\dest");
    for (int device1 = 0; device1 < device_count; device1++)
      printf("      GPU%i", device1);
    printf("\n");

    for (int device1 = 0; device1 < device_count; device1++)
    {
      printf("      GPU%i:", device1 );
      for (int device2 = 0; device2 < device_count; device2++)
         printf("%10i", cuda_perf_topo[device1*device_count+device2]);
      printf("\n");
    }

    /* mask */
    printf("\nDevice performance rank mask\n");
    if (1)
    for (int device1 = 0; device1 < device_count; device1++)
    { 
      printf("GPU%i: ", device1);
      for (int rank = 0; rank < cuda_count_perfrank; ++rank)
      {
        _print_mask( buffer, device_count, cuda_perf_device[device1*cuda_count_perfrank+ rank] );
        printf("%s",buffer);
        if (rank != cuda_count_perfrank-1) printf(", ");
      }
      printf("\n");
    } 
  } 
#endif
}
#endif



/*
*/
static inline void kaapi_cuda_plugin_lock(void)
{
  pthread_mutex_lock(&kaapi_cuda_lock);
}

/*
*/
static inline void kaapi_cuda_plugin_unlock(void)
{
  pthread_mutex_unlock(&kaapi_cuda_lock);
}


#if KAAPI_CUDA_CACHE
/*
*/
#define PERCENTAGE    0.2
static void cuda_mem_cache_init(kaapi_device_cuda_t* dev)
{
  void* ptr =0;
  cudaError_t res;
  size_t size;
  
  size = (size_t)(dev->inherited.free_mem * PERCENTAGE);
  res = cudaMalloc( &ptr, size );
  kaapi_assert(res !=  cudaErrorMemoryAllocation );
  CudaCheckError(res);

  kaapi_assert(ptr != 0);
  dev->cache = calloc(1, sizeof(cuda_cache_t));
  dev->cache->base = (uintptr_t)ptr;
  dev->cache->size = size;
  dev->cache->freelist = 0;
}

static void cuda_mem_cache_destroy(kaapi_device_cuda_t* dev)
{
  cudaFree(dev->cache->base);
  free(dev->cache);
}

static uintptr_t cuda_mem_alloc_cache(kaapi_memory_device_t* dev, size_t size)
{
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev->device;
  uintptr_t ptr;

  if (size > device->cache->size)
  {
    // try to recover previous memory block 
    if (device->cache->freelist==0)
      return 0; // no free block

    cuda_cache_blk_t* blk = device->cache->freelist;
    cuda_cache_blk_t* prev = 0;
    size_t size_infree=0;
    while (blk->size < size)
    {
      prev = blk;
      size_infree+= blk->size;
      blk = blk->next;
    }
    //kaapi_assert(blk != 0);
    if (blk == 0) return 0;

    // first
    if (prev == 0)
      device->cache->freelist = blk->next;
    else
      prev->next = blk->next;

    ptr = blk->ptr;
    free(blk);

    return ptr;
  }

  device->cache->size -= size;
  ptr = device->cache->base;
  device->cache->base += size;

  return ptr;
}

static void cuda_mem_free_cache(kaapi_memory_device_t* dev, uintptr_t ptr, size_t size)
{
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev->device;
  cuda_cache_blk_t* blk = malloc(sizeof(cuda_cache_blk_t));
  blk->ptr = ptr;
  blk->size = size;
  blk->next = 0;
  if (device->cache->freelist==0) {
    device->cache->freelist = blk;
  } else {
    blk->next = device->cache->freelist;
    device->cache->freelist = blk;
  }
}
#endif // KAAPI_CUDA_CACHE

/*
*/
static uintptr_t cuda_alloc(kaapi_memory_device_t* dev, size_t size, int* flag)
{
	/*
	 * - If unified memory is activated, we does not need to allocate on the GPU
	 */
  if (dev->device->use_unified)
    return 0;

  /* else We need to allocate something */
  void* ptr;
  cudaError_t res;
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev->device;

  /* here we limit the size of allocated memory for the cache system */
  if (((device->inherited.size_alloc - device->inherited.size_free) + size) > device->inherited.mem_limit)
  {
    if (flag) *flag = KAAPI_MEMORY_DEVICE_FLAG_FULL;
    return 0;
  }

  kaapi_assert(plugin_initialized == true);

  res = cudaMalloc( &ptr, size );
  if (res == cudaErrorMemoryAllocation )
  {
    printf(" CUDA ERROR:: free %li, request: %li\n", cuda_get_free_mem(dev), size);
    if (flag) *flag = KAAPI_MEMORY_DEVICE_FLAG_FULL;
    kaapi_assert(0);
    return 0;
  }
  CudaCheckError(res);

  kaapi_assert(ptr != 0);
#if _PLUGIN_DEBUG
  fprintf(stdout, "cuda:%s: self:%p, tid:%i, alloc ptr=%p size=%ld\n", __FUNCTION__, pthread_self(), device->inherited.ctxt->tid, (void*)ptr, size);
#endif
  device->inherited.size_alloc += size;

  if (flag)
  {
    if ( 1.0*(device->inherited.size_alloc - device->inherited.size_free) / device->inherited.mem_limit >= 0.9)
      *flag = KAAPI_MEMORY_DEVICE_FLAG_MOSTLY_FULL;
  }
  return (uintptr_t)ptr;
}


/*
*/
static void cuda_free(kaapi_memory_device_t* dev, uintptr_t ptr, size_t size)
{
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev->device;
  cudaError_t res;

  kaapi_assert(plugin_initialized == true);

  res = cudaFree((void*)ptr);
  CudaCheckError(res);
  device->inherited.size_free += size;

#if _PLUGIN_DEBUG
  fprintf(stdout, "cuda:%s: self:%p, tid:%i, free ptr=%p size=%ld\n", __FUNCTION__, pthread_self(), device->inherited.ctxt->tid, (void*)ptr, size);
#endif
}


/* Implementation of kaapi_memory_copy_async through f_copy interface of memory device.
*/
static int cuda_copy(
    kaapi_memory_device_t* dev,
    kaapi_pointer_t dest, const kaapi_memory_view_t* view_dest,
    kaapi_pointer_t src,  const kaapi_memory_view_t* view_src,
    int flags,
    kaapi_io_cbk_fnc_t cbk,
    void* arg0, void* arg1, void* arg2
)
{
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev->device;

  /* enforce method to only process H2D or D2D or D2H copy */
  kaapi_assert( (kaapi_memory_asid_get_arch(dest.asid) != KAAPI_PROC_TYPE_HOST)
            ||  (kaapi_memory_asid_get_arch(src.asid) != KAAPI_PROC_TYPE_HOST) );
  kaapi_assert( (dest.ptr != 0)
            &&  (src.ptr != 0) );

  kaapi_io_type_t io_type = 0;
  kaapi_io_stream_type_t tstream = 0;
  kaapi_io_copy_priority_t priority = KAAPI_IO_COPY_PRIORITY_NORMAL;

  if (flags == 0) /* low */
    priority = KAAPI_IO_COPY_PRIORITY_LOW;
  else if (flags == 2)
    priority = KAAPI_IO_COPY_PRIORITY_HIGH;
  /* else == normal */

  if ( (kaapi_memory_asid_get_arch(src.asid) == KAAPI_PROC_TYPE_HOST)
    && (kaapi_memory_asid_get_arch(dest.asid) != KAAPI_PROC_TYPE_HOST) )
  {
    io_type = KAAPI_IO_COPY_H2D;
    tstream = KAAPI_IO_STREAM_H2D;
    KAAPI_CTXT_PERFREG_ADD(device->inherited.ctxt,KAAPI_PERF_ID_CPYH2D_BYTES, kaapi_memory_view_size( view_dest ));
  }
  else if ( (kaapi_memory_asid_get_arch(src.asid) != KAAPI_PROC_TYPE_HOST)
      && (kaapi_memory_asid_get_arch(dest.asid) == KAAPI_PROC_TYPE_HOST) )
  {
    io_type = KAAPI_IO_COPY_D2H;
    tstream = KAAPI_IO_STREAM_D2H;
    KAAPI_CTXT_PERFREG_ADD(device->inherited.ctxt,KAAPI_PERF_ID_CPYD2H_BYTES, kaapi_memory_view_size( view_dest ));
  }
  else if ( (kaapi_memory_asid_get_arch(src.asid) != KAAPI_PROC_TYPE_HOST)
      && (kaapi_memory_asid_get_arch(dest.asid) != KAAPI_PROC_TYPE_HOST) )
  {
    io_type = KAAPI_IO_COPY_D2D;
#if KAAPI_USE_STREAM_D2D
    tstream = KAAPI_IO_STREAM_D2D;
#else
    tstream = KAAPI_IO_STREAM_H2D;
#endif
    KAAPI_CTXT_PERFREG_ADD(device->inherited.ctxt,KAAPI_PERF_ID_CPYD2D_BYTES, kaapi_memory_view_size( view_dest ));
  }

  /* verify iff all inputs are in local node */
  kaapi_assert_debug( device->inherited.stream.device == &device->inherited );

  kaapi_stream_insert_io_copy_inst(
      &device->inherited.stream,
      tstream,
      io_type,
      priority,
      kaapi_pointer2void(src), view_src, kaapi_memory_device_get(src.asid),
      kaapi_pointer2void(dest), view_dest, kaapi_memory_device_get(dest.asid),
      cbk, arg0, arg1, arg2
  );

  return EINPROGRESS;
}



/*
*/
static int cuda_memsync(kaapi_memory_device_t* dev, int begend)
{
#if _PLUGIN_DEBUG || KAAPI_USE_CUDA_RUNTIME_API
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev->device;
#endif
  cudaError_t res;
  res = cudaSetDevice(kaapi_device_ids[device->inherited.device_id]);
  CudaCheckError(res);
  res = cudaDeviceSynchronize();
  CudaCheckError(res);
  return 0;
}



/*
*/
static size_t cuda_get_mem_info(kaapi_memory_device_t* dev, size_t* mem_total, size_t* mem_limit)
{
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev->device;
#if _PLUGIN_DEBUG
  fprintf(stdout, "cuda:%s: device %d init\n", __FUNCTION__, device->inherited.device_id);
#endif
  if (mem_total) *mem_total = device->inherited.mem_total;
  if (mem_limit) *mem_limit = device->inherited.mem_limit;
#if _PLUGIN_DEBUG
  fprintf(stdout, "cuda:%s: device %d init\n", __FUNCTION__, device->inherited.device_id, (mem_total ==0 ? -1 : *mem_total), (mem_limit ==0 ? -1 : *mem_limit));
#endif
  return device->inherited.mem_total;
}



/*
*/
static size_t cuda_get_free_mem(kaapi_memory_device_t* dev)
{
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev->device;
  size_t free;
  size_t total;
  cudaError_t res;
  res = cudaSetDevice(kaapi_device_ids[device->inherited.device_id]);
  CudaCheckError(res);
  res = cudaMemGetInfo(&free, &total);
  CudaCheckError(res);

  device->inherited.free_mem = (size_t)free;

  return device->inherited.free_mem;
}


/* TG NOTE: here if perfcounter is enable, then 2 events per communication may be inserted:
   the first that inserted just before the communication, the second just after.
   Using such insertions, it is able to compute (online) the bandwidth of communication.
   + enable timing
*/
static void _kaapi_cuda_create_event( kaapi_cuda_io_stream_t* cios, int k )
{
  cudaError_t res;
#if KAAPI_USE_PERFCOUNTER || (KAAPI_USE_TRACELIB==1)
  res = cudaEventCreateWithFlags(&cios->end_events[k], cudaEventDefault);
  CudaCheckError(res);
#else
  res = cudaEventCreateWithFlags(&cios->end_events[k], cudaEventDisableTiming);
  CudaCheckError(res);
#endif
#if KAAPI_USE_PERFCOUNTER || KAAPI_USE_TRACELIB
  res = cudaEventCreateWithFlags(&cios->start_events[k], cudaEventDefault);
  CudaCheckError(res);
#endif
}

static void _kaapi_cuda_destroy_event( kaapi_cuda_io_stream_t* cios, int k )
{
  cudaError_t res;
#if KAAPI_USE_PERFCOUNTER || (KAAPI_USE_TRACELIB==1)
  res = cudaEventDestroy(cios->end_events[k]);
  CudaCheckError(res);
#else
  res = cudaEventDestroy(cios->end_events[k]);
  CudaCheckError(res);
#endif
#if KAAPI_USE_PERFCOUNTER || KAAPI_USE_TRACELIB
  res = cudaEventDestroy(cios->start_events[k]);
  CudaCheckError(res);
#endif
}



/*
*/
static void kaapi_cuda_init_cuda_stream(
    kaapi_cuda_io_stream_t* cios,
    int type,
    unsigned int capacity
)
{
  int leastPriority, greatestPriority;
  
#if CONFIG_USE_EVENT
  /* */
  for (int k=0; k<capacity; ++k)
    _kaapi_cuda_create_event(cios, k);
#endif
  
  cudaError_t res;
  res = cudaDeviceGetStreamPriorityRange ( &leastPriority, &greatestPriority );
  CudaCheckError(res);
       //
  res = cudaStreamCreateWithPriority (&cios->stream, cudaStreamNonBlocking, greatestPriority);
  CudaCheckError(res);
  /* used by prefetching operation */
  res = cudaStreamCreateWithPriority (&cios->stream_low, cudaStreamNonBlocking, leastPriority);
  CudaCheckError(res);
#if KAAPI_USE_PERSTREAM_BLASHANDLE
  cios->handle = 0;
#endif
  if (type == KAAPI_IO_STREAM_KERN)
  {
    kaapi_assert_debug( thread_type == 0 );
#if KAAPI_USE_PERSTREAM_BLASHANDLE
    /*
     */
    cublasStatus_t cres = cublasCreate(&cios->handle);
    kaapi_assert(cres == CUBLAS_STATUS_SUCCESS);
    cres = cublasSetStream( cios->handle, cios->stream);
    kaapi_assert(cres == CUBLAS_STATUS_SUCCESS);
#endif
  }
  else
  {
#if KAAPI_HAVE_IO_THREADS
    kaapi_assert_debug( ((type == KAAPI_IO_STREAM_H2D) && (thread_type == 1)) 
                     || ((type == KAAPI_IO_STREAM_D2H) && (thread_type == 2)) );
#endif
  }
}


/*
 */
static kaapi_io_stream_t* cuda_stream_alloc(
    kaapi_device_t* dev,
    int type,
    unsigned int capacity
)
{
  cudaError_t res;
  kaapi_assert_debug(plugin_initialized == true);
  kaapi_assert_debug((dev->device_id >= 0) && (dev->device_id < kaapi_device_count) );

  kaapi_cuda_io_stream_t* cios = (kaapi_cuda_io_stream_t*)malloc(sizeof(kaapi_cuda_io_stream_t));
  if (cios ==0)
    return 0;

#if CONFIG_USE_EVENT
  cios->end_events = (cudaEvent_t*)malloc( capacity * sizeof(cudaEvent_t) );
#  if KAAPI_USE_PERFCOUNTER || KAAPI_USE_TRACELIB
  cios->start_events = (cudaEvent_t*)malloc( capacity * sizeof(cudaEvent_t) );
#  endif
  if (cios->end_events ==0)
  {
    free(cios);
    return 0;
  }
#  if KAAPI_USE_PERFCOUNTER || KAAPI_USE_TRACELIB
  if (cios->start_events ==0)
  {
    free(cios->end_events);
    free(cios);
    return 0;
  }
#  endif
#endif

  cios->stream = 0;
  cios->stream_low = 0;
#if KAAPI_HAVE_IO_THREADS
  /* do not initialize kernel streams if io threads are spawned */
  if (type != KAAPI_IO_STREAM_KERN) return &cios->inherited;
#endif
  kaapi_cuda_init_cuda_stream( cios, type, capacity );
  return &cios->inherited;
}

/*
 */
static void cuda_stream_free(
    kaapi_device_t* dev,
    kaapi_io_stream_t* ios
)
{
  kaapi_cuda_io_stream_t* cios = (kaapi_cuda_io_stream_t*)ios;
#if KAAPI_USE_PERSTREAM_BLASHANDLE
  if (cios->handle)
    cublasDestroy(cios->handle);
#endif

#if CONFIG_USE_EVENT
  free(cios->end_events);
#  if KAAPI_USE_PERFCOUNTER || KAAPI_USE_TRACELIB
  free(cios->start_events);
#  endif
#endif
  cudaStreamDestroy(cios->stream);
  cudaStreamDestroy(cios->stream_low);
  free(cios);
}


/*
*/
typedef enum host_register_request_op {
  DEVICE_REGISTER_REQUEST,
  DEVICE_UNREGISTER_REQUEST
} host_register_request_op_t;

/*
*/
typedef enum register_state {
  REQUEST_INIT,
  REQUEST_POST,
  REQUEST_WAIT,
  REQUEST_DONE
} request_state_t;

/* Request for asynchronous memory pinning operation.
   Store request for pinning memory region (ptr,size).
   Once the operation complets, call the callback
   cbk(status, arg0, arg1, arg2), if cbk is not null.
   The caller thread waiting on the request lock the request' mutex
   and wait on the request condition.
*/
typedef struct host_register_request {
  host_register_request_op_t op;
  request_state_t            state;
  int                        err;    /* error code if any */
  pthread_mutex_t            lock;
  pthread_cond_t             cond;
  void*                      ptr;
  size_t                     size;
#if KAAPI_USE_PERFCOUNTER
  double                     t0;    /* time to the post op */
#endif
  kaapi_io_cbk_fnc_t cbk;
  void* arg0; void* arg1; void* arg2;
} host_register_request_t;


typedef struct host_register_queue {
  #define KAAPI_MAX_REGLIST 256
  pthread_t         thread;
  volatile uint64_t posw;  /* index of the next request to store */
  volatile uint64_t posr;  /* index of the next request to read */
  pthread_mutex_t   lock;
  pthread_cond_t    cond;
  pthread_cond_t    cond_waitall;  /* broadcasted when request is processed */
  host_register_request_t req[KAAPI_MAX_REGLIST];
} host_register_queue_t __attribute__ ((aligned (KAAPI_CACHE_LINE_SIZE)));


/* array of lists of requests */
static int all_rrl_size = 0;
static host_register_queue_t* all_rrl = 0;


static void kaapi_cuda_init_reqreg_list( host_register_queue_t* rrl )
{
  rrl->posw = 0;
  rrl->posr = 0;
  kaapi_assert(0 == pthread_mutex_init(&rrl->lock, 0));
  kaapi_assert(0 == pthread_cond_init(&rrl->cond, 0));
  kaapi_assert(0 == pthread_cond_init(&rrl->cond_waitall, 0));
  memset(rrl->req, 0, sizeof(rrl->req));
  for (int i=0; i<KAAPI_MAX_REGLIST; ++i)
  {
    kaapi_assert(0 == pthread_mutex_init(&rrl->req[i].lock, 0));
    kaapi_assert(0 == pthread_cond_init(&rrl->req[i].cond, 0));
    rrl->req[i].state = REQUEST_INIT;
  }
};

/* daemon thread, one per queue
*/
void* kaapi_cuda_register_thread(void* dummy )
{
  kaapi_thread_t* kthread = kaapi_thread_bind(KAAPI_PROC_TYPE_INTERNAL,0);
  kaapi_assert( kthread != 0);
  kaapi_context_t* kctxt = kaapi_thread2context(kthread);
  
  int tid = (int)(uintptr_t)dummy;
  kaapi_assert( tid < all_rrl_size );
  host_register_queue_t* rrl = &all_rrl[tid];

  kaapi_assert( 0 == pthread_mutex_lock(&rrl->lock) );
  while (1)
  {
    /* wait for request until plugin is finished */
    while (plugin_initialized && (rrl->posw == rrl->posr))
      kaapi_assert(0 == pthread_cond_wait(&rrl->cond, &rrl->lock));

    /* yeh, one request ? */
    if (rrl->posw > rrl->posr)
    {
      uint64_t index = rrl->posr % KAAPI_MAX_REGLIST;

      /* recopy request */
      host_register_request_t req = rrl->req[index];
      req.err = 0;

      kaapi_assert(0 == pthread_mutex_unlock(&rrl->lock));
#if KAAPI_USE_PERFCOUNTER
      double t0p = kaapi_get_elapsedtime();
#endif
      cudaError_t err = cudaSuccess;
      if (req.size >0)
      {
        if (req.op == DEVICE_REGISTER_REQUEST)
        {
          /* TG: todo if we want to have perdevice use_unified.
             this global test should be changed.
          */
#if defined(KAAPI_UNIFIED)
          if (kaapi_default_param.use_unified)
          {
            // We need to prefetch the data
            struct cudaMemLocation loc;
            loc.type = cudaMemLocationTypeDevice;
            loc.id = 0;
#if CUDART_VERSION >= 13000
            err = cudaMemAdvise(req.ptr, req.size, cudaMemAdviseSetPreferredLocation, loc );
#else
            err = cudaMemAdvise_v2(req.ptr, req.size, cudaMemAdviseSetPreferredLocation, loc );
#endif
      //err = cudaMemPrefetchAsync( req.ptr, req.size, 0, NULL );
          } else
#endif
	  {
            err = cudaHostRegister(req.ptr, req.size, cudaHostRegisterPortable);
            if (!( (cudaSuccess == err) || (cudaErrorHostMemoryAlreadyRegistered == err)))
            {
              printf("***[%s]: cudaHostRegister error: %i : %s\n", __func__, err,cudaGetErrorString(err));
              req.err = EALREADY;
            }
          }
        }
        else if (req.op == DEVICE_UNREGISTER_REQUEST)
        {
#if defined(KAAPI_UNIFIED)
          if (kaapi_default_param.use_unified)
          {
            /* TG: todo if we want to have perdevice use_unified.
               this global test should be changed.
            */
            struct cudaMemLocation loc;
            loc.type = cudaMemLocationTypeHost;
            loc.id = 0;
#if CUDART_VERSION >= 13000
            cudaMemAdvise(req.ptr, req.size, cudaMemAdviseUnsetPreferredLocation, loc);
#else
            cudaMemAdvise_v2(req.ptr, req.size, cudaMemAdviseUnsetPreferredLocation, loc);
#endif
      //cudaMemAdvise_v2(req.ptr, req.size, cudaMemAdviseSetPreferredLocation, loc);
      //err = cudaMemPrefetchAsync( req.ptr, req.size, cudaCpuDeviceId, NULL );
          } else
#endif
	  {
            err = cudaHostUnregister(req.ptr);
            if (!( (cudaSuccess == err) || (cudaErrorHostMemoryNotRegistered == err)))
            {
              printf("***[%s]: cudaHostUnregister error: %i: %s\n", __func__, err, cudaGetErrorString(err));
              req.err = EALREADY;
            }
          }
        }
      }
#if KAAPI_USE_PERFCOUNTER
      double t1 = kaapi_get_elapsedtime();
#endif

      if (req.cbk !=0)
      {
        kaapi_io_status_t ios = {0, req.err };
        req.cbk(ios, 0, req.arg0, req.arg1, req.arg2);
      }
#if KAAPI_USE_PERFCOUNTER==1
      double t1p = kaapi_get_elapsedtime();

/* register thread has a k-thread attached, so perfcounter and event can be generated
      //TODO: toverhead += (t0p-rrl->req[index].t0) + (t1p-t1);
      if (req.op == DEVICE_REGISTER_REQUEST)
        kaapi_perthread_asyncpin[tid].dcounter[KAAPI_TIME_OS_PIN] += t1-t0p;
      else
        kaapi_perthread_asyncpin[tid].dcounter[KAAPI_TIME_OS_UNPIN] += t1-t0p;
      kaapi_perthread_asyncpin[tid].dcounter[KAAPI_TIME_OVERHEAD_PIN]
          += (t0p-req.t0) + (t1p-t1);
*/
#endif

      kaapi_assert(0 == pthread_mutex_lock(&rrl->lock));

      /* request lock */
      kaapi_assert(0 == pthread_mutex_lock(&rrl->req[index].lock));
      request_state_t state = rrl->req[index].state;
      rrl->req[index].err = req.err;
      rrl->req[index].state = REQUEST_DONE;
      if (state == REQUEST_WAIT)
        kaapi_assert(0 == pthread_cond_signal( &rrl->req[index].cond ));
      kaapi_assert(0 == pthread_mutex_unlock( &rrl->req[index].lock));
      kaapi_assert_debug( rrl->posr % KAAPI_MAX_REGLIST == index );
      ++rrl->posr;
      /* always broadcast to waiters on all requests: may be optimized */
      kaapi_assert(0 == pthread_cond_broadcast( &rrl->cond_waitall ));
    }
    /* if queue empty and plugin dinitialized then exit */
    else if (!plugin_initialized) break;
  }
  kaapi_assert(0 == pthread_mutex_unlock(&rrl->lock));
  kaapi_assert(0 == kaapi_thread_unbind(kthread));
  return 0;
}



static char* name_io[] = {
  "IO_NOP",
  "IO_BEGIN",
  "IO_END",
  "IO_COPY_H2H",
  "IO_COPY_H2D",
  "IO_COPY_D2H",
  "IO_COPY_D2D",
  "IO_BARRIER",
  "IO_KERN"
};


/*
 */
static int cuda_stream_decode_ioinstruction(
    kaapi_device_t* dev,
    kaapi_io_stream_t* ios,
    kaapi_io_instruction_t* instr
)
{
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev;

  KAAPI_PLUGIN_TRACE_IN
  KAAPI_PLUGIN_TRACE_MSG("%s: instr '%s'\n", __FUNCTION__, name_io[instr->type]);

  kaapi_cuda_io_stream_t* cios = (kaapi_cuda_io_stream_t*)ios;
  cudaError_t res = cudaSuccess;
  cudaStream_t* stream = 0;
  //cudaSetDevice(kaapi_device_ids[device->inherited.device_id]);
  uint8_t type; /* 1D, 2D */

  switch (instr->type)
  {
    case KAAPI_IO_NOP:
    case KAAPI_IO_BEGIN:
    case KAAPI_IO_END:
      return 0;

    case KAAPI_IO_COPY_H2H:
    case KAAPI_IO_COPY_H2D:
    case KAAPI_IO_COPY_D2H:
    case KAAPI_IO_COPY_D2D:
    {
#if KAAPI_HAVE_IO_THREADS
      kaapi_assert_debug( (thread_type == 1) || (thread_type == 2) );
#endif

      if (instr->type == KAAPI_IO_COPY_D2D)
        stream = &cios->stream_low;
      else
        stream = &cios->stream;
      kaapi_assert_debug(*stream !=0);

#if CONFIG_USE_EVENT && (KAAPI_USE_PERFCOUNTER || KAAPI_USE_TRACELIB)
      instr->t1 = kaapi_get_elapsedtime();
      res = cudaEventRecord(cios->start_events[ ios->pos_wp % ios->count ], *stream );
      kaapi_assert(res == cudaSuccess);
#endif

      struct kaapi_io_copy* op = &instr->inst.c_io;

      /* switch among view_src type (1D, 2D or 3D).
         May be some redistribution may be implemented here ?
       */
      size_t size = kaapi_memory_view_size(op->view_src);
      kaapi_assert( size == kaapi_memory_view_size(op->view_dest));
      kaapi_assert_debug( size == kaapi_memory_view_size(op->view_dest));
      type = op->view_src->type;
      kaapi_assert_debug( type == op->view_dest->type);
      uint8_t storage = op->view_src->storage;
      kaapi_assert_debug( storage == op->view_dest->storage);
      int test = kaapi_memory_view_iscontiguous(op->view_src) && kaapi_memory_view_iscontiguous(op->view_dest);

      if (test)
      {
        type = KAAPI_MEMORY_VIEW_1D;
      }
      kaapi_assert_debug( test || (instr->type != KAAPI_IO_COPY_D2D) );

      void* src  = kaapi_memory_view2pointer((void*)op->src, op->view_src);
      void* dest = kaapi_memory_view2pointer((void*)op->dest, op->view_dest);
      
      KAAPI_EVENT_PUSH1( &kaapi_self_context()->kproc, KAAPI_EVT_OFFLOAD_CPY,
         1 /* begin */, op->reserved );
      uint64_t delay = kaapi_get_elapsedns();
      switch (type)
      {
        case KAAPI_MEMORY_VIEW_1D:
        {

          KAAPI_PLUGIN_TRACE_MSG("%s: instr '%s' 1D data\n", __FUNCTION__, name_io[instr->type]);
          //printf("%f: instr '%s' 1D data\n", kaapi_get_elapsedtime(), name_io[instr->type]);
          switch (instr->type)
          {
            case KAAPI_IO_COPY_H2H:
              memcpy( dest, src, size );
              delay = kaapi_get_elapsedns()-delay;
              KAAPI_EVENT_PUSH2( &kaapi_self_context()->kproc, KAAPI_EVT_OFFLOAD_CPY,
                 2 /* end */, op->reserved, delay );
              res = 0;
            break;
            case KAAPI_IO_COPY_H2D:
              res = cudaMemcpyAsync( dest,
                                     src,
                                     size,
                                     cudaMemcpyHostToDevice,
                                     *stream);
              COUNTER_CNT_H2D(dev)++;
              COUNTER_SIZE_H2D(dev) += size;
            break;
            case KAAPI_IO_COPY_D2H:
              res = cudaMemcpyAsync( dest,
                                     src,
                                     size,
                                     cudaMemcpyDeviceToHost,
                                     *stream);
              COUNTER_CNT_D2H(dev)++;
              COUNTER_SIZE_D2H(dev)+= size;
            break;

            case KAAPI_IO_COPY_D2D:
              res = cudaMemcpyPeerAsync( dest,
                                         kaapi_device_ids[op->dev_dest->device->device_id],
                                         src,
                                         kaapi_device_ids[op->dev_src->device->device_id],
                                         size,
                                         *stream);
              COUNTER_CNT_D2D(dev)++;
              COUNTER_SIZE_D2D(dev)+= size;
            break;
            default:
              kaapi_assert_debug(0);
          };
          CudaCheckError(res);
        } break;

        case KAAPI_MEMORY_VIEW_2D:
        {
          size_t width, height, dpitch, spitch;
          if (storage == KAAPI_MEMORY_STORAGE_ROWMAJOR)
          {
            width  = op->view_dest->size[1] * op->view_dest->wordsize;
            height = op->view_dest->size[0];
          }
          else if (storage == KAAPI_MEMORY_STORAGE_COLMAJOR)
          {
            width  = op->view_dest->size[0] * op->view_dest->wordsize;
            height = op->view_dest->size[1];
          } else {
            kaapi_abort( __LINE__, __FILE__, "Invalid storage");
          }
          dpitch = op->view_dest->ld * op->view_dest->wordsize;
          spitch = op->view_src->ld * op->view_src->wordsize;

          switch (instr->type)
          {
            case KAAPI_IO_COPY_H2H:
              res = cudaMemcpy2DAsync ( dest, dpitch, src, spitch, width, height, cudaMemcpyHostToHost, *stream );
            break;
            case KAAPI_IO_COPY_H2D:
              res = cudaMemcpy2DAsync ( dest, dpitch, src, spitch, width, height, cudaMemcpyHostToDevice, *stream );
              COUNTER_CNT_H2D(dev)++;
              COUNTER_SIZE_H2D(dev)   += size;
            break;
            case KAAPI_IO_COPY_D2H:
              res = cudaMemcpy2DAsync ( dest, dpitch, src, spitch, width, height, cudaMemcpyDeviceToHost, *stream );
              COUNTER_CNT_D2H(dev)++;
              COUNTER_SIZE_D2H(dev)   += size;
            break;
            case KAAPI_IO_COPY_D2D:
              res = cudaMemcpy2DAsync ( dest, dpitch, src, spitch, width, height, cudaMemcpyDeviceToDevice, *stream );
              COUNTER_CNT_D2D(dev)++;
              COUNTER_SIZE_D2D(dev) += size;
            break;
            default:
              kaapi_assert(0);
          };
	        CudaCheckError(res);
        } break;

        case KAAPI_MEMORY_VIEW_3D:
        default:
          kaapi_assert(false); 
          break;
      };

#if CONFIG_SYNCHRONOUS_COPY
      res = cudaStreamSynchronize( *stream );
      CudaCheckError(res);
#if KAAPI_USE_TRACELIB==1
      /* TODO: add end event before synchronize and report the elpased time between start/end events */
      delay = kaapi_get_elapsedns()-delay;
      if ((type != KAAPI_MEMORY_VIEW_1D) && (instr->type != KAAPI_IO_COPY_H2H))
        KAAPI_EVENT_PUSH2( &kaapi_self_context()->kproc, KAAPI_EVT_OFFLOAD_CPY,
         2 /* end */, op->reserved, delay );
#endif
      ++ios->ok_p;
#elif CONFIG_USE_EVENT 
      res = cudaEventRecord( cios->end_events[ ios->pos_wp % ios->count ], *stream );
      CudaCheckError(res);
#else // no use event, no synchronous == synchronous
      #error "Unsupported configuration"
#endif
      KAAPI_PLUGIN_TRACE_MSG("%s: stream %p instr '%s' src:%p, dest:%p size:%zu\n", __FUNCTION__,
          (void*)*stream,
          name_io[instr->type],
          (void*)src,
          (void*)dest,
          size
      );
    } break;

    case KAAPI_IO_BARRIER:
      res = cudaStreamSynchronize( cios->stream );
      kaapi_assert(res == cudaSuccess);
      res = cudaStreamSynchronize( cios->stream_low );
      kaapi_assert(res == cudaSuccess);
      ++ios->ok_p;
      break;

    case KAAPI_IO_KERN:
    {
#if KAAPI_HAVE_IO_THREADS
      kaapi_assert_debug( thread_type == 0 );
#endif
      /* same as cublas */
      stream = &cios->stream;
      struct kaapi_io_kernel* op = &instr->inst.k_io;
      KAAPI_PLUGIN_TRACE_MSG("%s: instr '%s' exec task:%p, stream: %p\n", __FUNCTION__,
          name_io[instr->type],
          op->task,
          (void*)*stream
      );
      KAAPI_EVENT_PUSH1( &kaapi_self_context()->kproc, KAAPI_EVT_OFFLOAD_KERN,
         1 /* begin */, op->reserved );
#if KAAPI_USE_PERFCOUNTER || KAAPI_USE_TRACELIB
      instr->t1 = kaapi_get_elapsedtime();
#  if CONFIG_USE_EVENT
      res = cudaEventRecord(cios->start_events[ ios->pos_wp % ios->count ], *stream );
      kaapi_assert(res == cudaSuccess);
#  endif
#endif
#if KAAPI_USE_PERSTREAM_BLASHANDLE==0
      /* the call + execute_task should be atomic */
      cublasStatus_t cres = cublasSetStream(device->handle, *stream);
      kaapi_assert(cres == CUBLAS_STATUS_SUCCESS);
#endif
      kaapi_offload_device_execute_task(
        &device->inherited,
        op->task,
#if KAAPI_USE_PERSTREAM_BLASHANDLE
        cios->handle
#else
        device->handle
#endif
      );

#if CONFIG_SYNCHRONOUS_KERNEL
#if KAAPI_USE_PERFCOUNTER||(KAAPI_USE_TRACELIB==1) 
      res = cudaEventRecord(cios->end_events[ ios->pos_wp % ios->count ], *stream );
      kaapi_assert(res == cudaSuccess);
#endif
      res = cudaStreamSynchronize( *stream );
      kaapi_assert(res == CUDA_SUCCESS);

#if KAAPI_USE_PERFCOUNTER || KAAPI_USE_TRACELIB
      float gpu_delay;
      res = cudaEventElapsedTime ( &gpu_delay, cios->start_events[ios->pos_wp % ios->count], cios->end_events[ios->pos_wp % ios->count] );
      if (res != cudaSuccess) {
         CudaCheckError(res);
         kaapi_assert(0);
      }
      uint64_t delay = gpu_delay*1000.0; // convert to ns
      KAAPI_EVENT_PUSH2( &kaapi_self_context()->kproc, KAAPI_EVT_OFFLOAD_KERN,
         2 /* end */, op->reserved, delay );
#endif
      ++ios->ok_p;
#elif CONFIG_USE_EVENT 
      res = cudaEventRecord(cios->end_events[ ios->pos_wp % ios->count ], *stream );
      kaapi_assert(res == cudaSuccess);
#else // no use event, no synchronous
      #error "Unsupported configuration"
#endif
    }
  }

  KAAPI_PLUGIN_TRACE_OUT
  return EINPROGRESS;
}


/* The purpose of this function is to increase ios->ok_p
   but whithout calling callback
 */
static int cuda_stream_advance_pending(
    kaapi_device_t* dev,
    kaapi_io_stream_t* ios,
    int blocking
)
{
#ifdef KAAPI_NVTX
  nvtxRangePushA( __func__ );
  //nvtxRangePop();
#endif
  KAAPI_PLUGIN_TRACE_IN

  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev;
  cudaError_t res;
  //cudaSetDevice(kaapi_device_ids[device->inherited.device_id]);

  kaapi_cuda_io_stream_t* cios = (kaapi_cuda_io_stream_t*)ios;
  if (kaapi_io_stream_emptypending(ios))
  {
#ifdef KAAPI_NVTX
  //nvtxRangePushA( __func__ );
  nvtxRangePop();
#endif
    return 0;
  }
#if CONFIG_USE_EVENT 
  if (blocking)
  {
    res = cudaStreamSynchronize( cios->stream );
    CudaCheckError(res);
    res = cudaStreamSynchronize( cios->stream_low );
    CudaCheckError(res);
    ios->ok_p = ios->pos_wp;
#ifdef KAAPI_NVTX
    //nvtxRangePushA( __func__ );
    nvtxRangePop();
#endif
    return 0;
  }

  size_t len_p = kaapi_io_stream_sizepending(ios);

#if 0 // best
  int queue_max[4];
  queue_max[KAAPI_IO_STREAM_H2D]  = kaapi_default_param.cuda_conc_kernel;
  queue_max[KAAPI_IO_STREAM_KERN] = kaapi_default_param.cuda_conc_kernel;
  queue_max[KAAPI_IO_STREAM_D2H]  = kaapi_default_param.cuda_conc_kernel;
  queue_max[KAAPI_IO_STREAM_D2D]  = kaapi_default_param.cuda_conc_kernel;
  if ((len_p >1) && (len_p>= queue_max[ios->type]))
  {
    int shift = 0; //(ios->type == KAAPI_IO_STREAM_KERN ? 0: len_p/2-1);
    int idx = (ios->ok_p + shift)% ios->count;
    res = hipEventSynchronize(cios->end_events[idx]);
  }
#endif//if 0

  /* ios->ok_p is past the last ok pending request: test from ok_p to pos_wp */
  int cnt;
  uint64_t ios_okp = ios->ok_p; 
  int prev_iosokp = ios_okp-1;
  while (ios_okp < ios->pos_wp)
  {
    int idx = ios_okp % ios->count;
    kaapi_io_instruction_t* op = &ios->pending[idx];
    res = cudaSuccess;
    switch (op->type)
    {
      case KAAPI_IO_KERN:
      case KAAPI_IO_COPY_H2H:
      case KAAPI_IO_COPY_H2D:
      case KAAPI_IO_COPY_D2H:
      case KAAPI_IO_COPY_D2D:
        for (int cnt=0; cnt<1; ++cnt)
        {
          res = cudaEventQuery( cios->end_events[idx] );
          kaapi_assert_debug((res == cudaErrorNotReady)  || (res == cudaSuccess));
          if (res == cudaErrorNotReady)
            //goto break_label;
            pthread_yield();
          else {
#if KAAPI_USE_TRACELIB==1
            float delay; /* ms */
            res = cudaEventElapsedTime ( &delay, cios->start_events[idx], cios->end_events[idx] );
            if (res != cudaSuccess) {
              printf("   invalid Cuda event state at: %d non fifo order ?\n", idx );
              delay = 0;
              kaapi_assert(0);
            }
            if (op->type != KAAPI_IO_KERN)
            {
              KAAPI_EVENT_PUSH2( &kaapi_self_context()->kproc, KAAPI_EVT_OFFLOAD_CPY,
                 2 /* end */, op->inst.c_io.reserved, (uint64_t)(1000000.0*delay));
//printf("Delay CPY: %lu\n", (uint64_t)(1000000.0*delay));
            }
            else
            {
              KAAPI_EVENT_PUSH2( &kaapi_self_context()->kproc, KAAPI_EVT_OFFLOAD_KERN,
                 2 /* end */, op->inst.k_io.reserved, (uint64_t)(1000000.0*delay));
//printf("Delay KERNEL: %lu\n", (uint64_t)(1000000.0*delay));
            }
#endif
            if (prev_iosokp+1 == ios_okp) ++prev_iosokp;
          }
        }
  
#if KAAPI_USE_PERFCOUNTER
        if (res == cudaSuccess)
          op->t2 = kaapi_get_elapsedtime();
#endif

#if LOG_DBG
        printf("%s:: instruction pos:%i, instr '%s' ok\n", __func__, ios_okp,  name_io[op->type]);
#endif

      case KAAPI_IO_END:
      case KAAPI_IO_BARRIER:
      case KAAPI_IO_NOP:
        ++ios_okp;
        break;

      default:
        fprintf(stderr, "%i:: bad instruction type at pos:%li\n", dev->ld->idx, ios_okp);
        kaapi_assert(0);
        break;
    }
  }
break_label:
  /* all events have been tested, test the prev_iosokp has been incremented */
  ios_okp = ios->ok_p;
  if (prev_iosokp != ios_okp-1) 
  {
    ios->ok_p = prev_iosokp+1;
#ifdef KAAPI_NVTX
  //nvtxRangePushA( __func__ );
  nvtxRangePop();
#endif
    return 0;
  }
#ifdef KAAPI_NVTX
  //nvtxRangePushA( __func__ );
  nvtxRangePop();
#endif
  return EINPROGRESS;

#elif CONFIG_SYNCHRONOUS_COPY && CONFIG_SYNCHRONOUS_KERNEL
  /* if synchronous call then advance automatically at the end of the operation */ 
  ;
#else
  /* if do not use event */
  if (blocking)
  {
    res = cudaStreamSynchronize( cios->stream );
    CudaCheckError(res);
    res = cudaStreamSynchronize( cios->stream_low );
    CudaCheckError(res);
    ios->ok_p = ios->pos_wp;
#ifdef KAAPI_NVTX
  //nvtxRangePushA( __func__ );
  nvtxRangePop();
#endif
    return 0;
  }
  else
  {
    res = cudaStreamQuery( cios->stream );
    if (res == cudaErrorNotReady)
    {
      KAAPI_PLUGIN_TRACE_OUT
#ifdef KAAPI_NVTX
  //nvtxRangePushA( __func__ );
  nvtxRangePop();
#endif
      return EINPROGRESS;
    }
    CudaCheckError(res);
    res = cudaStreamQuery( cios->stream_low );
    if (res == cudaErrorNotReady)
    {
      KAAPI_PLUGIN_TRACE_OUT
#ifdef KAAPI_NVTX
  //nvtxRangePushA( __func__ );
  nvtxRangePop();
#endif
      return EINPROGRESS;
    }
    CudaCheckError(res);

    ios->ok_p = ios->pos_wp;
  }
#endif
#ifdef KAAPI_NVTX
  //nvtxRangePushA( __func__ );
  nvtxRangePop();
#endif
  KAAPI_PLUGIN_TRACE_OUT
}



/*
 */
static int cuda_stream_process_pending(
    kaapi_device_t* device,
    kaapi_io_stream_t* ios,
    int blocking
)
{
#ifdef KAAPI_NVTX
  nvtxRangePushA( __func__  );
  //nvtxRangePop();
#endif
  kaapi_cuda_io_stream_t* cios = (kaapi_cuda_io_stream_t*)ios;

  do {
    cuda_stream_advance_pending(device, ios, blocking );

    KAAPI_PLUGIN_TRACE_IN

    kaapi_io_status_t status = {0,0};

    /* call callback functions */
    for (uint64_t pos = ios->pos_rp; pos<ios->ok_p; ++pos)
    {
      int idx = pos % ios->count;
      kaapi_io_instruction_t* op = &ios->pending[idx];
      switch (op->type)
      {
        case KAAPI_IO_KERN:
        case KAAPI_IO_COPY_H2H:
        case KAAPI_IO_COPY_H2D:
        case KAAPI_IO_COPY_D2H:
        case KAAPI_IO_COPY_D2D:
        case KAAPI_IO_END:
        case KAAPI_IO_BARRIER:
        {
#if KAAPI_USE_PERFCOUNTER || KAAPI_USE_TRACELIB
          cudaError_t res;
#  if KAAPI_DEBUG
          res = cudaEventQuery( cios->start_events[idx] );
          if (res != cudaSuccess)
            printf("   invalid start_event state at: %d \n", idx );
#  endif
          res = cudaEventElapsedTime ( &status.gpu_delay, cios->start_events[idx], cios->end_events[idx] );
          if (res != cudaSuccess) {
            printf("   invalid Cuda event state at: %d, type:%i. non fifo order ?\n", idx, op->type );
            status.gpu_delay = 0;
            CudaCheckError(res);
            kaapi_assert(0);
          }

          /* second*/
          status.gpu_delay *= 1e-3;
          status.cpu_delay = op->t2 - op->t1; 
#endif
          if ((op->type >= KAAPI_IO_COPY_H2H) && (op->type <= KAAPI_IO_COPY_D2D))
          {
            status.bytes = kaapi_memory_view_size(op->inst.c_io.view_src);
#if KAAPI_USE_PERFCOUNTER
            device->sum_comdelay += status.gpu_delay;
            device->sum_bwd += status.bytes / status.gpu_delay;
            device->size_com += status.bytes;
//            printf("(*)%g MB, %g s, bwd: %g\n", status.bytes*1.0/(1024*1024.0), status.gpu_delay, status.bytes / (1024.0*1024.0*status.gpu_delay) );
            ++device->cnt_com;
#endif
          }


          if (op->inst.cbk.fnc)
            op->inst.cbk.fnc(status, ios, op->inst.cbk.arg[0], op->inst.cbk.arg[1], op->inst.cbk.arg[2]);
  
#if KAAPI_USE_PERFCOUNTER
//TG: #warning "Model to compute work ?"
          if (op->inst.cbk.fnc) op->t3 = kaapi_get_elapsedtime();
          else op->t3 = op->t2;
          if (op->type == KAAPI_IO_KERN)
          {
            kaapi_context_t* ctxt = device->ctxt;
//            kaapi_perthread_stat[ctxt->tid].dcounter[KAAPI_CNT_TASK_WORK_OVERHEAD_CPU] += (op->t1-op->t0)+(op->t3-op->t2);
          }
#endif
          op->type = KAAPI_IO_NOP;
        }
  
        case KAAPI_IO_NOP:
          /* commit index for the next event */
          ++ios->pos_rp;
          //return 0;
          break;
  
        default:
          fprintf(stderr, "%i:: bad instruction type at pos:%li\n", device->ld->idx, pos);
          kaapi_assert(0);
          break;
      }
    }
  } while (0); 
  KAAPI_PLUGIN_TRACE_OUT
#ifdef KAAPI_NVTX
  //nvtxRangePushA( __func__ );
  nvtxRangePop();
#endif
  return 0;
}


/* Return the source device to send data to device in the destination memory 'dev'.
 */
static uint16_t cuda_get_source(
    kaapi_memory_device_t* dev,
    uint16_t lid0,
    KAAPI_MEMORY_VALUE_TYPE valid_bit,
    KAAPI_MEMORY_VALUE_TYPE xfer_bit
)
{
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev->device;
  int device_id_dest = kaapi_device_ids[dev->device->device_id];
  uint16_t lid_dest = kaapi_memory_asid_get_lid(dev->asid);
  uint16_t lid_src;
  kaapi_assert_debug((valid_bit !=0) || (xfer_bit !=0));

  /* return the device with the higher affinity rank with lid_dest
     - does not consider the last performance rank
   */
#if KAAPI_USE_TOPO_D2D
  for (int rank = 0; rank < cuda_count_perfrank-1; ++rank)
  {
    if (valid_bit !=0)
      lid_src = KAAPI_MEMORY_FFS( valid_bit & device->affinity[rank] );
      //lid_src = _kaapi_get_random_bit1(valid_bit & device->affinity[rank], &device->inherited.ctxt->seed); 
    else 
      lid_src = KAAPI_MEMORY_FFS( xfer_bit & device->affinity[rank]);
      //lid_src = _kaapi_get_random_bit1(xfer_bit & device->affinity[rank], &device->inherited.ctxt->seed); 
    if (lid_src !=0)
    {
      --lid_src;
      kaapi_assert_debug(lid_src < KAAPI_MEMORY_MAX_NODES);
      return lid_src;
    }
  }
#endif
  /* first return a random valid data, else an xfer data */
  if (valid_bit !=0)
  {
    uint16_t retval = _kaapi_get_random_bit1(valid_bit, &device->inherited.ctxt->seed)-1; 
    //printf("RndBit(%i).1=%i\n", valid_bit, retval );
    return retval;
  }
  if (xfer_bit !=0)
  {
    uint16_t retval = _kaapi_get_random_bit1(xfer_bit, &device->inherited.ctxt->seed)-1; 
    //printf("RndBiti(%i).2=%i\n", xfer_bit, retval );
    return retval;
  }
  return (uint16_t)-1;
}


#if KAAPI_HAVE_IO_THREADS
static int kaapi_cuda_io_thread( kaapi_device_cuda_t* device, kaapi_io_stream_type_t type )
{
  cudaError_t res;
  res = cudaSetDevice(kaapi_device_ids[device->inherited.device_id]);
  kaapi_assert( res == cudaSuccess );

  /* initialize all IO cuda stream within the current context */
  kaapi_offload_stream_t* const stream = &device->inherited.stream;
  for (unsigned int i=0; i< stream->count[type]; ++i)
    kaapi_cuda_init_cuda_stream( (kaapi_cuda_io_stream_t*)stream->ios[type][i], type, stream->ios[type][i]->count );

  /* infinite loop */
  while (!device->inherited.finalize)
  {
    int count = 0;
    kaapi_offload_stream_process_instruction( stream, type );
    for (unsigned int i=0; i< stream->count[type]; ++i)
    {
      uint64_t old_ok_p = stream->ios[type][i]->ok_p;
      cuda_stream_advance_pending( &device->inherited, stream->ios[type][i], 0 );
      if (old_ok_p != stream->ios[type][i]->ok_p) ++count;
    }
    if (count ==0) pthread_yield();
  }
}


static void* kaapi_cuda_H2D_io_thread( void* arg )
{
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)arg;
  /* for debug */
  thread_type = 1;

  kaapi_cuda_io_thread(device, KAAPI_IO_STREAM_H2D);
  return 0;
}

static void* kaapi_cuda_D2H_io_thread( void* arg )
{ 
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)arg;
  /* for debug */
  thread_type = 2;

  kaapi_cuda_io_thread(device, KAAPI_IO_STREAM_D2H);
  return 0;
}
#endif


/* Update pthread_attr_t with the CPUset to start the thread that manages the device
   Return ENOTSUP is hwloc is not available or some internal error occurs.
*/
static int kaapi_set_cpuset(cpu_set_t* schedset, int device_id)
{
  KAAPI_OFFLOAD_TRACE_IN

  if (schedset ==0) return EINVAL;

  int err;
  CPU_ZERO(schedset);

  /*TG: patch. It seems than CPU set by slurm does not intersect cpu that have affinity with
    GPU. Disable the feature until patch will be found
  */
  return ENOTSUP; 

#if KAAPI_USE_HWLOC
  hwloc_cpuset_t cpuset;
  hwloc_obj_t obj;

  cpuset = hwloc_bitmap_alloc();
#if KAAPI_USE_CUDA_RUNTIME_API
  err = hwloc_cudart_get_device_cpuset( topology, kaapi_device_ids[device_id], cpuset );
#endif
  if (err == 0)
  {
    {
      err = hwloc_cpuset_to_glibc_sched_affinity (topology, cpuset, schedset, sizeof(cpu_set_t));
      kaapi_assert(err == 0);
      if (err !=0) {
        err = ENOTSUP;
        goto retval;
      }
    }
  }
#else
  /* no hwloc: do nothing, op not supported */
  err = ENOTSUP;
#endif

retval:
#if KAAPI_USE_HWLOC 
  hwloc_bitmap_free(cpuset);
#endif

  KAAPI_OFFLOAD_TRACE_OUT
  return err;
}



/*
*/
KAAPI_CLASS_ENTRYPOINT const char *
KAAPI_PLUGIN_ENTRYPOINT(get_name)(void)
{
  KAAPI_PLUGIN_TRACE_IN
  KAAPI_PLUGIN_TRACE_OUT
#if KAAPI_USE_HIP
  return "hip";
#else
  return "cuda";
#endif
}


/*
*/
KAAPI_CLASS_ENTRYPOINT unsigned int 
KAAPI_PLUGIN_ENTRYPOINT(get_flags)(void)
{
  return 0;
}


/*
*/
KAAPI_CLASS_ENTRYPOINT unsigned int 
KAAPI_PLUGIN_ENTRYPOINT(get_type)(void)
{
  return KAAPI_PROC_TYPE_CUDA;
}


/*
*/
KAAPI_CLASS_ENTRYPOINT unsigned int 
KAAPI_PLUGIN_ENTRYPOINT(get_number)(void)
{
  assert(plugin_initialized == true);
  return kaapi_device_count;
}


/*
*/
KAAPI_CLASS_ENTRYPOINT unsigned int 
KAAPI_PLUGIN_ENTRYPOINT(get_ndevices)(void)
{
  int device_count;
  CudaCheckError(cudaGetDeviceCount(&device_count));
  return (unsigned int)device_count;
}

struct _kaapi_known_arch {
  const char* name;
  kaapi_dev_arch_t arch;
  int has_unified;
};

static struct _kaapi_known_arch kaapi_known_devicebyname[] = {
  {"Tesla V100", KAAPI_ARCH_V100, 0},
  {"NVIDIA A100", KAAPI_ARCH_A100, 0},
  {"NVIDIA H100", KAAPI_ARCH_H100, 0},
  {"NVIDIA GH200", KAAPI_ARCH_GRACEHOPPER, 1},
  { 0, KAAPI_ARCH_UNKNOWN, 0}
};
#define KAAPI_KNOWN_DEVICE 4

/*
*/
KAAPI_CLASS_ENTRYPOINT int
KAAPI_PLUGIN_ENTRYPOINT(get_devices_info)(int* arch, int* has_unified)
{
  int device_count;
  CudaCheckError(cudaGetDeviceCount(&device_count));
  
  struct cudaDeviceProp prop;
  cudaError_t res;
  
  for (int i=0; i<device_count; ++i)
  {
    res = cudaSetDevice(i);
    CudaCheckError(res);

    res = cudaGetDeviceProperties(&prop, i);
    CudaCheckError(res);
    
    /* delete primary context */
    cudaDeviceReset();
    
    /* UVM:
        MASK_SOFT_UVM = 0x1
        MASK_HARD_UVM = 0x2 (implicitlyy imply performance)
    */
    if (prop.unifiedAddressing ==1) *has_unified |= 0x1;
    else *has_unified &= ~0x1;

    if (prop.managedMemory == 1) *has_unified |= 0x1;
    else *has_unified &= ~0x1;

    if (prop.concurrentManagedAccess == 1) *has_unified |= 0x1;
    else *has_unified &= ~0x1;

    if (prop.pageableMemoryAccess == 1) *has_unified |= 0x2; /* ??? */
    else *has_unified &= ~0x2;
    
    /* look if known name */
    int j;
    for (j=0; j<KAAPI_KNOWN_DEVICE; ++j)
    {
      if (kaapi_known_devicebyname[j].name == 0) break;
      size_t len = strlen(kaapi_known_devicebyname[j].name);
      if (strncmp(prop.name, kaapi_known_devicebyname[j].name, len)==0)
      {
        if (kaapi_known_devicebyname[j].has_unified) *has_unified |= 0x2;
        else *has_unified &= ~0x2;
        if (*arch == KAAPI_ARCH_UNDEF) *arch = kaapi_known_devicebyname[j].arch;
        else if (*arch != kaapi_known_devicebyname[j].arch) *arch = KAAPI_ARCH_UNKNOWN;
        break;
      }
    }
    if (j == KAAPI_KNOWN_DEVICE)
      *arch = KAAPI_ARCH_UNKNOWN;
  }
  
  /* if software UVM capability is 0 then reset
     the hardware performance capability to 0
  */
  if ((*has_unified & 0x1) ==0) *has_unified = 0;

  return 0;
}


/*
*/
KAAPI_CLASS_ENTRYPOINT int 
KAAPI_PLUGIN_ENTRYPOINT(init)(void)
{
  cudaError_t res;
  kaapi_cuda_plugin_lock();
  if(plugin_initialized == true){
      kaapi_cuda_plugin_unlock();
      return 0;
  }
  
  /* to check: only from cuda >= 12.0 ? */
  //cudaInitDevice();
  
  int device_count;
  res = cudaGetDeviceCount(&device_count);
  CudaCheckError(res);

  kaapi_device_list = (kaapi_device_cuda_t**)calloc( device_count, sizeof(kaapi_device_cuda_t) );
  kaapi_default_param.sys_ngpus = device_count;

  if (kaapi_default_param.ngpus == (uint8_t)-1)
  {
    kaapi_default_param.ngpus = device_count;
    kaapi_default_param.gpu_set = (1<<device_count)-1;
  }

  /* bad number of GPUS ? */
  if (kaapi_default_param.ngpus > device_count)
  {
    printf("[%s] too many GPUs requested: %i. Use system default count: %i\n",__func__, kaapi_default_param.ngpus, device_count);
    kaapi_default_param.ngpus = device_count;
  }

  kaapi_device_count = kaapi_default_param.ngpus;
  kaapi_device_ids = (int*)malloc( kaapi_default_param.ngpus*sizeof(int) );
  int gpuset = kaapi_default_param.gpu_set;
  for (int i=0; i<kaapi_default_param.ngpus; ++i)
  {
    int idx = __builtin_ffs((unsigned int)gpuset);
    kaapi_assert( idx != 0);
    --idx;
    gpuset &= ~(1<<idx);
    kaapi_device_ids[i] = idx;
    //fprintf(stdout,"[%s] take GPU id:%2i= device_id:%i\n", __FUNCTION__, i, idx);
  }

  kaapi_device_count = kaapi_default_param.ngpus;
  plugin_initialized = true;
  kaapi_cuda_plugin_unlock();
#if _PLUGIN_DEBUG
  fprintf(stdout, "cuda:%s: cuda init with %d devices\n", __FUNCTION__, kaapi_device_count);
#endif

#if KAAPI_USE_HWLOC
  hwloc_topology_init(&topology);
  //hwloc_topology_set_io_types_filter(topology, HWLOC_TYPE_FILTER_KEEP_IMPORTANT);
  hwloc_topology_load(topology);
#endif

#if KAAPI_CUDA_USE_NVLINK_TOPO
  _kaapi_get_gpu_topo();
#endif

  int nrrl = getenv("KAAPI_RRL_SIZE") ? atoi(getenv("KAAPI_RRL_SIZE")) : 1;
  if (nrrl <=0) nrrl = 1;
  if (nrrl >= kaapi_default_param.ngpus) nrrl = kaapi_default_param.ngpus;
  //printf("*** NEW: #rrl=%i\n", nrrl);
  all_rrl_size =nrrl;
  all_rrl = (host_register_queue_t*)malloc(all_rrl_size* sizeof(host_register_queue_t));
  for (int i=0; i<nrrl; ++i)
  {
    kaapi_cuda_init_reqreg_list(&all_rrl[i]);
    int err = pthread_create(&all_rrl[i].thread, 0, kaapi_cuda_register_thread, (void*)(uintptr_t)i );
    kaapi_assert(err ==0);
  }

  return 0;
}


/*
*/
KAAPI_CLASS_ENTRYPOINT void 
KAAPI_PLUGIN_ENTRYPOINT(finalize)(void)
{
  kaapi_cuda_plugin_lock();
  if (plugin_initialized == true)
  {
    plugin_initialized = false;
#if _PLUGIN_DEBUG
    fprintf(stdout, "cuda:%s: cuda finalize\n", __FUNCTION__);
#endif
  }
  kaapi_cuda_plugin_unlock();

  /* */
  void* tmp;
  for (int i=0; i<all_rrl_size; ++i)
  {
    kaapi_assert(0 == pthread_cond_signal( &all_rrl[i].cond ));
    kaapi_assert(0 == pthread_join( all_rrl[i].thread, &tmp ));
  }
  free( all_rrl );
  all_rrl_size = 0;
  all_rrl = 0;

  free(kaapi_device_ids);
  kaapi_device_ids = 0;

#if KAAPI_USE_HWLOC
  hwloc_topology_destroy(topology);
#endif

  free(  kaapi_device_list );
  kaapi_device_list = 0;
}


static uint64_t post_request(
    host_register_request_op_t op,
    void* ptr, size_t size,
    kaapi_io_cbk_fnc_t cbk,
    void* arg0, void* arg1, void* arg2
)
{
  if (ptr ==0) return (uint64_t)-1;

  /* Hash function from self_thread to get its request register list */
  int hash = kaapi_hash_ulong( pthread_self() ) % all_rrl_size;
  host_register_queue_t* rrl = &all_rrl[hash];
  kaapi_assert(0 == pthread_mutex_lock( &rrl->lock ));
  while (rrl->posw - rrl->posr >= KAAPI_MAX_REGLIST)
    pthread_cond_wait( &rrl->cond_waitall, &rrl->lock );
  uint64_t index = rrl->posw;
  ++rrl->posw;
  int idx = index % KAAPI_MAX_REGLIST;
  rrl->req[idx].op   = op;
  rrl->req[idx].state= REQUEST_POST;
  rrl->req[idx].size = size;
  rrl->req[idx].cbk  = cbk;
  rrl->req[idx].arg0 = arg0;
  rrl->req[idx].arg1 = arg1;
  rrl->req[idx].arg2 = arg2;
  rrl->req[idx].ptr  = ptr;
#if KAAPI_USE_PERFCOUNTER
  rrl->req[idx].t0   = kaapi_get_elapsedtime();
#endif
  /* signal daemon thread */
  kaapi_assert(0 == pthread_cond_signal( &rrl->cond ));
  kaapi_assert(0 == pthread_mutex_unlock( &rrl->lock ));
  return index;
}

/*
*/
KAAPI_CLASS_ENTRYPOINT
uint64_t KAAPI_PLUGIN_ENTRYPOINT(host_register)(
    void* ptr, size_t size,
    kaapi_io_cbk_fnc_t cbk,
    void* arg0, void* arg1, void* arg2
)
{
  if (ptr ==0) return (uint64_t)-1;
  return post_request( DEVICE_REGISTER_REQUEST, ptr, size, cbk, arg0, arg1, arg2 );
}

/*
*/
KAAPI_CLASS_ENTRYPOINT
uint64_t KAAPI_PLUGIN_ENTRYPOINT(host_unregister)(
    void* ptr, size_t size,
    kaapi_io_cbk_fnc_t cbk,
    void* arg0, void* arg1, void* arg2
)
{
  if (ptr ==0) return (uint64_t)-1;
  return post_request( DEVICE_UNREGISTER_REQUEST, ptr, size, cbk, arg0, arg1, arg2 );
}


/*
*/
KAAPI_CLASS_ENTRYPOINT
int KAAPI_PLUGIN_ENTRYPOINT(host_register_testwait)(
    uint64_t index,
    int flag
)
{
  /* Hash function from the thread id to request register list */
  int hash = kaapi_hash_ulong( pthread_self() ) % all_rrl_size;
  host_register_queue_t* rrl = &all_rrl[hash];

  if ((flag != 2) && ((index == (uint64_t)-1) || (index >= rrl->posw)))
    return EINVAL;

  switch (flag) 
  {
    case 0: /* test: do not lock if test is true, else may it is a false negative */
      if (index <= rrl->posr) return 0;
      return EINPROGRESS;

    case 1: /* wait */
      /*TODO: cannot compute the time between T0 of the post_request and now if the index < rrl->posr
        because it means that requests have been proceed but we lost t0 stored in the request struct.
        One solution: sum t0, sum twait here and at the end returns sum twait - sum t0 as the sum of the delay.
        One case should be take into account: is post without corresponding wait=> each wait should account for all request between rrl->posr until the current index !.
        Other solution: keep the list of waiting requests index increment on wait_request.
      */
      kaapi_assert(0 == pthread_mutex_lock( &rrl->lock ));
      if (index >= rrl->posr)
      {
        int idx = index % KAAPI_MAX_REGLIST;
        kaapi_assert(0 == pthread_mutex_lock( &rrl->req[idx].lock ));
        kaapi_assert(0 == pthread_mutex_unlock( &rrl->lock ));
        kaapi_assert_debug((rrl->req[idx].state == REQUEST_POST) || (rrl->req[idx].state == REQUEST_DONE));
        if (rrl->req[idx].state == REQUEST_POST)
        {
          rrl->req[idx].state = REQUEST_WAIT;
          kaapi_assert(0 == pthread_cond_wait( &rrl->req[idx].cond, &rrl->req[idx].lock ));
          kaapi_assert_debug( rrl->req[idx].state == REQUEST_DONE );
          kaapi_assert(0 == pthread_mutex_unlock( &rrl->req[idx].lock ));
        }
        return 0;
      }
      else {
        kaapi_assert(0 == pthread_mutex_unlock( &rrl->lock ));
        return 0;
      }

    case 2: /* wait all */
    {
      kaapi_assert(0 == pthread_mutex_lock( &rrl->lock ));
      uint64_t pos = rrl->posw;
      while (pos > rrl->posr)
        kaapi_assert(0 == pthread_cond_wait( &rrl->cond_waitall, &rrl->lock ));
      kaapi_assert(0 == pthread_mutex_unlock( &rrl->lock ));
      return 0;
    }
    default: 
      return EINVAL;
  } 
  return 0;
}


/*
*/
KAAPI_CLASS_ENTRYPOINT int
KAAPI_PLUGIN_ENTRYPOINT(device_set_cpuset)(cpu_set_t* schedset, int dev)
{
  KAAPI_OFFLOAD_TRACE_IN
  int err = kaapi_set_cpuset(schedset, dev);
  KAAPI_OFFLOAD_TRACE_OUT
  return err;
}


/*
*/
KAAPI_CLASS_ENTRYPOINT kaapi_device_t* 
KAAPI_PLUGIN_ENTRYPOINT(device_create)(kaapi_driver_t* driver, int dev)
{
  KAAPI_OFFLOAD_TRACE_IN
  kaapi_device_cuda_t* cudadevice = (kaapi_device_cuda_t*)malloc(sizeof(kaapi_device_cuda_t));
  memset(cudadevice, 0, sizeof(kaapi_device_cuda_t) );
  cudadevice->inherited.device_id = dev;
#if KAAPI_USE_CUDA_RUNTIME_API
  cudadevice->save_device_id = -1;
#endif
  KAAPI_OFFLOAD_TRACE_OUT
  return &cudadevice->inherited;
}



/*
*/
KAAPI_CLASS_ENTRYPOINT int 
KAAPI_PLUGIN_ENTRYPOINT(device_destroy)(kaapi_device_t* dev)
{
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev;
  KAAPI_OFFLOAD_TRACE_IN

  dev->state = KAAPI_DEVICE_STATE_DESTROY;

  free(device);

  KAAPI_OFFLOAD_TRACE_OUT
  return 0;
}


/*
*/
KAAPI_CLASS_ENTRYPOINT int 
KAAPI_PLUGIN_ENTRYPOINT(device_init)(kaapi_device_t* dev)
{
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev;
  KAAPI_OFFLOAD_TRACE_IN

  int err = 0;
  int pi;

  if ((plugin_initialized != true) || (dev == 0))
  { 
    err = EINVAL;
    goto out;
  }

  struct cudaDeviceProp prop;
  cudaError_t res;
  res = cudaSetDevice(kaapi_device_ids[dev->device_id]);
  CudaCheckError(res);

  res = cudaGetDeviceProperties(&prop, kaapi_device_ids[dev->device_id]);
  CudaCheckError(res);
  
  device->prop.pciBusID = prop.pciBusID;
  device->prop.pciDeviceID = prop.pciDeviceID;
#ifndef __HIP_PLATFORM_AMD__
#if CUDART_VERSION < 13000
  device->prop.overlap = prop.deviceOverlap;
#endif
  device->prop.async_engines = prop.asyncEngineCount;
  device->prop.map = prop.canMapHostMemory;
  device->prop.integrated = prop.integrated;
#endif
  device->prop.concurrent = prop.concurrentKernels;
  dev->mem_total = prop.totalGlobalMem;
  memset(device->prop.name, 0, 64*sizeof(char));
  strncpy(device->prop.name, prop.name, 64);

  /* memory device */
  device->inherited.size_alloc = 0;
  device->inherited.size_free = 0;
  device->inherited.free_mem = 0;
#if KAAPI_CUDA_CACHE
  dev->memdev.f_alloc = cuda_mem_alloc_cache;
  dev->memdev.f_free = cuda_mem_free_cache;
  if (getenv("KAAPI_NO_GPUALLOCATOR"))
  {
    dev->memdev.f_alloc = cuda_alloc;
    dev->memdev.f_free = cuda_free;
  }
#else
  if (getenv("KAAPI_NO_GPUALLOCATOR"))
  {
    printf("[XKAAPI] KAAPI_NO_GPUALLOCATOR but code do not compile for this option\n");
  } 
  dev->memdev.f_alloc = cuda_alloc;
  dev->memdev.f_free = cuda_free;
#endif

  dev->memdev.f_copy = cuda_copy;
  dev->memdev.f_memsync = cuda_memsync;
  dev->memdev.f_get_mem_info = cuda_get_mem_info;
  dev->memdev.f_get_free_mem = cuda_get_free_mem;
  {
    size_t free;
    size_t total;
    res = cudaMemGetInfo(&free, &total);
    CudaCheckError(res);

    device->inherited.free_mem = (size_t)free;
  }
  /* limit the memory allocation: reserve about 180MB for runing something */
  dev->mem_limit = (size_t)((double)kaapi_default_param.cuda_cache_limit
          * (double)(device->inherited.free_mem-180UL*1024UL*1024UL));
  dev->memdev.f_get_source = cuda_get_source;

#if KAAPI_CUDA_CACHE
  if (!getenv("KAAPI_NO_GPUALLOCATOR"))
    cuda_mem_cache_init(device);
#endif

  /* stream device */
  dev->stream.f_stream_free = cuda_stream_free;
  dev->stream.f_stream_alloc = cuda_stream_alloc;
  dev->stream.f_stream_process_pending = cuda_stream_process_pending;
  dev->stream.f_stream_decode_ioinstruction = cuda_stream_decode_ioinstruction;

  /* register the device as a driver' device */
  kaapi_device_list[ dev->device_id ] = device;

#if KAAPI_USE_PERSTREAM_BLASHANDLE==0
  cublasStatus_t cres = cublasCreate(&device->handle);
  kaapi_assert(cres == CUBLAS_STATUS_SUCCESS);
#endif
out:
  KAAPI_OFFLOAD_TRACE_OUT
  return err;
}



/* Call on all devices of the driver after they have been initialized
*/
KAAPI_CLASS_ENTRYPOINT int KAAPI_PLUGIN_ENTRYPOINT(device_commit)(kaapi_device_t* dev)
{
  KAAPI_OFFLOAD_TRACE_IN
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev;

  /* all other devices 'peer' context have been initialized, enable peer */
#if CONFIG_USE_P2P
  cudaError_t res;
#if KAAPI_DEBUG
  int devid;
  cudaGetDevice(&devid);
  kaapi_assert(devid == kaapi_device_ids[device->inherited.device_id]);
#endif

  /* similar to cuda_perf_device but with ldid index in place of cuda device number */
  kaapi_localitydomain_t* ld = device->inherited.ld;
  kaapi_assert(ld !=0);
  ld->perfrank = cuda_count_perfrank-1;
  ld->affinity = (uint64_t*)malloc( sizeof(uint64_t)* ld->perfrank);
  device->affinity = (uint64_t*)malloc( sizeof(uint64_t)* ld->perfrank );
  for (int i=0; i<cuda_count_perfrank-1; ++i)
  {
    ld->affinity[i] = 0;
    device->affinity[i] = 0;
  }

  for (int j=0; j<kaapi_device_count; j++)
  {
    if ( device != kaapi_device_list[j] )
    {
      int access;
      res = cudaDeviceCanAccessPeer(&access,
        kaapi_device_ids[device->inherited.device_id],
        kaapi_device_ids[kaapi_device_list[j]->inherited.device_id]);
      CudaCheckError(res);
      if (access)
      {
        res = cudaDeviceEnablePeerAccess(kaapi_device_ids[kaapi_device_list[j]->inherited.device_id], 0 );
        if ((res == cudaSuccess)||(res ==cudaErrorPeerAccessAlreadyEnabled))
        {
          int device1 = kaapi_device_ids[device->inherited.device_id];
          int device2 = kaapi_device_ids[kaapi_device_list[j]->inherited.device_id];
          int rank = cuda_perf_topo[device1*cuda_device_count+device2];
          kaapi_assert_debug(rank !=0);
          if (cuda_perf_device[ device1*cuda_count_perfrank+ rank] & (1<<device2))
          {
            device->affinity[rank-1] |= (1UL<<kaapi_memory_asid_get_lid(kaapi_device_list[j]->inherited.memdev.asid));
            ld->affinity[rank-1] |= (1UL<<kaapi_memory_asid_get_lid(kaapi_device_list[j]->inherited.memdev.asid));
          }
        }
      }
    }
    else
    { /* add device with itself */
      device->affinity[0] |= (1UL<<kaapi_memory_asid_get_lid(kaapi_device_list[j]->inherited.memdev.asid));
      ld->affinity[0] |= (1UL<<kaapi_memory_asid_get_lid(kaapi_device_list[j]->inherited.memdev.asid));
    }
  }
#endif // CONFIG_USE_P2P
  return 0;
}


/*
*/
KAAPI_CLASS_ENTRYPOINT const char* KAAPI_PLUGIN_ENTRYPOINT(device_info)(kaapi_device_t* dev)
{
  KAAPI_OFFLOAD_TRACE_IN
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev;
  static char buffer[256];
  static char buf1[16];
  static char buf2[16];
  static char buf3[16];
  buf1[10] = 0;
  buf2[10] = 0;
  buf3[10] = 0;
  _print_mask(buf1, 10, device->affinity[0]);
  _print_mask(buf2, 10, device->affinity[1]);
  _print_mask(buf3, 10, device->affinity[2]);
  snprintf(buffer, 256, "%s, cuda device: %i, pci: %02x:%02x, %i async engine(s), %.2f (GB), cache limit %.2f (GB), affinity: %s,%s,%s",
    device->prop.name,
    device->inherited.device_id,
    device->prop.pciBusID,
    device->prop.pciDeviceID,
    device->prop.async_engines,
    ((double)dev->mem_total)/1024.0/1024.0/1024.0,
    ((double)dev->mem_limit)/1024.0/1024.0/1024.0,
    buf1, buf2, buf3
  );
  return buffer;
}


/*
*/
KAAPI_CLASS_ENTRYPOINT void 
KAAPI_PLUGIN_ENTRYPOINT(device_finalize)(kaapi_device_t* dev)
{
  KAAPI_OFFLOAD_TRACE_IN

  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev;
  kaapi_assert(plugin_initialized == true);

  kaapi_offload_stream_destroy(&dev->stream);
#if KAAPI_PIPELINE_GPUTASK
  kaapi_assert(0== pthread_mutex_destroy(&dev->pipe_lock));
#endif

#if KAAPI_CUDA_CACHE
  if (!getenv("KAAPI_NO_GPUALLOCATOR"))
    cuda_mem_cache_destroy(device);
#endif

#if KAAPI_USE_PERSTREAM_BLASHANDLE==0
  if (device->handle)
    cublasDestroy(device->handle);
#endif

  dev->state = KAAPI_DEVICE_STATE_FINALIZED;
  KAAPI_OFFLOAD_TRACE_OUT
}


/*
*/
KAAPI_CLASS_ENTRYPOINT int 
KAAPI_PLUGIN_ENTRYPOINT(device_attach)(kaapi_device_t* dev)
{
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev;
  assert(plugin_initialized == true);

  kaapi_assert(device->save_device_id == -1);
  cudaError_t res;
  res = cudaGetDevice(&device->save_device_id);
  CudaCheckError(res);
  res = cudaSetDevice( kaapi_device_ids[device->inherited.device_id] );
  CudaCheckError(res);

  return 0;
}

#if defined(KAAPI_UNIFIED)
KAAPI_CLASS_ENTRYPOINT void
KAAPI_PLUGIN_ENTRYPOINT(malloc_unified)( void** pptr, size_t size )
{
  cudaError_t res;
  res = cudaMallocManaged( pptr, size, cudaMemAttachGlobal );
  CudaCheckError(res);
}

KAAPI_CLASS_ENTRYPOINT void
KAAPI_PLUGIN_ENTRYPOINT(free_unified)( void* ptr )
{
  cudaError_t res;
  res = cudaFree( ptr );
  CudaCheckError(res);
}
#endif //defined(KAAPI_UNIFIED)

KAAPI_CLASS_ENTRYPOINT int
KAAPI_PLUGIN_ENTRYPOINT(hostalloc)(void**ptr,size_t size)
{
  if (cudaSuccess== cudaHostAlloc(ptr, size, cudaHostAllocPortable)) return 0;
  return EINVAL;
}

KAAPI_CLASS_ENTRYPOINT int
KAAPI_PLUGIN_ENTRYPOINT(freehost)(void*ptr)
{
  if (cudaSuccess== cudaFreeHost(ptr)) return 0;
  return EINVAL;
}

/*
*/
KAAPI_CLASS_ENTRYPOINT int 
KAAPI_PLUGIN_ENTRYPOINT(device_detach)(kaapi_device_t* dev)
{
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev;
  assert(plugin_initialized == true);

  if (device->save_device_id >=0)
  {
    cudaError_t res;
    res = cudaSetDevice( device->save_device_id );
    CudaCheckError(res);
    device->save_device_id =-1;
  }

  return 0;
}


/*
*/
KAAPI_CLASS_ENTRYPOINT void* 
KAAPI_PLUGIN_ENTRYPOINT(get_gpublas_handle)(kaapi_device_t* dev)
{
  kaapi_device_cuda_t* device = (kaapi_device_cuda_t*)dev;
#if KAAPI_USE_PERSTREAM_BLASHANDLE==0
  return (void*)(uintptr_t)device->handle;
#else
  return 0;
#endif
}

__thread cudaStream_t  local_thread_stream = NULL;
void init_local_thread_stream()
{
	cudaStreamCreateWithFlags( &local_thread_stream, cudaStreamNonBlocking );
}

#if defined(KAAPI_DIRECT_MEMORY_MANAGEMENT)
KAAPI_CLASS_ENTRYPOINT void
KAAPI_PLUGIN_ENTRYPOINT(memset)( void* ptr, int val, size_t count )
{
	if(local_thread_stream == NULL)
		init_local_thread_stream();

	cudaMemsetAsync( ptr, val, count, local_thread_stream );
	cudaStreamSynchronize( local_thread_stream );
}

KAAPI_CLASS_ENTRYPOINT void
KAAPI_PLUGIN_ENTRYPOINT(memcpy)( void* dst, void* src, size_t count )
{
	if(local_thread_stream == NULL)
		init_local_thread_stream();

	cudaMemcpyAsync( dst, src, count, cudaMemcpyDefault, local_thread_stream );
	cudaStreamSynchronize( local_thread_stream );
}

KAAPI_CLASS_ENTRYPOINT void 
KAAPI_PLUGIN_ENTRYPOINT(advise_gpu)(void* ptr,size_t size)
{
	struct cudaMemLocation loc;
	loc.type = cudaMemLocationTypeDevice;
	loc.id = 0;
	cudaMemAdvise_v2(ptr, size, cudaMemAdviseSetPreferredLocation, loc );
	// TODO check error
}

KAAPI_CLASS_ENTRYPOINT void 
KAAPI_PLUGIN_ENTRYPOINT(advise_cpu)(void* ptr,size_t size)
{
	struct cudaMemLocation loc;
	loc.type = cudaMemLocationTypeHost;
	loc.id = 0;
	//cudaMemAdvise_v2(ptr, size, cudaMemAdviseUnsetPreferredLocation, loc);
	cudaMemAdvise_v2(ptr, size, cudaMemAdviseSetPreferredLocation, loc);
}

KAAPI_CLASS_ENTRYPOINT void 
KAAPI_PLUGIN_ENTRYPOINT(host_register_direct)(void* ptr,size_t size)
{
        cudaHostRegister(ptr, size, cudaHostRegisterPortable);
}

KAAPI_CLASS_ENTRYPOINT void 
KAAPI_PLUGIN_ENTRYPOINT(host_unregister_direct)(void* ptr)
{
        cudaHostUnregister(ptr);
}
#endif

#if 0
// TODO clean this, temporary
extern void cuda_sniv12(cudaStream_t,float*,float*,int*,int,int,int,int,int,int);
KAAPI_CLASS_ENTRYPOINT void
KAAPI_PLUGIN_ENTRYPOINT(sniv12_sync)( int nrows, int nass1, int nelim,
								int* IW, 
								float* A, int nfront,
								float* A_SON, int ncols, int cb_compressed )
{
	if(local_thread_stream == NULL)
		init_local_thread_stream();

	cuda_sniv12( local_thread_stream, A, A_SON, IW, nrows, ncols, nass1, nelim, nfront, cb_compressed );
  cudaStreamSynchronize( local_thread_stream );
}

extern void cuda_dniv12(cudaStream_t,double*,double*,int*,int,int,int,int,int,int);
KAAPI_CLASS_ENTRYPOINT void
KAAPI_PLUGIN_ENTRYPOINT(dniv12_sync)( int nrows, int nass1, int nelim,
								int* IW, 
								double* A, int nfront,
								double* A_SON, int ncols, int cb_compressed )
{
	if(local_thread_stream == NULL)
		init_local_thread_stream();

	cuda_dniv12( local_thread_stream, A, A_SON, IW, nrows, ncols, nass1, nelim, nfront, cb_compressed );
  cudaStreamSynchronize( local_thread_stream );
}
#endif

#if 0
extern void cuda_cniv12(cudaStream_t,cuComplex*,cuComplex*,int*,int,int,int,int,int,int);
KAAPI_CLASS_ENTRYPOINT void
KAAPI_PLUGIN_ENTRYPOINT(cniv12_sync)( int nrows, int nass1, int nelim,
								int* IW, 
								Complex32_t* A, int nfront,
								Complex32_t* A_SON, int ncols, int cb_compressed )
{
	if(local_thread_stream == NULL)
		init_local_thread_stream();

	cuda_cniv12( local_thread_stream, A, A_SON, IW, nrows, ncols, nass1, nelim, nfront, cb_compressed );
  cudaStreamSynchronize( local_thread_stream );
}
extern void cuda_zniv12(cudaStream_t,cuDoubleComplex*,cuDoubleComplex*,int*,int,int,int,int,int,int);
KAAPI_CLASS_ENTRYPOINT void
KAAPI_PLUGIN_ENTRYPOINT(zniv12_sync)( int nrows, int nass1, int nelim,
								int* IW, 
								Complex64_t* A, int nfront,
								Complex64_t* A_SON, int ncols, int cb_compressed )
{
	if(local_thread_stream == NULL)
		init_local_thread_stream();

	cuda_zniv12( local_thread_stream, A, A_SON, IW, nrows, ncols, nass1, nelim, nfront, cb_compressed );
  cudaStreamSynchronize( local_thread_stream );
}
#endif

  /* */
#define EP(func)                                                     \
    driver->f_##func = KAAPI_PLUGIN_ENTRYPOINT(func)

int KAAPI_PLUGIN_ENTRYPOINT(get_cuda_driver)(kaapi_driver_t* driver)
{
  /* test if driver/runtime are compatible together */
  int driverVersion;
  int runtimeVersion;
  cudaError_t err = cudaDriverGetVersion(&driverVersion);
  if (err != cudaSuccess) return EINVAL;
  if (driverVersion ==0) return ENOTSUP; /* should never appears because catched by error code of cudaDriverGetVersion */
  
  err = cudaRuntimeGetVersion(&runtimeVersion);
  if (err != cudaSuccess) return EINVAL;

  if( runtimeVersion > driverVersion ) return ENOTSUP;
  
  /* test for cublas version/architecture */
  cublasHandle_t handle;
  cublasStatus_t status = cublasCreate(&handle);
  if (status != CUBLAS_STATUS_SUCCESS)
  {
    return ENOTSUP;
  }
  cublasDestroy(handle);

  /* */
  EP (get_name);
  EP (get_flags);
  EP (get_type);
  EP (get_number);
  EP (get_ndevices);
  EP (get_devices_info);
  EP (init);
  EP (finalize);
  EP (host_register);
  EP (host_register_testwait);
  EP (host_unregister);

  EP (device_set_cpuset);
  EP (device_create);
  EP (device_destroy);
  EP (device_info);
  EP (device_init);
  EP (device_commit);
  EP (device_finalize);
  EP (device_attach);
  EP (device_detach);
  EP (get_gpublas_handle);

#if defined(KAAPI_UNIFIED)
  EP (malloc_unified);
  EP (free_unified);
#endif //defined(KAAPI_UNIFIED)
  EP (hostalloc);
  EP (freehost);
#if defined(KAAPI_DIRECT_MEMORY_MANAGEMENT)
  EP (memset);
  EP (memcpy);
  EP (advise_gpu);
  EP (advise_cpu);
  EP (host_register_direct);
  EP (host_unregister_direct);
#endif
  return 0;
}
