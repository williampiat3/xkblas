/* ************************************************************************** */
/*                                                                            */
/*   driver_cu.cc                                                             */
/*                                                                   .-*-.    */
/*   Author: Romain PEREIRA <romain.pereira@inria.fr>              .'* *.'    */
/*                                                              __/_*_*(_     */
/*   Created: 2024/12/17 13:03:43 by Romain PEREIRA            / _______ \    */
/*   Updated: 2025/05/22 02:57:14 by Romain PEREIRA            \_)     (_/    */
/*                                                                            */
/*   License: CeCILL-C                                                        */
/*                                                                            */
/* ************************************************************************** */

// https://docs.nvidia.com/cu/cu-driver-api/

# define XKRT_DRIVER_ENTRYPOINT(N) XKRT_DRIVER_TYPE_CU_ ## N

# include <xkrt/runtime.h>
# include <xkrt/support.h>
# include <xkrt/driver/device.hpp>
# include <xkrt/driver/driver.h>
# include <xkrt/driver/driver-cu.h>
# include <xkrt/driver/stream.h>
# include <xkrt/logger/logger.h>
# include <xkrt/logger/logger-cu.h>
# include <xkrt/logger/logger-cublas.h>
# include <xkrt/logger/metric.h>
# include <xkrt/sync/bits.h>
# include <xkrt/sync/mutex.h>

# include <cuda.h>
# include <cublas_v2.h>

# if XKRT_SUPPORT_NVML
#  include <nvml.h>
#  include <xkrt/logger/logger-nvml.h>
# endif /* XKRT_SUPPORT_NVML */

# include <hwloc.h>
# include <hwloc/cuda.h>
# include <hwloc/glibc-sched.h>

# include <aml/area/cuda.h>
# include <xkrt/logger/logger-aml.h>

# include <cassert>
# include <cstdio>
# include <cstdint>
# include <cerrno>

/* number of used device for this run */
static xkrt_device_cu_t DEVICES[XKRT_DEVICES_MAX] = {};

static inline xkrt_device_t *
device_get(int device_driver_id)
{
    return (xkrt_device_t *) (DEVICES + device_driver_id);
}

static inline xkrt_device_cu_t *
device_cu_get(int device_driver_id)
{
    return (xkrt_device_cu_t *) device_get(device_driver_id);
}

static inline void
cu_set_context(int device_driver_id)
{
    xkrt_device_cu_t * device = device_cu_get(device_driver_id);
    CU_SAFE_CALL(cuCtxSetCurrent(device->cu.context));
}

static unsigned int
XKRT_DRIVER_ENTRYPOINT(get_ndevices_max)(void)
{
    int device_count = 0;
    CU_SAFE_CALL(cuDeviceGetCount(&device_count));
    return (unsigned int)device_count;
}

/* cu_perf_topo[i,j] returns the perf_rank of the communication link between
   device.
   cu_perf_device[d][i] for i=0,..,cu_count_perfrank-1 is the mask of device
   for which the device d has link with performance i.
*/

static int        cu_device_count   = 0;
static int *      cu_perf_topo      = NULL;
static int        cu_count_perfrank = 0;
static uint64_t * cu_perf_device    = NULL;
static bool       cu_use_p2p        = false;

static void
get_gpu_topo(
    unsigned int ndevices,
    bool use_p2p
) {
    cu_device_count = ndevices;

    int min_perf = 0;
    int max_perf = 0;

    cu_perf_topo = (int *) malloc(sizeof(int) * cu_device_count * cu_device_count);
    assert(cu_perf_topo);

    for (int i = 0; i < cu_device_count; ++i)
    // Enumerates Device <-> Device links and store perf_rank
    for (int i = 0; i < cu_device_count; ++i)
    {
        xkrt_device_cu_t * device_i = device_cu_get(i);
        for (int j = 0; j < cu_device_count; ++j)
        {
            const int idx = i*cu_device_count+j;
            if (i == j)
            {
                // device to same device = highest perf
                cu_perf_topo[idx] = 0;
            }
            else
            {
                cu_perf_topo[i*cu_device_count+j] = INT_MAX;

                if (use_p2p)
                {
                    xkrt_device_cu_t * device_j = device_cu_get(j);
                    int perf_rank = 0;
                    int access_supported = 0;

                    CU_SAFE_CALL(
                            cuDeviceGetP2PAttribute(
                                &access_supported,
                                CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED,
                                device_i->cu.device,
                                device_j->cu.device
                                )
                            );

                    if (access_supported)
                    {
                        CU_SAFE_CALL(
                                cuDeviceGetP2PAttribute(
                                    &perf_rank,
                                    CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK,
                                    device_i->cu.device,
                                    device_j->cu.device
                                    )
                                );

                        cu_perf_topo[i*cu_device_count+j] = 1 + perf_rank;
                        max_perf = MAX(perf_rank, max_perf);
                        min_perf = MIN(perf_rank, min_perf);
                    }
                }
            }
        }
    }

    /* if there is no link, set to the minmum perf */
    ++min_perf;
    for (int i = 0 ; i < cu_device_count*cu_device_count ; ++i)
    {
        if (cu_perf_topo[i] == INT_MAX)
            cu_perf_topo[i] = min_perf + 1;
    }

    cu_count_perfrank = min_perf - max_perf + 2;
    assert(cu_count_perfrank < XKRT_DEVICES_PERF_RANK_MAX);
    if (cu_count_perfrank >= XKRT_DEVICES_PERF_RANK_MAX)
        LOGGER_FATAL("Too many perf ranks. Recompile increasing `XKRT_DEVICES_PERF_RANK_MAX` to at least %d", cu_count_perfrank);

    size_t size = cu_device_count * cu_count_perfrank * sizeof(uint64_t);
    cu_perf_device = (uint64_t *) malloc(size);
    assert(cu_perf_device);
    memset(cu_perf_device, 0, size);

    for (int device_cu_id = 0 ; device_cu_id < cu_device_count ; ++device_cu_id)
    {
        for (int other_device_cu_id = 0 ; other_device_cu_id < cu_device_count ; ++other_device_cu_id)
        {
            int rank = cu_perf_topo[device_cu_id*cu_device_count+other_device_cu_id];
            assert(0 <= device_cu_id * cu_device_count   + rank);
            assert(     device_cu_id * cu_count_perfrank + rank <= cu_device_count * cu_count_perfrank);

            cu_perf_device[device_cu_id * cu_count_perfrank + rank] |= (1UL << other_device_cu_id);
        }
    }
}

static int
XKRT_DRIVER_ENTRYPOINT(init)(
    unsigned int ndevices,
    bool use_p2p
) {
    CUresult err = cuInit(0);
    if (err != CUDA_SUCCESS)
    {
        if (err == CUDA_ERROR_STUB_LIBRARY)
            LOGGER_WARN("Tried to load Cuda driver with a stub library...");
        return 1;
    }
    cu_use_p2p = use_p2p;

    int ndevices_max;
    err = cuDeviceGetCount(&ndevices_max);
    if (err)
        return 1;
    ndevices = MIN((int)ndevices, ndevices_max);

    // TODO : move that to device init
    assert(ndevices <= XKRT_DEVICES_MAX);
    for (unsigned int i = 0 ; i < ndevices ; ++i)
    {
        xkrt_device_cu_t * device = device_cu_get(i);
        device->inherited.state = XKRT_DEVICE_STATE_DEALLOCATED;
        CU_SAFE_CALL(cuDeviceGet(&device->cu.device, i));
        CU_SAFE_CALL(cuCtxCreate(&device->cu.context, 0, device->cu.device));
    }

    get_gpu_topo(ndevices, use_p2p);

    # if XKRT_SUPPORT_NVML
    NVML_SAFE_CALL(nvmlInit());

    // TODO : that shit may allow to control nvlink power use, could be interesting in the future

    // NVML_GPU_NVLINK_BW_MODE_FULL      = 0x0
    // NVML_GPU_NVLINK_BW_MODE_OFF       = 0x1
    // NVML_GPU_NVLINK_BW_MODE_MIN       = 0x2
    // NVML_GPU_NVLINK_BW_MODE_HALF      = 0x3
    // NVML_GPU_NVLINK_BW_MODE_3QUARTER  = 0x4
    // NVML_GPU_NVLINK_BW_MODE_COUNT     = 0x5
    // TODO NVML_SAFE_CALL(nvmlSystemSetNvlinkBwMode(0x3));

    # endif /* XKRT_SUPPORT_NVML */

    return 0;
}

static void
XKRT_DRIVER_ENTRYPOINT(finalize)(void)
{
    # if XKRT_SUPPORT_NVML
    NVML_SAFE_CALL(nvmlShutdown());
    # endif /* XKRT_SUPPORT_NVML */
}

static const char *
XKRT_DRIVER_ENTRYPOINT(get_name)(void)
{
    return "CUDA";
}

static int
XKRT_DRIVER_ENTRYPOINT(device_cpuset)(hwloc_topology_t topology, cpu_set_t * schedset, int device_driver_id)
{
    assert(device_driver_id >= 0);
    assert(device_driver_id < XKRT_DEVICES_MAX);

    hwloc_cpuset_t cpuset = hwloc_bitmap_alloc();
    HWLOC_SAFE_CALL(hwloc_cuda_get_device_cpuset(topology, device_driver_id, cpuset));

    CPU_ZERO(schedset);
    HWLOC_SAFE_CALL(hwloc_cpuset_to_glibc_sched_affinity(topology, cpuset, schedset, sizeof(cpu_set_t)));

    hwloc_bitmap_free(cpuset);

    return 0;
}

static xkrt_device_t *
XKRT_DRIVER_ENTRYPOINT(device_create)(xkrt_driver_t * driver, int device_driver_id)
{
    (void) driver;

    assert(device_driver_id >= 0 && device_driver_id < XKRT_DEVICES_MAX);

    xkrt_device_cu_t * device = device_cu_get(device_driver_id);
    assert(device->inherited.state == XKRT_DEVICE_STATE_DEALLOCATED);

    return (xkrt_device_t *) device;
}

static void
XKRT_DRIVER_ENTRYPOINT(device_init)(int device_driver_id)
{
    cu_set_context(device_driver_id);

    xkrt_device_cu_t * device = device_cu_get(device_driver_id);
    assert(device);
    assert(device->inherited.state == XKRT_DEVICE_STATE_CREATE);

    CU_SAFE_CALL(cuDeviceGetAttribute(&device->cu.prop.pciBusID,    CU_DEVICE_ATTRIBUTE_PCI_BUS_ID,         device->cu.device));
    CU_SAFE_CALL(cuDeviceGetAttribute(&device->cu.prop.pciDeviceID, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID,      device->cu.device));

    memset(device->cu.prop.name, 0, sizeof(device->cu.prop.name));
    CU_SAFE_CALL(cuDeviceGetName(device->cu.prop.name, sizeof(device->cu.prop.name), device->cu.device));

    CU_SAFE_CALL(cuDeviceTotalMem(&device->cu.prop.mem_total, device->cu.device));
}

# define USE_MMAP_EXPLICITLY 0

# if USE_MMAP_EXPLICITLY
static inline void
get_prop_and_size(
    int device_driver_id,
    const size_t size,
    CUmemAllocationProp * prop,
    size_t * actualsize
) {
    prop->type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop->requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
    prop->location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop->location.id = device_driver_id;
    prop->win32HandleMetaData = NULL;
    prop->allocFlags.compressionType = CU_MEM_ACCESS_FLAGS_PROT_NONE;
    prop->allocFlags.gpuDirectRDMACapable = 0;
    prop->allocFlags.usage = 0;
    prop->allocFlags.reserved[0] = 0;
    prop->allocFlags.reserved[1] = 0;
    prop->allocFlags.reserved[2] = 0;
    prop->allocFlags.reserved[3] = 0;

    size_t granularity;
    CU_SAFE_CALL(cuMemGetAllocationGranularity(
                &granularity, prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    *actualsize = (size + granularity - 1) & ~(granularity - 1);
}
# endif /* USE_MMAP_EXPLICITLY */

static void *
XKRT_DRIVER_ENTRYPOINT(memory_device_allocate)(
    int device_driver_id,
    const size_t size,
    int area_idx
) {
    assert(area_idx == 0);

    # if USE_MMAP_EXPLICITLY
    CUmemAllocationProp prop;
    size_t actualsize;
    get_prop_and_size(device_driver_id, size, &prop, &actualsize);

    CUdeviceptr addr = 0;
    CU_SAFE_CALL(cuMemAddressReserve(&addr, actualsize, 0, 0, 0));  // reserve VA space

    CUmemGenericAllocationHandle handle;
    CU_SAFE_CALL(cuMemCreate(&handle, actualsize, &prop, 0));       // allocate physical memory
    CU_SAFE_CALL(cuMemMap(addr, actualsize, 0, handle, 0));         // map it
    CU_SAFE_CALL(cuMemRelease(handle));                             // (optional) release handle

    CUmemAccessDesc desc = {};
    desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = device_driver_id;
    desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CU_SAFE_CALL(cuMemSetAccess(addr, actualsize, &desc, 1));

    return (void *) addr;
    # else
    cu_set_context(device_driver_id);
    CUdeviceptr device_ptr = (CUdeviceptr) NULL;
    cuMemAlloc(&device_ptr, size);
    return (void *) device_ptr;
    # endif
}

static void
XKRT_DRIVER_ENTRYPOINT(memory_device_deallocate)(
    int device_driver_id,
    void * ptr,
    const size_t size,
    int area_idx
) {
    assert(area_idx == 0);
    # if USE_MMAP_EXPLICITLY
    CUmemAllocationProp prop;
    size_t actualsize;
    get_prop_and_size(device_driver_id, size, &prop, &actualsize);
    CU_SAFE_CALL(cuMemUnmap((CUdeviceptr) ptr, actualsize));
    CU_SAFE_CALL(cuMemAddressFree((CUdeviceptr) ptr, actualsize));
    # else
    (void) size;
    cu_set_context(device_driver_id);
    CU_SAFE_CALL(cuMemFree((CUdeviceptr) ptr));
    # endif
}

static void *
XKRT_DRIVER_ENTRYPOINT(memory_unified_allocate)(int device_driver_id, const size_t size)
{
    (void) device_driver_id;
    CUdeviceptr device_ptr;
    CU_SAFE_CALL(cuMemAllocManaged(&device_ptr, size, CU_MEM_ATTACH_GLOBAL));
    return (void *) device_ptr;
}

static void
XKRT_DRIVER_ENTRYPOINT(memory_unified_deallocate)(int device_driver_id, void * ptr, const size_t size)
{
    (void) device_driver_id;
    (void) size;
    CU_SAFE_CALL(cuMemFree((CUdeviceptr) ptr));
}

static void
XKRT_DRIVER_ENTRYPOINT(memory_device_info)(
    int device_driver_id,
    xkrt_device_memory_info_t infos[XKRT_DEVICE_MEMORIES_MAX],
    int * nmemories
) {
    cu_set_context(device_driver_id);

    const int memory_index = 0;
    xkrt_device_memory_info_t * info = infos + memory_index;
    strncpy(info->name, "(null)", sizeof(info->name));

    AML_SAFE_CALL(aml_area_cuda_create(&info->aml.area, device_driver_id, AML_AREA_CUDA_FLAG_DEFAULT));

    size_t free, total;
    CU_SAFE_CALL(cuMemGetInfo(&free, &total));
    info->capacity = total;
    info->used     = total - free;
    strncpy(info->name, "(null)", sizeof(info->name));
    *nmemories = 1;
}

static int
XKRT_DRIVER_ENTRYPOINT(device_destroy)(int device_driver_id)
{
    xkrt_device_cu_t * device = device_cu_get(device_driver_id);
    (void) device;
    return 0;
}

/* Called for each device of the driver once they all have been initialized */
static int
XKRT_DRIVER_ENTRYPOINT(device_commit)(
    int device_driver_id,
    xkrt_device_global_id_bitfield_t * affinity
) {
    assert(affinity);

    xkrt_device_cu_t * device = device_cu_get(device_driver_id);
    assert(device);
    assert(device->inherited.state == XKRT_DEVICE_STATE_INIT);

    cu_set_context(device_driver_id);

    /* all other devices have been initialized, enable peer */
    for (int other_device_driver_id = 0 ; other_device_driver_id < XKRT_DEVICES_MAX ; ++other_device_driver_id)
    {
        xkrt_device_cu_t * other_device = device_cu_get(other_device_driver_id);
        assert(other_device);
        if (other_device->inherited.state < XKRT_DEVICE_STATE_INIT)
            continue ;

        /* add device with itself */
        if (device_driver_id == other_device_driver_id)
        {
            affinity[0] |= (xkrt_device_global_id_bitfield_t) (1UL << device->inherited.global_id);
        }
        else
        {
            if (cu_use_p2p)
            {
                int access;
                CU_SAFE_CALL(cuDeviceCanAccessPeer(&access, device->cu.device, other_device->cu.device));

                if (access)
                {
                    CUresult res = cuCtxEnablePeerAccess(other_device->cu.context, 0);
                    if ((res == CUDA_SUCCESS) || (res == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED))
                    {
                        int rank = cu_perf_topo[device_driver_id*cu_device_count+other_device_driver_id];
                        assert(rank);
                        if (cu_perf_device[device_driver_id*cu_count_perfrank+rank] & (1UL << other_device_driver_id))
                        {
                            affinity[rank - 1] |= (xkrt_device_global_id_bitfield_t) (1UL << other_device_driver_id);
                        }
                    }
                    else
                    {
                        LOGGER_WARN("Could not enable peer from %d to %d",
                                device->inherited.global_id, other_device->inherited.global_id);
                    }
                }
                else
                {
                    LOGGER_WARN("GPU peer from %d to %d is not possible",
                            device->inherited.global_id, other_device->inherited.global_id);
                }
            }
            else
            {
                LOGGER_WARN("GPU Peer disabled");
            }
        }
    }

    return 0;
}

static int
XKRT_DRIVER_ENTRYPOINT(memory_host_register)(
    void * ptr,
    uint64_t size
) {
    // if no context is set, set context '0'
    CUcontext ctx;
    CU_SAFE_CALL(cuCtxGetCurrent(&ctx));
    if (ctx == NULL)
        cu_set_context(0);

    // even though we are using `CU_MEMHOSTREGISTER_PORTABLE` - which should
    // pin across all contextes, it seems Cuda Driver requires the current
    // thread to be bound to some context
    CU_SAFE_CALL(cuMemHostRegister(ptr, size, CU_MEMHOSTREGISTER_PORTABLE));

    return 0;
}

static int
XKRT_DRIVER_ENTRYPOINT(memory_host_unregister)(
    void * ptr,
    uint64_t size
) {
    (void) size;
    CU_SAFE_CALL(cuMemHostUnregister(ptr));
    return 0;
}

static void *
XKRT_DRIVER_ENTRYPOINT(memory_host_allocate)(
    int device_driver_id,
    uint64_t size
) {
    (void) device_driver_id;
    void * ptr;
    cu_set_context(device_driver_id);
    CU_SAFE_CALL(cuMemHostAlloc(&ptr, size, CU_MEMHOSTREGISTER_PORTABLE));
    // CU_SAFE_CALL(cuHostAlloc(&ptr, size, cuHostRegisterPortable | cuHostAllocWriteCombined));
    return ptr;
}

static void
XKRT_DRIVER_ENTRYPOINT(memory_host_deallocate)(
    int device_driver_id,
    void * mem,
    uint64_t size
) {
    (void) device_driver_id;
    (void) size;
    CU_SAFE_CALL(cuMemFreeHost(mem));
}

static int
XKRT_DRIVER_ENTRYPOINT(stream_suggest)(
    int device_driver_id,
    xkrt_stream_type_t stype
) {
    (void) device_driver_id;

    switch (stype)
    {
        case (XKRT_STREAM_TYPE_KERN):
            return 8;
        default:
            return 4;
    }
}

static int
XKRT_DRIVER_ENTRYPOINT(stream_instruction_launch)(
    xkrt_stream_t * istream,
    xkrt_stream_instruction_t * instr,
    xkrt_stream_instruction_counter_t idx
) {
    xkrt_stream_cu_t * stream = (xkrt_stream_cu_t *) istream;
    assert(stream);

    CUevent event = stream->cu.events.buffer[idx];
    CUstream handle = stream->cu.handle.high;

    switch (instr->type)
    {
        case (XKRT_STREAM_INSTR_TYPE_COPY_H2D_1D):
        case (XKRT_STREAM_INSTR_TYPE_COPY_D2H_1D):
        case (XKRT_STREAM_INSTR_TYPE_COPY_D2D_1D):
        {
            const size_t count  = instr->copy.D1.size;
            assert(count > 0);

            void * src = (void *) instr->copy.D1.src_device_addr;
            void * dst = (void *) instr->copy.D1.dst_device_addr;

            switch (instr->type)
            {
                case (XKRT_STREAM_INSTR_TYPE_COPY_H2D_1D):
                {
                    CU_SAFE_CALL(cuMemcpyHtoDAsync((CUdeviceptr) dst, src, count, handle));
                    break ;
                }

                case (XKRT_STREAM_INSTR_TYPE_COPY_D2H_1D):
                {
                    CU_SAFE_CALL(cuMemcpyDtoHAsync(dst, (CUdeviceptr) src, count, handle));
                    break ;
                }

                case (XKRT_STREAM_INSTR_TYPE_COPY_D2D_1D):
                {
                    CU_SAFE_CALL(cuMemcpyDtoDAsync((CUdeviceptr) dst, (CUdeviceptr) src, count, handle));
                    break ;
                }

                default:
                {
                    LOGGER_FATAL("unreachable");
                    break ;
                }

            }
            CU_SAFE_CALL(cuEventRecord(event, handle));
            return EINPROGRESS;
        }

        case (XKRT_STREAM_INSTR_TYPE_COPY_H2D_2D):
        case (XKRT_STREAM_INSTR_TYPE_COPY_D2H_2D):
        case (XKRT_STREAM_INSTR_TYPE_COPY_D2D_2D):
        {
            CUdeviceptr src_deviceptr, dst_deviceptr;
            CUmemorytype src_type, dst_type;
            void * src_host, * dst_host;

            void * src = (void *) instr->copy.D2.src_device_view.addr;
            void * dst = (void *) instr->copy.D2.dst_device_view.addr;

            switch (instr->type)
            {
                case (XKRT_STREAM_INSTR_TYPE_COPY_H2D_2D):
                {
                    src_type = CU_MEMORYTYPE_HOST;
                    dst_type = CU_MEMORYTYPE_DEVICE;

                    src_deviceptr   = 0;
                    src_host        = src;

                    dst_deviceptr   = (CUdeviceptr) dst;
                    dst_host        = NULL;

                    break ;
                }

                case (XKRT_STREAM_INSTR_TYPE_COPY_D2H_2D):
                {
                    src_type = CU_MEMORYTYPE_DEVICE;
                    dst_type = CU_MEMORYTYPE_HOST;

                    src_deviceptr   = (CUdeviceptr) src;
                    src_host        = NULL;

                    dst_deviceptr   = 0;
                    dst_host        = dst;

                    break ;
                }

                case (XKRT_STREAM_INSTR_TYPE_COPY_D2D_2D):
                {
                    src_type = CU_MEMORYTYPE_DEVICE;
                    dst_type = CU_MEMORYTYPE_DEVICE;

                    src_deviceptr   = (CUdeviceptr) src;
                    src_host        = NULL;

                    dst_deviceptr   = (CUdeviceptr) dst;
                    dst_host        = NULL;

                    break ;
                }

                default:
                {
                    LOGGER_FATAL("unreachable");
                    break ;
                }
            }

            const size_t dpitch = instr->copy.D2.dst_device_view.ld * instr->copy.D2.sizeof_type;
            const size_t spitch = instr->copy.D2.src_device_view.ld * instr->copy.D2.sizeof_type;

            const size_t width  = instr->copy.D2.m * instr->copy.D2.sizeof_type;
            const size_t height = instr->copy.D2.n;
            assert(width > 0);
            assert(height > 0);

            CUDA_MEMCPY2D cpy = {
                .srcXInBytes    = 0,
                .srcY           = 0,
                .srcMemoryType  = src_type,
                .srcHost        = src_host,
                .srcDevice      = src_deviceptr,
                .srcArray       = NULL,
                .srcPitch       = spitch,
                .dstXInBytes    = 0,
                .dstY           = 0,
                .dstMemoryType  = dst_type,
                .dstHost        = dst_host,
                .dstDevice      = dst_deviceptr,
                .dstArray       = NULL,
                .dstPitch       = dpitch,
                .WidthInBytes   = width,
                .Height         = height
            };
            CU_SAFE_CALL(cuMemcpy2DAsync(&cpy, handle));
            CU_SAFE_CALL(cuEventRecord(event, handle));
            return EINPROGRESS;
        }

        default:
            return EINVAL;
    }

    /* unreachable code */
    LOGGER_FATAL("Unreachable code");
}

static inline int
XKRT_DRIVER_ENTRYPOINT(stream_instructions_wait)(
    xkrt_stream_t * istream
) {
    xkrt_stream_cu_t * stream = (xkrt_stream_cu_t *) istream;
    assert(stream);

    CU_SAFE_CALL(cuStreamSynchronize(stream->cu.handle.high));
    CU_SAFE_CALL(cuStreamSynchronize(stream->cu.handle.low));

    return 0;
}

static inline int
XKRT_DRIVER_ENTRYPOINT(stream_instructions_progress)(
    xkrt_stream_t * istream,
    xkrt_stream_instruction_t * instr,
    xkrt_stream_instruction_counter_t idx
) {
    xkrt_stream_cu_t * stream = (xkrt_stream_cu_t *) istream;
    assert(stream);

    switch (instr->type)
    {
        case (XKRT_STREAM_INSTR_TYPE_KERN):
        case (XKRT_STREAM_INSTR_TYPE_COPY_H2H_1D):
        case (XKRT_STREAM_INSTR_TYPE_COPY_H2D_1D):
        case (XKRT_STREAM_INSTR_TYPE_COPY_D2H_1D):
        case (XKRT_STREAM_INSTR_TYPE_COPY_D2D_1D):
        case (XKRT_STREAM_INSTR_TYPE_COPY_H2H_2D):
        case (XKRT_STREAM_INSTR_TYPE_COPY_H2D_2D):
        case (XKRT_STREAM_INSTR_TYPE_COPY_D2H_2D):
        case (XKRT_STREAM_INSTR_TYPE_COPY_D2D_2D):
        {
            /* poll events */
            for (int i = 0 ; i < 16 ; ++i)
            {
                CUresult res = cuEventQuery(stream->cu.events.buffer[idx]);
                if (res == CUDA_ERROR_NOT_READY)
                    sched_yield();
                else if (res == CUDA_SUCCESS)
                    return 0;
                else
                    LOGGER_FATAL("Error querying event");
            }
            break ;
        }

        default:
            LOGGER_FATAL("Wrong instruction");
    }

    return EINPROGRESS;
}

static xkrt_stream_t *
XKRT_DRIVER_ENTRYPOINT(stream_create)(
    xkrt_device_t * device,
    xkrt_stream_type_t type,
    xkrt_stream_instruction_counter_t capacity
) {
    assert(device);
    cu_set_context(device->driver_id);

    uint8_t * mem = (uint8_t *) malloc(sizeof(xkrt_stream_cu_t) + capacity * sizeof(CUevent));
    assert(mem);

    xkrt_stream_cu_t * stream = (xkrt_stream_cu_t *) mem;

    /*************************/
    /* init xkrt stream */
    /*************************/
    xkrt_stream_init(
        (xkrt_stream_t *) stream,
        type,
        capacity,
        XKRT_DRIVER_ENTRYPOINT(stream_instruction_launch),
        XKRT_DRIVER_ENTRYPOINT(stream_instructions_progress),
        XKRT_DRIVER_ENTRYPOINT(stream_instructions_wait)
    );

    /*************************/
    /* do cu specific init */
    /*************************/

    /* events */
    stream->cu.events.buffer = (CUevent *) (stream + 1);
    stream->cu.events.capacity = capacity;

    for (unsigned int i = 0 ; i < capacity ; ++i)
        CU_SAFE_CALL(cuEventCreate(stream->cu.events.buffer + i, CU_EVENT_DISABLE_TIMING));

    /* streams */
    int leastPriority, greatestPriority;
    CU_SAFE_CALL(cuCtxGetStreamPriorityRange(&leastPriority, &greatestPriority));
    CU_SAFE_CALL(cuStreamCreateWithPriority(&stream->cu.handle.high, CU_STREAM_NON_BLOCKING, greatestPriority));
    CU_SAFE_CALL(cuStreamCreateWithPriority(&stream->cu.handle.low, CU_STREAM_NON_BLOCKING, leastPriority));

    if (type == XKRT_STREAM_TYPE_KERN)
    {
        CUBLAS_SAFE_CALL(cublasCreate(&stream->cu.blas.handle));
        CUBLAS_SAFE_CALL(cublasSetStream(stream->cu.blas.handle, stream->cu.handle.high));
    }
    else
    {
        stream->cu.blas.handle = 0;
    }

    return (xkrt_stream_t *) stream;
}

static void
XKRT_DRIVER_ENTRYPOINT(stream_delete)(
    xkrt_stream_t * istream
) {
    xkrt_stream_cu_t * stream = (xkrt_stream_cu_t *) istream;
    if (stream->cu.blas.handle)
        cublasDestroy(stream->cu.blas.handle);
    CU_SAFE_CALL(cuStreamDestroy(stream->cu.handle.high));
    CU_SAFE_CALL(cuStreamDestroy(stream->cu.handle.low));
    free(stream);
}

static inline void
_print_mask(char * buffer, ssize_t size, uint64_t v)
{
    for (int i = 0; i < size; ++i)
        buffer[size-1-i] = (v & (1ULL<<i)) ? '1' : '0';
}

void
XKRT_DRIVER_ENTRYPOINT(device_info)(
    int device_driver_id,
    char * buffer,
    size_t size
) {
    xkrt_device_cu_t * device = device_cu_get(device_driver_id);
    assert(device);

    snprintf(buffer, size, "%s, cu device: %i, pci: %02x:%02x, %.2f (GB)",
        device->cu.prop.name,
        device->inherited.global_id,
        device->cu.prop.pciBusID,
        device->cu.prop.pciDeviceID,
        ((double)device->cu.prop.mem_total)/1e9
    );
}

xkrt_driver_module_t
XKRT_DRIVER_ENTRYPOINT(module_load)(
    int device_driver_id,
    uint8_t * bin,
    size_t binsize,
    xkrt_driver_module_format_t format
) {
    (void) binsize;
    assert(format == XKRT_DRIVER_MODULE_FORMAT_NATIVE);
    cu_set_context(device_driver_id);
    xkrt_driver_module_t module = NULL;
    CU_SAFE_CALL(cuModuleLoadData((CUmodule *) &module, bin));
    assert(module);
    return module;
}

void
XKRT_DRIVER_ENTRYPOINT(module_unload)(
    xkrt_driver_module_t module
) {
    CU_SAFE_CALL(cuModuleUnload((CUmodule) module));
}

xkrt_driver_module_fn_t
XKRT_DRIVER_ENTRYPOINT(module_get_fn)(
    xkrt_driver_module_t module,
    const char * name
) {
    xkrt_driver_module_fn_t fn = NULL;
    CU_SAFE_CALL(cuModuleGetFunction((CUfunction *) &fn, (CUmodule) module, name));
    assert(fn);
    return fn;
}

# if XKRT_SUPPORT_NVML
void
XKRT_DRIVER_ENTRYPOINT(power_start)(int device_driver_id, xkrt_power_t * pwr)
{
    (void) device_driver_id;
    (void) pwr;
    LOGGER_FATAL("impl me");
}

void
XKRT_DRIVER_ENTRYPOINT(power_stop)(int device_driver_id, xkrt_power_t * pwr)
{
    (void) device_driver_id;
    (void) pwr;
    LOGGER_FATAL("impl me");
}

# endif /* XKRT_SUPPORT_NVML */

xkrt_driver_t *
XKRT_DRIVER_ENTRYPOINT(create_driver)(void)
{
    xkrt_driver_cu_t * driver = (xkrt_driver_cu_t *) calloc(1, sizeof(xkrt_driver_cu_t));
    assert(driver);

    # define REGISTER(func) driver->super.f_##func = XKRT_DRIVER_ENTRYPOINT(func)

    REGISTER(init);
    REGISTER(finalize);

    REGISTER(get_name);
    REGISTER(get_ndevices_max);

    REGISTER(device_create);
    REGISTER(device_init);
    REGISTER(device_commit);
    REGISTER(device_destroy);

    REGISTER(device_info);

    REGISTER(memory_device_info);
    REGISTER(memory_device_allocate);
    REGISTER(memory_device_deallocate);
    REGISTER(memory_host_allocate);
    REGISTER(memory_host_deallocate);
    REGISTER(memory_host_register);
    REGISTER(memory_host_unregister);
    REGISTER(memory_unified_allocate);
    REGISTER(memory_unified_deallocate);

    REGISTER(device_cpuset);

    REGISTER(stream_suggest);
    REGISTER(stream_create);
    REGISTER(stream_delete);

    REGISTER(module_load);
    REGISTER(module_unload);
    REGISTER(module_get_fn);

    # if XKRT_SUPPORT_NVML
    REGISTER(power_start);
    REGISTER(power_stop);
    # endif /* XKRT_SUPPORT_NVML */

    # undef REGISTER

    return (xkrt_driver_t *) driver;
}
