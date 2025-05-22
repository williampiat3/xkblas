/* ************************************************************************** */
/*                                                                            */
/*   sched.cc                                                                 */
/*                                                                   .-*-.    */
/*   Author: Romain PEREIRA <romain.pereira@inria.fr>              .'* *.'    */
/*                                                              __/_*_*(_     */
/*   Created: 2024/12/17 13:03:44 by Romain PEREIRA            / _______ \    */
/*   Updated: 2025/05/22 03:17:53 by Romain PEREIRA            \_)     (_/    */
/*                                                                            */
/*   License: CeCILL-C                                                        */
/*                                                                            */
/* ************************************************************************** */

# include <xkrt/memory/access/blas/region/memory-tree.hpp>
# include <xkrt/xkrt.h>
# include <xkrt/runtime.h>
# include <xkrt/driver/device.hpp>
# include <xkrt/driver/driver.h>
# include <xkrt/driver/stream.h>
# include <xkrt/logger/logger.h>
# include <xkrt/logger/bits-to-str.h>
# include <xkrt/logger/todo.h>
# include <xkrt/sync/mem.h>
# include <xkrt/stats/stats.h>
# include <xkrt/task/task.hpp>

# include <cassert>
# include <cstring>
# include <cerrno>

# ifndef _GNU_SOURCE
#  define _GNU_SOURCE
# endif /* _GNU_SOURCE */
# include <sched.h> /* getcpu */

/////////////////////////
//  DEVICE PROGRESSION //
/////////////////////////

inline void
xkrt_device_prepare_task(
    xkrt_runtime_t * runtime,
    xkrt_device_t * device,
    xkrt_device_global_id_t device_global_id,
    task_t * task
) {
    assert((device == NULL && device_global_id == HOST_DEVICE_GLOBAL_ID) || (device && device->global_id == device_global_id));
    assert(  task->state.value == TASK_STATE_READY);

    LOGGER_DEBUG("Preparing task `%s` of format `%d` on device %d",
            task->label, task->fmtid, device_global_id);

    if (task->flags & TASK_FLAG_DEPENDENT)
    {
        task_dep_info_t * dep = TASK_DEP_INFO(task);
        assert(TASK_DEP_INFO(task)->wc == 0);

        /* if there is at least one access */
        if (dep->ac > 0)
        {
            /* increase task 'fetching' counter so it does not get ready early
             * (eg before we processed all accesses bellow) */
            __task_fetching(1, task);

            /* for each access */
            assert(dep->ac <= TASK_MAX_ACCESSES);
            access_t * accesses = TASK_ACCESSES(task);
            for (int i = 0 ; i < dep->ac ; ++i)
            {
                access_t * access = accesses + i;
                if (access->mode == ACCESS_MODE_V)
                    continue ;

                assert(task == access->task);
                MemoryCoherencyController * mcc = task_get_memory_controller(runtime, task->parent, access);
                if (mcc)
                    mcc->fetch(access, device_global_id);
            }

            /* decrease the task 'fetching' counter to detect early-fetch completion */
            __task_fetched(1, task, xkrt_device_task_execute, runtime, device);
            /* else the task will be launched in a callback while all accesses were fetched */
        }
    }
    else
    {
        xkrt_device_task_execute(runtime, device, task);
    }
}

/* main loop for the thread responsible the passed device */
static inline int
xkrt_device_thread_main_loop(
    xkrt_runtime_t * runtime,
    xkrt_device_t * device,
    xkrt_thread_t * thread,
    uint8_t device_tid
) {
    assert(thread == xkrt_thread_t::get_tls());

    while (device->state == XKRT_DEVICE_STATE_COMMIT)
    {
        task_t * task;
        while ((task = thread->deque.pop()) == NULL &&
                device->offloader_streams_are_empty(device_tid, XKRT_STREAM_TYPE_ALL) &&
                device->state == XKRT_DEVICE_STATE_COMMIT)
            thread->pause();

        if (device->state != XKRT_DEVICE_STATE_COMMIT)
        {
            assert(device->state == XKRT_DEVICE_STATE_STOP);
            break ;
        }

        if (task)
            xkrt_device_prepare_task(runtime, device, device->global_id, task);

        if (!device->offloader_streams_are_empty(device_tid, XKRT_STREAM_TYPE_ALL))
            device->offloader_poll(device_tid);
    }

    return EINTR;
}

///////////
//  MAIN //
///////////

/* Main entry thread created per device */
void *
xkrt_device_thread_main(
    xkrt_team_t * team,
    xkrt_thread_t * thread
) {
    // unpack args
    xkrt_device_team_args_t * args = (xkrt_device_team_args_t *) team->desc.args;
    assert(args);

    // get the id of that thread in the args->devices list
    // attach threads in a compact manner, similarly to how the team is
    // created, so the thread hits a device topologically close
    int id = thread->tid % args->ndevices;

    // unpack args runtime
    xkrt_runtime_t * runtime        = args->runtime;
    xkrt_driver_type_t driver_type  = args->devices[id].driver_type;
    uint8_t device_driver_id        = args->devices[id].device_driver_id;

    // get the driver
    xkrt_driver_t * driver = runtime->driver_get(driver_type);
    int is_device_main_thread = thread->tid < args->ndevices;

    // create device
    if (is_device_main_thread)
    {
        assert(driver->f_device_create);

        // create the device
        xkrt_device_t * device = driver->f_device_create(driver, device_driver_id);
        if (device == NULL)
            LOGGER_FATAL("Could not create a device");

        runtime->drivers.devices.n.fetch_add(1, std::memory_order_relaxed);

        // initialize device attributes
        device->state       = XKRT_DEVICE_STATE_CREATE;
        device->driver_type = driver_type;
        device->driver_id   = device_driver_id;
        device->conf        = &(runtime->conf.device);
        device->global_id   = (driver_type == XKRT_DRIVER_TYPE_HOST) ? 0 : runtime->drivers.devices.next_id.fetch_add(1, std::memory_order_relaxed);

        // register device to the global list
        runtime->drivers.devices.list[device->global_id] = device;

        // register device to the driver list
        driver->devices[device_driver_id] = device;

        // init device by the driver
        driver->f_device_init(device->driver_id);

        char buffer[512];
        driver->f_device_info(device_driver_id, buffer, sizeof(buffer));
        LOGGER_INFO("  global id = %2u | %s", device->global_id, buffer);

        /* get total memory and allocate chunk0 */
        if (driver->f_memory_device_info)
        {
            driver->f_memory_device_info(device->driver_id, device->memories, &device->nmemories);
            assert(device->nmemories > 0);
            for (int i = 0 ; i < device->nmemories ; ++i)
            {
                xkrt_device_memory_info_t * info = device->memories + i;
                LOGGER_INFO("Found memory `%s` of capacity %zuGB", info->name, info->capacity/(size_t)1e9);

                if (driver->f_memory_device_allocate)
                {
                    /* memory to give to the allocator */
                    # if 1
                    double f = runtime->conf.device.gpu_mem_percent / 100.0;
                    info->size0 = (size_t) ((double)info->capacity * f);
                    info->ptr0 = driver->f_memory_device_allocate(device->driver_id, info->size0, i);
                    assert(info->ptr0);
                    # else
                    info->size0 = 0;
                    info->ptr0 = NULL;
                    # endif
                }
                /* reset memory allocator */
                device->memory_reset_on(i);
            }
        }

        assert(device->state == XKRT_DEVICE_STATE_CREATE);
        device->state = XKRT_DEVICE_STATE_INIT;
    }

    // wait for all devices to be in the 'init' state and for all threads to join
    pthread_barrier_wait(&driver->barrier);

    // register the device thread
    xkrt_device_t * device = driver->devices[device_driver_id];
    assert(device);
    uint8_t device_tid = device->nthreads.fetch_add(1, std::memory_order_relaxed);
    device->threads[device_tid] = thread;

    // print thread
    unsigned int cpu, node;
    getcpu(&cpu, &node);
    LOGGER_INFO("Starting thread for %s device (device_driver_id=%d, device_global_id=%d) on cpu %d of node %d",
            driver->f_get_name(), device_driver_id, device->global_id, cpu, node);

    // 'commit' all devices
    if (is_device_main_thread)
    {
        // commit
        assert(driver->f_device_commit);
        xkrt_device_global_id_bitfield_t * affinity = &(runtime->router.affinity[device->global_id][0]);
        memset(affinity, 0, sizeof(runtime->router.affinity[device->global_id]));
        int err = driver->f_device_commit(device->driver_id, affinity);
        if (err)
            LOGGER_FATAL("Commit fail device %d of driver %s", device->driver_id, driver->f_get_name());
        assert(device->state == XKRT_DEVICE_STATE_INIT);
        device->state = XKRT_DEVICE_STATE_COMMIT;
        ++driver->ndevices_commited;

        // can only have 1 host device, that is the device 0
        assert(driver_type != XKRT_DRIVER_TYPE_HOST || driver->ndevices_commited == 1);

        // print affinity
        for (int i = 0 ; i < XKRT_DEVICES_PERF_RANK_MAX ; ++i)
        {
            xkrt_device_global_id_bitfield_t bf = affinity[i];
            constexpr int nbytes = sizeof(xkrt_device_global_id_bitfield_t);
            char buffer[8*nbytes + 1];
            xkrt_bits_to_str(buffer, (unsigned char *) &bf, nbytes);
            LOGGER_DEBUG("Device `%2u` affinity mask for perf `%2u` is `%s`", device->global_id, i, buffer);
        }

        // init offloader
        device->offloader_init(driver->f_stream_suggest);
    }

    // wait for all devices to be in the 'commit' state with the offloader init
    pthread_barrier_wait(&driver->barrier);

    // initialize offloader thread to initialize streams
    device->offloader_init_thread(device_tid, driver->f_stream_create);

    // wait for all threads to have streams initialized
    pthread_barrier_wait(&driver->barrier);
    // cannot use 'args->barrier' after this point

    /* infinite loop with the device context */
    int err = xkrt_device_thread_main_loop(runtime, device, thread, device_tid);
    assert((err==0) || (err==EINTR));

    // delete streams
    if (driver->f_stream_delete)
        for (uint8_t j = 0 ; j < XKRT_STREAM_TYPE_ALL ; ++j)
            for (int k = 0 ; k < device->count[j] ; ++k)
                driver->f_stream_delete(device->streams[device_tid][j][k]);

    // wait for all thread to delete their streams
    pthread_barrier_wait(&driver->barrier);

    /* deinitialize driver */
    if (is_device_main_thread)
    {
        // release memory
        if (driver->f_memory_device_deallocate)
        {
            for (int j = 0 ; j < device->nmemories ; ++j)
            {
                xkrt_device_memory_info_t * info = device->memories + j;
                if (info->ptr0)
                    driver->f_memory_device_deallocate(device->driver_id, info->ptr0, info->size0, j);
            }
        }
        else
            LOGGER_WARN("Driver `%u` is missing `f_device_memory_deallocate`", driver_type);

        // delete device
        if (driver->f_device_destroy)
            driver->f_device_destroy(device->driver_id);
        else
            LOGGER_WARN("Driver `%u` is missing `f_device_destroy`", driver_type);
    }

    /* wait for all the main thread to deinit */
    pthread_barrier_wait(&driver->barrier);

    return NULL;
}

void
xkrt_team_thread_task_enqueue(
    xkrt_runtime_t * runtime,
    xkrt_team_t * team,
    xkrt_thread_t * thread,
    task_t * task
) {
    (void) runtime;
    (void) team;
    // TODO : thread should be woke up here, no ?
    thread->deque.push(task);
    thread->wakeup();
}
