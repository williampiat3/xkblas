/* ************************************************************************** */
/*                                                                            */
/*   device.cc                                                                */
/*                                                                   .-*-.    */
/*   Author: Romain PEREIRA <romain.pereira@inria.fr>              .'* *.'    */
/*                                                              __/_*_*(_     */
/*   Created: 2024/12/17 13:03:44 by Romain PEREIRA            / _______ \    */
/*   Updated: 2025/05/22 03:10:22 by Romain PEREIRA            \_)     (_/    */
/*                                                                            */
/*   License: CeCILL-C                                                        */
/*                                                                            */
/* ************************************************************************** */

# include <xkrt/driver/device.hpp>
# include <xkrt/logger/logger-aml.h>

# include <aml/higher/allocator.h>
# include <aml/higher/buddy.h>
# include <aml/higher/freelist.h>

//////////////////////
// MEMORY MANAGMENT //
//////////////////////

static inline struct aml_allocator *
get_allocator(xkrt_device_t * device, int memory_idx)
{
    assert(memory_idx >= 0);
    assert(memory_idx < device->nmemories);
    return device->memories[memory_idx].aml.allocator;
}

void
xkrt_device_t::memory_reset_on(int memory_idx)
{
    xkrt_device_memory_info_t * memory = this->memories + memory_idx;
    if (memory->aml.area == NULL)
        return ;
    struct aml_allocator ** allocator_addr = &memory->aml.allocator;

    /* delete and recreate allocator */
    if (*allocator_addr)
    {
        //AML_SAFE_CALL(aml_allocator_buddy_destroy(allocator_addr));
        AML_SAFE_CALL(aml_allocator_freelist_destroy(allocator_addr));
    }

    struct aml_area_mmap_options *opts = NULL;
    //AML_SAFE_CALL(aml_allocator_buddy_create(allocator_addr, memory->aml.area, opts));
    AML_SAFE_CALL(aml_allocator_freelist_create(allocator_addr, memory->aml.area, opts));

    /* give memory to the allocator */
    if (memory->ptr0 && memory->size0)
        AML_SAFE_CALL(aml_allocator_give(memory->aml.allocator, memory->ptr0, memory->size0));

    XKRT_STATS_INCR(this->stats.memory.freed, this->stats.memory.allocated.currently);
    XKRT_STATS_SET (this->stats.memory.allocated.currently, 0);
}

void
xkrt_device_t::memory_reset(void)
{
    for (int i = 0 ; i < this->nmemories ; ++i)
        this->memory_reset_on(i);
}

void
xkrt_device_t::memory_deallocate_on(struct aml_allocator_chunk * chunk, int memory_idx)
{
    struct aml_allocator * allocator = get_allocator(this, memory_idx);
    aml_allocator_free_chunk(allocator, chunk);
    XKRT_STATS_INCR(this->stats.memory.freed, chunk->size);
    XKRT_STATS_DECR(this->stats.memory.allocated.currently, chunk->size);
}

void
xkrt_device_t::memory_deallocate(struct aml_allocator_chunk * chunk)
{
    return this->memory_deallocate_on(chunk, 0);
}

struct aml_allocator_chunk *
xkrt_device_t::memory_allocate_on(const size_t user_size, int memory_idx)
{
    struct aml_allocator * allocator = get_allocator(this, memory_idx);
    struct aml_allocator_chunk * chunk = aml_allocator_alloc_chunk(allocator, user_size);

    if (chunk)
    {
        XKRT_STATS_INCR(this->stats.memory.allocated.total,     chunk->size);
        XKRT_STATS_INCR(this->stats.memory.allocated.currently, chunk->size);
    }

    return chunk;
}

struct aml_allocator_chunk *
xkrt_device_t::memory_allocate(const size_t user_size)
{
    return this->memory_allocate_on(user_size, 0);
}

///////////////////////
// STREAM MANAGEMENT //
///////////////////////

void
xkrt_device_t::offloader_init(
    int (*f_stream_suggest)(int device_driver_id, xkrt_stream_type_t type)
) {
    /* next stream to use (round robin) */
    this->next_thread = 0;
    memset(this->next_stream, 0, sizeof(this->next_stream));

    /* count total number of stream */
    this->nstreams_per_thread = 0;

    // TODO : hardcoded ugly stuff here
    if (this->driver_type == XKRT_DRIVER_TYPE_HOST)
        return ;

    for (int stype = 0 ; stype < XKRT_STREAM_TYPE_ALL ; ++stype)
    {
        this->count[stype] = (this->conf->offloader.streams[stype].n > 0) ? this->conf->offloader.streams[stype].n : f_stream_suggest ? f_stream_suggest(this->driver_id, (xkrt_stream_type_t) stype) : 4;
        this->nstreams_per_thread += this->count[stype];
    }
}

void
xkrt_device_t::offloader_init_thread(
    uint8_t device_tid,
    xkrt_stream_t * (*f_stream_create)(xkrt_device_t * device, xkrt_stream_type_t type, xkrt_stream_instruction_counter_t capacity)
) {
    if (this->nstreams_per_thread == 0)
        return ;

    /* retrieve the thread that is initializing its streams */
    xkrt_thread_t * thread = this->threads[device_tid];
    assert(thread);

    /* allocate streams array */
    assert(this->nstreams_per_thread);
    xkrt_stream_t ** all_streams = (xkrt_stream_t **) malloc(sizeof(xkrt_stream_t *) * this->nstreams_per_thread);
    assert(all_streams);

    /* retrieve stream offset per type */
    uint16_t i = 0;
    for (int stype = 0 ; stype < XKRT_STREAM_TYPE_ALL ; ++stype)
    {
        this->streams[device_tid][stype] = all_streams + i;
        for (int j = 0 ; j < this->count[stype] ; ++j, ++i)
        {
            // create a new stream
            all_streams[i] = f_stream_create(this, static_cast<xkrt_stream_type_t>(stype), this->conf->offloader.capacity);
            assert(all_streams[i]);
        }
    }
    assert(i == this->nstreams_per_thread);
}

bool
xkrt_device_t::offloader_streams_are_empty(
    uint8_t device_tid,
    const xkrt_stream_type_t stype
) const {
    unsigned int bgn = (stype == XKRT_STREAM_TYPE_ALL) ?                    0 : stype;
    unsigned int end = (stype == XKRT_STREAM_TYPE_ALL) ? XKRT_STREAM_TYPE_ALL : stype + 1;
    for (unsigned int s = bgn ; s < end ; ++s)
        for (int i = 0 ; i < this->count[s] ; ++i)
            if (!this->streams[device_tid][s][i]->is_empty())
                return false;
    return true;
}

int
xkrt_device_t::offloader_stream_instructions_launch(
    uint8_t device_tid,
    const xkrt_stream_type_t stype
) {
    int err = 0;

    unsigned int bgn = (stype == XKRT_STREAM_TYPE_ALL) ?                    0 : stype;
    unsigned int end = (stype == XKRT_STREAM_TYPE_ALL) ? XKRT_STREAM_TYPE_ALL : stype + 1;
    for (unsigned int s = bgn ; s < end ; ++s)
    {
        for (int i = 0 ; i < this->count[s] ; ++i)
        {
            xkrt_stream_t * stream = this->streams[device_tid][s][i];
            assert(stream);

            stream->lock();
            int r = stream->launch_ready_instructions();
            stream->unlock();

            switch (r)
            {
                case (0):
                    break ;

                case (EINPROGRESS):
                {
                    err = EINPROGRESS;
                    break ;
                }

                case (ENOSYS):
                {
                    LOGGER_FATAL("Not implemented");
                    break ;
                }

                default:
                {
                    LOGGER_FATAL("Driver implementation of `stream_instruction_launch` returned an unknown error code");
                    break ;
                }
            }
        }
    }

    return err;
}

void
xkrt_device_t::offloader_stream_next(
    xkrt_stream_type_t stype,
    xkrt_thread_t ** pthread,       /* OUT */
    xkrt_stream_t ** pstream        /* OUT */
) {
    // round robin on the thread for this stream type
    uint8_t next_thread = this->next_thread.fetch_add(1, std::memory_order_relaxed) % this->nthreads;

    // round robin on streams for the streams of the given type on the choosen thread
    int count = this->count[stype];
    assert(count);
    int snext = this->next_stream[next_thread][stype].fetch_add(1, std::memory_order_relaxed) % count;

    // save thread/stream
    *pthread = this->threads[next_thread];
    *pstream  = this->streams[next_thread][stype][snext];
}

int
xkrt_device_t::offloader_poll(uint8_t device_tid)
{
    int err = 0;

    err = this->offloader_stream_instructions_launch(device_tid, XKRT_STREAM_TYPE_ALL);
    assert((err == 0) || (err == EINPROGRESS));

    err = this->offloader_stream_instructions_progress<false>(device_tid, XKRT_STREAM_TYPE_ALL);
    assert((err == 0) || (err == EINPROGRESS));

    return err;
}

////////////////////////////
// INSTRUCTION SUBMISSION //
////////////////////////////

/* commit a stream instruction and wakeup thread */
void
xkrt_device_t::offloader_stream_instruction_commit(
    xkrt_thread_t * thread,
    xkrt_stream_t * stream,
    xkrt_stream_instruction_t * instr
) {
    /* commit instruction to the stream */
    stream->commit(instr);

    /* wakeup device worker thread */
    thread->wakeup();
}

void
xkrt_device_t::offloader_stream_instruction_new(
    const xkrt_stream_type_t stype,             /* IN  */
          xkrt_thread_t ** pthread,             /* OUT */
          xkrt_stream_t ** pstream,             /* OUT */
    const xkrt_stream_instruction_type_t itype, /* IN  */
          xkrt_stream_instruction_t ** pinstr,  /* OUT */
    const xkrt_callback_t & callback            /* IN */
) {
    assert(pstream);
    assert(pinstr);

    /* retrieve native stream */
    this->offloader_stream_next(stype, pthread, pstream);
    assert(*pthread);
    assert(*pstream);
    assert((*pstream)->type == stype);

    /* allocate the instruction */
    do {
        (*pstream)->lock();
        (*pinstr) = (*pstream)->instruction_new(itype, callback);
        if (*pinstr)
            break ;
        (*pstream)->unlock();

        LOGGER_FATAL("Stream is full, increase 'XKRT_OFFLOADER_CAPACITY' or implement support for full-queue management yourself :-) (sorry)");

    } while (1);

    /* stream is locked, will be unlocked in the commit */
}

void
xkrt_device_t::offloader_stream_instruction_submit_kernel(
    void (*launch)(void * istream, void * instr, xkrt_stream_instruction_counter_t idx),
    void * vargs,
    const xkrt_callback_t & callback
) {
    /* create a new instruction and retrieve its offload stream */
    xkrt_thread_t * thread;
    xkrt_stream_t * stream;
    xkrt_stream_instruction_t * instr;
    this->offloader_stream_instruction_new(
        XKRT_STREAM_TYPE_KERN,          /* IN */
       &thread,                         /* OUT */
       &stream,                         /* OUT */
        XKRT_STREAM_INSTR_TYPE_KERN,    /* IN */
       &instr,                          /* OUT */
        callback
    );
    assert(thread);
    assert(stream);
    assert(instr);
    assert(stream->is_locked());

    /* create a new kernel instruction */
    instr->kern.launch = launch;
    instr->kern.vargs = vargs;

    this->offloader_stream_instruction_commit(thread, stream, instr);
}
