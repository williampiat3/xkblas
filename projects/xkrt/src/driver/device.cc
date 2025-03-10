/* ************************************************************************** */
/*                                                                            */
/*   device.cc                                                                */
/*                                                                   .-*-.    */
/*   Author: Romain PEREIRA <romain.pereira@inria.fr>              .'* *.'    */
/*                                                              __/_*_*(_     */
/*   Created: 2024/12/17 13:03:44 by Romain PEREIRA            / _______ \    */
/*   Updated: 2025/03/10 14:04:34 by Romain PEREIRA            \_)     (_/    */
/*                                                                            */
/*   License: CeCILL-C                                                        */
/*                                                                            */
/* ************************************************************************** */

# include <xkrt/driver/device.hpp>
# include <aml/higher/allocator.h>

# include <aml/higher/buddy.h>
// # include <aml/higher/freelist.h>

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
    struct aml_allocator ** allocator_addr = &memory->aml.allocator;

    /* delete and create allocator */
    aml_allocator_buddy_destroy(allocator_addr);

    struct aml_area_mmap_options *opts = NULL;
    aml_allocator_buddy_create(allocator_addr, memory->aml.area, opts);

    /* give memory to the allocator */
    # if 0
    size_t size = (size_t) ((double)info->capacity * (double)(runtime->conf.device.gpu_mem_percent / 100.0));
    void * device_ptr = aml_area_mmap(info->aml.area, size, opts);
    aml_allocator_give(info->aml.allocator, device_ptr, size);
    info->chunk0.size = size;
    info->chunk0.device_ptr = (uintptr_t) device_ptr;
    # endif

    # if 0
    aml_allocator_wipe(allocator);
    # endif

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
    this->memory_deallocate_on(chunk, 0);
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
    int (*f_stream_suggest)(int device_driver_id, xkrt_stream_type_t type),
    xkrt_stream_t * (*f_stream_create)(xkrt_device_t * device, xkrt_stream_type_t type, xkrt_stream_instruction_counter_t capacity)
) {
    assert(f_stream_create);

    /* next stream to use (round robin) */
    memset(this->next, 0, sizeof(this->next));

    /* count total number of stream */
    int cnt = 0;
    for (int stype = 0 ; stype < XKRT_STREAM_TYPE_ALL ; ++stype)
    {
        this->count[stype] = (this->conf->offloader.streams[stype].n > 0) ? this->conf->offloader.streams[stype].n : f_stream_suggest ? f_stream_suggest(this->driver_id, (xkrt_stream_type_t) stype) : 4;
        cnt += this->conf->offloader.streams[stype].n;
    }

    /* allocate streams array */
    xkrt_stream_t ** all_streams = (xkrt_stream_t **) malloc(sizeof(xkrt_stream_t *) * cnt);
    assert(all_streams);

    /* retrieve stream offset per type */
    uint16_t i = 0;
    for (int stype = 0 ; stype < XKRT_STREAM_TYPE_ALL ; ++stype)
    {
        this->streams[stype] = all_streams + i;
        for (int j = 0 ; j < this->conf->offloader.streams[stype].n ; ++j, ++i)
        {
            all_streams[i] = f_stream_create(this, static_cast<xkrt_stream_type_t>(stype), this->conf->offloader.capacity);
            assert(all_streams[i]);
        }
    }

    assert(i == cnt);
}

bool
xkrt_device_t::offloader_streams_are_empty(const xkrt_stream_type_t stype) const
{
    int err = 0;

    unsigned int bgn = (stype == XKRT_STREAM_TYPE_ALL) ?                    0 : stype;
    unsigned int end = (stype == XKRT_STREAM_TYPE_ALL) ? XKRT_STREAM_TYPE_ALL : stype + 1;
    for (unsigned int s = bgn ; s < end ; ++s)
        for (unsigned int i = 0 ; i < this->count[s] ; ++i)
            if (!this->streams[s][i]->is_empty())
                return false;

    return true;
}

int
xkrt_device_t::offloader_stream_instructions_launch(const xkrt_stream_type_t stype)
{
    # pragma message(TODO "Better handling of error in case 'STREAM_ALL'")

    int err = 0;

    unsigned int bgn = (stype == XKRT_STREAM_TYPE_ALL) ?                    0 : stype;
    unsigned int end = (stype == XKRT_STREAM_TYPE_ALL) ? XKRT_STREAM_TYPE_ALL : stype + 1;
    for (unsigned int s = bgn ; s < end ; ++s)
    {
        for (unsigned int i = 0 ; i < this->count[s] ; ++i)
        {
            xkrt_stream_t * stream = this->streams[s][i];
            assert(stream);

            stream->lock();
            err = stream->launch_ready_instructions();
            stream->unlock();

            switch (err)
            {
                case (0):
                case (EINPROGRESS):
                    break ;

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

xkrt_stream_t *
xkrt_device_t::offloader_stream_next(xkrt_stream_type_t stype)
{
    /* find native stream to use */
    int count = this->count[stype];
    switch (count)
    {
        case (0):
            LOGGER_FATAL("No stream of type %d", stype);

        case (1):
            return this->streams[stype][0];

        default:
        {
            int snext = this->next[stype].fetch_add(1, std::memory_order_relaxed) % count;
            return this->streams[stype][snext];
        }
    }
}

int
xkrt_device_t::offloader_poll(void)
{
    int err = 0;
    assert(Thread::self() == this->thread);

    err = this->offloader_stream_instructions_launch(XKRT_STREAM_TYPE_ALL);
    assert((err == 0) || (err == EINPROGRESS));

    err = this->offloader_stream_instructions_progress<false>(XKRT_STREAM_TYPE_ALL);
    assert((err == 0) || (err == EINPROGRESS));

    return err;
}

////////////////////////////
// INSTRUCTION SUBMISSION //
////////////////////////////

/* commit a stream instruction and wakeup thread */
void
xkrt_device_t::offloader_stream_instruction_commit(
    xkrt_stream_t * stream,
    xkrt_stream_instruction_t * instr
) {
    /* commit instruction to the stream */
    stream->commit(instr);

    /* wakeup device worker thread */
    this->thread->wakeup();

    /* unlock the stream */
    stream->unlock();
}

void
xkrt_device_t::offloader_stream_instruction_new(
    const xkrt_stream_type_t stype,             /* IN  */
          xkrt_stream_t ** pstream,             /* OUT */
    const xkrt_stream_instruction_type_t itype, /* IN  */
          xkrt_stream_instruction_t ** pinstr,  /* OUT */
    const xkrt_callback_t & callback            /* IN */
) {
    assert(pstream);
    assert(pinstr);

    /* retrieve native stream */
    xkrt_stream_t * stream = this->offloader_stream_next(stype);
    assert(stream->type == stype);

    /* allocate the instruction */
    xkrt_stream_instruction_t * instr;
try_instruction_new:

    do {
        stream->lock();
        instr = stream->instruction_new(itype, callback);
        if (instr)
            break ;
        stream->unlock();

        LOGGER_FATAL("Stream is full, increase 'XKRT_OFFLOADER_CAPACITY' or implement support for full-queue management yourself :-) (sorry)");

    } while (1);

    /* stream is locked, will be unlocked in the commit */

    /* out */
    assert(stream);
    assert(instr);
    *pstream = stream;
    *pinstr  = instr;
}

void
xkrt_device_t::offloader_stream_instruction_submit_kernel(
    void (*launch)(void * istream, void * instr, xkrt_stream_instruction_counter_t idx),
    void * vargs,
    const xkrt_callback_t & callback
) {
    /* create a new instruction and retrieve its offload stream */
    xkrt_stream_t * stream;
    xkrt_stream_instruction_t * instr;
    this->offloader_stream_instruction_new(
        XKRT_STREAM_TYPE_KERN,          /* IN */
       &stream,                         /* OUT */
        XKRT_STREAM_INSTR_TYPE_KERN,    /* IN */
       &instr,                          /* OUT */
        callback
    );
    assert(stream);
    assert(instr);
    assert(stream->is_locked());

    /* create a new kernel instruction */
    instr->kern.launch = launch;
    instr->kern.vargs = vargs;

    this->offloader_stream_instruction_commit(stream, instr);
}
