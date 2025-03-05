/* ************************************************************************** */
/*                                                                            */
/*   device.cc                                                                */
/*                                                                   .-*-.    */
/*   Author: Romain PEREIRA <romain.pereira@inria.fr>              .'* *.'    */
/*                                                              __/_*_*(_     */
/*   Created: 2024/12/17 13:03:44 by Romain PEREIRA            / _______ \    */
/*   Updated: 2025/03/05 00:03:01 by Romain PEREIRA            \_)     (_/    */
/*                                                                            */
/*   License: CeCILL-C                                                        */
/*                                                                            */
/* ************************************************************************** */

# include <xkrt/driver/device.hpp>
# include <type_traits>

//////////////////////
// MEMORY MANAGMENT //
//////////////////////

void
xkrt_device_t::memory_reset_on(int area_idx)
{
    xkrt_area_t * area = &(this->memories[area_idx].area);

    LOGGER_FATAL("Impl me");

    # if 0
    # pragma message(TODO "This is leaking")
    xkrt_area_chunk_t * chunk0 = (xkrt_area_chunk_t *) malloc(sizeof(xkrt_area_chunk_t));
    assert(chunk0);
    memcpy(chunk0, &(area->chunk0), sizeof(xkrt_area_chunk_t));
    area->free_chunk_list = chunk0;

    XKRT_STATS_INCR(this->stats.memory.freed, this->stats.memory.allocated.currently);
    XKRT_STATS_SET (this->stats.memory.allocated.currently, 0);
    # endif
}

void
xkrt_device_t::memory_reset(void)
{
    for (int i = 0 ; i < this->nmemories ; ++i)
        this->memory_reset_on(i);
}

void
xkrt_device_t::memory_set_chunk0(
    uintptr_t device_ptr,
    size_t size,
    int area_idx
) {
    xkrt_area_t * area = &(this->memories[area_idx].area);

    LOGGER_FATAL("Impl me");

    # if 0
    area->chunk0.device_ptr    = device_ptr;
    area->chunk0.size          = size;
    area->chunk0.state         = XKRT_ALLOC_CHUNK_STATE_FREE;
    area->chunk0.prev          = NULL;
    area->chunk0.next          = NULL;
    area->chunk0.freelink      = NULL;
    area->chunk0.use_counter   = 0;

    this->memory_reset_on(area_idx);
    # endif
}

void
xkrt_device_t::memory_deallocate(xkrt_area_chunk_t * chunk)
{
    LOGGER_FATAL("Impl me");
    XKRT_STATS_INCR(this->stats.memory.freed, chunk->size);
    XKRT_STATS_DECR(this->stats.memory.allocated.currently, chunk->size);
}

xkrt_area_chunk_t *
xkrt_device_t::memory_allocate_on(const size_t user_size, int area_idx)
{
    /* retrieve area */
    assert(area_idx >= 0);
    assert(area_idx < this->nmemories);
    xkrt_area_t * area = &(this->memories[area_idx].area);

    const size_t size = (user_size + 7UL) & ~7UL;

    LOGGER_FATAL("Impl me");


    if (1)
    {
        XKRT_STATS_INCR(this->stats.memory.allocated.total,       size);
        XKRT_STATS_INCR(this->stats.memory.allocated.currently,   size);
    }

    return NULL;

}

xkrt_area_chunk_t *
xkrt_device_t::memory_allocate(const size_t user_size)
{
    /* Heuristic: allocate on device's memory with increasing index order */
    for (int i = 0 ; i < this->nmemories ; ++i)
    {
        xkrt_area_chunk_t * chunk = this->memory_allocate_on(user_size, i);
        if (chunk)
            return chunk;
    }
    return NULL;
}

///////////////////////
// STREAM MANAGEMENT //
///////////////////////

void
xkrt_device_t::offloader_init(
    xkrt_stream_t * (*f_stream_create)(xkrt_device_t * device, xkrt_stream_type_t type, xkrt_stream_instruction_counter_t capacity)
) {
    assert(f_stream_create);

    /* next stream to use (round robin) */
    memset(this->next, 0, sizeof(this->next));

    /* count total number of stream */
    int cnt = 0;
    for (int stype = 0 ; stype < XKRT_STREAM_TYPE_ALL ; ++stype)
    {
        this->count[stype] = this->conf->offloader.streams[stype].n;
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
