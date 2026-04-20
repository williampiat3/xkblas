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
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
#include <dirent.h>
#include <string.h>
#include <limits.h>
#if defined(__linux__)
#  include <linux/limits.h>
#endif

#define KAAPI_PREFIX "."

#include "kaapi_impl.h"
#include "kaapi_offload.h"

/* number of devices from plugins */
static unsigned int kaapi_offload_num_devices = 0;

/* kaapi device pointers indexed by Id */
kaapi_device_t** kaapi_offload_devices = NULL;

/* current device Id (internal) */
static __thread kaapi_device_t* kaapi_offload_current_device = 0;

/* head of the list of all the configured drivers */
static kaapi_driver_t* kaapi_list_drivers = 0;

/* driver by type table */
static kaapi_driver_t* kaapi_drivers_bytype[KAAPI_PROC_TYPE_MAX];


/*
*/
kaapi_device_t* kaapi_offload_device(int devid)
{
  if ((devid<0) && (devid >=kaapi_offload_num_devices))
     return 0;
  kaapi_device_t* device = kaapi_offload_devices[devid];
  kaapi_assert(device->state >= KAAPI_DEVICE_STATE_INIT);
  return device;
}


/*
*/
void kaapi_offload_set_current_device(kaapi_device_t* device)
{
  kaapi_offload_current_device = device;
}

/*
*/
kaapi_device_t* kaapi_offload_self_device(void)
{
  kaapi_device_t* device = kaapi_offload_current_device;
  return device;
}


#if KAAPI_USE_DYNLOADER
static bool kaapi_offload_check_plugin_name(char* fname)
{
  const char *prefix = "libkaapi_plugin_";
#if defined(__linux__)
  const char *suffix = ".so.1";
#elif defined(__APPLE__)
  const char *suffix = ".1.dylib";
#endif
  if (!fname)
    return false;
  if (strncmp(fname, prefix, strlen(prefix)) != 0)
    return false;
  if (strncmp(fname + strlen(fname) - strlen(suffix), suffix,
             strlen(suffix)) != 0)
    return false;
  return true;
}

/* based on GCC GOMP implementation (target.c) 
*/
static bool kaapi_offload_load_plugin(
    kaapi_driver_t* const driver,
    const char* plugin_name
)
{
  KAAPI_OFFLOAD_TRACE_IN
  char* err = NULL;

  dlerror();
  driver->handle = dlopen(plugin_name, RTLD_LAZY);
  if (driver->handle == NULL){
    err = dlerror();
    goto out;
  }
  /* */
#define DLSYM(func)                                                     \
  do                                                                    \
  {                                                                     \
    *(void**)(&driver->f_##func) = dlsym (driver->handle, KAAPI_PLUGIN_ENTRYPOINT_NAME(func));	                        \
    if (driver->f_##func ==0) {                                         \
      err = dlerror ();                                                 \
      goto out;                                                         \
    }                                                                   \
  }                                                                     \
  while (0)

#define DLSYM_OPT(func)                                                 \
    *(void**)(&driver->f_##func) = dlsym (driver->handle, KAAPI_PLUGIN_ENTRYPOINT_NAME(func))

  /* */
  DLSYM (get_name);
  DLSYM (get_flags);
  DLSYM (get_type);
  DLSYM (get_number);
  DLSYM (get_ndevices);
  DLSYM (init);
  DLSYM (finalize);
  DLSYM (host_register);
  DLSYM (host_register_testwait);
  DLSYM (host_unregister);
  DLSYM (device_set_cpuset);
  DLSYM (device_create);
  DLSYM (device_destroy);
  DLSYM (device_info);
  DLSYM (device_init);
  DLSYM (device_commit);
  DLSYM (device_finalize);
  DLSYM (device_attach);
  DLSYM (device_detach);
  DLSYM (get_gpublas_handle);

out:
  if(err != NULL){
    fprintf(stderr, "**** Error loading offload plugin '%s', "
            "file: '%s', line: %d, error='%s'\n", plugin_name,
            __FILE__, __LINE__, err);
    if(driver->handle != NULL)
      dlclose(driver->handle);
  }
#if _OFFLOAD_DEBUG
  else {
    fprintf(stdout, "%s: plugin %s successfully loaded\n", __FUNCTION__, plugin_name );
    fflush(stdout);
  }
#endif
KAAPI_OFFLOAD_TRACE_OUT
  return err == NULL;
}
#undef DLSYM
#undef DLSYM_OPT
#endif


/*
*/
void _kaapi_offload_config_data_field_device(kaapi_driver_t* driver, kaapi_device_t* device)
{
  device->state  = KAAPI_DEVICE_STATE_CREATE;
  device->driver = driver;
  device->tid = 0;
  device->spawn_count = 0;
  device->exec_count = 0;
  device->finalize = false;
  kaapi_assert( 0 == pthread_mutex_init(&device->lock, 0));
  kaapi_assert( 0 == pthread_cond_init(&device->cond, 0));
  kaapi_assert( 0 == pthread_cond_init(&device->cond_sleep, 0));
  device->issleeping = 0;
  device->request.op = KAAPI_DEVICEOP_NOP;
  device->request.arg = 0;
  device->request.counter = 0;

  KAAPI_ATOMIC_WRITE(&device->cnt_push, 0);
  device->name = driver->f_get_name();

  device->memdev.device = device;
  device->stream.device = device;

#if KAAPI_DEBUG
  device->memdev.size_alloc = 0;
  device->memdev.size_free = 0;
  device->memdev.size_dev_alloc = 0;
  device->memdev.size_dev_free = 0;
#endif
}


#if KAAPI_DEBUG
static void print_cpuset( cpu_set_t* cs )
{
  for (int i=127; i>=0; --i)
  {
    if (CPU_ISSET(i, cs)) 
      printf("1");
    else
      printf("0");
  }
}
#endif

/* Configure Kaapi based on the loaded driver plugin.
   All devices managed by the driver are intialized.
*/
static void
kaapi_offload_config_devices(kaapi_driver_t* driver)
{
  KAAPI_OFFLOAD_INIT_TRACE_IN
  int n_devices;
  int i;

  if (driver->f_init() != 0)
    goto out;

  n_devices = driver->f_get_number();
  if (n_devices < 1)
    goto out;
    
  KAAPI_OFFLOAD_INIT_TRACE_MSG("driver @:%x name:%s == %i device(s)\n", driver, driver->name, n_devices);

  /*
  */
  kaapi_offload_devices =
      (kaapi_device_t**)realloc( kaapi_offload_devices,
                                (kaapi_offload_num_devices+n_devices)*sizeof(kaapi_device_t*));
  if (kaapi_offload_devices == 0 )
    return;
  memset(kaapi_offload_devices+kaapi_offload_num_devices, 0, n_devices*sizeof(kaapi_device_t*));

  cpu_set_t save_schedset;
  pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), &save_schedset);
  for (i= 0; i < n_devices; i++)
  {
    kaapi_driver_thread_arg_t* arg = (kaapi_driver_thread_arg_t*)malloc(sizeof(kaapi_driver_thread_arg_t));
    arg->driver= driver;
    arg->device_id = i;
    arg->global_device_id = kaapi_offload_num_devices;
    arg->tid = 0;
    arg->ld  = 0;
    int type = driver->f_get_type();

    /* */
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    cpu_set_t schedset;
    int err = driver->f_device_set_cpuset(&schedset, i);
    if (err ==0)
    {
#if KAAPI_DEBUG
printf("New CPU set is  : "); print_cpuset( &schedset ); printf("\n");
#endif
      err = pthread_attr_setaffinity_np(&attr, sizeof(cpu_set_t), &schedset);
      kaapi_assert(err == 0);

      /* move running thread on the specific cpuset */
      pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &schedset);
      for (int i=0; i<10; ++i) sched_yield();
    }
#if _OFFLOAD_DEBUG
    else {
      _kaapi_lock_print();
      printf("%i::[%s] cannot get thread cpuset\n", __LINE__, __func__ );
      _kaapi_unlock_print();
    }
#endif

    switch (type) {
      case KAAPI_PROC_TYPE_HOST:
        arg->ld = malloc(sizeof(kaapi_localitydomain_t));
        kaapi_localitydomain_init(arg->ld, 0);
        kaapi_localitydomain_attach( KAAPI_LD_NUMA, 0, arg->ld );
        break;
#if KAAPI_USE_CUDA
      case KAAPI_PROC_TYPE_CUDA:
#elif KAAPI_USE_HIP
      case KAAPI_PROC_TYPE_HIP :
#endif
        arg->ld = malloc(sizeof(kaapi_localitydomain_t));
        kaapi_localitydomain_init(arg->ld, 0);
        kaapi_localitydomain_attach( KAAPI_LD_GPU, 0, arg->ld );
        break;
    default:
      abort();
    };

    KAAPI_OFFLOAD_INIT_TRACE_MSG("device_id: %i / global_id: %i of driver name:%s\n", arg->device_id, arg->global_device_id, driver->name);
    if (err ==0)
      err = pthread_create(&arg->tid, &attr, kaapi_offload_device_thread, arg);
    else 
      err = pthread_create(&arg->tid, 0, kaapi_offload_device_thread, arg);
    if (err !=0) fprintf(stderr,"%i::[kaapi_offload_config_devices] Error: %s\n", __LINE__, strerror(err) ); 
    kaapi_assert(err ==0);
    kaapi_offload_num_devices++;
  }
  pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &save_schedset);

out:
  KAAPI_OFFLOAD_INIT_TRACE_OUT
  return;
}


#if KAAPI_USE_DYNLOADER
/*
*/
static int
kaapi_offload_plugin_filter(kaapi_driver_t* driver, char *const plugin_filter)
{
  char* filter;
  char* _filter; /* to free */
  char* token;
  const char* sep = ",";
  const char* plugin_name = driver->f_get_name();

  /* No filter = load all plugins */
  if ((plugin_filter == NULL)|| (strcmp(plugin_filter,"") ==0))
    return true;

  /* Plugin with no name = load it */
  if (plugin_name == NULL)
    return true;

  filter = _filter = strdup(plugin_filter);
  while ((token = strsep(&filter, sep)) != NULL ){
    if (strcmp(token, plugin_name) == 0 ){
      /* load this plugin */
      free(_filter);
      return true;
    }
  }
  free(_filter);

  /* not NULL, does not load plugins by default */
  return false;
}
#endif



#if KAAPI_USE_DYNLOADER
/* Find available plugins and dynamically load them.
   Return error if any else return 0.
*/
static int
kaapi_offload_find_plugins(void)
{
  int err = 0;
  KAAPI_OFFLOAD_INIT_TRACE_IN
  char* plugin_path = getenv("KAAPI_PLUGIN_PATH"); // Path to compiled plugins
  char* env_plugin_filter = getenv("KAAPI_DEVICE_TYPE"); // device type: cuda, host, etc
  char plugin_filter[128];
  if (env_plugin_filter !=0)
    snprintf(plugin_filter, 128, "%s", env_plugin_filter);
  else
    plugin_filter[0] = 0;

  DIR* dir = NULL;
  struct dirent *ent;
  char plugin_name[PATH_MAX];

  if (plugin_path == 0)
    plugin_path = KAAPI_PREFIX "/lib";

  if (plugin_path == NULL)
  {
#if _OFFLOAD_DEBUG
    fprintf(stdout, "%s: empty KAAPI_PLUGIN_PATH\n", __FUNCTION__ );
    fflush(stdout);
#endif
    goto return_label;
  }

  /* */
  dir = opendir(plugin_path);
  if(dir == NULL)
  {
#if _OFFLOAD_DEBUG
    fprintf(stdout, "%s: directory %s does not exist\n", __FUNCTION__, plugin_path);
    fflush(stdout);
#endif
    goto return_label;
  }

#if _OFFLOAD_DEBUG
  fprintf(stdout, "%s: reading directory %s\n", __FUNCTION__, plugin_path);
  fflush(stdout);
#endif

  while ((ent = readdir(dir)) != NULL)
  {
    if(!kaapi_offload_check_plugin_name(ent->d_name))
      continue;
    if(strlen(plugin_path) + 1 + strlen(ent->d_name) >= PATH_MAX)
      continue;

    strcpy(plugin_name, plugin_path);
    strcat(plugin_name, "/");
    strcat(plugin_name, ent->d_name);

#if _OFFLOAD_DEBUG
    fprintf(stdout, "%s: found %s\n", __FUNCTION__, plugin_name);
    fflush(stdout);
#endif
    kaapi_driver_t* current = malloc(sizeof(kaapi_driver_t));
    if (!kaapi_offload_load_plugin(current, plugin_name))
    {
      free(current);
      continue;
    }  

    /* Can I load this device ? */
    if (kaapi_offload_plugin_filter(current, plugin_filter))
    {
      kaapi_offload_config_devices(current);
#if _OFFLOAD_DEBUG
      fprintf(stdout, "%s: plugin %s configured\n", __FUNCTION__, plugin_name);
      fflush(stdout);
#endif
      current->next = kaapi_list_drivers;
      kaapi_list_drivers = current;
      unsigned int type = current->f_get_type();
      kaapi_assert( type < KAAPI_PROC_TYPE_MAX );
      kaapi_drivers_bytype[type] = current;
    }
    else {
      free(current);
    }
  }

  closedir(dir);
return_label:
  KAAPI_OFFLOAD_INIT_TRACE_OUT
  return err;
}

#else // no KAAPI_USE_DYNLOADER

static int
kaapi_offload_find_plugins(void)
{
  int err = 0;
  KAAPI_OFFLOAD_INIT_TRACE_IN
  kaapi_driver_t* current;

#if KAAPI_USE_HOST_PLUGIN
{ /* should never return error */
  current = malloc(sizeof(kaapi_driver_t));
  memset(current, 0, sizeof(*current));
  extern int KAAPI_PLUGIN_ENTRYPOINT(get_host_driver)(kaapi_driver_t* driver);
  err = KAAPI_PLUGIN_ENTRYPOINT(get_host_driver)(current);
  if (err !=0) {
    free(current);
    return err;
  }
  current->name = "HOST";
  current->handle = 0;
  KAAPI_ATOMIC_WRITE(&current->ndevices, 0);
  KAAPI_ATOMIC_WRITE(&current->ndevices_commit, 0);
  current->next = kaapi_list_drivers;
  kaapi_list_drivers = current;
  unsigned int type = current->f_get_type();
  kaapi_assert( type < KAAPI_PROC_TYPE_MAX );
  kaapi_drivers_bytype[type] = current;
  KAAPI_OFFLOAD_INIT_TRACE_MSG("Driver 'host' loaded @:%x\n",current);
  //kaapi_offload_config_devices(current);
}
#endif
#if KAAPI_USE_CUDA
{
  current = malloc(sizeof(kaapi_driver_t));
  memset(current, 0, sizeof(*current));
  /* export symbol */
  extern int KAAPI_PLUGIN_ENTRYPOINT(get_cuda_driver)(kaapi_driver_t* driver);
  err = KAAPI_PLUGIN_ENTRYPOINT(get_cuda_driver)(current);
  if (err !=0) {
    free(current);
    return err;
  }
  current->name = "CUDA";
  current->handle = 0;
  KAAPI_ATOMIC_WRITE(&current->ndevices, 0);
  KAAPI_ATOMIC_WRITE(&current->ndevices_commit, 0);
  current->next = kaapi_list_drivers;
  kaapi_list_drivers = current;
  unsigned int type = current->f_get_type();
  kaapi_assert( type < KAAPI_PROC_TYPE_MAX );
  kaapi_drivers_bytype[type] = current;
  //kaapi_offload_config_devices(current);
  KAAPI_OFFLOAD_INIT_TRACE_MSG("Driver 'CUDA' loaded @:%x\n",current);
}
#elif KAAPI_USE_HIP
{
  current = malloc(sizeof(kaapi_driver_t));
  memset(current, 0, sizeof(*current));
  extern int KAAPI_PLUGIN_ENTRYPOINT(get_hip_driver)(kaapi_driver_t* driver);
  err = KAAPI_PLUGIN_ENTRYPOINT(get_hip_driver)(current);
  if (err !=0) {
    free(current);
    return err;
  }
  current->name = "HIP";
  current->handle = 0;
  KAAPI_ATOMIC_WRITE(&current->ndevices, 0);
  KAAPI_ATOMIC_WRITE(&current->ndevices_commit, 0);
  current->next = kaapi_list_drivers;
  kaapi_list_drivers = current;
  unsigned int type = current->f_get_type();
  kaapi_assert( type < KAAPI_PROC_TYPE_MAX );
  kaapi_drivers_bytype[type] = current;
  //kaapi_offload_config_devices(current);
  KAAPI_OFFLOAD_INIT_TRACE_MSG("Driver 'HIP' loaded @:%x\n",current);
}
#endif

  KAAPI_OFFLOAD_INIT_TRACE_OUT
  return err;
}

#endif


/*
*/
unsigned int kaapi_offload_get_num_devices(void)
{
  return kaapi_offload_num_devices;
}

/*
*/
unsigned int kaapi_offload_ndevices(void)
{
  int err = kaapi_offload_init(0);
  if (err !=0) return 0;

  unsigned int ndevices = 0;
  /* */
  kaapi_driver_t* current = kaapi_list_drivers;
  while (current !=0)
  {
    if (current->f_get_type() != KAAPI_PROC_TYPE_HOST)
      ndevices += current->f_get_ndevices();
    current = current->next;
  }
  return ndevices;
}


/*
*/
int kaapi_offload_properties( struct kaapi_dev_prop_t* prop )
{
  if (prop ==0) return EINVAL;

  /* initialize the field */
  prop->arch = KAAPI_ARCH_UNKNOWN;
  prop->has_unified = 0;
  prop->device_count = 0;

  /* Get all the drivers installed */
  int err = kaapi_offload_init(0);
  if (err !=0) return err;

  unsigned int ndevices = 0;

  /* */
  int arch = KAAPI_ARCH_UNDEF;
  int has_unified = 0;
  kaapi_driver_t* current = kaapi_list_drivers;
  while (current !=0)
  {
    int ndevice_per_driver = 0;
    if (current->f_get_type() != KAAPI_PROC_TYPE_HOST)
    {
      int ndevices_per_driver = current->f_get_ndevices();
      /* get_devices_info accumulate value in has_unified and arch as it is
         described in the documentation in kaapi.h for kaapi_offload_properties.
      */
      current->f_get_devices_info( &arch, &has_unified );
      ndevices += ndevices_per_driver;
    }
    current = current->next;
  }

#if !defined(KAAPI_UNIFIED)
  /* we let the runtime to determine uvm and arch and then reset it if KAAPI_UNFIED not defined */
  prop->has_unified = 0;
#else
  prop->has_unified = has_unified;
#endif

  prop->arch = arch;
  prop->device_count = ndevices;
  return 0;
}


/* Return 1 iff hardware can be used with UVM
*/
int kaapi_offload_get_unified_capacity(void)
{
  struct kaapi_dev_prop_t prop;
  int err = kaapi_offload_properties( &prop );
  if ((err==0) && (prop.has_unified & 0x1))
    return 1;
  return 0;
}


/*
*/
int kaapi_offload_force_set_unified(void)
{
  if (kaapi_offload_get_unified_capacity() !=0)
  {
    kaapi_default_param.use_unified = 1;
    return 0;
  }
  kaapi_default_param.use_unified = 0;
  return EINVAL;
}



/* This function is  make all communications progress through all the stream.
   A a thread or a set of threads management communication progress for the device, this
   function becomes not necessary.
   This function must be called by the agregation protocol through call
   to kaapi_place_internalop for instance.
*/
int kaapi_offload_poll_device( kaapi_device_t* device)
{
#ifdef KAAPI_NVTX
  nvtxRangePushA( __func__ );
  //nvtxRangePop();
#endif
  int err =0;
  kaapi_assert_debug( kaapi_offload_self_device() == device );

  if (device->use_unified ==0)
  {
#if KAAPI_USE_STREAM_D2D
    err = kaapi_offload_stream_process_instruction(&device->stream, KAAPI_IO_STREAM_D2D);
    kaapi_assert_debug( (err == 0) || (err == EINPROGRESS));
#endif
    err = kaapi_offload_stream_process_instruction(&device->stream, KAAPI_IO_STREAM_H2D);
    kaapi_assert_debug( (err == 0) || (err == EINPROGRESS));

    err = kaapi_offload_stream_process_instruction( &device->stream, KAAPI_IO_STREAM_D2H );
    kaapi_assert_debug( (err == 0) || (err == EINPROGRESS));
  } // device->use_unified ==0

  err = kaapi_offload_stream_process_instruction( &device->stream, KAAPI_IO_STREAM_KERN );
  kaapi_assert_debug( (err == 0) || (err == EINPROGRESS));

  err = kaapi_offload_test_stream(&device->stream, KAAPI_IO_STREAM_KERN);
  kaapi_assert_debug( (err == 0) || (err == EINPROGRESS));

#if KAAPI_USE_STREAM_D2D
  err = kaapi_offload_test_stream(&device->stream, KAAPI_IO_STREAM_D2D);
  kaapi_assert_debug( (err == 0) || (err == EINPROGRESS));
#endif
  err = kaapi_offload_test_stream(&device->stream, KAAPI_IO_STREAM_H2D);
  kaapi_assert_debug( (err == 0) || (err == EINPROGRESS));

  err = kaapi_offload_test_stream( &device->stream, KAAPI_IO_STREAM_D2H );
  kaapi_assert_debug( (err == 0) || (err == EINPROGRESS));

#ifdef KAAPI_NVTX
  //nvtxRangePushA( __func__ );
  nvtxRangePop();
#endif
  return err;
}


/* Pool for all devices.
*/
int kaapi_offload_poll_devices(void)
{
  int err, i;
  for (i=0; i<kaapi_offload_num_devices; ++i)
  {
    kaapi_device_t* device = kaapi_offload_device(i);
    err = kaapi_offload_poll_device( device );
    if ((err !=0) && (err !=EINPROGRESS)) return err;
  }
  return 0;
}


/* Return 0 in case of success, else return an error.
*/
static int kaapi_offload_init_called = 0;
static int kaapi_offload_init_error = 0;
int kaapi_offload_init(int flag)
{
  KAAPI_OFFLOAD_INIT_TRACE_IN
  if (kaapi_offload_init_called ==0)
  {
    kaapi_offload_init_called = 1;

    /* global vars. init */
    memset(kaapi_drivers_bytype, 0, sizeof(kaapi_drivers_bytype));
  
    /* load device plugins and functions 
       The driver starts a thread to initialize/commit the device.
    */
    kaapi_offload_init_error = kaapi_offload_find_plugins();
  }
  KAAPI_OFFLOAD_INIT_TRACE_OUT
  return kaapi_offload_init_error;
}


/*
*/
int kaapi_offload_start(void)
{
  if (kaapi_offload_init_error !=0) return kaapi_offload_init_error;
  
  KAAPI_OFFLOAD_INIT_TRACE_IN
#if _OFFLOAD_DEBUG
  fprintf(stdout, "%s: #devices = %i\n", __FUNCTION__, kaapi_offload_num_devices );
  fflush(stdout);
#endif
  /* configure all devices from all driver */
  /* force creation / configuration of HOST driver first */
  kaapi_offload_config_devices(kaapi_drivers_bytype[KAAPI_PROC_TYPE_HOST]);
#if KAAPI_USE_CUDA
  kaapi_offload_config_devices(kaapi_drivers_bytype[KAAPI_PROC_TYPE_CUDA]);
#elif KAAPI_USE_HIP
  kaapi_offload_config_devices(kaapi_drivers_bytype[KAAPI_PROC_TYPE_HIP]);
#endif


  /* wait all threads per driver */
  kaapi_driver_t* driver;

#if KAAPI_USE_CUDA
{
  driver = kaapi_drivers_bytype[KAAPI_PROC_TYPE_CUDA];
  int ndevices = driver->f_get_number();
  while (KAAPI_ATOMIC_READ(&driver->ndevices_commit) < ndevices)
    kaapi_slowdown_cpu();
}
#elif KAAPI_USE_HIP
{
  driver = kaapi_drivers_bytype[KAAPI_PROC_TYPE_HIP];
  int ndevices = driver->f_get_number();
  while (KAAPI_ATOMIC_READ(&driver->ndevices_commit) < ndevices)
    kaapi_slowdown_cpu();
}
#endif

  KAAPI_OFFLOAD_INIT_TRACE_OUT
  return 0;
}


/*
*/
int kaapi_offload_free_memory(void)
{
  KAAPI_OFFLOAD_TRACE_IN

  if (kaapi_offload_num_devices > 0)
  {
    int i;
    for(i = 0; i < kaapi_offload_num_devices; i++)
      kaapi_offload_device_free_memory(kaapi_offload_devices[i]);
  }
  KAAPI_OFFLOAD_TRACE_OUT
  return 0;
}


/*
*/
int kaapi_offload_finalize(void)
{
  if (kaapi_offload_init_error !=0) return kaapi_offload_init_error;
  
  KAAPI_OFFLOAD_INIT_TRACE_IN
  if (kaapi_offload_num_devices > 0)
  {
    int i;
    for(i = 0; i < kaapi_offload_num_devices; i++)
      kaapi_offload_device_stop(kaapi_offload_devices[i]);
    for(i = 0; i < kaapi_offload_num_devices; i++)
    {
      int err = pthread_join(kaapi_offload_devices[i]->tid, 0);
      kaapi_assert(err ==0);
      kaapi_offload_device_finalize(kaapi_offload_devices[i]);
    }
    free(kaapi_offload_devices);
    kaapi_offload_devices = 0;
    kaapi_offload_num_devices = 0;
  }

  /* */
  while (kaapi_list_drivers !=0)
  {
#if KAAPI_USE_PERFCOUNTER
    /* do not print stats for virtual device cpu */
    if ((kaapi_default_param.verbose>0) && (kaapi_list_drivers->f_get_type() != KAAPI_PROC_TYPE_CPU))
    {
      printf("Resume for driver: %s\n", kaapi_list_drivers->name );
      printf("\tTASK: %u\n", kaapi_list_drivers->cnt_task );
      printf("\tWORK: %g (cpu s), %g (gpu s)\n", kaapi_list_drivers->sum_cpudelay, kaapi_list_drivers->sum_gpudelay );
      printf("\tMEM : %lu, %lu\n", kaapi_list_drivers->size_alloc, kaapi_list_drivers->size_free);
      printf("\tH2D : %li, %li\n", COUNTER_CNT_H2D(kaapi_list_drivers), COUNTER_SIZE_H2D(kaapi_list_drivers));
      printf("\tD2H : %li, %li\n", COUNTER_CNT_D2H(kaapi_list_drivers), COUNTER_SIZE_D2H(kaapi_list_drivers));
      printf("\tD2D : %li, %li\n", COUNTER_CNT_D2D(kaapi_list_drivers), COUNTER_SIZE_D2D(kaapi_list_drivers));
      printf("\tCOM : %g MB, %g s\n", kaapi_list_drivers->size_com*1.0/(1024.0*1024.0), kaapi_list_drivers->sum_comdelay);
      printf("\tABWD: %g MB/s\n", kaapi_list_drivers->sum_bwd/kaapi_list_drivers->cnt_com /(1024.0*1024.0));
    }
#endif

    kaapi_driver_t* next_driver = kaapi_list_drivers->next;
    kaapi_list_drivers->f_finalize();
#if KAAPI_USE_DYNLOADER
    if (kaapi_list_drivers->handle != NULL)
      dlclose(kaapi_list_drivers->handle);
#endif
    free(kaapi_list_drivers);
    kaapi_list_drivers = next_driver;
  }
  memset(kaapi_drivers_bytype, 0, sizeof(kaapi_drivers_bytype));
  kaapi_offload_init_called = 0;

  KAAPI_OFFLOAD_INIT_TRACE_OUT
  return 0;
}

/*
*/
kaapi_driver_t* kaapi_offload_driver_bytype( unsigned int type )
{
  if (type >=KAAPI_PROC_TYPE_MAX) return 0;
  return kaapi_drivers_bytype[type];
}
