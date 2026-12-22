// sillyCUDA: OpenMP's serial "stub routines" (OpenMP spec, appendix "Stub
// Implementation for the OpenMP Runtime Library"). sillynvcc uses these when
// -fopenmp is requested but Homebrew's libomp isn't installed: pragmas are
// ignored and the program runs as one thread, which the spec allows.
// _OPENMP stays undefined, as for any compile without OpenMP.
#pragma once
#include <sys/time.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum omp_sched_t { omp_sched_static = 1, omp_sched_dynamic = 2, omp_sched_guided = 3, omp_sched_auto = 4 } omp_sched_t;
typedef struct { int owner; } omp_lock_t;
typedef struct { int owner, count; } omp_nest_lock_t;

static inline void omp_set_num_threads(int n) { (void)n; }
static inline int omp_get_num_threads(void) { return 1; }
static inline int omp_get_max_threads(void) { return 1; }
static inline int omp_get_thread_num(void) { return 0; }
static inline int omp_get_num_procs(void) { return 1; }
static inline int omp_in_parallel(void) { return 0; }
static inline void omp_set_dynamic(int d) { (void)d; }
static inline int omp_get_dynamic(void) { return 0; }
static inline void omp_set_nested(int n) { (void)n; }
static inline int omp_get_nested(void) { return 0; }
static inline void omp_set_schedule(omp_sched_t k, int c) { (void)k; (void)c; }
static inline void omp_get_schedule(omp_sched_t* k, int* c) { *k = omp_sched_static; *c = 0; }
static inline int omp_get_thread_limit(void) { return 1; }
static inline void omp_set_max_active_levels(int n) { (void)n; }
static inline int omp_get_max_active_levels(void) { return 0; }
static inline int omp_get_level(void) { return 0; }
static inline int omp_get_active_level(void) { return 0; }
static inline int omp_get_ancestor_thread_num(int level) { return level == 0 ? 0 : -1; }
static inline int omp_get_team_size(int level) { return level == 0 ? 1 : -1; }
static inline int omp_in_final(void) { return 1; }

static inline void omp_init_lock(omp_lock_t* l) { l->owner = 0; }
static inline void omp_destroy_lock(omp_lock_t* l) { l->owner = 0; }
static inline void omp_set_lock(omp_lock_t* l) { l->owner = 1; }  // one thread: never contended
static inline void omp_unset_lock(omp_lock_t* l) { l->owner = 0; }
static inline int omp_test_lock(omp_lock_t* l) { return l->owner ? 0 : (l->owner = 1); }
static inline void omp_init_nest_lock(omp_nest_lock_t* l) { l->owner = l->count = 0; }
static inline void omp_destroy_nest_lock(omp_nest_lock_t* l) { l->owner = l->count = 0; }
static inline void omp_set_nest_lock(omp_nest_lock_t* l) { l->owner = 1; l->count++; }
static inline void omp_unset_nest_lock(omp_nest_lock_t* l) { if (--l->count == 0) l->owner = 0; }
static inline int omp_test_nest_lock(omp_nest_lock_t* l) { l->owner = 1; return ++l->count; }

static inline double omp_get_wtime(void) {
    struct timeval t;
    gettimeofday(&t, 0);
    return t.tv_sec + t.tv_usec * 1e-6;
}
static inline double omp_get_wtick(void) { return 1e-6; }

#ifdef __cplusplus
}
#endif
