/* SPDX-License-Identifier: AGPL-3.0-only */
/* Copied into every kernel rhoc builds; the output exception in NOTICE
 * leaves those kernels under whatever terms their author chooses. */
/* The runtime a ρ kernel is linked with: a pool of threads that a sweep is
 * split across. One cell is one expression, so a sweep has no order and any
 * part of it can run on any thread; the only decision is how many parts.
 *
 * The pool is made on the first sweep, with RHO_THREADS threads when that is
 * set, else the count the kernel was compiled with, else one per online CPU.
 * Workers spin briefly for the next sweep and then sleep, so a kernel that is
 * called in a tight loop pays no wake-up and one that is idle costs nothing.
 * A sweep shorter than the grain — what the kernel was compiled with, 16384
 * cells unless said otherwise, or RHO_GRAIN — runs on the caller alone.
 *
 * Two calls of a kernel may run at once, from two threads of the caller:
 * each hands its parts its own table of pointers (`ctx`), a sweep on the
 * caller alone touches nothing shared, a sweep split across the pool takes
 * the pool for itself until it is done, and the scratch kept between calls
 * is held by one call at a time.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Scratch a kernel keeps between calls: an intermediate no caller asked for,
 * a fold's lines, a loop's next grid. Its size is fixed by the shapes at
 * compile time, so it is made on first use and kept until the library
 * unloads; a call then pays no page faults for memory it only borrows,
 * which cost more than the sweeps did at a million cells. */
/* Zero memory in a way the compiler may not drop as a dead store: the
 * empty asm claims to read the bytes after the memset. */
static void rt_wipe(void *p, unsigned long n) {
    memset(p, 0, n);
    __asm__ __volatile__("" : : "r"(p) : "memory");
}

/* Two calls at once must not share it. Every entrypoint says when a call
 * starts and ends, on the caller's thread; the call that finds the kept
 * scratch free holds it until it ends, and a call that overlaps it gets
 * scratch of its own, wiped and freed when it ends. A call alone, the usual
 * case, pays one exchange. */
struct rt_fresh {
    struct rt_fresh *next;
    unsigned long bytes;
};
static int rt_keep_busy;
static _Thread_local long rt_call_depth;
static _Thread_local int rt_call_owns;
static _Thread_local struct rt_fresh *rt_call_fresh;
void rho_rt_call_enter(void) {
    if (rt_call_depth++ > 0) return;
    int expected = 0;
    rt_call_owns = __atomic_compare_exchange_n(&rt_keep_busy, &expected, 1, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED);
    rt_call_fresh = 0;
}
void rho_rt_call_leave(void) {
    if (--rt_call_depth > 0) return;
    if (rt_call_owns) {
        rt_call_owns = 0;
        __atomic_store_n(&rt_keep_busy, 0, __ATOMIC_RELEASE);
    }
    while (rt_call_fresh != 0) {
        struct rt_fresh *f = rt_call_fresh;
        rt_call_fresh = f->next;
        rt_wipe(f, sizeof *f + f->bytes);
        free(f);
    }
}

#define RT_MAX_SCRATCH 4096
static void *rt_scratch[RT_MAX_SCRATCH];
static unsigned long rt_scratch_bytes[RT_MAX_SCRATCH];
static long rt_scratch_count;
void *rho_rt_scratch(void **slot, unsigned long bytes) {
    if (rt_call_depth > 0 && !rt_call_owns) {
        /* The header is 16 bytes, so the cells keep malloc's alignment. */
        struct rt_fresh *f = malloc(sizeof *f + bytes);
        if (f == 0) {
            fputs("rho kernel: out of memory for its scratch\n", stderr);
            abort();
        }
        f->bytes = bytes;
        f->next = rt_call_fresh;
        rt_call_fresh = f;
        return f + 1;
    }
    void *kept = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (kept != 0) return kept;
    /* Two first calls at once each allocate, and the one that loses the
     * exchange frees its own: the slot is set once. Out of memory there is
     * nowhere for the sweep to write, so the process stops with a reason
     * rather than writing through a null pointer. */
    void *fresh = malloc(bytes);
    if (fresh == 0) {
        fputs("rho kernel: out of memory for its scratch\n", stderr);
        abort();
    }
    void *expected = 0;
    if (!__atomic_compare_exchange_n(slot, &expected, fresh, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        free(fresh);
        return expected;
    }
    long at = __atomic_fetch_add(&rt_scratch_count, 1, __ATOMIC_ACQ_REL);
    if (at < RT_MAX_SCRATCH) {
        rt_scratch[at] = fresh;
        rt_scratch_bytes[at] = bytes;
    }
    return fresh;
}
static void rt_free_scratch(void) {
    long kept = rt_scratch_count < RT_MAX_SCRATCH ? rt_scratch_count : RT_MAX_SCRATCH;
    for (long i = 0; i < kept; i++) free(rt_scratch[i]);
    rt_scratch_count = 0;
}

/* Overwrite `bytes` of the stack below the caller: the frames a kernel's
 * entrypoint used, when this is reached at the same depth. */
__attribute__((noinline)) static void rt_burn_stack(unsigned long bytes) {
    void *p = __builtin_alloca(bytes);
    rt_wipe(p, bytes);
}

/* rho_kernel_zeroize: every byte of kept scratch, then the stack. The
 * scratch stays allocated, so the next call needs no new pages. */
void rho_rt_zeroize(unsigned long stack_bytes) {
    long kept = rt_scratch_count < RT_MAX_SCRATCH ? rt_scratch_count : RT_MAX_SCRATCH;
    for (long i = 0; i < kept; i++) rt_wipe(rt_scratch[i], rt_scratch_bytes[i]);
    rt_burn_stack(stack_bytes);
}

/* The floating-point control a kernel computes under. A kernel linked into
 * a program inherits whatever that program left in the control register: a
 * program built with -ffast-math flushes subnormals to zero from its first
 * instruction, another may have changed the rounding or asked for a signal
 * on an invalid operation. Under any of those the kernel's bits are no
 * longer the interpreter's, or it dies making a NaN it was asked to make.
 *
 * So every entrypoint saves the control, sets the default — round to
 * nearest, subnormals kept, every exception masked — runs, and puts the
 * caller's control back. The register is read first and written only when
 * it is not already the default, since a write to it stops the pipeline on
 * some cores and the usual caller has never touched it.
 *
 * The exception flags are not part of this: a flag the caller had raised
 * stays raised, and whether the kernel adds its own is not specified (most
 * of a sweep runs on other threads, whose flags the caller never sees). */
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
/* MXCSR: denormals-are-zero, the six masks, the rounding mode, flush-to-zero;
 * the low six bits are the flags. */
#define RT_FP_CONTROL 0xffc0u
#define RT_FP_DEFAULT 0x1f80u
unsigned long rho_rt_fp_enter(void) {
    unsigned int was = _mm_getcsr();
    if ((was & RT_FP_CONTROL) != RT_FP_DEFAULT) _mm_setcsr((was & ~RT_FP_CONTROL) | RT_FP_DEFAULT);
    return was;
}
void rho_rt_fp_leave(unsigned long was) {
    if (((unsigned int)was & RT_FP_CONTROL) != RT_FP_DEFAULT)
        _mm_setcsr((_mm_getcsr() & ~RT_FP_CONTROL) | ((unsigned int)was & RT_FP_CONTROL));
}
#elif defined(__aarch64__)
/* FPCR is control alone (the flags are in FPSR), and its default is zero. */
unsigned long rho_rt_fp_enter(void) {
    unsigned long was;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(was));
    if (was != 0) {
        unsigned long zero = 0;
        __asm__ __volatile__("msr fpcr, %0" : : "r"(zero));
    }
    return was;
}
void rho_rt_fp_leave(unsigned long was) {
    if (was != 0) __asm__ __volatile__("msr fpcr, %0" : : "r"(was));
}
#else
unsigned long rho_rt_fp_enter(void) { return 0; }
void rho_rt_fp_leave(unsigned long was) { (void)was; }
#endif

#if defined(_WIN32)

typedef void (*rho_part_fn)(long lo, long hi, long part, void *ctx);
static _Thread_local long rt_parts = 1;
void rho_rt_run(rho_part_fn fn, void *ctx, long n, long threads, long grain) {
    (void)threads;
    (void)grain;
    rt_parts = 1;
    if (n > 0) fn(0, n, 0, ctx);
}
long rho_rt_parts(void) { return rt_parts; }

#else

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <unistd.h>

typedef void (*rho_part_fn)(long lo, long hi, long part, void *ctx);

#define RT_MAX_THREADS 256
#define RT_SPINS 50000

static atomic_long rt_threads;   /* 0 until the count is settled */
static long rt_grain = 16384;    /* written before rt_threads is */
static pthread_mutex_t rt_settle_mu = PTHREAD_MUTEX_INITIALIZER;
/* Held by the caller whose sweep is on the pool, from publishing it until
 * every part is done: the pool runs one sweep at a time. */
static pthread_mutex_t rt_run_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_t rt_workers[RT_MAX_THREADS];
static long rt_made;             /* workers running */
static atomic_int rt_quit;       /* set when the kernel is being unloaded */
static pthread_mutex_t rt_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t rt_cv = PTHREAD_COND_INITIALIZER;
/* The sweep being run, published as one word so that a worker's view of it
 * is consistent: generation << 32 | parts << 16 | next part to take. A
 * worker that read an older generation finds its tag gone and takes nothing;
 * one that read this generation cannot take a part past this generation's
 * count. What the word does not carry is written before it is published and
 * not touched again until every part of it has finished. */
static atomic_ulong rt_word;
static atomic_long rt_gen;       /* what sleeping workers wait on */
static atomic_long rt_remaining; /* parts of the current sweep not yet done */
static rho_part_fn rt_fn;
static void *rt_ctx;
static long rt_n, rt_chunk;
/* How many parts the calling thread's last run was split into. */
static _Thread_local long rt_parts;

static void rt_take_parts(unsigned long gen) {
    for (;;) {
        unsigned long w = atomic_load_explicit(&rt_word, memory_order_acquire);
        if ((w >> 32) != gen) return;
        unsigned long parts = (w >> 16) & 0xffff;
        unsigned long next = w & 0xffff;
        if (next >= parts) return;
        if (!atomic_compare_exchange_weak_explicit(&rt_word, &w, w + 1,
                                                   memory_order_acq_rel,
                                                   memory_order_acquire))
            continue;
        long p = (long)next;
        long lo = p * rt_chunk;
        long hi = lo + rt_chunk;
        if (hi > rt_n) hi = rt_n;
        if (lo < hi) rt_fn(lo, hi, p, rt_ctx);
        atomic_fetch_sub_explicit(&rt_remaining, 1, memory_order_acq_rel);
    }
}

static void *rt_worker(void *arg) {
    (void)arg;
    /* A worker is made inside a call, after the control is set, and a new
     * thread starts with its maker's; said again here so that it does not
     * rest on that. */
    (void)rho_rt_fp_enter();
    long seen = 0;
    for (;;) {
        long g;
        int spins = 0;
        while ((g = atomic_load_explicit(&rt_gen, memory_order_acquire)) == seen) {
            if (atomic_load_explicit(&rt_quit, memory_order_acquire)) return 0;
            if (++spins < RT_SPINS) {
                sched_yield();
                continue;
            }
            pthread_mutex_lock(&rt_mu);
            while (atomic_load_explicit(&rt_gen, memory_order_acquire) == seen &&
                   !atomic_load_explicit(&rt_quit, memory_order_acquire))
                pthread_cond_wait(&rt_cv, &rt_mu);
            pthread_mutex_unlock(&rt_mu);
        }
        seen = g;
        rt_take_parts((unsigned long)g);
    }
    return 0;
}

/* The kernel is being unloaded (or the process is ending): no worker may
 * outlive its code. Wake them all, tell them to leave, and wait. */
__attribute__((destructor)) static void rt_stop(void) {
    if (rt_made > 0) {
        pthread_mutex_lock(&rt_mu);
        atomic_store_explicit(&rt_quit, 1, memory_order_release);
        pthread_cond_broadcast(&rt_cv);
        pthread_mutex_unlock(&rt_mu);
        for (long i = 0; i < rt_made; i++) pthread_join(rt_workers[i], 0);
        rt_made = 0;
    }
    rt_free_scratch();
}

static long rt_env(const char *name, long fallback) {
    const char *s = getenv(name);
    if (!s || !*s) return fallback;
    long v = strtol(s, 0, 10);
    return v > 0 ? v : fallback;
}

/* Settle how many threads to use, once; the workers are made when first
 * needed. */
static long rt_settle(long compiled, long grain) {
    pthread_mutex_lock(&rt_settle_mu);
    long n = atomic_load_explicit(&rt_threads, memory_order_acquire);
    if (n == 0) {
        n = rt_env("RHO_THREADS", compiled);
        if (n <= 0) n = sysconf(_SC_NPROCESSORS_ONLN);
        if (n <= 0) n = 1;
        if (n > RT_MAX_THREADS) n = RT_MAX_THREADS;
        rt_grain = rt_env("RHO_GRAIN", grain > 0 ? grain : rt_grain);
        atomic_store_explicit(&rt_threads, n, memory_order_release);
    }
    pthread_mutex_unlock(&rt_settle_mu);
    return n;
}

/* Under rt_run_mu. */
static void rt_start(void) {
    long want = atomic_load_explicit(&rt_threads, memory_order_acquire);
    for (long i = 1; i < want; i++) {
        if (pthread_create(&rt_workers[rt_made], 0, rt_worker, 0) != 0) break;
        rt_made++;
    }
    /* as many as could be made */
    atomic_store_explicit(&rt_threads, rt_made + 1, memory_order_release);
}

/* Run fn over [0, n) in parts, on the pool and the calling thread, each
 * part given ctx, the calling kernel's table. Returns when every part has
 * finished. */
void rho_rt_run(rho_part_fn fn, void *ctx, long n, long threads, long grain) {
    if (n <= 0) {
        rt_parts = 0;
        return;
    }
    long th = atomic_load_explicit(&rt_threads, memory_order_acquire);
    if (th == 0) th = rt_settle(threads, grain);
    if (th == 1 || n < rt_grain) {
        rt_parts = 1;
        fn(0, n, 0, ctx);
        return;
    }
    pthread_mutex_lock(&rt_run_mu);
    if (rt_made == 0) rt_start();
    th = atomic_load_explicit(&rt_threads, memory_order_acquire);
    if (th == 1) {
        pthread_mutex_unlock(&rt_run_mu);
        rt_parts = 1;
        fn(0, n, 0, ctx);
        return;
    }
    /* Parts of a whole number of 64-cell lines: a boundary that is a
     * multiple of the vector width keeps most of every part in its body. */
    long chunk = (n + th - 1) / th;
    chunk = (chunk + 63) & ~63L;
    long parts = (n + chunk - 1) / chunk;
    rt_fn = fn;
    rt_ctx = ctx;
    rt_n = n;
    rt_chunk = chunk;
    rt_parts = parts;
    unsigned long gen = (unsigned long)atomic_load_explicit(&rt_gen, memory_order_relaxed) + 1;
    atomic_store_explicit(&rt_remaining, parts, memory_order_release);
    atomic_store_explicit(&rt_word, (gen << 32) | ((unsigned long)parts << 16),
                          memory_order_release);
    pthread_mutex_lock(&rt_mu);
    atomic_store_explicit(&rt_gen, (long)gen, memory_order_release);
    pthread_cond_broadcast(&rt_cv);
    pthread_mutex_unlock(&rt_mu);
    rt_take_parts(gen);
    while (atomic_load_explicit(&rt_remaining, memory_order_acquire) != 0)
        sched_yield();
    pthread_mutex_unlock(&rt_run_mu);
}

/* How many parts the calling thread's last run was split into: the partial
 * results a sweep left behind are indexed by part. */
long rho_rt_parts(void) { return rt_parts; }

#endif

/* Grade: for every line of a space along one axis, the positions that put
 * the line in order, written where the line's cells are. `outer` lines
 * before the axis, `extent` along it, `inner` cells between two of its
 * neighbours. The order is the one ast::grade_order names: numbers by
 * value, -0 equal to +0, a NaN after every number whichever way, two NaNs
 * equal. Every sort here is stable, so the positions are the ones every
 * stable sort gives — the interpreter's.
 *
 * A short line is merge-sorted by comparing its cells. A long one is
 * sorted by key: each cell becomes an unsigned integer whose order is the
 * grade's (the sign bit flipped for a positive number, every bit for a
 * negative one, -0 taken as +0, the order reversed for a falling grade, and
 * every NaN the largest key of all), and the keys, each with its position,
 * are radix-sorted eleven bits at a time from the lowest, which keeps equal
 * keys in their order. The counts for every digit come from one read of the
 * line, and a digit every key shares is skipped. */
#define RHO_GRADE_RADIX_FROM 64
#define RHO_GRADE_DIGIT 11
#define RHO_GRADE_BUCKETS (1 << RHO_GRADE_DIGIT)
#define RHO_GRADE(NAME, T, U, BITS)                                                \
static int NAME##_before(T x, T y, int down) {                                     \
    int nx = x != x, ny = y != y;                                                  \
    if (nx) return 0;                                                              \
    if (ny) return 1;                                                              \
    return down ? (x > y) : (x < y);                                               \
}                                                                                  \
static U NAME##_key(T x, int down) {                                               \
    if (x != x) return (U)~(U)0;                                                   \
    if (x == 0) x = 0;                                                             \
    U bits;                                                                        \
    memcpy(&bits, &x, sizeof bits);                                                \
    U top = (U)1 << (BITS - 1);                                                    \
    U key = (bits & top) ? (U)~bits : (U)(bits ^ top);                             \
    return down ? (U)~key : key;                                                   \
}                                                                                  \
typedef struct { U key; long at; } NAME##_pair;                                    \
enum { NAME##_passes = (BITS + RHO_GRADE_DIGIT - 1) / RHO_GRADE_DIGIT };           \
void NAME(const T *src, T *dst, long outer, long extent, long inner, int down) {   \
    if (extent <= 0) return;                                                       \
    int radix = extent >= RHO_GRADE_RADIX_FROM;                                    \
    long *order = radix ? 0 : malloc(sizeof(long) * (size_t)extent * 2);           \
    T *line = radix ? 0 : malloc(sizeof(T) * (size_t)extent);                      \
    NAME##_pair *pairs = radix                                                     \
        ? malloc(sizeof(NAME##_pair) * (size_t)extent * 2) : 0;                    \
    long (*count)[RHO_GRADE_BUCKETS] = radix                                       \
        ? malloc(sizeof(long) * RHO_GRADE_BUCKETS * NAME##_passes) : 0;            \
    if (radix ? (pairs == 0 || count == 0) : (order == 0 || line == 0)) {          \
        fprintf(stderr, "rho: out of memory for a grade of %ld cells\n", extent);  \
        abort();                                                                   \
    }                                                                              \
    for (long o = 0; o < outer; o++) {                                             \
        for (long t = 0; t < inner; t++) {                                         \
            long base = o * extent * inner + t;                                    \
            if (radix) {                                                           \
                NAME##_pair *from = pairs, *to = pairs + extent;                   \
                memset(count, 0, sizeof(long) * RHO_GRADE_BUCKETS * NAME##_passes); \
                for (long k = 0; k < extent; k++) {                                \
                    U key = NAME##_key(src[base + k * inner], down);               \
                    from[k].key = key;                                             \
                    from[k].at = k;                                                \
                    for (int p = 0; p < NAME##_passes; p++)                        \
                        count[p][(key >> (p * RHO_GRADE_DIGIT)) & (RHO_GRADE_BUCKETS - 1)]++; \
                }                                                                  \
                for (int p = 0; p < NAME##_passes; p++) {                          \
                    int shift = p * RHO_GRADE_DIGIT;                               \
                    long *c = count[p];                                            \
                    /* a digit every key shares moves nothing */                  \
                    if (c[(from[0].key >> shift) & (RHO_GRADE_BUCKETS - 1)] == extent) \
                        continue;                                                  \
                    long sum = 0;                                                  \
                    for (int b = 0; b < RHO_GRADE_BUCKETS; b++) {                  \
                        long n = c[b];                                             \
                        c[b] = sum;                                                \
                        sum += n;                                                  \
                    }                                                              \
                    for (long k = 0; k < extent; k++) {                            \
                        NAME##_pair v = from[k];                                   \
                        to[c[(v.key >> shift) & (RHO_GRADE_BUCKETS - 1)]++] = v;   \
                    }                                                              \
                    NAME##_pair *swap = from; from = to; to = swap;                \
                }                                                                  \
                for (long k = 0; k < extent; k++)                                  \
                    dst[base + k * inner] = (T)from[k].at;                         \
                continue;                                                          \
            }                                                                      \
            long *spare = order + extent;                                          \
            for (long k = 0; k < extent; k++) {                                    \
                line[k] = src[base + k * inner];                                   \
                order[k] = k;                                                      \
            }                                                                      \
            long *from = order, *to = spare;                                       \
            for (long width = 1; width < extent; width *= 2) {                     \
                for (long lo = 0; lo < extent; lo += 2 * width) {                  \
                    long mid = lo + width < extent ? lo + width : extent;          \
                    long hi = lo + 2 * width < extent ? lo + 2 * width : extent;   \
                    long i = lo, j = mid, w = lo;                                  \
                    while (i < mid && j < hi) {                                    \
                        /* the right one first only when strictly before */      \
                        if (NAME##_before(line[from[j]], line[from[i]], down))     \
                            to[w++] = from[j++];                                   \
                        else                                                       \
                            to[w++] = from[i++];                                   \
                    }                                                              \
                    while (i < mid) to[w++] = from[i++];                           \
                    while (j < hi) to[w++] = from[j++];                            \
                }                                                                  \
                long *swap = from; from = to; to = swap;                           \
            }                                                                      \
            for (long k = 0; k < extent; k++)                                      \
                dst[base + k * inner] = (T)from[k];                                \
        }                                                                          \
    }                                                                              \
    free(order);                                                                   \
    free(line);                                                                    \
    free(pairs);                                                                   \
    free(count);                                                                   \
}
RHO_GRADE(rho_rt_grade_f64, double, unsigned long long, 64)
RHO_GRADE(rho_rt_grade_f32, float, unsigned int, 32)
