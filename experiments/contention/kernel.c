/* Public synthetic control workload. It is not an LLM performance result. */
#define _GNU_SOURCE
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static volatile uint64_t sink;
static uint64_t mix(uint64_t x) {
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    return x * UINT64_C(2685821657736338717);
}

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    size_t bytes = strtoull(argv[2], NULL, 10);
    unsigned rounds = (unsigned)strtoul(argv[3], NULL, 10);
    unsigned work = (unsigned)strtoul(argv[4], NULL, 10);
    if (bytes < 4096 || bytes > 268435456 || !rounds || !work) return 2;
    size_t count = bytes / sizeof(uint64_t);
    uint64_t *data = aligned_alloc(64, (bytes + 63) / 64 * 64);
    if (!data) return 3;
    for (size_t i = 0; i < count; ++i) data[i] = i * UINT64_C(1234567891) + 17;
    if (!strcmp(argv[1], "stress")) {
        uint64_t x = 123;
        for (;;) {
            for (size_t i = 0; i < count; i += 8) x += data[i];
            sink = x;
        }
    }
    if (!strcmp(argv[1], "compute")) {
        uint64_t x = 123;
        for (;;) { for (unsigned i = 0; i < 100000; ++i) x = mix(x); sink = x; }
    }
    double start = omp_get_wtime();
    uint64_t sums[2] = {0, 0};
    omp_set_dynamic(0);
    omp_set_num_threads(2);
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        uint64_t x = 123 + tid;
        /* Uneven, deterministic work creates real barrier waits. Each thread
           reads its own region. Background workers have independent arrays. */
        for (unsigned r = 0; r < rounds; ++r) {
            unsigned n = tid ? work / 4 + 1 : work;
            for (unsigned j = 0; j < n; ++j) {
                x = mix(x);
                x += data[(x % (count / 2)) + tid * (count / 2)];
            }
            #pragma omp barrier
        }
        sums[tid] = x;
    }
    double seconds = omp_get_wtime() - start;
    printf("{\"seconds\":%.9f,\"checksum\":\"%016llx%016llx\",\"threads\":2,\"bytes\":%zu,\"rounds\":%u,\"work\":%u}\n",
           seconds, (unsigned long long)sums[0], (unsigned long long)sums[1], bytes, rounds, work);
    free(data);
    return 0;
}
