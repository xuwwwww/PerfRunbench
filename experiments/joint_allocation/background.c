/* Public synthetic background jobs. Real timing is written per completed job. */
#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static volatile sig_atomic_t stopped;
static volatile uint64_t sink;
static void stop(int sig) { (void)sig; stopped = 1; }
static uint64_t now_ns(clockid_t clock) {
    struct timespec ts;
    clock_gettime(clock, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + ts.tv_nsec;
}
static uint64_t mix(uint64_t x) {
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    return x * UINT64_C(2685821657736338717);
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    int id = atoi(argv[2]);
    size_t bytes;
    if (!strcmp(argv[1], "register_compute")) bytes = 0;
    else if (!strcmp(argv[1], "private_cache")) bytes = 64 * 1024;
    else if (!strcmp(argv[1], "llc_capacity")) bytes = 16 * 1024 * 1024;
    else if (!strcmp(argv[1], "memory_stream")) bytes = 128 * 1024 * 1024;
    else return 2;
    size_t count = bytes / sizeof(uint64_t);
    uint64_t *data = bytes ? malloc(bytes) : NULL;
    if (bytes && !data) return 3;
    for (size_t i = 0; i < count; ++i) data[i] = (i * 17 + 23) ^ (uint64_t)id;
    signal(SIGTERM, stop);
    signal(SIGINT, stop);
    setvbuf(stdout, NULL, _IOLBF, 0);
    unsigned long job = 0;
    while (!stopped) {
        uint64_t start = now_ns(CLOCK_MONOTONIC), cpu = now_ns(CLOCK_PROCESS_CPUTIME_ID);
        uint64_t x = 123 + id;
        if (!bytes) {
            for (unsigned i = 0; i < 5000000; ++i) x = mix(x);
        } else if (!strcmp(argv[1], "memory_stream")) {
            for (unsigned r = 0; r < 4; ++r)
                for (size_t i = 0; i < count; i += 8) x += data[i];
        } else {
            for (unsigned i = 0; i < 2000000; ++i) {
                x = mix(x);
                x += data[x % count];
            }
        }
        sink = x;
        uint64_t end = now_ns(CLOCK_MONOTONIC);
        printf("{\"worker\":%d,\"job\":%lu,\"start_ns\":%" PRIu64 ",\"end_ns\":%" PRIu64
               ",\"seconds\":%.9f,\"cpu_seconds\":%.9f,\"checksum\":\"%016" PRIx64 "\"}\n",
               id, job++, start, end, (end-start)/1e9, (now_ns(CLOCK_PROCESS_CPUTIME_ID)-cpu)/1e9, x);
    }
    free(data);
    return 0;
}
