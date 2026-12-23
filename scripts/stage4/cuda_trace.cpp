// Cooperative CUDA profiler, loaded only by a supervised native GPU task.
// Built against the pinned CUPTI 12 release. No project or database access.
#include <cupti.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace {
std::atomic<bool> stop{false};
std::thread *timer;
FILE *output;
std::mutex writer;

void diagnostic(const char *where, CUptiResult result) {
    if (result != CUPTI_SUCCESS) {
        std::fprintf(output, "error %s %d\n", where, int(result));
        std::fflush(output);
    }
}

void CUPTIAPI provide(uint8_t **bytes, size_t *capacity, size_t *max_records) {
    *capacity = 1024 * 1024;
    *max_records = 0;
    *bytes = static_cast<uint8_t *>(std::malloc(*capacity));
    if (!*bytes) *capacity = 0;
}

using Tick = unsigned long long;
void CUPTIAPI collect(CUcontext ctx, uint32_t stream, uint8_t *buffer,
                      size_t, size_t bytes) {
    std::lock_guard<std::mutex> guard(writer);
    CUpti_Activity *record = nullptr;
    CUptiResult result;
    while ((result = cuptiActivityGetNextRecord(buffer, bytes, &record)) == CUPTI_SUCCESS) {
        switch (record->kind) {
        case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
            auto k = reinterpret_cast<CUpti_ActivityKernel9 *>(record);
            std::fprintf(output, "kernel %u %llu %llu %.200s\n", k->deviceId,
                         Tick(k->start), Tick(k->end), k->name ? k->name : "unknown");
            break;
        }
        case CUPTI_ACTIVITY_KIND_DEVICE: {
            auto dev = reinterpret_cast<CUpti_ActivityDevice5 *>(record);
            std::fprintf(output, "device %u ", dev->id);
            for (unsigned char b : dev->uuid.bytes) std::fprintf(output, "%02x", b);
            std::fputc('\n', output);
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMORY2: {
            auto m = reinterpret_cast<CUpti_ActivityMemory4 *>(record);
            if (m->memoryKind == CUPTI_ACTIVITY_MEMORY_KIND_DEVICE)
                std::fprintf(output, "memory %u %u %llu %u %llu\n",
                             m->deviceId, m->processId, Tick(m->timestamp),
                             unsigned(m->memoryOperationType), Tick(m->bytes));
            break;
        }
        default: break;
        }
    }
    if (result != CUPTI_ERROR_MAX_LIMIT_REACHED) diagnostic("read", result);
    size_t lost = 0;
    diagnostic("drop-count", cuptiActivityGetNumDroppedRecords(ctx, stream, &lost));
    if (lost) std::fprintf(output, "error dropped %zu\n", lost);
    std::fflush(output);
    std::free(buffer);
}

void finish() {
    stop = true;
    if (timer) timer->join();
    diagnostic("finish", cuptiActivityFlushAll(0));
    std::lock_guard<std::mutex> guard(writer);
    std::fputs("end\n", output);
    std::fflush(output);
}
} // namespace

extern "C" int InitializeInjection() {
    if (output) return 1;
    struct stat binary {};
    char name[4096];
    const char *folder = std::getenv("WEDGE_TRACE_DIR");
    const char *token = std::getenv("WEDGE_TRACE_ATTEMPT");
    if (!folder || !token || std::strlen(token) != 32 ||
        stat("/proc/self/exe", &binary) ||
        std::snprintf(name, sizeof name, "%s/%ld.cuda", folder, long(getpid())) >= int(sizeof name))
        return 0;
    output = std::fopen(name, "wx");
    if (!output) return 0;
    std::fprintf(output, "start 1 %s %ld %ld %llu %llu\n", token, long(getpid()),
                 long(getppid()), Tick(binary.st_dev), Tick(binary.st_ino));
    diagnostic("callbacks", cuptiActivityRegisterCallbacks(provide, collect));
    diagnostic("device", cuptiActivityEnable(CUPTI_ACTIVITY_KIND_DEVICE));
    diagnostic("memory", cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMORY2));
    diagnostic("kernels", cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    std::fflush(output);
    std::atexit(finish);
    timer = new std::thread([] {
        while (!stop) {
            usleep(20000);
            if (!stop) diagnostic("flush", cuptiActivityFlushAll(0));
        }
    });
    return 1;
}
