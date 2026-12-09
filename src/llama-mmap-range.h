#pragma once

#include <cstddef>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#if defined(__APPLE__) && TARGET_OS_OSX && defined(__aarch64__)
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

struct llama_mmap_range {
    void * base = nullptr;
    size_t size = 0;
    size_t prefix = 0;

    llama_mmap_range(const llama_mmap_range &) = delete;
    llama_mmap_range & operator=(const llama_mmap_range &) = delete;

    llama_mmap_range(int fd, size_t offset, size_t length) {
#if defined(__APPLE__) && TARGET_OS_OSX && defined(__aarch64__)
        struct stat info;
        if (fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size < 0 ||
            length == 0 || offset > size_t(info.st_size) || length > size_t(info.st_size) - offset) {
            return;
        }
        const size_t page = getpagesize();
        prefix = offset % page;
        size = prefix + length;
        void * addr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, offset - prefix);
        if (addr != MAP_FAILED) {
            base = addr;
        }
#else
        (void) fd;
        (void) offset;
        (void) length;
#endif
    }

    ~llama_mmap_range() {
#if defined(__APPLE__) && TARGET_OS_OSX && defined(__aarch64__)
        if (base) {
            munmap(base, size);
        }
#endif
    }
};
