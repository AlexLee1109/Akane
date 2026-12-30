/* Darwin. Count present file pages, without dereferencing or modifying model data. */
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    int fd = open(argv[1], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || (st.st_size != 4215695776LL && st.st_size != 5680522464LL)) return 2;
    const size_t page = getpagesize(), len = (size_t)st.st_size;
    if (page != 16384) return 3;
    const size_t count = (len + page - 1)/page;
    const size_t start = len == 4215695776LL ? 31317088 : 845339872, bytes = len == 4215695776LL ? 1585446912 : 572129280;
    const size_t begin = start/page, end = (start + bytes + page - 1)/page;
    void *map = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) return 4;
    char *vec = calloc(count, 1);
    if (!vec || mincore(map, len, vec)) return 5;
    size_t total = 0, ple = 0;
    for (size_t i = 0; i < count; ++i) {
        if (vec[i] & MINCORE_INCORE) {
            total++;
            if (begin <= i && i < end) ple++;
        }
    }
    free(vec);
    if (munmap(map, len) || close(fd)) return 6;
    printf("%zu %zu %zu %zu %zu\n", page, count, total, end-begin, ple);
    return 0;
}
