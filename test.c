#include <stdio.h>
#include <stdint.h>

typedef uint8_t u8;

struct S {
    uint32_t :10, rc:10, lc:10;
};

int main() {
    struct S s;
    s.rc = 0x3FF;
    s.lc = 0x2AA;

    printf("%x\n", *(uint32_t*)&s);
}