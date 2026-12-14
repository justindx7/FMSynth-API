#include <stdint.h>

/*
 * Functions to take a list of 145 DX7 parameters and write them as a DX7 SYSEX file
 * tensor_to_bulk_patches is intended to be called from python
 *
 * Written by [TODO credits n such]
 *
 * DX7 SYSEX FORMAT
 * https://homepages.abdn.ac.uk/d.j.benson/pages/dx7/sysex-format.txt
 *
 * !!! Manual is wrong for line 116 for the bit packing. Should be 3 bits for each LPMS and LFW
 */

typedef uint8_t u8;

// Bit packing magic
// DX7 sysex never uses the MSB, so that one is always 0
// Bit fields are ordered LSB to MSB, at least on gcc/clang on x86_64
// Can't use regular padding because we need to be able to init to 0
typedef struct __attribute__((packed)) {
    u8 r1:7,  _0:1,  r2:7,  _1:1,  r3:7,  _2:1,  r4:7,  _3:1;
    u8 l1:7,  _4:1,  l2:7,  _5:1,  l3:7,  _6:1,  l4:7,  _7:1;
    u8 bp:7,  _8:1;
    u8 ld:7,  _9:1;
    u8 rd:7,  _10:1;
    u8 lc:2,  rc:2,  _11:4;
    u8 rs:3,  det:4, _12:1;
    u8 ams:2, kvs:3, _13:3;
    u8 ol:7,  _14:1;
    u8 m:1,   fc:5,  _15:2;
    u8 ff:7,  _16:1;
} _Packed_oscillator_t;

typedef struct __attribute__((packed)) {
    _Packed_oscillator_t osc[6];
    u8 pr1:7,  _0:1,  pr2:7,  _1:1,  pr3:7, _2:1,  pr4:7, _3:1;
    u8 pl1:7,  _4:1,  pl2:7,  _5:1,  pl3:7, _6:1,  pl4:7, _7:1;
    u8 alg:5,  _8:2,  _9:1;
    u8 fb:3,   oks:1, _10:4;
    u8 lfs:7,  _11:1;
    u8 lfd:7,  _12:1;
    u8 lpmd:7, _13:1;
    u8 lamd:7, _14:1;
    u8 lks:1,  lfw:3, lpms:3, _15:1;
    u8 transp:7, _16:1;
    u8 name[10];
} Packed_patch_t;

typedef struct {
    u8 header0;
    u8 header1;
    u8 header2;
    u8 header3;
    u8 header4;
    u8 header5;
    Packed_patch_t patches[32];
    u8 checksum;
    u8 tail;
} Sysex_t;

typedef struct __attribute__((packed)) {
    u8 r1, r2, r3, r4;
    u8 l1, l2, l3, l4;
    u8 bp;
    u8 ld;
    u8 rd;
    u8 lc;
    u8 rc;
    u8 rs;
    u8 ams;
    u8 kvs;
    u8 ol;
    u8 m;
    u8 fc;
    u8 ff;
    u8 det;
} _Unpacked_oscillator_t;

typedef struct __attribute__((packed)) {
    _Unpacked_oscillator_t osc[6];
    u8 pr1, pr2, pr3, pr4;
    u8 pl1, pl2, pl3, pl4;
    u8 alg;
    u8 fb;
    u8 oks;
    u8 lfs;
    u8 lfd;
    u8 lpmd;
    u8 lamd;
    u8 lks;
    u8 lfw;
    u8 lpms;
    u8 transp;
} Unpacked_patch_t;




const static u8 node_levels[32][10] = {
    {0,1,0,1,2,3},
    {0,1,0,1,2,3},
    {0,1,2,0,1,2},
    {0,1,2,0,1,2},
    {0,1,0,1,0,1},
    {0,1,0,1,0,1},
    {0,1,0,1,1,2},
    {0,1,0,1,1,2},
    {0,1,0,1,1,2},
    {0,1,2,0,1,1},
    {0,1,2,0,1,1},
    {0,1,0,1,1,1},
    {0,1,0,1,1,1},
    {0,1,0,1,2,2},
    {0,1,0,1,2,2},
    {0,1,1,1,2,2},
    {0,1,1,1,2,2},
    {0,1,1,1,2,3},
    {0,1,2,0,0,1},
    {0,1,0,1,1,1},
    {0,0,1,0,0,1},
    {0,1,0,0,0,1},
    {0,0,1,0,0,1},
    {0,0,0,0,0,1},
    {0,0,0,0,0,1},
    {0,0,1,0,1,1},
    {0,0,1,0,1,1},
    {0,1,0,1,1,0},
    {0,0,0,1,0,1},
    {0,0,0,1,2,0},
    {0,0,0,0,0,1},
    {0,0,0,0,0,0},
};