/*
    Copyright (C) 2026 radicalten

    This file is part of NooDS-Wii.

    NooDS-Wii is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    NooDS-Wii is distributed in the hope that it will be useful, but
    WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
    General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with NooDS-Wii. If not, see <https://www.gnu.org/licenses/>.
*/

// v1.108: DS 3D drawn by the Wii's graphics processor (GX).
//
// The geometry engine is unchanged: it still produces a list of clipped polygons in screen
// coordinates. Instead of rasterising them scanline by scanline in software, the whole list
// is sent to GX once per 3D frame into a 256x192 corner of the embedded frame buffer, the
// result is copied back to main memory and unpacked into the line buffers the 2D compositor
// reads, so everything after the 3D layer works as before.
//
// Known differences from the software rasteriser (see README): approximate fog, no edge marking,
// anti-aliasing, shadow polygons or wireframe; toon/highlight shading is per vertex; vertex
// colours are interpolated without perspective correction; translucent pixels over an empty
// background are slightly darker.

#include <gccore.h>
#include <malloc.h>
/* GX texture cache index. The authoritative records and equality checks remain
 * in the renderer; the table only narrows the search. No deletion except clear.
 * 512 slots for at most 256 records guarantees an empty terminator. */
#include <stdint.h>
#include <string.h>

struct GxTextureIndex {
    uint16_t slots[512] = {}; // record index + 1; zero means empty

    void clear()
    {
        memset(slots, 0, sizeof(slots));
    }

    template <typename P> static uint32_t hash(const P &p)
    {
        uint32_t h = (p.textureAddr >> 3) * 0x9e3779b1u;
        h ^= (p.paletteAddr >> 3) * 0x85ebca6bu;
        h ^= (uint32_t)p.sizeS * 0xc2b2ae35u;
        h ^= (uint32_t)p.sizeT * 0x27d4eb2du;
        h ^= (uint32_t)p.textureFmt * 0x165667b1u;
        h ^= (uint32_t)p.transparent0 * 0xd3a2646cu;
        h ^= h >> 16;
        return h & 511u;
    }

    template <typename P, typename E> static bool same(const P &p, const E &e)
    {
        return e.addr == p.textureAddr && e.pal == p.paletteAddr && e.w == p.sizeS && e.h == p.sizeT &&
               e.fmt == p.textureFmt && e.trans0 == p.transparent0;
    }

    // Returns the record index or -1, and the existing/first empty slot.
    template <typename P, typename E> int find(const P &p, const E *entries, uint32_t &slot) const
    {
        slot = hash(p);
        while (slots[slot]) {
            int i = slots[slot] - 1;
            if (same(p, entries[i])) return i;
            slot = (slot + 1) & 511u;
        }
        return -1;
    }
    void insert(uint32_t slot, int index)
    {
        slots[slot] = (uint16_t)(index + 1);
    }
};


#ifndef NOODS_GX_TEX_INDEX
#define NOODS_GX_TEX_INDEX 1
#endif
#include <string.h>

#include "core.h"

// v15d: outline-edge depth override state, owned by gpu_3d_renderer.cpp.
struct GxSpanDstRow { int16_t id, x2, x3; uint8_t horiz; uint8_t zn; int32_t depth; };
extern GxSpanDstRow gxSpanDst[192];
extern int32_t gxSpanOutlineA, gxSpanOutlineB;
extern int32_t gxSpanRowX2, gxSpanRowX3, gxSpanRowHoriz;

#include "settings.h"

#ifndef NOODS_GX_EDGE_EXPERIMENT
#define NOODS_GX_EDGE_EXPERIMENT 0
#endif
#include "wii_video.h"

#ifndef NOODS_GX_INDEXED
#define NOODS_GX_INDEXED 0
#endif
#ifndef NOODS_GX_INDEXED_VERIFY
#define NOODS_GX_INDEXED_VERIFY 0
#endif

#ifndef NOODS_GX_EMPTY_FAST
#define NOODS_GX_EMPTY_FAST 1
#endif

#ifndef NOODS_GX_DEFER_DRAWDONE
#define NOODS_GX_DEFER_DRAWDONE 1
#endif
#ifndef NOODS_GX_UNLOCK_WAIT
#define NOODS_GX_UNLOCK_WAIT 1
#endif

#ifndef NOODS_POLY_TRACE
#define NOODS_POLY_TRACE 0
#endif

#ifndef NOODS_GX_SPAN_COVERAGE
#define NOODS_GX_SPAN_COVERAGE 0
#endif
#ifndef NOODS_V130_GX
#define NOODS_V130_GX 1
#endif

#ifndef GX3D_OFS_X
#define GX3D_OFS_X 0.0f
#define GX3D_OFS_Y 0.0f
#endif

// Harness debug tracer (POLY_LOG=1), compiled out of release builds: it records
// which GX path every submitted polygon took, so a failing scene can be traced
// back to the path decision that produced it. Build with NOODS_POLY_TRACE=1 (or
// -DNOODS_POLY_TRACE=1) to enable.
#if NOODS_POLY_TRACE
struct NoodsPolyRec {
    int32_t i, id, size, alpha, tex, mode, wbuf, zEq, uniZ, uniW, uniC, w, z, disp, idPass, path;
};
NoodsPolyRec g_noodsPolyRecs[8192];
uint32_t g_noodsPolyRecCount = 0;
void *g_noodsPolyRecPtr = (void *)g_noodsPolyRecs;
#else
uint32_t g_noodsPolyRecCount = 0;
void *g_noodsPolyRecPtr = nullptr;
#endif
// v15b: per-frame "same-ID shared edge" flags, filled once per frame below.
static uint8_t s_shareIdEdge[2048];
static bool noodsPolyLog = false;
static int noodsPolyRecNow = -1;

// v15a: DS depth is an unsigned 24-bit value. The geometry engine clamps the
// interpolated Z to [0, 0xFFFFFF] before it reaches the depth test, so a
// *negative* Z is nearer than the near plane (depth 0), not beyond the far
// plane. Converting with a raw (uint32_t) cast turned every negative Z into a
// huge depth that clamped to the far plane, which inverted the depth order for
// exactly the scenes that use Z=-512 ("nearer than everything"): the poly
// suite's edge-marking scenes then let the far polygon win the depth test.
static FORCE_INLINE uint32_t gxDepth24(int32_t z)
{
    return (z <= 0) ? 0u : ((uint32_t)z > 0x00FFFFFFu ? 0x00FFFFFFu : (uint32_t)z);
}

// v20a: the DS rear plane's opacity is CLEAR_COLOR bit 15 (0 = transparent,
// 1 = opaque), which the software rasterizer encodes as alpha 0x3F plus attrib
// bit 13. The GX path derived it from bits 16..20 only, which a DS game never
// writes (Super Mario 64 DS clears with bit 15 set and 0x00000000 above it), so
// every cleared pixel became transparent and the 2D backdrop showed through the
// 3D layer. Honour bit 15 first, then fall back to the 5-bit field.
#if NOODS_GX_CLEAR_ALPHA
static FORCE_INLINE uint32_t gxClearAlpha5(uint32_t cc)
{
    if (cc & 0x8000u) return 31u;
    return (cc >> 16) & 0x1Fu;
}
#else
static FORCE_INLINE uint32_t gxClearAlpha5(uint32_t cc)
{
    return (cc >> 16) & 0x1Fu;
}
#endif

static FORCE_INLINE float gxDepthF(int32_t z)
{
    return (float)gxDepth24(z) * (1.0f / 16777216.0f);
}

uint32_t g_gxSpanStats[4];    // eligible polygons, reference rows, emitted rows, skipped eligibility
uint32_t g_gxIndexedStats[8]; // packed fmt2/3/4, binds, verified frames, wrong pixels, fallbacks, decoded texels
uint32_t g_gxDeltaStats[12]; // v1.160 frames, corrected pixels, critical polygons, skipped, rows, full, cached, misses,
                             // budget, max polys, max critical, max rows

extern void *Noods_MEM2_Alloc(size_t size);
[[noreturn]] void Noods_FatalOom(const char *what, size_t reqBytes);
namespace {
bool s_ciReference = false, s_ciVerifyActive = false;
#if GX3D_EMPTY_SELFTEST
bool s_emptyTestDone = false, s_emptyTestBypass = false;
#endif


struct TexEntry {
    uint32_t addr, pal, hash, lastFrame, bytes, gen, palGen, idxGen;
    uint16_t w, h;
    uint8_t fmt, wrapS, wrapT;
    bool trans0;
    void *data;
    GXTexObj obj;
    GXTlutObj tlut;
    bool indexed;
};

const int MAX_TEX = 256;
const uint32_t MAX_TEX_BYTES = 6 * 1024 * 1024;
TexEntry s_tex[MAX_TEX];
#if NOODS_GX_TEX_INDEX
GxTextureIndex s_texIndex;
#endif
int s_texCount = 0;
uint32_t s_texBytes = 0;
uint32_t s_frame = 0;
uint8_t *s_copyBuf[3] = {};
bool s_copyBufHeap[3] = {};
int s_copyIdx = 0;
static uint8_t *allocCopyBuf(int idx)
{
    if (s_copyBuf[idx]) return s_copyBuf[idx];
    void *p = Noods_MEM2_Alloc(256 * 192 * 4);
    if (p) {
        s_copyBuf[idx] = (uint8_t *)p;
        s_copyBufHeap[idx] = false;
    } else {
        s_copyBuf[idx] = (uint8_t *)memalign(32, 256 * 192 * 4);
        s_copyBufHeap[idx] = true;
    }
    if (!s_copyBuf[idx]) Noods_FatalOom("gx3d_copyBuf", 256 * 192 * 4);
    return s_copyBuf[idx];
}
uint8_t *s_scratch = nullptr;
uint8_t *s_idBuf = nullptr;   // v1.110: polygon IDs read back for shadows (R8, 8x4 tiles)
uint8_t *s_zBuf = nullptr;    // v1.110: depth read back for shadows (Z24X8, 4x4 tiles)
// v10a: per-pixel DS edge-bit map recorded during the span ID pass (1 = edge
// pixel or unrecorded); gxApplyEdgeMark only marks recorded edge pixels.
static uint8_t s_edgeBuf[256 * 192];
static bool s_edgeBufValid = false;
// v10b: per-pixel winning (smallest) uniform-depth key among ID-matched
// recorded polygons, so the frontmost polygon's edge bit is the one kept.
static uint32_t s_edgeZ[256 * 192];
uint8_t s_stencil[256 * 192]; // shadow mask (stamped with s_stencilGen)
uint8_t s_stencilGen = 0;
uint8_t s_shadowId[256 * 192]; // ID of the last shadow drawn on a pixel (0xFF = none)
bool s_shadowIdInit = false;
bool s_texDirty = false;
bool s_texAllocFailed = false;
#if NOODS_V130_GX
// Polygon-local vertices: strip vertices may have different alpha/texture scales
// in different polygons. The arrays stay immutable until GX_DrawDone below.
struct GxVertex {
    float pos[3], tex[3];
    uint8_t color[4];
};
GxVertex *s_vertices = nullptr;
uint32_t s_vertexCapacity = 0;
uint16_t s_vertexBase[2048];
#endif

inline uint32_t hashBytes(uint32_t h, const uint8_t *p, uint32_t n)
{
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        uint32_t w;
        memcpy(&w, p + i, 4);
        h = (h ^ w) * 0x9E3779B1u;
        h = (h << 13) | (h >> 19);
    }
    for (; i < n; i++)
        h = (h ^ p[i]) * 0x01000193u;
    return h;
}

void freeAllTextures()
{
    for (int i = 0; i < s_texCount; i++)
        free(s_tex[i].data);
    s_texCount = 0;
#if NOODS_GX_TEX_INDEX
    s_texIndex.clear();
#endif
    s_texBytes = 0;
    s_texDirty = true;
}

void evictStaleTextures()
{
    int dst = 0;
    uint32_t keptBytes = 0;
    for (int i = 0; i < s_texCount; i++) {
        if ((uint32_t)(s_frame - s_tex[i].lastFrame) > 2u) {
            free(s_tex[i].data);
        } else {
            if (dst != i) s_tex[dst] = s_tex[i];
            keptBytes += s_tex[dst].bytes;
            dst++;
        }
    }
    if (dst == s_texCount) {
        freeAllTextures();
        return;
    }
    s_texCount = dst;
    s_texBytes = keptBytes;
#if NOODS_GX_TEX_INDEX
    s_texIndex.clear();
    for (int i = 0; i < s_texCount; i++) {
        struct Key {
            uint32_t textureAddr, paletteAddr;
            uint16_t sizeS, sizeT;
            uint8_t textureFmt;
            bool transparent0;
        };
        const Key k = {s_tex[i].addr, s_tex[i].pal, s_tex[i].w, s_tex[i].h, s_tex[i].fmt, s_tex[i].trans0};
        uint32_t slot = GxTextureIndex::hash(k);
        while (s_texIndex.slots[slot])
            slot = (slot + 1) & 511u;
        s_texIndex.insert(slot, i);
    }
#endif
    s_texDirty = true;
    if (s_texCount >= MAX_TEX - 16 || s_texBytes > MAX_TEX_BYTES - (512 * 1024)) evictStaleTextures();
}

bool hasStaleTextures()
{
    for (int i = 0; i < s_texCount; i++) {
        if ((uint32_t)(s_frame - s_tex[i].lastFrame) > 2u) return true;
    }
    return false;
}

void maybeEvictTexturesBeforeFrame()
{
    if (s_texCount >= MAX_TEX - 16 || s_texBytes > MAX_TEX_BYTES - (512 * 1024)) {
        freeAllTextures();
        s_texAllocFailed = false;
        return;
    }
    if (s_texCount > 0) {
        const uintptr_t lo = (uintptr_t)SYS_GetArena2Lo();
        const uintptr_t hi = (uintptr_t)SYS_GetArena2Hi();
        const uintptr_t a2free = (hi > lo) ? (hi - lo) : 0u;
        if (s_texAllocFailed || a2free < 512u * 1024u) {
            if (hasStaleTextures())
                evictStaleTextures();
            else if (s_texAllocFailed)
                freeAllTextures();
            s_texAllocFailed = false;
        }
    }
}

inline uint8_t c6to8(uint32_t c)
{
    return (uint8_t)((c << 2) | (c >> 4));
}

// v3a: exact-DS-modulation scaling for the TEV.
//
// The DS modulates 6-bit channels as ((t+1)*(c+1)-1)>>6.  The Wii TEV instead
// multiplies its 8-bit operands and shifts right by 8 (Dolphin: Tev.cpp,
// "temp >> 8"), and this build reads the EFB back as the top 6 bits of each
// channel.  Feeding both factors through (v+1)*4 - clamped to 255, which keeps
// 255 opaque and still round-trips - makes that chain evaluate to
// floor((t+1)*(c+1)/64), i.e. the DS result, for 96.85% of all (texel,colour)
// pairs instead of 40.89% with c6to8() on both operands.  The remaining 3.15%
// are pairs whose (t+1)*(c+1) is an exact multiple of 64: no separable 8-bit
// pair can land one bucket lower, so they are unreachable by construction.
#ifndef NOODS_GX_TEXMOD6
#define NOODS_GX_TEXMOD6 1
#endif
#if NOODS_GX_TEXMOD6
inline uint8_t m6to8(uint32_t c)
{
    const uint32_t v = (c + 1u) << 2;
    return (uint8_t)(v > 255u ? 255u : v);
}
#else
inline uint8_t m6to8(uint32_t c) { return c6to8(c); }
#endif
// True while a textured polygon's vertices are emitted: only then are the
// channels pre-scaled.  Untextured polygons use the TEV PASSCLR path, where
// c6to8() is already exact through the >>2 unpack, so they must not be scaled.
bool g_gxMod6 = false;
inline uint8_t v6to8(uint32_t c) { return g_gxMod6 ? m6to8(c) : c6to8(c); }

// Exact 5-bit DS channel -> 6-bit (c ? c*2+1 : 0) -> 8-bit c6to8 lookup.
// v3a: same table in the modulated (m6to8) domain: a 5-bit channel expands to
// e = (v<<1)|(v>>4) (6-bit) and is fed to the TEV as 4*(e+1).
#if NOODS_GX_TEXMOD6
constexpr uint8_t s_c5to8[32] = {4,   16,  24,  32,  40,  48,  56,  64,  72,  80,  88,  96,  104, 112, 120, 128,
                                 136, 144, 152, 160, 168, 176, 184, 192, 200, 208, 216, 224, 232, 240, 248, 255};
#else
constexpr uint8_t s_c5to8[32] = {0,   12,  20,  28,  36,  44,  52,  60,  69,  77,  85,  93,  101, 109, 117, 125,
                                 134, 142, 150, 158, 166, 174, 182, 190, 199, 207, 215, 223, 231, 239, 247, 255};
#endif
// Alpha lookup must NOT use the m6to8 +4 offset: alpha 0 must stay 0 so the
// GX alpha test rejects transparent texels and writes no depth.
constexpr uint8_t s_a5to8[32] = {0,   12,  20,  28,  36,  44,  52,  60,  69,  77,  85,  93,  101, 109, 117, 125,
                                 134, 142, 150, 158, 166, 174, 182, 190, 199, 207, 215, 223, 231, 239, 247, 255};
constexpr uint8_t s_a3to8[8] = {s_a5to8[0],  s_a5to8[4],  s_a5to8[9],  s_a5to8[13],
                                s_a5to8[18], s_a5to8[22], s_a5to8[27], s_a5to8[31]};

inline uint16_t rgb555To5a3(uint16_t c)
{
    return (uint16_t)(0x8000u | ((c & 0x1Fu) << 10) | (c & 0x3E0u) | ((c >> 10) & 0x1Fu));
}

inline uint16_t mix5To5a3(uint16_t c0, uint16_t c1, uint32_t w)
{
    // Compressed texel interpolation happens in 5-bit space with truncation
    // (mode 1 average (2+5)/2 = 3, not the 6-bit rounded 4).
    const uint32_t inv = 8u - w;
    const uint32_t r5 = (((c0 & 0x1Fu) * inv + (c1 & 0x1Fu) * w) >> 3);
    const uint32_t g5 = ((((c0 >> 5) & 0x1Fu) * inv + ((c1 >> 5) & 0x1Fu) * w) >> 3);
    const uint32_t b5 = ((((c0 >> 10) & 0x1Fu) * inv + ((c1 >> 10) & 0x1Fu) * w) >> 3);
    return (uint16_t)(0x8000u | (r5 << 10) | (g5 << 5) | b5);
}

inline void storeBE16(uint8_t *p, uint16_t v)
{
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    *(uint16_t *)p = v;
#else
    p[0] = (uint8_t)(v >> 8);
    p[1] = (uint8_t)(v & 0xFF);
#endif
}

// 1.0f / (16.0f * size) for power-of-2 DS texture sizes 8..1024 without fdivs.
inline float inv16Size(uint16_t sz)
{
    static constexpr float kInv16[8] = {1.0f / (16.0f * 8.0f),   1.0f / (16.0f * 16.0f),  1.0f / (16.0f * 32.0f),
                                        1.0f / (16.0f * 64.0f),  1.0f / (16.0f * 128.0f), 1.0f / (16.0f * 256.0f),
                                        1.0f / (16.0f * 512.0f), 1.0f / (16.0f * 1024.0f)};
    const unsigned idx = (unsigned)__builtin_ctz((unsigned)sz) - 3u;
    return (idx < 8u) ? kInv16[idx] : (1.0f / (16.0f * (float)sz));
}

// Unpack GX RGBA8 4x4 tiles (AR pairs, then GB pairs) into the 3D line buffers.
// Uses paired 32-bit loads on big-endian host to halve memory loads per tile row.
static __attribute__((noinline)) void unpackEfbRgba8(const uint8_t *copyBuf, uint32_t *fb, uint8_t *alphaClass)
{
    const uint8_t *tile = copyBuf;
    for (int ty = 0; ty < 192; ty += 4) {
        uint32_t and0 = 0xFC00FC00u, and1 = 0xFC00FC00u, and2 = 0xFC00FC00u, and3 = 0xFC00FC00u;
        uint32_t or0 = 0u, or1 = 0u, or2 = 0u, or3 = 0u;
        uint32_t *r0 = &fb[ty * 512];
        uint32_t *r1 = r0 + 512;
        uint32_t *r2 = r0 + 1024;
        uint32_t *r3 = r0 + 1536;
        // All 256 pixels of the four rows are written below: claim their cache lines first.
        for (uint32_t *const row : {r0, r1, r2, r3})
            claimRange(row, 256 * sizeof(uint32_t));
        const uint32_t baseBit = BIT(26);
        for (int tx = 0; tx < 256; tx += 4) {
#if defined(__PPC__) || defined(__powerpc__)
#define UNPACK_PAIR(OUT0, OUT1, AR, GB)                                                                                \
    do {                                                                                                               \
        uint32_t p0 = baseBit, p1 = baseBit;                                                                           \
        __asm__("rlwimi %0, %2, 24,  8, 13\n\t"                                                                        \
                "rlwimi %1, %2,  8,  8, 13\n\t"                                                                        \
                "rlwimi %0, %2, 14, 26, 31\n\t"                                                                        \
                "rlwimi %1, %2, 30, 26, 31\n\t"                                                                        \
                "rlwimi %0, %3, 12, 20, 25\n\t"                                                                        \
                "rlwimi %1, %3, 28, 20, 25\n\t"                                                                        \
                "rlwimi %0, %3, 26, 14, 19\n\t"                                                                        \
                "rlwimi %1, %3, 10, 14, 19"                                                                            \
                : "+r"(p0), "+r"(p1)                                                                                   \
                : "r"(AR), "r"(GB));                                                                                   \
        (OUT0) = p0;                                                                                                   \
        (OUT1) = p1;                                                                                                   \
    } while (0)
#else
#define UNPACK_PAIR(OUT0, OUT1, AR, GB)                                                                                \
    do {                                                                                                               \
        (OUT0) = baseBit | (((AR) & 0xFC000000u) >> 8) | (((AR) & 0x00FC0000u) >> 18) | (((GB) & 0xFC000000u) >> 20) | \
                 (((GB) & 0x00FC0000u) >> 6);                                                                          \
        (OUT1) = baseBit | (((AR) & 0x0000FC00u) << 8) | (((AR) & 0x000000FCu) >> 2) | (((GB) & 0x0000FC00u) >> 4) |   \
                 (((GB) & 0x000000FCu) << 10);                                                                         \
    } while (0)
#endif
#define UNPACK_ROW(ROW, Y, ANDV, ORV)                                                                                  \
    do {                                                                                                               \
        const uint32_t *ar32 = (const uint32_t *)(tile + (Y) * 8);                                                     \
        const uint32_t *gb32 = (const uint32_t *)(tile + 32 + (Y) * 8);                                                \
        const uint32_t ar01 = ar32[0], gb01 = gb32[0];                                                                 \
        const uint32_t ar23 = ar32[1], gb23 = gb32[1];                                                                 \
        ANDV &= (ar01 & ar23);                                                                                         \
        ORV |= (ar01 | ar23);                                                                                          \
        UNPACK_PAIR((ROW)[0], (ROW)[1], ar01, gb01);                                                                   \
        UNPACK_PAIR((ROW)[2], (ROW)[3], ar23, gb23);                                                                   \
        (ROW) += 4;                                                                                                    \
    } while (0)
            UNPACK_ROW(r0, 0, and0, or0);
            UNPACK_ROW(r1, 1, and1, or1);
            UNPACK_ROW(r2, 2, and2, or2);
            UNPACK_ROW(r3, 3, and3, or3);
#undef UNPACK_ROW
#undef UNPACK_PAIR
            tile += 64;
        }
        if (alphaClass) {
            alphaClass[ty + 0] = ((or0 & 0xFC00FC00u) == 0u) ? 0u : (((and0 & 0xFC00FC00u) == 0xFC00FC00u) ? 1u : 2u);
            alphaClass[ty + 1] = ((or1 & 0xFC00FC00u) == 0u) ? 0u : (((and1 & 0xFC00FC00u) == 0xFC00FC00u) ? 1u : 2u);
            alphaClass[ty + 2] = ((or2 & 0xFC00FC00u) == 0u) ? 0u : (((and2 & 0xFC00FC00u) == 0xFC00FC00u) ? 1u : 2u);
            alphaClass[ty + 3] = ((or3 & 0xFC00FC00u) == 0u) ? 0u : (((and3 & 0xFC00FC00u) == 0xFC00FC00u) ? 1u : 2u);
        }
    }
}

} // namespace

// Called after the renderer thread has stopped and its draw-done fences have
// completed. No CPU or GX command may retain these allocations at this point.
// Deferred GX_WaitDrawDone() state for NOODS_GX_DIRECT_3D paths.
// When direct-3D stays on GX (no immediate CPU unpack), we issue GX_SetDrawDone()
// and release Wii_GxLock() without blocking, then drain GX_WaitDrawDone() before
// the next GX offscreen render (before texture/vertex/copyBuf reuse), before any
// lazy CPU readback (ensureCpuUnpacked), or on cache teardown.
static bool s_gxDrawPending = false;

void gx3dWaitPendingDrawDone()
{
    if (s_gxDrawPending) {
        GX_WaitDrawDone();
        s_gxDrawPending = false;
    }
}

void gx3dReleaseCaches()
{
    gx3dWaitPendingDrawDone();
    freeAllTextures();
    for (int i = 0; i < 3; i++) {
        if (s_copyBuf[i] && s_copyBufHeap[i]) free(s_copyBuf[i]);
        if (s_copyBufHeap[i]) s_copyBuf[i] = nullptr;
    }
    s_copyIdx = 0;
    free(s_scratch);
    s_scratch = nullptr;
    free(s_idBuf);
    s_idBuf = nullptr;
    free(s_zBuf);
    s_zBuf = nullptr;
#if NOODS_V130_GX
    free(s_vertices);
    s_vertices = nullptr;
    s_vertexCapacity = 0;
#endif
    s_frame = 0;
}

uint32_t g_gx3dDbg[8];
uint32_t g_gxEdgeDbg[4]; // [0]=frames with edge marking on, [1]=id pass runs, [2]=pixels marked, [3]=last disp3DCnt
uint32_t g_gx3dTexAllocFail = 0;
uint32_t g_gxDirect3DStats[4]; // [0]=directFrames, [1]=hwShadowFrames, [2]=lazyUnpacks, [3]=directPresentFrames
void Gpu3DRenderer::ensureCpuUnpacked()
{
    if (hwFrame && !hwCpuUnpacked && hwDirectTex) {
        gx3dWaitPendingDrawDone();
        ensureFb0();
        DCInvalidateRange(hwDirectTex, 256 * 192 * 4);
        unpackEfbRgba8(hwDirectTex, framebuffer[0], hwLineAlphaClass);
        hwCpuUnpacked = true;
        ++g_gxDirect3DStats[2];
    }
}
static uint16_t s_shadowPolys[2048];
static int s_shadowPolyCount = 0;
extern uint32_t g_vramGen;         // memory.cpp: counts VRAM mapping changes
extern uint32_t g_vramTex3DGen[4]; // memory.cpp: per-slot 3D texture VRAM generation
extern uint32_t g_vramPal3DGen[6]; // memory.cpp: per-slot 3D palette VRAM generation

#if NOODS_V161_GX_OVERLAY
uint32_t g_gxOverlayActive = 0;
uint32_t g_gxOverlayBudgetSkip = 0;
uint32_t g_gxOverlayRunCount = 0;
GxOverlayRun g_gxOverlayRuns[MAX_GX_OVERLAY_RUNS];
uint32_t g_gxOverlayStats[8] = {};

// Replay a CPU-derived final-image primitive list as GX quads. The displayed
// EFB is written by GX; no CPU pixel writes or software framebuffer fallback.
static void gx3d_submitOverlay()
{
    const uint32_t count = g_gxOverlayRunCount;
    if (!g_gxOverlayActive || !count) return;

    GX_SetNumTexGens(0);
    GX_SetNumTevStages(1);
    GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
    GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
    GX_SetFog(GX_FOG_NONE, 0.0f, 1.0f, 0.0f, 1.0f, (GXColor){0, 0, 0, 0});
    GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
    GX_SetZMode(GX_FALSE, GX_ALWAYS, GX_FALSE);
    GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
    GX_SetColorUpdate(GX_TRUE);
    GX_SetAlphaUpdate(GX_TRUE);
    GX_ClearVtxDesc();
    GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_NRM, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_CLR0, GX_DIRECT);
    GX_SetVtxAttrFmt(GX_VTXFMT1, GX_VA_POS, GX_POS_XYZ, GX_F32, 0);
    GX_SetVtxAttrFmt(GX_VTXFMT1, GX_VA_NRM, GX_NRM_XYZ, GX_F32, 0);
    GX_SetVtxAttrFmt(GX_VTXFMT1, GX_VA_CLR0, GX_CLR_RGBA, GX_RGBA8, 0);
    GX_PixModeSync();

    // GX_Begin's vertex count is 16-bit; cap each batch at 4096 quads.
    for (uint32_t base = 0; base < count;) {
        const uint32_t n = (count - base > 4096) ? 4096 : (count - base);
        GX_Begin(GX_QUADS, GX_VTXFMT1, n * 4);
        for (uint32_t k = 0; k < n; ++k) {
            const GxOverlayRun &r = g_gxOverlayRuns[base + k];
            const uint32_t c = r.color;
            const uint8_t red = c6to8(c & 0x3F);
            const uint8_t green = c6to8((c >> 6) & 0x3F);
            const uint8_t blue = c6to8((c >> 12) & 0x3F);
            const uint8_t alpha = c6to8((c >> 18) & 0x3F);
            const float x0 = (float)r.x0, x1 = (float)r.x1;
            const float y0 = (float)r.y, y1 = y0 + 1.0f;
            GX_Position3f32(x0, y0, 0.0f);
            GX_Normal3f32(0, 0, 1);
            GX_Color4u8(red, green, blue, alpha);
            GX_Position3f32(x1, y0, 0.0f);
            GX_Normal3f32(0, 0, 1);
            GX_Color4u8(red, green, blue, alpha);
            GX_Position3f32(x1, y1, 0.0f);
            GX_Normal3f32(0, 0, 1);
            GX_Color4u8(red, green, blue, alpha);
            GX_Position3f32(x0, y1, 0.0f);
            GX_Normal3f32(0, 0, 1);
            GX_Color4u8(red, green, blue, alpha);
        }
        GX_End();
        base += n;
    }
    GX_SetNumTexGens(1);
}
#endif

// Hash of the guest memory a texture is decoded from, so that a changed texture is re-decoded.
uint32_t Gpu3DRenderer::gxTextureHash(_Polygon *p)
{
    uint32_t texels = (uint32_t)p->sizeS * p->sizeT, texBytes, palBytes;
    switch (p->textureFmt) {
    case 1:
        texBytes = texels;
        palBytes = 64;
        break;
    case 2:
        texBytes = texels / 4;
        palBytes = 8;
        break;
    case 3:
        texBytes = texels / 2;
        palBytes = 32;
        break;
    case 4:
        texBytes = texels;
        palBytes = 512;
        break;
    case 5:
        texBytes = texels / 4;
        palBytes = 0;
        break;
    case 6:
        texBytes = texels;
        palBytes = 16;
        break;
    default:
        texBytes = texels * 2;
        palBytes = 0;
        break;
    }
    uint32_t h = 0x811C9DC5u;
    const uint32_t off = p->textureAddr & 0x1FFFF;
    if (const uint8_t *slot = core->memory.tex3D[(p->textureAddr >> 17) & 3]) {
        const uint32_t n = (off + texBytes > 0x20000) ? (0x20000 - off) : texBytes;
        h = hashBytes(h, slot + off, n);
    }
    if (p->textureFmt == 5) {
        // 4x4 compressed: the per-block palette words live in slot 1
        const uint32_t idxAddr = 0x20000 + off / 2 + (((p->textureAddr >> 17) == 2) ? 0x10000 : 0);
        if (const uint8_t *slot = core->memory.tex3D[(idxAddr >> 17) & 3]) {
            const uint32_t o = idxAddr & 0x1FFFF, n0 = texels / 8;
            h = hashBytes(h, slot + o, (o + n0 > 0x20000) ? (0x20000 - o) : n0);
        }
    }
    if (palBytes && p->paletteAddr < (6u << 14)) {
        if (const uint8_t *slot = core->memory.pal3D[p->paletteAddr >> 14]) {
            const uint32_t o = p->paletteAddr & 0x3FFF;
            h = hashBytes(h, slot + o, (o + palBytes > 0x4000) ? (0x4000 - o) : palBytes);
        }
    }
    return h;
}

// Find or build the GX texture for a polygon. Returns an index into s_tex, or -1.
int Gpu3DRenderer::gxGetTexture(_Polygon *p)
{
    // Restrict hardware palette lookup to fully mapped contiguous input spans.
    const bool paletteFmt = p->textureFmt >= 2 && p->textureFmt <= 4;
    const uint32_t entries = p->textureFmt == 2 ? 4u : (p->textureFmt == 3 ? 16u : 256u);
    const uint32_t texBytes = (p->sizeS * p->sizeT) >> (p->textureFmt == 2 ? 2 : (p->textureFmt == 3 ? 1 : 0));
    const uint8_t *ciTex = nullptr, *ciPal = nullptr;
#if NOODS_GX_INDEXED
    if (paletteFmt && !s_ciReference && p->textureAddr < 0x80000u &&
        (p->textureAddr & 0x1FFFFu) + texBytes <= 0x20000u && p->paletteAddr < 0x18000u &&
        (p->paletteAddr & 0x3FFFu) + entries * 2 <= 0x4000u) {
        ciTex = getTexture(p->textureAddr);
        ciPal = getPalette(p->paletteAddr);
    }
#endif
    const bool indexed = ciTex && ciPal;
    // The guest memory behind a texture is hashed once per 3D frame, however many polygons use it.
    int found = -1;
#if NOODS_GX_TEX_INDEX
    uint32_t indexSlot;
    found = s_texIndex.find(*p, s_tex, indexSlot);
#else
    for (int i = 0; i < s_texCount; i++) {
        if (GxTextureIndex::same(*p, s_tex[i])) {
            found = i;
            break;
        }
    }
#endif
    const uint32_t texSlotGen = g_vramTex3DGen[(p->textureAddr >> 17) & 3u];
    const uint32_t idxSlotGen = (p->textureFmt == 5)
                                    ? g_vramTex3DGen[((0x20000u + ((p->textureAddr & 0x1FFFFu) >> 1) +
                                                       (((p->textureAddr >> 17) == 2u) ? 0x10000u : 0u)) >>
                                                      17) &
                                                     3u]
                                    : 0u;
    const bool usesPalSlot = (p->textureFmt >= 1 && p->textureFmt <= 4) || p->textureFmt == 6;
    const uint32_t palSlotGen =
        (usesPalSlot && p->paletteAddr < (6u << 14)) ? g_vramPal3DGen[p->paletteAddr >> 14] : 0u;

    if (found >= 0) {
        TexEntry &e = s_tex[found];
        if (e.indexed == indexed) {
            if (e.lastFrame == s_frame) return found;
            // Texture-mapped VRAM cannot be written until remapped. Check only
            // the specific 3D texture/index/palette slots backing this entry so
            // unrelated 2D VRAM bank flips do not trigger texture re-hashing.
            if (e.gen == texSlotGen && e.idxGen == idxSlotGen && e.palGen == palSlotGen) {
                e.lastFrame = s_frame;
                return found;
            }
        }
    }
    const uint32_t hash = gxTextureHash(p);
    if (found >= 0 && s_tex[found].indexed == indexed && s_tex[found].hash == hash) {
        s_tex[found].lastFrame = s_frame;
        s_tex[found].gen = texSlotGen;
        s_tex[found].idxGen = idxSlotGen;
        s_tex[found].palGen = palSlotGen;
        return found;
    }

    const bool alphaFmt = (p->textureFmt == 1 || p->textureFmt == 6);
    const uint32_t w = p->sizeS, h = p->sizeT;
    // Keep capacity sufficient for either representation across VRAM remaps.
    // Palette storage remains immutable while queued GX commands reference it.
    const uint32_t bytes = w * h * (alphaFmt ? 4 : 2) + ((NOODS_GX_INDEXED && paletteFmt) ? 512u : 0u);
    if (found < 0) {
        if (s_texCount >= MAX_TEX || s_texBytes + bytes > MAX_TEX_BYTES) {
            g_gx3dTexAllocFail++;
            return -1;
        }
        void *data = memalign(32, (bytes + 31) & ~31u);
        if (!data) {
            s_texAllocFailed = true;
            g_gx3dTexAllocFail++;
            return -1;
        }
        found = s_texCount++;
        s_texBytes += bytes;
        TexEntry &e = s_tex[found];
        e.addr = p->textureAddr;
        e.pal = p->paletteAddr;
        e.w = w;
        e.h = h;
        e.fmt = p->textureFmt;
        e.trans0 = p->transparent0;
        e.data = data;
        e.bytes = bytes;
#if NOODS_GX_TEX_INDEX
        s_texIndex.insert(indexSlot, found);
#endif
    }
    TexEntry &e = s_tex[found];
    e.hash = hash;
    e.lastFrame = s_frame;
    e.gen = texSlotGen;
    e.idxGen = idxSlotGen;
    e.palGen = palSlotGen;
    e.indexed = indexed;
    if (indexed) {
        uint8_t *pal = (uint8_t *)e.data + w * h * 2; // 32-byte aligned
        memset(pal, 0, 512);
        NoodsGx::packIndices(ciTex, (uint8_t *)e.data, w, h, p->textureFmt);
        NoodsGx::packPalette(ciPal, pal, entries, p->transparent0);
        DCFlushRange(e.data, w * h);
        DCFlushRange(pal, 512);
        GX_InitTlutObj(&e.tlut, pal, GX_TL_RGB5A3, 256);
        GX_InitTexObjCI(&e.obj, e.data, w, h, GX_TF_CI8, GX_CLAMP, GX_CLAMP, GX_FALSE, GX_TLUT0);
        GX_InitTexObjLOD(&e.obj, GX_NEAR, GX_NEAR, 0.0f, 0.0f, 0.0f, GX_FALSE, GX_FALSE, GX_ANISO_1);
        e.wrapS = GX_CLAMP;
        e.wrapT = GX_CLAMP;
        ++g_gxIndexedStats[p->textureFmt - 2];
        g_gxIndexedStats[7] += w * h;
        s_texDirty = true;
        return found;
    }
    if (NOODS_GX_INDEXED && paletteFmt && !s_ciReference) ++g_gxIndexedStats[6];

    // Fast path: decode directly from contiguous VRAM slots into GX 4x4 tiles,
    // avoiding per-texel readTexture() calls and 5->6->5 round-trips.
    uint8_t *dst = (uint8_t *)e.data;
    bool fastDecoded = false;
    const uint32_t texOff = p->textureAddr & 0x1FFFFu;
    const uint32_t palOff = p->paletteAddr & 0x3FFFu;
    if (p->textureAddr < 0x80000u) {
        switch (p->textureFmt) {
        case 1: { // A3I5 -> GX_TF_RGBA8
            const uint32_t need = w * h;
            if (texOff + need <= 0x20000u && p->paletteAddr < 0x18000u && palOff + 64u <= 0x4000u) {
                const uint8_t *src = getTexture(p->textureAddr);
                const uint8_t *pal = getPalette(p->paletteAddr);
                if (src && pal) {
                    uint8_t palR[32];
                    uint16_t palGB[32];
                    for (uint32_t k = 0; k < 32; ++k) {
                        const uint16_t c = U8TO16(pal, k * 2);
                        palR[k] = s_c5to8[c & 0x1Fu];
                        palGB[k] = (uint16_t)(((uint16_t)s_c5to8[(c >> 5) & 0x1Fu] << 8) | s_c5to8[(c >> 10) & 0x1Fu]);
                    }
                    for (uint32_t ty = 0; ty < h; ty += 4) {
                        const uint8_t *r0 = src + ty * w;
                        const uint8_t *r1 = r0 + w;
                        const uint8_t *r2 = r1 + w;
                        const uint8_t *r3 = r2 + w;
                        for (uint32_t tx = 0; tx < w; tx += 4) {
                            const uint8_t *rows4[4] = {r0 + tx, r1 + tx, r2 + tx, r3 + tx};
                            for (uint32_t y = 0; y < 4; ++y) {
                                const uint8_t *srow = rows4[y];
                                uint8_t *ar = dst + y * 8;
                                uint8_t *gb = dst + 32 + y * 8;
                                for (uint32_t x = 0; x < 4; ++x) {
                                    const uint8_t idx = srow[x];
                                    const uint8_t ci = idx & 0x1Fu;
                                    storeBE16(ar + x * 2, (uint16_t)(((uint16_t)s_a3to8[idx >> 5] << 8) | palR[ci]));
                                    storeBE16(gb + x * 2, palGB[ci]);
                                }
                            }
                            dst += 64;
                        }
                    }
                    fastDecoded = true;
                }
            }
            break;
        }
        case 2: { // 4-color 2bpp -> GX_TF_RGB5A3
            const uint32_t need = (w * h) >> 2;
            if (texOff + need <= 0x20000u && p->paletteAddr < 0x18000u && palOff + 8u <= 0x4000u) {
                const uint8_t *src = getTexture(p->textureAddr);
                const uint8_t *pal = getPalette(p->paletteAddr);
                if (src && pal) {
                    uint16_t p5[4];
                    for (uint32_t k = 0; k < 4; ++k)
                        p5[k] = rgb555To5a3(U8TO16(pal, k * 2));
                    if (p->transparent0) p5[0] = 0;
                    const uint32_t stride = w >> 2;
                    for (uint32_t ty = 0; ty < h; ty += 4) {
                        const uint8_t *r0 = src + ty * stride;
                        const uint8_t *r1 = r0 + stride;
                        const uint8_t *r2 = r1 + stride;
                        const uint8_t *r3 = r2 + stride;
                        for (uint32_t tx = 0; tx < stride; ++tx) {
                            const uint8_t b0 = r0[tx], b1 = r1[tx], b2 = r2[tx], b3 = r3[tx];
                            storeBE16(dst + 0, p5[b0 & 3]);
                            storeBE16(dst + 2, p5[(b0 >> 2) & 3]);
                            storeBE16(dst + 4, p5[(b0 >> 4) & 3]);
                            storeBE16(dst + 6, p5[b0 >> 6]);
                            storeBE16(dst + 8, p5[b1 & 3]);
                            storeBE16(dst + 10, p5[(b1 >> 2) & 3]);
                            storeBE16(dst + 12, p5[(b1 >> 4) & 3]);
                            storeBE16(dst + 14, p5[b1 >> 6]);
                            storeBE16(dst + 16, p5[b2 & 3]);
                            storeBE16(dst + 18, p5[(b2 >> 2) & 3]);
                            storeBE16(dst + 20, p5[(b2 >> 4) & 3]);
                            storeBE16(dst + 22, p5[b2 >> 6]);
                            storeBE16(dst + 24, p5[b3 & 3]);
                            storeBE16(dst + 26, p5[(b3 >> 2) & 3]);
                            storeBE16(dst + 28, p5[(b3 >> 4) & 3]);
                            storeBE16(dst + 30, p5[b3 >> 6]);
                            dst += 32;
                        }
                    }
                    fastDecoded = true;
                }
            }
            break;
        }
        case 3: { // 16-color 4bpp -> GX_TF_RGB5A3
            const uint32_t need = (w * h) >> 1;
            if (texOff + need <= 0x20000u && p->paletteAddr < 0x18000u && palOff + 32u <= 0x4000u) {
                const uint8_t *src = getTexture(p->textureAddr);
                const uint8_t *pal = getPalette(p->paletteAddr);
                if (src && pal) {
                    uint16_t p5[16];
                    for (uint32_t k = 0; k < 16; ++k)
                        p5[k] = rgb555To5a3(U8TO16(pal, k * 2));
                    if (p->transparent0) p5[0] = 0;
                    const uint32_t stride = w >> 1;
                    for (uint32_t ty = 0; ty < h; ty += 4) {
                        const uint8_t *r0 = src + ty * stride;
                        const uint8_t *r1 = r0 + stride;
                        const uint8_t *r2 = r1 + stride;
                        const uint8_t *r3 = r2 + stride;
                        for (uint32_t tx = 0; tx < stride; tx += 2) {
                            const uint8_t *rows4[4] = {r0 + tx, r1 + tx, r2 + tx, r3 + tx};
                            for (uint32_t y = 0; y < 4; ++y) {
                                const uint8_t b0 = rows4[y][0], b1 = rows4[y][1];
                                uint8_t *d = dst + y * 8;
                                storeBE16(d + 0, p5[b0 & 0x0Fu]);
                                storeBE16(d + 2, p5[b0 >> 4]);
                                storeBE16(d + 4, p5[b1 & 0x0Fu]);
                                storeBE16(d + 6, p5[b1 >> 4]);
                            }
                            dst += 32;
                        }
                    }
                    fastDecoded = true;
                }
            }
            break;
        }
        case 4: { // 256-color 8bpp -> GX_TF_RGB5A3
            const uint32_t need = w * h;
            if (texOff + need <= 0x20000u && p->paletteAddr < 0x18000u && palOff + 512u <= 0x4000u) {
                const uint8_t *src = getTexture(p->textureAddr);
                const uint8_t *pal = getPalette(p->paletteAddr);
                if (src && pal) {
                    uint16_t p5[256];
                    for (uint32_t k = 0; k < 256; ++k)
                        p5[k] = rgb555To5a3(U8TO16(pal, k * 2));
                    if (p->transparent0) p5[0] = 0;
                    for (uint32_t ty = 0; ty < h; ty += 4) {
                        const uint8_t *r0 = src + ty * w;
                        const uint8_t *r1 = r0 + w;
                        const uint8_t *r2 = r1 + w;
                        const uint8_t *r3 = r2 + w;
                        for (uint32_t tx = 0; tx < w; tx += 4) {
                            const uint8_t *rows4[4] = {r0 + tx, r1 + tx, r2 + tx, r3 + tx};
                            for (uint32_t y = 0; y < 4; ++y) {
                                const uint8_t *srow = rows4[y];
                                uint8_t *d = dst + y * 8;
                                storeBE16(d + 0, p5[srow[0]]);
                                storeBE16(d + 2, p5[srow[1]]);
                                storeBE16(d + 4, p5[srow[2]]);
                                storeBE16(d + 6, p5[srow[3]]);
                            }
                            dst += 32;
                        }
                    }
                    fastDecoded = true;
                }
            }
            break;
        }
        case 5: { // 4x4 compressed -> GX_TF_RGB5A3 (1 palette decode per tile instead of 16)
            const uint32_t numTiles = (w >> 2) * (h >> 2);
            const uint32_t needTex = numTiles * 4u;
            const uint32_t idxAddr = 0x20000u + (texOff >> 1) + (((p->textureAddr >> 17) == 2u) ? 0x10000u : 0u);
            const uint32_t idxOff = idxAddr & 0x1FFFFu;
            const uint32_t needIdx = numTiles * 2u;
            if (texOff + needTex <= 0x20000u && idxAddr < 0x80000u && idxOff + needIdx <= 0x20000u) {
                const uint8_t *src = getTexture(p->textureAddr);
                const uint8_t *idxSrc = getTexture(idxAddr);
                if (src && idxSrc) {
                    for (uint32_t tile = 0; tile < numTiles; ++tile) {
                        const uint16_t palBase = U8TO16(idxSrc, tile * 2);
                        const uint32_t palAddr = p->paletteAddr + (palBase & 0x3FFFu) * 4u;
                        const uint8_t *pal =
                            (palAddr < 0x18000u && (palAddr & 0x3FFFu) <= 0x3FF8u) ? getPalette(palAddr) : nullptr;
                        if (!pal) {
                            // Unmapped or cross-slot palette: fall back per-texel for this tile
                            if (palAddr >= 0x18000u || !getPalette(palAddr)) {
                                memset(dst, 0, 32);
                                dst += 32;
                                continue;
                            }
                            fastDecoded = false;
                            break;
                        }
                        uint16_t tp[4];
                        const uint16_t c0 = U8TO16(pal, 0);
                        const uint16_t c1 = U8TO16(pal, 2);
                        tp[0] = rgb555To5a3(c0);
                        tp[1] = rgb555To5a3(c1);
                        switch (palBase >> 14) {
                        case 0:
                            tp[2] = rgb555To5a3(U8TO16(pal, 4));
                            tp[3] = 0;
                            break;
                        case 1:
                            tp[2] = mix5To5a3(c0, c1, 4u);
                            tp[3] = 0;
                            break;
                        case 2:
                            tp[2] = rgb555To5a3(U8TO16(pal, 4));
                            tp[3] = rgb555To5a3(U8TO16(pal, 6));
                            break;
                        default:
                            tp[2] = mix5To5a3(c0, c1, 3u);
                            tp[3] = mix5To5a3(c0, c1, 5u);
                            break;
                        }
                        const uint8_t *tb = src + tile * 4;
                        for (uint32_t y = 0; y < 4; ++y) {
                            const uint8_t b = tb[y];
                            uint8_t *d = dst + y * 8;
                            storeBE16(d + 0, tp[b & 3]);
                            storeBE16(d + 2, tp[(b >> 2) & 3]);
                            storeBE16(d + 4, tp[(b >> 4) & 3]);
                            storeBE16(d + 6, tp[b >> 6]);
                        }
                        dst += 32;
                    }
                    if (dst == (uint8_t *)e.data + numTiles * 32u) fastDecoded = true;
                }
            }
            break;
        }
        case 6: { // A5I3 -> GX_TF_RGBA8
            const uint32_t need = w * h;
            if (texOff + need <= 0x20000u && p->paletteAddr < 0x18000u && palOff + 16u <= 0x4000u) {
                const uint8_t *src = getTexture(p->textureAddr);
                const uint8_t *pal = getPalette(p->paletteAddr);
                if (src && pal) {
                    uint8_t palR[8];
                    uint16_t palGB[8];
                    for (uint32_t k = 0; k < 8; ++k) {
                        const uint16_t c = U8TO16(pal, k * 2);
                        palR[k] = s_c5to8[c & 0x1Fu];
                        palGB[k] = (uint16_t)(((uint16_t)s_c5to8[(c >> 5) & 0x1Fu] << 8) | s_c5to8[(c >> 10) & 0x1Fu]);
                    }
                    for (uint32_t ty = 0; ty < h; ty += 4) {
                        const uint8_t *r0 = src + ty * w;
                        const uint8_t *r1 = r0 + w;
                        const uint8_t *r2 = r1 + w;
                        const uint8_t *r3 = r2 + w;
                        for (uint32_t tx = 0; tx < w; tx += 4) {
                            const uint8_t *rows4[4] = {r0 + tx, r1 + tx, r2 + tx, r3 + tx};
                            for (uint32_t y = 0; y < 4; ++y) {
                                const uint8_t *srow = rows4[y];
                                uint8_t *ar = dst + y * 8;
                                uint8_t *gb = dst + 32 + y * 8;
                                for (uint32_t x = 0; x < 4; ++x) {
                                    const uint8_t idx = srow[x];
                                    const uint8_t ci = idx & 0x07u;
                                    storeBE16(ar + x * 2, (uint16_t)(((uint16_t)s_a5to8[idx >> 3] << 8) | palR[ci]));
                                    storeBE16(gb + x * 2, palGB[ci]);
                                }
                            }
                            dst += 64;
                        }
                    }
                    fastDecoded = true;
                }
            }
            break;
        }
        default: { // Direct 16-bit -> GX_TF_RGB5A3
            const uint32_t need = w * h * 2u;
            if (texOff + need <= 0x20000u) {
                const uint8_t *src = getTexture(p->textureAddr);
                if (src) {
                    const uint32_t stride = w * 2u;
                    for (uint32_t ty = 0; ty < h; ty += 4) {
                        const uint8_t *r0 = src + ty * stride;
                        const uint8_t *r1 = r0 + stride;
                        const uint8_t *r2 = r1 + stride;
                        const uint8_t *r3 = r2 + stride;
                        for (uint32_t tx = 0; tx < stride; tx += 8) {
                            const uint8_t *rows4[4] = {r0 + tx, r1 + tx, r2 + tx, r3 + tx};
                            for (uint32_t y = 0; y < 4; ++y) {
                                const uint8_t *srow = rows4[y];
                                uint8_t *d = dst + y * 8;
                                for (uint32_t x = 0; x < 4; ++x) {
                                    const uint16_t c = U8TO16(srow, x * 2);
                                    storeBE16(d + x * 2, (c & 0x8000u) ? rgb555To5a3(c) : 0u);
                                }
                            }
                            dst += 32;
                        }
                    }
                    fastDecoded = true;
                }
            }
            break;
        }
        }
    }

    if (!fastDecoded) {
        // Fallback: decode with the software texel reader into GX's 4x4-tiled layout.
        _Polygon tmp = *p;
        tmp.repeatS = tmp.repeatT = tmp.flipS = tmp.flipT = false;
        dst = (uint8_t *)e.data;
        for (uint32_t ty = 0; ty < h; ty += 4) {
            for (uint32_t tx = 0; tx < w; tx += 4) {
                for (uint32_t y = 0; y < 4; y++) {
                    for (uint32_t x = 0; x < 4; x++) {
                        const uint32_t c = readTexture(&tmp, tx + x, ty + y); // a6 b6 g6 r6
                        const uint32_t r = c & 0x3F, g = (c >> 6) & 0x3F, b = (c >> 12) & 0x3F, a = (c >> 18) & 0x3F;
                        const uint32_t i = y * 4 + x;
                        if (alphaFmt) {
                            dst[i * 2] = c6to8(a);
                            dst[i * 2 + 1] = m6to8(r);
                            dst[32 + i * 2] = m6to8(g);
                            dst[32 + i * 2 + 1] = m6to8(b);
                        } else {
                            const uint16_t v = a ? (0x8000 | ((r >> 1) << 10) | ((g >> 1) << 5) | (b >> 1)) : 0;
                            dst[i * 2] = v >> 8;
                            dst[i * 2 + 1] = v & 0xFF;
                        }
                    }
                }
                dst += alphaFmt ? 64 : 32;
            }
        }
    }
    DCFlushRange(e.data, (bytes + 31) & ~31u);
    GX_InitTexObj(&e.obj, e.data, w, h, alphaFmt ? GX_TF_RGBA8 : GX_TF_RGB5A3, GX_CLAMP, GX_CLAMP, GX_FALSE);
    GX_InitTexObjLOD(&e.obj, GX_NEAR, GX_NEAR, 0.0f, 0.0f, 0.0f, GX_FALSE, GX_FALSE, GX_ANISO_1);
    e.wrapS = GX_CLAMP;
    e.wrapT = GX_CLAMP;
    s_texDirty = true;
    return found;
}

// v1.110: shadow polygons, drawn on the CPU over the image read back from GX.
// DS rules: a shadow polygon with ID 0 is a mask and marks the pixels where it is hidden
// behind the scene; a shadow polygon with another ID is drawn where it is visible, the mask
// is set, and the pixel does not belong to a polygon with the same ID (so an object does not
// shadow itself). A pixel takes one shadow per ID.
// v1p291: DS edge marking on the GX path. The EFB has no per-pixel polygon ID, so the ID
// pass above redraws the opaque polygons with their ID as colour and copies the depth out;
// this walks the two read-backs and applies the same rule as the software rasteriser: a
// pixel is marked with its polygon's edge colour when a 4-neighbour belongs to a different
// polygon and this pixel is the nearer of the two.
__attribute__((noinline)) void Gpu3DRenderer::gxApplyEdgeMark()
{
    if (!s_idBuf || !s_zBuf) return;
    ensureFb0();
    uint32_t *const fb = framebuffer[0];
    const uint32_t clearId = (clearColor >> 24) & 0x3F;
    const uint32_t clearZ = (uint32_t)((clearDepth == 0x7FFF) ? 0xFFFFFFu : ((uint32_t)clearDepth << 9));
    // v10a: AA edge-marked pixels carry attrib alpha 0x20 (DS). The rear-plane
    // colour/alpha at a pixel decides the finalize: opaque rear blends the
    // edge colour 32/63 over the rear; empty rear leaves alpha 32 (the 2D
    // compositor then blends 50% over the layer below).
    const bool emAA = (disp3DCnt & BIT(4)) != 0;
    const uint8_t *const emRearImg = (disp3DCnt & BIT(14)) ? core->memory.tex3D[2] : nullptr;
    const uint8_t *const emRearDep = (disp3DCnt & BIT(14)) ? core->memory.tex3D[3] : nullptr;
    const int emOx = clearImageOffset & 0xFF;
    const int emOy = (clearImageOffset >> 8) & 0xFF;
    const uint32_t emClearA5 = (clearColor >> 16) & 0x1F;
    const uint32_t emClear6 = rgba5ToRgba6(clearColor & 0x7FFFu) | ((emClearA5 ? (emClearA5 * 2 + 1) : 0) << 18);
    // v9a: the DS applies fog after edge marking (software renderer
    // finishScanline order), so a marked pixel is fogged using its own depth.
    // The per-pixel polygon fog flag is lost after the EFB readback, so fog
    // marked pixels whenever global fog is active in colour mode.
    const bool fogAfterEM = (disp3DCnt & BIT(7)) && !(disp3DCnt & BIT(6));
    const unsigned emFogShift = (disp3DCnt & 0x0F00) >> 8;
    const uint32_t emFogPx =
        fogAfterEM ? rgba5ToRgba6(((fogColor & 0x001F0000) >> 1) | (fogColor & 0x00007FFF)) : 0;
    auto emFogDensity = [&](uint32_t depth) -> uint8_t {
        const int64_t rel = (int64_t)depth - ((int64_t)fogOffset << 9);
        if (rel < 0) return fogTable[0] == 127 ? 128 : fogTable[0];
        if (emFogShift > 10) return fogTable[31] == 127 ? 128 : fogTable[31];
        const uint64_t s = (uint64_t)(rel >> 2) << emFogShift;
        uint32_t fid = (uint32_t)(s >> 17);
        uint32_t frac = (uint32_t)(s & 0x1FFFF);
        if (fid >= 32) {
            fid = 32;
            frac = 0;
        }
        const unsigned t0 = fogTable[fid ? fid - 1 : 0];
        const unsigned t1 = fogTable[fid > 31 ? 31 : fid];
        const unsigned density = (t0 * (0x20000u - frac) + t1 * frac) >> 17;
        return density == 127 ? 128 : (uint8_t)density;
    };
    auto idAt = [](const uint8_t *base, int x, int y) -> uint32_t {
        const uint8_t *row = base + ((y >> 2) * 32) * 32 + (y & 3) * 8;
        return row[((x >> 3) << 5) + (x & 7)] >> 2;
    };
    auto zAt = [](const uint8_t *base, int x, int y) -> uint32_t {
        const uint8_t *row = base + ((y >> 2) * 64) * 64 + (y & 3) * 8;
        const uint8_t *zt = row + ((x >> 2) << 6) + ((x & 3) << 1);
        return ((uint32_t)zt[1] << 16) | ((uint32_t)zt[32] << 8) | zt[33];
    };
    // v10b: record DS edge bits for every ID-pass polygon (fan-drawn and
    // wireframe ones included; the span path alone left those at the default
    // "may mark", over-marking interior pixels). A polygon only stamps pixels
    // whose ID readback matches its own ID, so the bit kept is the frontmost
    // polygon's; same-ID overlaps compete on uniform depth instead of order.
    memset(s_edgeBuf, 1, sizeof(s_edgeBuf));
    memset(s_edgeZ, 0xFF, sizeof(s_edgeZ));
    {
        const int recCount = core->gpu3D.polygonCountOut < 2048 ? core->gpu3D.polygonCountOut : 2048;
        for (int i = 0; i < recCount; i++) {
            _Polygon *p = &core->gpu3D.polygonsOut[i];
            const bool isWire = (p->alpha == 0 && p->mode != 3 && p->textureFmt == 0 && p->size >= 3);
            const bool isOpaque = !(p->alpha < 0x3F || p->textureFmt == 1 || p->textureFmt == 6 ||
                                    p->mode == 3 || p->size < 3);
            if (!isWire && !isOpaque) continue;
            if (p->wBuffer) continue;
            const Vertex *v0 = &core->gpu3D.verticesOut[p->vertices];
            if (v0->w <= 0) continue;
            int top = 192, bottom = 0;
            bool uniformZ = true;
            for (int j = 0; j < p->size; ++j) {
                const Vertex *v = &core->gpu3D.verticesOut[p->vertices + j];
                if (v->z != v0->z) uniformZ = false;
                if (v->y < top) top = v->y;
                if (v->y > bottom) bottom = v->y;
            }
            if (!uniformZ) continue;
            if (top == bottom) ++bottom;
            polygonTop[i] = top;
            polygonBot[i] = bottom;
            polygonSharesSameIdOpaqueEdge[i] = s_shareIdEdge[i] != 0;
            polyInv[i] = computePolyInvariant(p);
            const int y0 = top < 0 ? 0 : top, y1 = bottom > 192 ? 192 : bottom;
            const uint32_t depthKey = gxDepth24(v0->z);
            gxSpanCapture = true;
            gxSpanFeature = 3;
            for (int y = y0; y < y1; ++y) {
                gxSpanBegin = gxSpanEnd = 0;
                drawPolygon(y, i);
                for (int x = (int)gxSpanBegin; x < (int)gxSpanEnd; ++x) {
                    if ((int)idAt(s_idBuf, x, y) != p->id) continue;
                    uint32_t &bestZ = s_edgeZ[y * 256 + x];
                    if (depthKey < bestZ) {
                        bestZ = depthKey;
                        s_edgeBuf[y * 256 + x] = gxSpanEdge[x];
                    }
                }
            }
            gxSpanCapture = false;
            gxSpanFeature = 0;
        }
        s_edgeBufValid = true;
    }
    for (int y = 0; y < 192; y++) {
        uint32_t *const row = fb + y * 512;
        for (int x = 0; x < 256; x++) {
            const uint32_t id = idAt(s_idBuf, x, y);
            const uint32_t z = zAt(s_zBuf, x, y);
            bool mark = false;
            for (int k = 0; k < 4 && !mark; k++) {
                const int nx = x + ((k == 0) ? -1 : (k == 1) ? 1 : 0);
                const int ny = y + ((k == 2) ? -1 : (k == 3) ? 1 : 0);
                uint32_t nid = clearId, nz = clearZ;
                if (nx >= 0 && nx < 256 && ny >= 0 && ny < 192) {
                    nid = idAt(s_idBuf, nx, ny);
                    nz = zAt(s_zBuf, nx, ny);
                }
                if (nid != id && z < nz) mark = true;   // v6a-R1: with GX_WaitDrawDone() synchronizing s_zBuf/s_idBuf, GX Z24X8 has near=small Z (matches DS depth).
            }
            // v10a: DS only marks true edge-bit pixels (x<=x2 || x>=x3 ||
            // horizontal); the span ID pass records them exactly.
            if (mark && s_edgeBufValid && !s_edgeBuf[y * 256 + x]) mark = false;
            if (mark) {
                uint32_t px = BIT(26) | rgba5ToRgba6((0x1F << 15) | edgeColor[id >> 3]);
                if (fogAfterEM && (z != clearZ || (clearColor & BIT(15)))) {
                    // v9a: fog applies after edge marking; density from the marked
                    // pixel's own depth (colour mode: RGB+alpha blend).
                    const uint8_t density = emFogDensity((int32_t)z);
                    if (density == 0) {
                        px = (px & 0x00ffffffu) | (1u << 26);
                    } else {
                        unsigned a = (((emFogPx >> 18) & 63u) * density + ((px >> 18) & 63u) * (128u - density)) / 128u;
                        unsigned r = (((emFogPx >> 0) & 63u) * density + ((px >> 0) & 63u) * (128u - density)) / 128u;
                        unsigned g = (((emFogPx >> 6) & 63u) * density + ((px >> 6) & 63u) * (128u - density)) / 128u;
                        unsigned b = (((emFogPx >> 12) & 63u) * density + ((px >> 12) & 63u) * (128u - density)) / 128u;
                        px = (1u << 26) | (a << 18) | (b << 12) | (g << 6) | r;
                    }
                }
                if (emAA) {
                    uint32_t rear6 = emClear6;
                    uint32_t rearDepth24 = clearZ;
                    if (emRearImg && emRearDep) {
                        const uint32_t idx = (uint32_t)(((y + emOy) & 0xFF) << 8) + ((x + emOx) & 0xFF);
                        const uint16_t img = U8TO16(emRearImg, idx * 2);
                        const uint16_t dep = U8TO16(emRearDep, idx * 2);
                        const uint16_t d15 = dep & 0x7FFFu;
                        rearDepth24 = (d15 == 0x7FFFu) ? 0xFFFFFFu : ((uint32_t)d15 << 9) | 0x1FFu;
                        if (img & BIT(15))
                            rear6 = rgba5ToRgba6(img & 0x7FFFu) | (63u << 18);
                    }
                    const uint32_t rearA6 = (rear6 >> 18) & 0x3F;
                    if (rearA6 > 0) {
                        if (fogAfterEM) {
                            const uint8_t density = emFogDensity((int32_t)rearDepth24);
                            if (density) {
                                unsigned a = (((emFogPx >> 18) & 63u) * density + rearA6 * (128u - density)) / 128u;
                                unsigned r = (((emFogPx >> 0) & 63u) * density + ((rear6 >> 0) & 63u) * (128u - density)) / 128u;
                                unsigned g = (((emFogPx >> 6) & 63u) * density + ((rear6 >> 6) & 63u) * (128u - density)) / 128u;
                                unsigned b = (((emFogPx >> 12) & 63u) * density + ((rear6 >> 12) & 63u) * (128u - density)) / 128u;
                                rear6 = (a << 18) | (b << 12) | (g << 6) | r;
                            }
                        }
                        const unsigned er = (px >> 0) & 63u, eg = (px >> 6) & 63u, eb = (px >> 12) & 63u;
                        const unsigned rr = ((rear6 >> 0) & 63u) * 31u + er * 32u;
                        const unsigned rg = ((rear6 >> 6) & 63u) * 31u + eg * 32u;
                        const unsigned rb = ((rear6 >> 12) & 63u) * 31u + eb * 32u;
                        px = BIT(26) | (63u << 18) | (((rb + 31u) / 63u) << 12) | (((rg + 31u) / 63u) << 6) | ((rr + 31u) / 63u);
                    } else {
                        px = (px & ~0xFC0000u) | (0x20u << 18);
                    }
                }
                row[x] = px;
                g_gxEdgeDbg[2]++;
            }
        }
    }
}

__attribute__((noinline)) void Gpu3DRenderer::gxDrawShadows()
{
    ensureFb0();
    Gpu3D &g3 = core->gpu3D;
    uint32_t *const fb = framebuffer[0];
    if (!s_shadowIdInit) {
        memset(s_shadowId, 0xFF, sizeof(s_shadowId));
        s_shadowIdInit = true;
    }
    auto bumpStencilGen = [&]() {
        if (++s_stencilGen == 0) {
            memset(s_stencil, 0, sizeof(s_stencil));
            s_stencilGen = 1;
        }
    };
    bumpStencilGen();
    int stencilX0 = 256, stencilX1 = 0, stencilY0 = 192, stencilY1 = 0;
    uint32_t dirtyRows[6] = {};
    const bool blendOn = (disp3DCnt & BIT(3)) != 0;

    auto one = [&](const _Polygon *p, const Vertex *verts) {
        const bool mask = (p->id == 0);
        // v10b: the DS stencil persists across mask/shadow pairs within a
        // frame (cleared only at frame start, above); a later pair's shadow
        // still draws over an earlier pair's masked area (#712). The old
        // generation bump on mask-after-shadow wrongly erased it.
        if (!mask) {
            if (p->alpha == 0) return;
            if (stencilY0 >= stencilY1) {
                g_gx3dDbg[0]++;
                return;
            }
        }

        // Integer X/Y bounds check first to skip float depth divisions on off-stencil/empty polys
        const int n = p->size;
        int yMin = 192, yMax = 0, xMinP = 256, xMaxP = 0;
        for (int j = 0; j < n; j++) {
            const int vxi = verts[j].x, vyi = verts[j].y;
            if (vyi < yMin) yMin = vyi;
            if (vyi > yMax) yMax = vyi;
            if (vxi < xMinP) xMinP = vxi;
            if (vxi > xMaxP) xMaxP = vxi;
        }
        if (yMin < 0) yMin = 0;
        if (yMax > 192) yMax = 192;
        if (!mask) {
            if (yMin < stencilY0) yMin = stencilY0;
            if (yMax > stencilY1) yMax = stencilY1;
            if (xMaxP <= stencilX0 || xMinP >= stencilX1) {
                g_gx3dDbg[0]++;
                return;
            }
        }
        if (yMin >= yMax || xMinP >= xMaxP) {
            g_gx3dDbg[0]++;
            return;
        }

        // vertices: screen position and the same depth value that was sent to GX
        float vx[10], vy[10], vd[10];
        if (p->wBuffer) {
            for (int j = 0; j < n; j++) {
                const Vertex *v = &verts[j];
                const float fw = v->w ? (float)(uint32_t)v->w : 1.0f;
                float d = 1.0f - gxWMin / fw;
                if (d < 0.0f) d = 0.0f;
                if (d > 0.99998f) d = 0.99998f;
                vx[j] = (float)v->x;
                vy[j] = (float)v->y;
                vd[j] = d * 16777215.0f;
            }
        } else {
            constexpr float kInv24 = 1.0f / 16777216.0f;
            for (int j = 0; j < n; j++) {
                const Vertex *v = &verts[j];
                float d = gxDepthF(v->z);
                if (d < 0.0f) d = 0.0f;
                if (d > 0.99998f) d = 0.99998f;
                vx[j] = (float)v->x;
                vy[j] = (float)v->y;
                vd[j] = d * 16777215.0f;
            }
        }
        if (p->crossed && n >= 4) {
            float t;
            t = vx[2];
            vx[2] = vx[3];
            vx[3] = t;
            t = vy[2];
            vy[2] = vy[3];
            vy[3] = t;
            t = vd[2];
            vd[2] = vd[3];
            vd[3] = t;
        }

        // Precompute non-horizontal edges once per polygon (avoids per-scanline fdivs)
        int eCount = 0;
        float ey0[10], ey1[10], ex0[10], ed0[10], edx[10], edd[10];
        for (int j = 0; j < n; j++) {
            const int k = (j + 1 == n) ? 0 : j + 1;
            const float y0 = vy[j], y1 = vy[k];
            if (y0 == y1) continue;
            const float invDy = 1.0f / (y1 - y0);
            const float sx = (vx[k] - vx[j]) * invDy;
            const float sd = (vd[k] - vd[j]) * invDy;
            if (y0 < y1) {
                ey0[eCount] = y0;
                ey1[eCount] = y1;
                ex0[eCount] = vx[j];
                ed0[eCount] = vd[j];
            } else {
                ey0[eCount] = y1;
                ey1[eCount] = y0;
                ex0[eCount] = vx[k];
                ed0[eCount] = vd[k];
            }
            edx[eCount] = sx;
            edd[eCount] = sd;
            eCount++;
        }

        // Precompute constant horizontal depth gradient for planar triangles & quads
        // when the polygon spans >= 2 scanlines (eliminates per-scanline fdiv + float->int LHS).
        bool hasConstDStep = false;
        float constDStep = 0.0f;
        int32_t constDStepFix = 0;
        if ((yMax - yMin) >= 2 && (n == 3 || n == 4)) {
            const float dx1 = vx[1] - vx[0], dy1 = vy[1] - vy[0];
            const float dx2 = vx[2] - vx[0], dy2 = vy[2] - vy[0];
            const float area = dx1 * dy2 - dx2 * dy1;
            if (area > 1e-4f || area < -1e-4f) {
                const float invArea = 1.0f / area;
                const float gx = ((vd[1] - vd[0]) * dy2 - (vd[2] - vd[0]) * dy1) * invArea;
                if (n == 3) {
                    constDStep = gx;
                    constDStepFix = (int32_t)(gx * 128.0f);
                    hasConstDStep = true;
                } else {
                    const float gy = (dx1 * (vd[2] - vd[0]) - dx2 * (vd[1] - vd[0])) * invArea;
                    const float d3Err = (vd[0] + gx * (vx[3] - vx[0]) + gy * (vy[3] - vy[0])) - vd[3];
                    if (d3Err > -1.0f && d3Err < 1.0f) {
                        constDStep = gx;
                        constDStepFix = (int32_t)(gx * 128.0f);
                        hasConstDStep = true;
                    }
                }
            }
        }

        const uint32_t col = verts[0].color;
        const uint32_t sr = col & 0x3F, sg = (col >> 6) & 0x3F, sb = (col >> 12) & 0x3F, sa = p->alpha;
        const uint8_t curGen = s_stencilGen;

        float fy = (float)yMin + 0.5f;
        for (int y = yMin; y < yMax; y++, fy += 1.0f) {
            float xl = 1e9f, xr = -1e9f, dl = 0, dr = 0;
            for (int e = 0; e < eCount; e++) {
                if (fy < ey0[e] || fy >= ey1[e]) continue;
                const float dy = fy - ey0[e];
                const float x = ex0[e] + edx[e] * dy;
                const float d = ed0[e] + edd[e] * dy;
                if (x < xl) {
                    xl = x;
                    dl = d;
                }
                if (x > xr) {
                    xr = x;
                    dr = d;
                }
            }
            if (xr <= xl) continue;
            int x0 = (int)(xl + 0.5f), x1 = (int)(xr + 0.5f);
            if (x0 < 0) x0 = 0;
            if (x1 > 256) x1 = 256;
            if (!mask) {
                if (x0 < stencilX0) x0 = stencilX0;
                if (x1 > stencilX1) x1 = stencilX1;
                if (x0 >= x1) continue;
            } else if (x0 >= x1) {
                continue;
            }
            const float dStep = hasConstDStep ? constDStep : ((dr - dl) / (xr - xl));
            const int32_t dStepFix = hasConstDStep ? constDStepFix : (int32_t)(dStep * 128.0f);
            float d = dl + dStep * ((float)x0 + 0.5f - xl);
            const uint8_t *zrow4 = s_zBuf + ((y >> 2) * 64) * 64 + (y & 3) * 8;
            const int rowBase = y * 256;

            if (mask) {
                uint8_t *stRow = s_stencil + rowBase;
                if (dl < 0.0f && dr < 0.0f) continue;
                if (dl >= 16777215.0f && dr >= 16777215.0f) {
                    memset(stRow + x0, curGen, (size_t)(x1 - x0));
                    if (x0 < stencilX0) stencilX0 = x0;
                    if (x1 > stencilX1) stencilX1 = x1;
                    if (y < stencilY0) stencilY0 = y;
                    if (y + 1 > stencilY1) stencilY1 = y + 1;
                    continue;
                }
                int32_t dFix = (int32_t)(d * 128.0f);
                int hitMin = x1, hitMax = x0;
                int x = x0;
                while (x < x1 && (x & 3)) {
                    const uint8_t *zt = zrow4 + ((x >> 2) << 6) + ((x & 3) << 1);
                    const int32_t zbFix = (int32_t)((((uint32_t)zt[1] << 16) | ((uint32_t)zt[32] << 8) | zt[33]) << 7);
                    if (dFix >= zbFix) {
                        stRow[x] = curGen;
                        if (x < hitMin) hitMin = x;
                        hitMax = x + 1;
                    }
                    x++;
                    dFix += dStepFix;
                }
                const uint32_t curGen4 = (uint32_t)curGen * 0x01010101u;
                const uint32_t *zTile = (const uint32_t *)(zrow4 + ((x >> 2) << 6));
                for (; x + 4 <= x1; x += 4, zTile += 16) {
                    const uint32_t hi01 = zTile[0], lo01 = zTile[8];
                    const uint32_t hi23 = zTile[1], lo23 = zTile[9];
                    const int32_t d0 = dFix;
                    const int32_t d1 = d0 + dStepFix;
                    const int32_t d2 = d1 + dStepFix;
                    const int32_t d3 = d2 + dStepFix;
                    dFix = d3 + dStepFix;
                    const int32_t zb0 = (int32_t)(((hi01 & 0x00FF0000u) | (lo01 >> 16)) << 7);
                    const int32_t zb1 = (int32_t)((((hi01 & 0x000000FFu) << 16) | (lo01 & 0xFFFFu)) << 7);
                    const int32_t zb2 = (int32_t)(((hi23 & 0x00FF0000u) | (lo23 >> 16)) << 7);
                    const int32_t zb3 = (int32_t)((((hi23 & 0x000000FFu) << 16) | (lo23 & 0xFFFFu)) << 7);
                    const bool h0 = d0 >= zb0, h1 = d1 >= zb1, h2 = d2 >= zb2, h3 = d3 >= zb3;
                    if (h0 & h1 & h2 & h3) {
                        *(uint32_t *)(stRow + x) = curGen4;
                        if (x < hitMin) hitMin = x;
                        hitMax = x + 4;
                    } else if (h0 | h1 | h2 | h3) {
                        if (h0) {
                            stRow[x] = curGen;
                            if (x < hitMin) hitMin = x;
                            hitMax = x + 1;
                        }
                        if (h1) {
                            stRow[x + 1] = curGen;
                            if (x + 1 < hitMin) hitMin = x + 1;
                            hitMax = x + 2;
                        }
                        if (h2) {
                            stRow[x + 2] = curGen;
                            if (x + 2 < hitMin) hitMin = x + 2;
                            hitMax = x + 3;
                        }
                        if (h3) {
                            stRow[x + 3] = curGen;
                            if (x + 3 < hitMin) hitMin = x + 3;
                            hitMax = x + 4;
                        }
                    }
                }
                for (; x < x1; x++, dFix += dStepFix) {
                    const uint8_t *zt = zrow4 + ((x >> 2) << 6) + ((x & 3) << 1);
                    const int32_t zbFix = (int32_t)((((uint32_t)zt[1] << 16) | ((uint32_t)zt[32] << 8) | zt[33]) << 7);
                    if (dFix >= zbFix) {
                        stRow[x] = curGen;
                        if (x < hitMin) hitMin = x;
                        hitMax = x + 1;
                    }
                }
                if (hitMin < hitMax) {
                    if (hitMin < stencilX0) stencilX0 = hitMin;
                    if (hitMax > stencilX1) stencilX1 = hitMax;
                    if (y < stencilY0) stencilY0 = y;
                    if (y + 1 > stencilY1) stencilY1 = y + 1;
                }
            } else {
                const uint8_t *stRow = s_stencil + rowBase;
                uint8_t *shRow = s_shadowId + rowBase;
                const uint8_t *irow8 = s_idBuf + ((y >> 2) * 32) * 32 + (y & 3) * 8;
                uint32_t *fbRow = fb + y * 512;
                const uint8_t pid = p->id;
                int32_t dFix = (int32_t)(d * 128.0f);
                const uint32_t curGen4 = (uint32_t)curGen * 0x01010101u;
                bool wroteRow = false;
                auto shadePx = [&](int pxIdx) {
                    if (shRow[pxIdx] == pid) return;
                    const uint32_t dstId = irow8[((pxIdx >> 3) << 5) + (pxIdx & 7)] >> 2;
                    if (dstId == pid) return;
                    shRow[pxIdx] = pid;
                    uint32_t &px = fbRow[pxIdx];
                    const uint32_t c = px;
                    uint32_t r = c & 0x3F, g = (c >> 6) & 0x3F, b = (c >> 12) & 0x3F, a = (c >> 18) & 0x3F;
                    if (blendOn && a) {
                        r = (sr * (sa + 1) + r * (63 - sa)) >> 6;
                        g = (sg * (sa + 1) + g * (63 - sa)) >> 6;
                        b = (sb * (sa + 1) + b * (63 - sa)) >> 6;
                        if (sa > a) a = sa;
                    } else {
                        r = sr;
                        g = sg;
                        b = sb;
                        a = sa;
                    }
                    px = BIT(26) | (a << 18) | (b << 12) | (g << 6) | r;
                    wroteRow = true;
                    g_gx3dDbg[1]++;
                };
                int x = x0;
                while (x < x1 && (x & 3)) {
                    if (stRow[x] == curGen) {
                        const uint8_t *zt = zrow4 + ((x >> 2) << 6) + ((x & 3) << 1);
                        const int32_t zbFix =
                            (int32_t)((((uint32_t)zt[1] << 16) | ((uint32_t)zt[32] << 8) | zt[33]) << 7);
                        if (dFix < zbFix) shadePx(x);
                    }
                    x++;
                    dFix += dStepFix;
                }
                const uint32_t *zTile = (const uint32_t *)(zrow4 + ((x >> 2) << 6));
                for (; x + 4 <= x1; x += 4, zTile += 16) {
                    const uint32_t st4 = *(const uint32_t *)(stRow + x);
                    const uint32_t diff = st4 ^ curGen4;
                    if ((((diff - 0x01010101u) & ~diff) & 0x80808080u) == 0u) {
                        dFix += dStepFix * 4;
                        continue;
                    }
                    const uint32_t hi01 = zTile[0], lo01 = zTile[8];
                    const uint32_t hi23 = zTile[1], lo23 = zTile[9];
                    const int32_t d0 = dFix;
                    const int32_t d1 = d0 + dStepFix;
                    const int32_t d2 = d1 + dStepFix;
                    const int32_t d3 = d2 + dStepFix;
                    dFix = d3 + dStepFix;
                    const int32_t zb0 = (int32_t)(((hi01 & 0x00FF0000u) | (lo01 >> 16)) << 7);
                    const int32_t zb1 = (int32_t)((((hi01 & 0x000000FFu) << 16) | (lo01 & 0xFFFFu)) << 7);
                    const int32_t zb2 = (int32_t)(((hi23 & 0x00FF0000u) | (lo23 >> 16)) << 7);
                    const int32_t zb3 = (int32_t)((((hi23 & 0x000000FFu) << 16) | (lo23 & 0xFFFFu)) << 7);
                    if ((d0 < zb0) && ((diff & 0xFF000000u) == 0u)) shadePx(x);
                    if ((d1 < zb1) && ((diff & 0x00FF0000u) == 0u)) shadePx(x + 1);
                    if ((d2 < zb2) && ((diff & 0x0000FF00u) == 0u)) shadePx(x + 2);
                    if ((d3 < zb3) && ((diff & 0x000000FFu) == 0u)) shadePx(x + 3);
                }
                for (; x < x1; x++, dFix += dStepFix) {
                    if (stRow[x] == curGen) {
                        const uint8_t *zt = zrow4 + ((x >> 2) << 6) + ((x & 3) << 1);
                        const int32_t zbFix =
                            (int32_t)((((uint32_t)zt[1] << 16) | ((uint32_t)zt[32] << 8) | zt[33]) << 7);
                        if (dFix < zbFix) shadePx(x);
                    }
                }
                if (wroteRow) dirtyRows[y >> 5] |= 1u << (y & 31);
            }
        }
        g_gx3dDbg[0]++;
    };
    for (int s = 0; s < s_shadowPolyCount; s++) {
        const _Polygon *p = &g3.polygonsOut[s_shadowPolys[s]];
        one(p, &g3.verticesOut[p->vertices]);
    }
    for (int w = 0; w < 6; w++) {
        uint32_t m = dirtyRows[w];
        while (m) {
            const int bit = __builtin_ctz(m);
            const int y = (w << 5) + bit;
            memset(s_shadowId + y * 256, 0xFF, 256);
            hwLineAlphaClass[y] = 2;
            m &= m - 1u;
        }
    }
#ifdef GX3D_FORCE_SHADOW
    { // self-test: a mask far behind the scene and a half-black shadow in front, ID 5
        _Polygon q;
        q.mode = 3;
        q.size = 4;
        q.alpha = 0x20;
        Vertex v[4];
        const int xs[4] = {40, 200, 200, 40}, ys[4] = {60, 60, 170, 170};
        for (int j = 0; j < 4; j++) {
            v[j].x = xs[j];
            v[j].y = ys[j];
            v[j].w = 1;
            v[j].color = 0;
        }
        q.id = 0;
        for (int j = 0; j < 4; j++)
            v[j].z = 0xF00000;
        one(&q, v);
        q.id = 5;
        for (int j = 0; j < 4; j++)
            v[j].z = 0x000100;
        one(&q, v);
    }
#endif
    // debug: one depth sample from the top-left pixel and from the centre
    g_gx3dDbg[2] = ((uint32_t)s_zBuf[1] << 16) | ((uint32_t)s_zBuf[32] << 8) | s_zBuf[33];
    g_gx3dDbg[3] = s_idBuf[0];
    g_gx3dDbg[4] = ((uint32_t)s_zBuf[0] << 24) | ((uint32_t)s_zBuf[1] << 16) | ((uint32_t)s_zBuf[32] << 8) | s_zBuf[33];
}

void Gpu3DRenderer::drawFrameGx()
{
#if NOODS_POLY_TRACE
    { extern bool g_noodsPolyLogOn; noodsPolyLog = g_noodsPolyLogOn; }
#endif
    Gpu3D &g3 = core->gpu3D;
    const int polyCount = g3.polygonCountOut;
    // v15d: no row has a destination yet.
    for (int y = 0; y < 192; ++y) gxSpanDst[y] = GxSpanDstRow{-1, 0, 0, 0, 0, 0};

    // v15b: the DS suppresses edge marking (and the "unusual fill" span rules) at an
    // edge shared by two size-3 opaque polygons with the SAME polygon ID. drawPolygon()
    // takes that as `polygonSharesSameIdOpaqueEdge`, and the software renderer derives
    // the flag for the whole frame up front (gpu_3d_renderer.cpp:~620). The GX path
    // used to hard-code the flag to false, so those edges were filled and edge-marked
    // wrongly in edge-marking scenes (#132/#133 = poly 37/38).
    {
        const int n = polyCount < 2048 ? polyCount : 2048;
        for (int i = 0; i < n; i++) s_shareIdEdge[i] = 0;
        if (disp3DCnt & BIT(5)) {
            // Opaque polygons grouped by ID: a shared edge can only exist inside one ID,
            // and grouping keeps the pairwise scan small (per-ID buckets, not O(n^2)).
            static int16_t bucketHead[64];
            static int16_t bucketNext[2048];
            for (int id = 0; id < 64; id++) bucketHead[id] = -1;
            for (int i = n - 1; i >= 0; i--) {
                const _Polygon *p = &g3.polygonsOut[i];
                const int pid = p->id & 0x3F;
                bucketNext[i] = (p->size >= 3 && p->alpha == 63) ? bucketHead[pid] : -1;
                if (p->size >= 3 && p->alpha == 63) bucketHead[pid] = (int16_t)i;
            }
            for (int i = 0; i < n; i++) {
                const _Polygon *polygon = &g3.polygonsOut[i];
                // only the LOW polygon of a pair needs to start the search
                if (polygon->size != 3 || polygon->alpha != 63 || s_shareIdEdge[i]) continue;
                const int pid = polygon->id & 0x3F;
                for (int o = bucketNext[i]; o >= 0; o = bucketNext[o]) {
                    const _Polygon *other = &g3.polygonsOut[o];
                    if (other->size < 3 || other->alpha != 63 || (other->id & 0x3F) != pid) continue;
                    bool shared = false;
                    for (int a = 0; a < 3 && !shared; a++) {
                        const Vertex *a0 = &g3.verticesOut[polygon->vertices + a];
                        const Vertex *a1 = &g3.verticesOut[polygon->vertices + ((a + 1) % 3)];
                        for (int b = 0; b < other->size; b++) {
                            const Vertex *b0 = &g3.verticesOut[other->vertices + b];
                            const Vertex *b1 = &g3.verticesOut[other->vertices + ((b + 1) % other->size)];
                            if ((a0->x == b0->x && a0->y == b0->y && a1->x == b1->x && a1->y == b1->y) ||
                                (a0->x == b1->x && a0->y == b1->y && a1->x == b0->x && a1->y == b0->y)) {
                                shared = true;
                                break;
                            }
                        }
                    }
                    if (shared) {
                        s_shareIdEdge[i] = 1;
                        if (other->size == 3) s_shareIdEdge[o] = 1;
                    }
                }
            }
        }
    }
#if NOODS_GX_INDEXED_VERIFY
    // Compare actual GX EFB readbacks for the SAME immutable polygon list,
    // first with the original expanded texture, then with CI8 + hardware TLUT.
    // Both complete their fences. This is deliberately not a speed build.
    static unsigned verifyCandidates = 0;
    bool hasPalette = false;
    if (!s_ciVerifyActive)
        for (int i = 0; i < polyCount && i < 2048; ++i)
            hasPalette |= g3.polygonsOut[i].textureFmt >= 2 && g3.polygonsOut[i].textureFmt <= 4;
    if (!s_ciVerifyActive && hasPalette && (++verifyCandidates % 13u) == 1u && g_gxIndexedStats[4] < 48) {
        static uint32_t reference[256 * 192];
        s_ciVerifyActive = true;
        s_ciReference = true;
        freeAllTextures();
        drawFrameGx();
        for (int y = 0; y < 192; ++y)
            memcpy(reference + y * 256, framebuffer[0] + y * 512, 256 * 4);
        s_ciReference = false;
        freeAllTextures();
        drawFrameGx();
        for (int y = 0; y < 192; ++y)
            for (int x = 0; x < 256; ++x)
                g_gxIndexedStats[5] += reference[y * 256 + x] != framebuffer[0][y * 512 + x];
        ++g_gxIndexedStats[4];
        s_ciVerifyActive = false;
        return;
    }
#endif
    s_frame++;
    ++g_gx3dDbg[6];
#if NOODS_V161_GX_OVERLAY
    // Fast path: when the cached primitive list covers the full 3D image,
    // GX can draw it directly. Skip normal polygon submission, texture
    // resolution, span capture, depth setup, and the CPU shadow pass.
    if (g_gxOverlayActive && g_gxOverlayRunCount) {
        gx3dWaitPendingDrawDone();
        s_copyIdx = (s_copyIdx + 1) % 3;
        uint8_t *dstCopyBuf = allocCopyBuf(s_copyIdx);
        if (!s_scratch) s_scratch = (uint8_t *)memalign(32, 256 * 192 / 2);
        Wii_GxLock();
        GX_SetPixelFmt(GX_PF_RGBA6_Z24, GX_ZC_LINEAR);
        GX_SetViewport(0, 0, 256, 192, 0, 1);
        GX_SetScissor(0, 0, 256, 192);
        Mtx44 proj;
        guOrtho(proj, 0, 192, 0, 256, 0, 1);
        GX_LoadProjectionMtx(proj, GX_ORTHOGRAPHIC);
        Mtx ident;
        guMtxIdentity(ident);
        GX_LoadPosMtxImm(ident, GX_PNMTX0);
        GX_SetCurrentMtx(GX_PNMTX0);
        GX_SetZCompLoc(GX_FALSE);
        GX_SetCullMode(GX_CULL_NONE);
        GX_SetClipMode(GX_CLIP_DISABLE);
        GX_SetDither(GX_FALSE);
        GX_SetColorUpdate(GX_TRUE);
        GX_SetAlphaUpdate(GX_TRUE);
        GX_SetDstAlpha(GX_DISABLE, 0);
        GX_SetNumChans(1);
        GX_SetChanCtrl(GX_COLOR0A0, GX_DISABLE, GX_SRC_REG, GX_SRC_VTX, GX_LIGHTNULL, GX_DF_NONE, GX_AF_NONE);
        GX_ClearVtxDesc();
        GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
        GX_SetVtxDesc(GX_VA_NRM, GX_DIRECT);
        GX_SetVtxDesc(GX_VA_CLR0, GX_DIRECT);
        GX_SetVtxAttrFmt(GX_VTXFMT1, GX_VA_POS, GX_POS_XYZ, GX_F32, 0);
        GX_SetVtxAttrFmt(GX_VTXFMT1, GX_VA_NRM, GX_NRM_XYZ, GX_F32, 0);
        GX_SetVtxAttrFmt(GX_VTXFMT1, GX_VA_CLR0, GX_CLR_RGBA, GX_RGBA8, 0);
        GX_SetNumTexGens(0);
        GX_SetNumTevStages(1);
        GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
        GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
        GX_SetFog(GX_FOG_NONE, 0.0f, 1.0f, 0.0f, 1.0f, (GXColor){0, 0, 0, 0});
        GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
        GX_SetZMode(GX_FALSE, GX_ALWAYS, GX_FALSE);
        GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
        GX_PixModeSync();
        gx3d_submitOverlay();

        Wii_GxCopyFilter(false);
        DCInvalidateRange(dstCopyBuf, 256 * 192 * 4);
        GX_SetTexCopySrc(0, 0, 256, 192);
        GX_SetTexCopyDst(256, 192, GX_TF_RGBA8, GX_FALSE);
        GX_CopyTex(dstCopyBuf, GX_FALSE);
        GX_PixModeSync();
        Wii_GxRestoreDisplayState();
        if (s_scratch) {
            GX_SetTexCopySrc(0, 0, 256, 192);
            GX_SetTexCopyDst(256, 192, GX_TF_I4, GX_FALSE);
            GX_CopyTex(s_scratch, GX_TRUE);
            GX_PixModeSync();
        }
#if NOODS_GX_UNLOCK_WAIT
        GX_SetDrawDone();
        Wii_GxUnlock();
        GX_WaitDrawDone();
#else
        GX_Flush();
        GX_DrawDone();
        Wii_GxUnlock();
#endif
        ensureFb0();
        unpackEfbRgba8(dstCopyBuf, framebuffer[0], hwLineAlphaClass);
        hwDirectTex = nullptr;
        hwCpuUnpacked = true;
        PPCIrqState st = PPCIrqLockByMsr();
        for (int i = 0; i < 192 * 2; i++)
            ready[i] = 3;
        PPCIrqUnlockByMsr(st);
        return;
    }
#endif
#if GX3D_EMPTY_SELFTEST
    if (!s_emptyTestDone && polyCount == 0) {
        s_emptyTestDone = s_emptyTestBypass = true;
        const uint32_t savedColor = clearColor;
        uint32_t bad = 0, tested = 0;
        FILE *test = fopen("sd:/empty-selftest.log", "w");
        // Exercise every 5-bit input value in each independent color/alpha
        // channel against the actual GX RGBA6 clear/copy/unpack path.
        for (uint32_t i = 0; i < 40; ++i) {
            uint32_t c = ((i * 7) & 31) | (((i * 13) & 31) << 5) | (((i * 23) & 31) << 10) | ((i & 31) << 16);
            if (i >= 32) c = 0x7FFFu | (((i - 32) * 4u) << 16);
            clearColor = c;
            drawFrameGx(); // forced reference path; fence completes before read
            const uint32_t a5 = (c >> 16) & 31u;
            const uint32_t expected = BIT(26) | rgba5ToRgba6(c & 0x7FFFu) | ((a5 ? a5 * 2u + 1u : 0u) << 18);
            uint32_t mismatches = 0;
            for (int y = 0; y < 192; ++y)
                for (int x = 0; x < 256; ++x)
                    mismatches += framebuffer[0][y * 512 + x] != expected;
            bad += mismatches != 0;
            ++tested;
            if (test)
                fprintf(test, "clear=%08X expected=%08X actual=%08X mismatched_pixels=%u\n", c, expected,
                        framebuffer[0][0], mismatches);
        }
        if (test) {
            fprintf(test, "SUMMARY tested=%u failed=%u\n", tested, bad);
            fclose(test);
        }
        clearColor = savedColor;
        s_emptyTestBypass = false;
    }
#endif
#if NOODS_GX_EMPTY_FAST
    // With no polygons, no clear-image mode and no injected shadow test, the
    // exact result is the constant RGBA6 clear value. Match the GX clear
    // quad's 5-to-6 expansion, including its special zero-alpha mapping.
    // This still processes the frame and publishes every ready scanline;
    // only an unnecessary EFB clear/copy/fence/unpack round trip is removed.
#ifndef GX3D_FORCE_SHADOW
    if (polyCount == 0 && !(disp3DCnt & BIT(14)) && !((disp3DCnt & BIT(7)) && (clearColor & BIT(15)))
#if GX3D_EMPTY_SELFTEST
        && !s_emptyTestBypass
#endif
    ) {
        const uint32_t a5 = gxClearAlpha5(clearColor);
        const uint32_t color = BIT(26) | rgba5ToRgba6(clearColor & 0x7FFFu) | ((a5 ? a5 * 2u + 1u : 0u) << 18);
        const uint8_t cls = ((color & 0xFC0000u) == 0u) ? 0u : (((color & 0xFC0000u) == 0xFC0000u) ? 1u : 2u);
        ensureFb0();
        for (int y = 0; y < 192; ++y) {
            for (int x = 0; x < 256; ++x)
                framebuffer[0][y * 512 + x] = color;
            hwLineAlphaClass[y] = cls;
        }
        hwDirectTex = nullptr;
        hwClearOpaque = (a5 == 31u);
        hwCpuUnpacked = true;
        PPCIrqState irq = PPCIrqLockByMsr();
        for (int i = 0; i < 192 * 2; ++i)
            ready[i] = 3;
        PPCIrqUnlockByMsr(irq);
        ++g_gx3dDbg[5];
        return;
    }
#endif
#endif

    gx3dWaitPendingDrawDone();
    s_copyIdx = (s_copyIdx + 1) % 3;
    uint8_t *dstCopyBuf = allocCopyBuf(s_copyIdx);

    // CPU-only preparation does not own the display/GX mutex. The previous
    // emulation draw completed before its arrays/textures can be reused.
    // Drop the texture cache when it is full; it refills from the polygons in use.
    maybeEvictTexturesBeforeFrame();

    // Resolve textures first so that the cache state is known before any drawing.
    static int16_t texIdx[2048];
    {
        // consecutive polygons usually share a texture: remember the last lookup
        const _Polygon *lp = nullptr;
        int lastIdx = -1;
        for (int i = 0; i < polyCount && i < 2048; i++) {
            _Polygon *p = &g3.polygonsOut[i];
            // v10a: DISP3DCNT BIT0 (texture enable) off draws untextured (#593).
            if (p->textureFmt == 0 || p->sizeS < 8 || p->sizeT < 8 || !(disp3DCnt & BIT(0))) {
                texIdx[i] = -1;
                continue;
            }
            if (lp && lp->textureAddr == p->textureAddr && lp->paletteAddr == p->paletteAddr && lp->sizeS == p->sizeS &&
                lp->sizeT == p->sizeT && lp->textureFmt == p->textureFmt && lp->transparent0 == p->transparent0) {
                texIdx[i] = lastIdx;
                continue;
            }
            texIdx[i] = lastIdx = gxGetTexture(p);
            lp = p;
        }
    }

    // Depth: the z-buffer value is linear in screen space and used as is. In w-buffer mode
    // 1 - wMin / w is used: it is monotonic in w and, unlike w, linear in screen space.
    // Fused pre-pass computes wBuf/wMin, indexed vertex offsets, and shadow polygon count together.
    bool wBuf = false;
    float wMin = 1.0f;
    int shadowMaskCount = 0, shadowDrawCount = 0;
    s_shadowPolyCount = 0;
#if NOODS_V130_GX
    uint32_t vertexCount = 0;
#endif
    {
        uint32_t m = 0xFFFFFFFFu;
        for (int i = 0; i < polyCount; i++) {
            const _Polygon *p = &g3.polygonsOut[i];
            if (p->wBuffer) wBuf = true;
            if (i < 2048) {
#if NOODS_V130_GX
                s_vertexBase[i] = (uint16_t)vertexCount;
                if (p->mode != 3 && p->size >= 3 && p->alpha != 0) vertexCount += p->size;
#endif
                if (p->mode == 3 && p->size >= 3) {
                    s_shadowPolys[s_shadowPolyCount++] = (uint16_t)i;
                    if (p->id == 0)
                        shadowMaskCount++;
                    else if (p->alpha != 0)
                        shadowDrawCount++;
                }
            }
            if (p->wBuffer) {
                for (int j = 0; j < p->size; j++) {
                    const uint32_t w = (uint32_t)g3.verticesOut[p->vertices + j].w;
                    if (w && w < m) m = w;
                }
            }
        }
        if (m != 0xFFFFFFFFu) wMin = (float)m;
    }
    gxWMin = wMin;

#if NOODS_V130_GX
    if (vertexCount > s_vertexCapacity) {
        // Old data was consumed by the previous frame's DrawDone. Keep the old
        // allocation on failure and fall back to direct submission this frame.
        const uint32_t capacity = (vertexCount + 255u) & ~255u;
        GxVertex *data = (GxVertex *)memalign(32, (capacity * sizeof(GxVertex) + 31u) & ~31u);
        if (data) {
            free(s_vertices);
            s_vertices = data;
            s_vertexCapacity = capacity;
        }
    }
    const bool indexed = vertexCount != 0 && vertexCount <= s_vertexCapacity;
    if (indexed) {
        for (int i = 0; i < polyCount && i < 2048; ++i) {
            _Polygon *p = &g3.polygonsOut[i];
            const int n = p->size, ti = texIdx[i];
            if (p->mode == 3 || n < 3 || p->alpha == 0) continue;
            const Vertex *const baseV = &g3.verticesOut[p->vertices];
            const bool crossed = p->crossed && n >= 4;
            const bool hasTex = ti >= 0;
            g_gxMod6 = hasTex; // see v6to8(): pre-scale channels only when modulating
            uint32_t wMax = 1;
            float fwMax = 1.0f, sScale = 0.0f, tScale = 0.0f;
            if (hasTex) {
                for (int j = 0; j < n; ++j)
                    if ((uint32_t)baseV[j].w > wMax) wMax = (uint32_t)baseV[j].w;
                fwMax = (float)wMax;
                sScale = inv16Size(p->sizeS);
                tScale = inv16Size(p->sizeT);
            }
            const uint32_t a8 = c6to8(p->alpha);
            const bool useWBuf = p->wBuffer;
            const bool isToon = (p->mode == 2);
#if NOODS_GX_EDGE_EXPERIMENT
            // EXPERIMENT ONLY: outward bias of opaque polygon coverage. Not DS accurate.
            int sx = 0, sy = 0;
            const bool expCoverage = (disp3DCnt & (BIT(4) | BIT(5))) && p->alpha == 63 && p->textureFmt != 1 &&
                                     p->textureFmt != 6 && !p->crossed;
            if (expCoverage)
                for (int k = 0; k < n; ++k) {
                    sx += baseV[k].x;
                    sy += baseV[k].y;
                }
#endif
            GxVertex *outBase = &s_vertices[s_vertexBase[i]];
            constexpr float kInv24 = 1.0f / 16777216.0f;
            if (!useWBuf && !isToon && !crossed
#if NOODS_GX_EDGE_EXPERIMENT
                && !expCoverage
#endif
            ) {
                if (hasTex) {
                    for (int j = 0; j < n; ++j) {
                        const Vertex *v = &baseV[j];
                        float d = gxDepthF(v->z);
                        if (d < 0.0f) d = 0.0f;
                        if (d > 0.99998f) d = 0.99998f;
                        const uint32_t vw = (uint32_t)v->w;
                        const float q = (vw == wMax) ? 1.0f : (fwMax / (vw ? (float)vw : 1.0f));
                        GxVertex &out = outBase[j];
                        out.pos[0] = (float)v->x + GX3D_OFS_X;
                        out.pos[1] = (float)v->y + GX3D_OFS_Y;
                        out.pos[2] = -d;
                        out.tex[0] = (float)v->s * sScale * q;
                        out.tex[1] = (float)v->t * tScale * q;
                        out.tex[2] = q;
                        const uint32_t col = v->color;
                        const uint32_t r8 = v6to8(col & 0x3Fu);
                        const uint32_t g8 = v6to8((col >> 6) & 0x3Fu);
                        const uint32_t b8 = v6to8((col >> 12) & 0x3Fu);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
                        *(uint32_t *)out.color = (r8 << 24) | (g8 << 16) | (b8 << 8) | a8;
#else
                        out.color[0] = (uint8_t)r8;
                        out.color[1] = (uint8_t)g8;
                        out.color[2] = (uint8_t)b8;
                        out.color[3] = (uint8_t)a8;
#endif
                    }
                } else {
                    for (int j = 0; j < n; ++j) {
                        const Vertex *v = &baseV[j];
                        float d = gxDepthF(v->z);
                        if (d < 0.0f) d = 0.0f;
                        if (d > 0.99998f) d = 0.99998f;
                        GxVertex &out = outBase[j];
                        out.pos[0] = (float)v->x + GX3D_OFS_X;
                        out.pos[1] = (float)v->y + GX3D_OFS_Y;
                        out.pos[2] = -d;
                        out.tex[0] = 0.0f;
                        out.tex[1] = 0.0f;
                        out.tex[2] = 1.0f;
                        const uint32_t col = v->color;
                        const uint32_t r8 = v6to8(col & 0x3Fu);
                        const uint32_t g8 = v6to8((col >> 6) & 0x3Fu);
                        const uint32_t b8 = v6to8((col >> 12) & 0x3Fu);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
                        *(uint32_t *)out.color = (r8 << 24) | (g8 << 16) | (b8 << 8) | a8;
#else
                        out.color[0] = (uint8_t)r8;
                        out.color[1] = (uint8_t)g8;
                        out.color[2] = (uint8_t)b8;
                        out.color[3] = (uint8_t)a8;
#endif
                    }
                }
                continue;
            }
            if (useWBuf && !isToon && !crossed
#if NOODS_GX_EDGE_EXPERIMENT
                && !expCoverage
#endif
            ) {
                if (hasTex) {
                    const float sScaleW = sScale * fwMax;
                    const float tScaleW = tScale * fwMax;
                    for (int j = 0; j < n; ++j) {
                        const Vertex *v = &baseV[j];
                        const float fw = v->w ? (float)(uint32_t)v->w : 1.0f;
                        const float invFw = 1.0f / fw;
                        float d = 1.0f - wMin * invFw;
                        if (d < 0.0f) d = 0.0f;
                        if (d > 0.99998f) d = 0.99998f;
                        GxVertex &out = outBase[j];
                        out.pos[0] = (float)v->x + GX3D_OFS_X;
                        out.pos[1] = (float)v->y + GX3D_OFS_Y;
                        out.pos[2] = -d;
                        out.tex[0] = (float)v->s * sScaleW * invFw;
                        out.tex[1] = (float)v->t * tScaleW * invFw;
                        out.tex[2] = fwMax * invFw;
                        const uint32_t col = v->color;
                        const uint32_t r8 = v6to8(col & 0x3Fu);
                        const uint32_t g8 = v6to8((col >> 6) & 0x3Fu);
                        const uint32_t b8 = v6to8((col >> 12) & 0x3Fu);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
                        *(uint32_t *)out.color = (r8 << 24) | (g8 << 16) | (b8 << 8) | a8;
#else
                        out.color[0] = (uint8_t)r8;
                        out.color[1] = (uint8_t)g8;
                        out.color[2] = (uint8_t)b8;
                        out.color[3] = (uint8_t)a8;
#endif
                    }
                } else {
                    for (int j = 0; j < n; ++j) {
                        const Vertex *v = &baseV[j];
                        const float fw = v->w ? (float)(uint32_t)v->w : 1.0f;
                        float d = 1.0f - wMin / fw;
                        if (d < 0.0f) d = 0.0f;
                        if (d > 0.99998f) d = 0.99998f;
                        GxVertex &out = outBase[j];
                        out.pos[0] = (float)v->x + GX3D_OFS_X;
                        out.pos[1] = (float)v->y + GX3D_OFS_Y;
                        out.pos[2] = -d;
                        out.tex[0] = 0.0f;
                        out.tex[1] = 0.0f;
                        out.tex[2] = 1.0f;
                        const uint32_t col = v->color;
                        const uint32_t r8 = v6to8(col & 0x3Fu);
                        const uint32_t g8 = v6to8((col >> 6) & 0x3Fu);
                        const uint32_t b8 = v6to8((col >> 12) & 0x3Fu);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
                        *(uint32_t *)out.color = (r8 << 24) | (g8 << 16) | (b8 << 8) | a8;
#else
                        out.color[0] = (uint8_t)r8;
                        out.color[1] = (uint8_t)g8;
                        out.color[2] = (uint8_t)b8;
                        out.color[3] = (uint8_t)a8;
#endif
                    }
                }
                continue;
            }
            for (int j = 0; j < n; ++j) {
                const int vj = (crossed && (j == 2 || j == 3)) ? (j ^ 1) : j;
                const Vertex *v = &baseV[vj];
                float d, q;
                if (useWBuf) {
                    const float fw = v->w ? (float)(uint32_t)v->w : 1.0f;
                    const float invFw = 1.0f / fw;
                    d = 1.0f - wMin * invFw;
                    q = hasTex ? (fwMax * invFw) : 1.0f;
                } else {
                    d = gxDepthF(v->z);
                    if (hasTex) {
                        const uint32_t vw = (uint32_t)v->w;
                        q = (vw == wMax) ? 1.0f : (fwMax / (vw ? (float)vw : 1.0f));
                    } else {
                        q = 1.0f;
                    }
                }
                if (d < 0.0f) d = 0.0f;
                if (d > 0.99998f) d = 0.99998f;
                uint32_t col = v->color;
                if (__builtin_expect(isToon, 0)) {
                    const uint32_t tc = rgba5ToRgba6(toonTable[(col & 0x3F) / 2]);
                    if (disp3DCnt & BIT(1)) {
                        const uint32_t hbase = col & 0x3F;
                        uint32_t r = hbase + (tc & 0x3F);
                        uint32_t g = hbase + ((tc >> 6) & 0x3F);
                        uint32_t b = hbase + ((tc >> 12) & 0x3F);
                        if (r > 63) r = 63;
                        if (g > 63) g = 63;
                        if (b > 63) b = 63;
                        col = (col & 0xFFFC0000u) | r | (g << 6) | (b << 12);
                    } else {
                        col = tc;
                    }
                }
                GxVertex &out = outBase[j];
                out.pos[0] = (float)v->x + GX3D_OFS_X;
                out.pos[1] = (float)v->y + GX3D_OFS_Y;
#if NOODS_GX_EDGE_EXPERIMENT
                if (expCoverage) {
                    out.pos[0] += v->x * n > sx ? 0.5f : (v->x * n < sx ? -0.5f : 0.0f);
#if NOODS_GX_EDGE_EXPERIMENT == 1
                    out.pos[1] += v->y * n > sy ? 0.5f : (v->y * n < sy ? -0.5f : 0.0f);
#endif
                }
#endif
                out.pos[2] = -d;
                if (hasTex) {
                    out.tex[0] = (float)v->s * sScale * q;
                    out.tex[1] = (float)v->t * tScale * q;
                    out.tex[2] = q;
                } else {
                    out.tex[0] = 0.0f;
                    out.tex[1] = 0.0f;
                    out.tex[2] = 1.0f;
                }
                const uint32_t r8 = v6to8(col & 0x3Fu);
                const uint32_t g8 = v6to8((col >> 6) & 0x3Fu);
                const uint32_t b8 = v6to8((col >> 12) & 0x3Fu);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
                *(uint32_t *)out.color = (r8 << 24) | (g8 << 16) | (b8 << 8) | a8;
#else
                out.color[0] = (uint8_t)r8;
                out.color[1] = (uint8_t)g8;
                out.color[2] = (uint8_t)b8;
                out.color[3] = (uint8_t)a8;
#endif
            }
        }
        DCFlushRange(s_vertices, (vertexCount * sizeof(GxVertex) + 31u) & ~31u);
    }
#endif
#ifdef GX3D_FORCE_SHADOW
    shadowMaskCount++;
    shadowDrawCount++;
#endif
    const int shadowCount = (shadowMaskCount && shadowDrawCount) ? (shadowMaskCount + shadowDrawCount) : 0;
    // v1p291: edge marking is applied on the CPU after the read-back, from the per-pixel
    // polygon ID and depth. It needs the same ID pass the shadows use, for every opaque
    // polygon rather than only the ones a shadow can darken.
    const bool edgeMarkOn = (disp3DCnt & BIT(5)) != 0 && !g_gxOverlayActive;
    if (disp3DCnt & BIT(5)) { g_gxEdgeDbg[0]++; g_gxEdgeDbg[3] = disp3DCnt; }
    if (shadowCount || edgeMarkOn) {
        if (!s_idBuf) s_idBuf = (uint8_t *)memalign(32, 256 * 192);
        if (!s_zBuf) s_zBuf = (uint8_t *)memalign(32, 256 * 192 * 4);
    }
#if NOODS_GX_DIRECT_3D
#if NOODS_GX_HW_SHADOWS
    const bool doHwShadows = !g_gxOverlayActive && shadowCount > 0;
    const bool doShadows = edgeMarkOn && s_idBuf && s_zBuf;
#else
    // v9a: the Stage-1 hardware shadow stencil cannot reproduce the DS rules
    // (equal-poly-ID skip, depth-tested shading, XLU blend weights). Route every
    // shadow frame through the readback + CPU pass, as edge-mark frames already do.
    const bool doHwShadows = false;
    const bool doShadows = (shadowCount || edgeMarkOn) && s_idBuf && s_zBuf;
#endif
#else
    const bool doHwShadows = false;
    const bool doShadows = !g_gxOverlayActive && (shadowCount || edgeMarkOn) && s_idBuf && s_zBuf;
#endif

    if (!s_scratch) s_scratch = (uint8_t *)memalign(32, 256 * 192 / 2);
    Wii_GxLock();
    if (s_texDirty) {
        GX_InvalidateTexAll();
        s_texDirty = false;
    }

    // ---- state ----
    GX_SetPixelFmt(GX_PF_RGBA6_Z24, GX_ZC_LINEAR);
    GX_SetViewport(0, 0, 256, 192, 0, 1);
    GX_SetScissor(0, 0, 256, 192);
    Mtx44 proj;
    guOrtho(proj, 0, 192, 0, 256, 0, 1);
    GX_LoadProjectionMtx(proj, GX_ORTHOGRAPHIC);
    Mtx ident;
    guMtxIdentity(ident);
    GX_LoadPosMtxImm(ident, GX_PNMTX0);
    GX_SetCurrentMtx(GX_PNMTX0);
    GX_LoadTexMtxImm(ident, GX_TEXMTX0, GX_MTX3x4);
    GX_SetZCompLoc(GX_FALSE); // depth after the alpha test, so cut-out texels leave no depth
    GX_SetCullMode(GX_CULL_NONE);
    GX_SetClipMode(GX_CLIP_DISABLE);
    GX_SetDither(GX_FALSE);
    GX_SetColorUpdate(GX_TRUE);
    GX_SetAlphaUpdate(GX_TRUE);
    GX_SetDstAlpha(GX_DISABLE, 0);
    GX_SetNumChans(1);
    GX_SetChanCtrl(GX_COLOR0A0, GX_DISABLE, GX_SRC_REG, GX_SRC_VTX, GX_LIGHTNULL, GX_DF_NONE, GX_AF_NONE);
    GX_ClearVtxDesc();
    GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_NRM, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_CLR0, GX_DIRECT);
    GX_SetVtxAttrFmt(GX_VTXFMT1, GX_VA_POS, GX_POS_XYZ, GX_F32, 0);
    GX_SetVtxAttrFmt(GX_VTXFMT1, GX_VA_NRM, GX_NRM_XYZ, GX_F32, 0);
    GX_SetVtxAttrFmt(GX_VTXFMT1, GX_VA_CLR0, GX_CLR_RGBA, GX_RGBA8, 0);
    // Texture coordinates travel in the normal as (s/w, t/w, 1/w); the 3x4 texgen makes the
    // hardware divide per pixel, which gives perspective-correct texturing under an
    // orthographic projection.
    GX_SetNumTexGens(1);
    GX_SetTexCoordGen(GX_TEXCOORD0, GX_TG_MTX3x4, GX_TG_NRM, GX_TEXMTX0);
    GX_SetNumTevStages(1);

    // ---- clear ----
    // Compute fog parameters before the clear quad so the rear-plane fog bit (clearColor BIT(15))
    // can fog the clear plane when fog is enabled.
    bool fogOk = false;
    int curFog = 0;
    float fogStart = 0.0f, fogEnd = 1.0f;
    GXColor fogCol = {0, 0, 0, 0};
    if ((disp3DCnt & BIT(7)) && !(disp3DCnt & BIT(6))) {
        const int step = 0x400 >> ((disp3DCnt & 0x0F00) >> 8);
        int lo = 0, hi = 31, dmax = fogTable[31];
        if (dmax > 0 && fogTable[0] >= dmax) {
            const float d0 = (float)fogOffset * (1.0f / 32768.0f);
            const uint32_t fc = rgba5ToRgba6(fogColor & 0x7FFF);
            fogCol = (GXColor){c6to8(fc & 0x3F), c6to8((fc >> 6) & 0x3F), c6to8((fc >> 12) & 0x3F), 0xFF};
            fogStart = d0 > 0.0f ? d0 : 0.0f;
            fogEnd = fogStart + (1.0f / 32768.0f);
            fogOk = true;
        } else {
            while (lo < 31 && fogTable[lo + 1] <= fogTable[0])
                lo++;
            while (hi > lo + 1 && fogTable[hi - 1] >= dmax)
                hi--;
            if (dmax > 0 && step > 0) {
                const float d0 = (float)(fogOffset + (lo + 1) * step) * (1.0f / 32768.0f);
                float d1 = (float)(fogOffset + (hi + 1) * step) * (1.0f / 32768.0f);
                d1 = d0 + (d1 - d0) * (127.0f / (float)dmax);
                if (d1 > d0) {
                    const uint32_t fc = rgba5ToRgba6(fogColor & 0x7FFF);
                    fogCol = (GXColor){c6to8(fc & 0x3F), c6to8((fc >> 6) & 0x3F), c6to8((fc >> 12) & 0x3F), 0xFF};
                    fogStart = d0;
                    fogEnd = d1;
                    fogOk = true;
                }
            }
        }
    }

#ifndef NOODS_GX_NO_FOG
#define NOODS_GX_NO_FOG 0
#endif
#if NOODS_GX_NO_FOG
    if (fogOk) { fogOk = false; fogStart = 0.0f; fogEnd = 1.0f; }
#endif

    // GX ortho fog reads the vertex z exactly as submitted, and the polygon path
    // submits z = -depth with depth in 0..0x7FFF (GX_Position3f32 calls below).
    // fogStart/fogEnd above are DS-normalised depth (0..1), four orders of
    // magnitude away from those units: passing them straight to GX_SetFog puts
    // every fragment past the far end of the ramp, so whole courses wash out to a
    // flat fog colour (MKDS Waluigi Pinball / Desert Hills). Convert once, in the
    // space the vertices actually use.
#ifndef NOODS_GX_FOG_UNITS
#define NOODS_GX_FOG_UNITS 1
#endif
#if NOODS_GX_FOG_UNITS
    const float gxFogNear = -fogStart * 32768.0f;
    const float gxFogFar = -fogEnd * 32768.0f;
#else
    const float gxFogNear = fogStart;
    const float gxFogFar = fogEnd;
#endif

    // v10a: exact DS fog (32-entry table) for CPU-prepared quads — the clear
    // plane, the rear image and flat opaque span polygons. GX hardware fog is
    // a single linear ramp in depth: it cannot reproduce arbitrary fog tables
    // (the fuzz fog tests use randomised, non-monotonic tables) and it has no
    // alpha-only mode. The density/blend math below mirrors the software
    // renderer's noodsFogDensityFast/noodsFogBlendFast exactly, in 6-bit
    // channel space; c6to8() round-trips through the >>2 EFB unpack.
    auto gxFogDensity = [&](int32_t depth24) -> uint8_t {
        const unsigned fogShift = (disp3DCnt & 0x0F00) >> 8;
        const int64_t rel = (int64_t)depth24 - ((int64_t)fogOffset << 9);
        if (rel < 0) return fogTable[0] == 127 ? 128 : fogTable[0];
        if (fogShift > 10) return fogTable[31] == 127 ? 128 : fogTable[31];
        const uint64_t s = (uint64_t)(rel >> 2) << fogShift;
        uint32_t id = (uint32_t)(s >> 17);
        uint32_t frac = (uint32_t)(s & 0x1FFFF);
        if (id >= 32) {
            id = 32;
            frac = 0;
        }
        const unsigned t0 = fogTable[id ? id - 1 : 0];
        const unsigned t1 = fogTable[id > 31 ? 31 : id];
        const unsigned density = (t0 * (0x20000u - frac) + t1 * frac) >> 17;
        return density == 127 ? 128 : (uint8_t)density;
    };
    const uint32_t fog6 = rgba5ToRgba6(((fogColor & 0x001F0000) >> 1) | (fogColor & 0x00007FFF));
    const bool fogAlphaOnly = (disp3DCnt & BIT(6)) != 0;
    const bool fogEnabled = (disp3DCnt & BIT(7)) != 0;
    auto gxFogApply6 = [&](uint32_t pix6, unsigned density) -> uint32_t {
        if (density == 0) return pix6;
        // v10h: the hardware fog alpha is computed in 5-bit space then
        // expanded (a5 = (fogA5*den + pixA5*(128-den))/128); the direct 6-bit
        // lerp rounds up to alpha 1 where the hardware yields 0 (#522).
        const unsigned a5 = ((((fog6 >> 18) & 63u) >> 1) * density + (((pix6 >> 18) & 63u) >> 1) * (128u - density)) / 128u;
        const unsigned a = a5 ? (a5 * 2 + 1) : 0;
        if (fogAlphaOnly) return (pix6 & ~(63u << 18)) | (a << 18);
        const unsigned r = (((fog6 >> 0) & 63u) * density + ((pix6 >> 0) & 63u) * (128u - density)) / 128u;
        const unsigned g = (((fog6 >> 6) & 63u) * density + ((pix6 >> 6) & 63u) * (128u - density)) / 128u;
        const unsigned b = (((fog6 >> 12) & 63u) * density + ((pix6 >> 12) & 63u) * (128u - density)) / 128u;
        return (a << 18) | (b << 12) | (g << 6) | r;
    };

    uint8_t clearA8 = 0;
    float clearDVal = 0.99999f;
    {
        const uint32_t cc = clearColor;
        const uint32_t a5 = gxClearAlpha5(cc);
        uint32_t clearPix6Raw = rgba5ToRgba6(cc & 0x7FFF) | ((a5 ? (a5 * 2 + 1) : 0) << 18);
        uint32_t clearPix6 = clearPix6Raw;
        if (fogEnabled && (cc & BIT(15))) {
            const int32_t cDepth24 = (clearDepth == 0x7FFF) ? 0xFFFFFF : ((int32_t)clearDepth << 9);
            clearPix6 = gxFogApply6(clearPix6, gxFogDensity(cDepth24));
        }
        const uint8_t r = c6to8(clearPix6 & 0x3F), g = c6to8((clearPix6 >> 6) & 0x3F),
                      b = c6to8((clearPix6 >> 12) & 0x3F);
        const uint32_t a5f = (clearPix6 >> 18) & 0x3F;
        const uint8_t a = c6to8(a5f);
        clearA8 = a;
        float d = (wBuf || clearDepth == 0x7FFF) ? 0.99999f : (float)(clearDepth << 9) * (1.0f / 16777216.0f);
        if (d > 0.99999f) d = 0.99999f;
        clearDVal = d;
        // v10a: the clear plane is fogged on the CPU above (exact table), so
        // the GX fog unit stays off for the clear/rear quads.
        GX_SetFog(GX_FOG_NONE, 0.0f, 1.0f, 0.0f, 1.0f, fogCol);
        curFog = 0;
        GX_SetZMode(GX_TRUE, GX_ALWAYS, GX_TRUE);
        GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
        GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
        GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
        GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
        const uint8_t *const rearImg = (disp3DCnt & BIT(14)) ? core->memory.tex3D[2] : nullptr;
        const uint8_t *const rearDep = (disp3DCnt & BIT(14)) ? core->memory.tex3D[3] : nullptr;
        if (rearImg && rearDep) {
            const int ox = clearImageOffset & 0xFF;
            const int oy = (clearImageOffset >> 8) & 0xFF;
            for (int y = 0; y < 192; ++y) {
                const int sy = (y + oy) & 0xFF;
                int x = 0;
                while (x < 256) {
                    const uint32_t idx = (uint32_t)((sy << 8) + ((x + ox) & 0xFF));
                    const uint16_t img = U8TO16(rearImg, idx * 2);
                    const uint16_t dep = U8TO16(rearDep, idx * 2);
                    int runEnd = x + 1;
                    while (runEnd < 256) {
                        const uint32_t nidx = (uint32_t)((sy << 8) + ((runEnd + ox) & 0xFF));
                        if (U8TO16(rearImg, nidx * 2) != img || U8TO16(rearDep, nidx * 2) != dep) break;
                        ++runEnd;
                    }
                    const uint16_t d15 = dep & 0x7FFFu;
                    float rd = (d15 == 0x7FFFu) ? 0.99999f : (float)(d15 << 9) * (1.0f / 16777216.0f);
                    if (rd > 0.99999f) rd = 0.99999f;
                    uint8_t rr = r, rg = g, rb = b, ra = a;
                    // v10a: exact CPU fog per run (GX hardware fog is left off
                    // in the clear/rear section). Image pixels fog iff the
                    // rear-depth bit15 is set; transparent image pixels keep
                    // the plain clear colour, fogged iff clearColor BIT15,
                    // at the rear pixel's depth (SW seeds depth |0x1FF).
                    if (img & BIT(15)) {
                        uint32_t c6 = rgba5ToRgba6(img & 0x7FFFu) | (63u << 18);
                        if (fogEnabled && (dep & BIT(15))) {
                            const int32_t d24 = (d15 == 0x7FFFu) ? 0xFFFFFF : (int32_t)((d15 << 9) | 0x1FFu);
                            c6 = gxFogApply6(c6, gxFogDensity(d24));
                        }
                        rr = c6to8(c6 & 0x3Fu);
                        rg = c6to8((c6 >> 6) & 0x3Fu);
                        rb = c6to8((c6 >> 12) & 0x3Fu);
                        ra = c6to8((c6 >> 18) & 0x3Fu);
                    } else if (fogEnabled && (clearColor & BIT(15))) {
                        const int32_t d24 = (d15 == 0x7FFFu) ? 0xFFFFFF : (int32_t)((d15 << 9) | 0x1FFu);
                        const uint32_t c6 = gxFogApply6(clearPix6Raw, gxFogDensity(d24));
                        rr = c6to8(c6 & 0x3Fu);
                        rg = c6to8((c6 >> 6) & 0x3Fu);
                        rb = c6to8((c6 >> 12) & 0x3Fu);
                        ra = c6to8((c6 >> 18) & 0x3Fu);
                    }
                    // v10e: a rear pixel fogged to alpha 0 captures as 0x0000 on
                    // hardware (the colour bits are not stored); blackening the
                    // colour at alpha 0 matches (#522). Display is unaffected
                    // (alpha 0 pixels are transparent in the 2D engine).
                    if (ra == 0) { rr = rg = rb = 0; }
                    GX_Begin(GX_QUADS, GX_VTXFMT1, 4);
                    GX_Position3f32((float)x, (float)y, -rd);
                    GX_Normal3f32(0, 0, 1);
                    GX_Color4u8(rr, rg, rb, ra);
                    GX_Position3f32((float)runEnd, (float)y, -rd);
                    GX_Normal3f32(0, 0, 1);
                    GX_Color4u8(rr, rg, rb, ra);
                    GX_Position3f32((float)runEnd, (float)(y + 1), -rd);
                    GX_Normal3f32(0, 0, 1);
                    GX_Color4u8(rr, rg, rb, ra);
                    GX_Position3f32((float)x, (float)(y + 1), -rd);
                    GX_Normal3f32(0, 0, 1);
                    GX_Color4u8(rr, rg, rb, ra);
                    GX_End();
                    x = runEnd;
                }
            }
        } else {
            GX_Begin(GX_QUADS, GX_VTXFMT1, 4);
            GX_Position3f32(0, 0, -d);
            GX_Normal3f32(0, 0, 1);
            GX_Color4u8(r, g, b, a);
            GX_Position3f32(256, 0, -d);
            GX_Normal3f32(0, 0, 1);
            GX_Color4u8(r, g, b, a);
            GX_Position3f32(256, 192, -d);
            GX_Normal3f32(0, 0, 1);
            GX_Color4u8(r, g, b, a);
            GX_Position3f32(0, 192, -d);
            GX_Normal3f32(0, 0, 1);
            GX_Color4u8(r, g, b, a);
            GX_End();
        }
    }

#if NOODS_V130_GX
    if (indexed) {
        GX_InvVtxCache();
        GX_SetArray(GX_VA_POS, s_vertices[0].pos, sizeof(GxVertex));
        GX_SetArray(GX_VA_NRM, s_vertices[0].tex, sizeof(GxVertex));
        GX_SetArray(GX_VA_CLR0, s_vertices[0].color, sizeof(GxVertex));
    }
    auto vertexMode = [&](bool useIndices, bool idColor) {
        GX_SetVtxDesc(GX_VA_POS, useIndices ? GX_INDEX16 : GX_DIRECT);
        GX_SetVtxDesc(GX_VA_NRM, useIndices ? GX_INDEX16 : GX_DIRECT);
        GX_SetVtxDesc(GX_VA_CLR0, (useIndices && !idColor) ? GX_INDEX16 : GX_DIRECT);
    };
    vertexMode(indexed, false);
#endif

    // ---- polygons ----
    const bool blendOn = (disp3DCnt & BIT(3)) != 0;
    const bool toonMode = !(disp3DCnt & BIT(1));
    (void)toonMode;
    int curTex = -2, curTev = -1;

    // fog parameters were computed before the clear quad above.
    if (disp3DCnt & BIT(2)) {
        const uint8_t ref5 = (uint8_t)(alphaTestRef & 0x1F);
        if (ref5 >= 31)
            GX_SetAlphaCompare(GX_NEVER, 0, GX_AOP_AND, GX_ALWAYS, 0);
        else
            GX_SetAlphaCompare(GX_GREATER, c6to8(ref5 ? (ref5 * 2 + 1) : 0), GX_AOP_AND, GX_ALWAYS, 0);
    } else {
        GX_SetAlphaCompare(GX_GREATER, 0, GX_AOP_AND, GX_ALWAYS, 0);
    }

    bool idPass = false;
    int curTexKey = -1; // texture and wrap mode currently loaded
    auto submit = [&](const int i) {
        _Polygon *p = &g3.polygonsOut[i];
        const int n = p->size;
        const int ti = texIdx[i];
        // Debug tracer (harness builds only): per-polygon path record so a test
        // scene can be checked against the path it was expected to take.
#if NOODS_POLY_TRACE
        if (noodsPolyLog && g_noodsPolyRecCount < 8192) {
            const Vertex *dv = &g3.verticesOut[p->vertices];
            bool uz = true, uw = true, uc = true;
            for (int dj = 1; dj < n; ++dj) {
                const Vertex *vv = &g3.verticesOut[p->vertices + dj];
                if (vv->z != dv->z) uz = false;
                if (vv->w != dv->w) uw = false;
                if (vv->color != dv->color) uc = false;
            }
            NoodsPolyRec &r = g_noodsPolyRecs[g_noodsPolyRecCount++];
            r.i = i; r.id = (int32_t)p->id; r.size = n; r.alpha = (int32_t)p->alpha;
            r.tex = p->textureFmt; r.mode = p->mode; r.wbuf = (int32_t)p->wBuffer;
            r.zEq = (int32_t)p->depthTestEqual; r.uniZ = (int32_t)uz; r.uniW = (int32_t)uw;
            r.uniC = (int32_t)uc; r.w = (int32_t)(uint32_t)dv->w; r.z = (int32_t)dv->z;
            r.disp = (int32_t)disp3DCnt; r.idPass = (int32_t)idPass; r.path = -1;
            noodsPolyRecNow = (int)g_noodsPolyRecCount - 1;
        }
#endif
        // texture + combiner
        if (idPass) {
            // colour = polygon ID from the vertex colour, alpha = texture alpha (cut-outs)
            if (ti >= 0) {
                TexEntry &e = s_tex[ti];
                const uint8_t ws = p->repeatS ? (p->flipS ? GX_MIRROR : GX_REPEAT) : GX_CLAMP;
                const uint8_t wt = p->repeatT ? (p->flipT ? GX_MIRROR : GX_REPEAT) : GX_CLAMP;
                const int key = (ti << 4) | (ws << 2) | wt;
                if (key != curTexKey) {
                    if (e.wrapS != ws || e.wrapT != wt) {
                        GX_InitTexObjWrapMode(&e.obj, ws, wt);
                        e.wrapS = ws;
                        e.wrapT = wt;
                    }
                    if (e.indexed) {
                        GX_LoadTlut(&e.tlut, GX_TLUT0);
                        ++g_gxIndexedStats[3];
                    }
                    GX_LoadTexObj(&e.obj, GX_TEXMAP0);
                    curTexKey = key;
                }
                if (curTev != 3) {
                    GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORD0, GX_TEXMAP0, GX_COLOR0A0);
                    GX_SetTevColorIn(GX_TEVSTAGE0, GX_CC_ZERO, GX_CC_ZERO, GX_CC_ZERO, GX_CC_RASC);
                    GX_SetTevColorOp(GX_TEVSTAGE0, GX_TEV_ADD, GX_TB_ZERO, GX_CS_SCALE_1, GX_TRUE, GX_TEVPREV);
                    GX_SetTevAlphaIn(GX_TEVSTAGE0, GX_CA_ZERO, GX_CA_ZERO, GX_CA_ZERO, GX_CA_TEXA);
                    GX_SetTevAlphaOp(GX_TEVSTAGE0, GX_TEV_ADD, GX_TB_ZERO, GX_CS_SCALE_1, GX_TRUE, GX_TEVPREV);
                    curTev = 3;
                }
            } else if (curTev != 0) {
                GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
                GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
                curTev = 0;
            }
        } else if (ti >= 0) {
            TexEntry &e = s_tex[ti];
            const uint8_t ws = p->repeatS ? (p->flipS ? GX_MIRROR : GX_REPEAT) : GX_CLAMP;
            const uint8_t wt = p->repeatT ? (p->flipT ? GX_MIRROR : GX_REPEAT) : GX_CLAMP;
            const int key = (ti << 4) | (ws << 2) | wt;
            if (key != curTexKey) {
                if (e.wrapS != ws || e.wrapT != wt) {
                    GX_InitTexObjWrapMode(&e.obj, ws, wt);
                    e.wrapS = ws;
                    e.wrapT = wt;
                }
                if (e.indexed) {
                    GX_LoadTlut(&e.tlut, GX_TLUT0);
                    ++g_gxIndexedStats[3];
                }
                GX_LoadTexObj(&e.obj, GX_TEXMAP0);
                curTexKey = key;
            }
            curTex = ti;
            const int tev = (p->mode == 1) ? 2 : 1;
            if (tev != curTev) {
                GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORD0, GX_TEXMAP0, GX_COLOR0A0);
                GX_SetTevOp(GX_TEVSTAGE0, (tev == 2) ? GX_DECAL : GX_MODULATE);
                curTev = tev;
            }
        } else if (curTev != 0) {
            GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
            GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
            curTev = 0;
        }

        const int wantFog = (fogOk && p->fog && !idPass) ? 1 : 0;
        if (wantFog != curFog) {
            if (wantFog)
                GX_SetFog(GX_FOG_ORTHO_LIN, gxFogNear, gxFogFar, 0.0f, 1.0f, fogCol);
            else
                GX_SetFog(GX_FOG_NONE, 0.0f, 1.0f, 0.0f, 1.0f, fogCol);
            curFog = wantFog;
        }

#if NOODS_GX_SPAN_COVERAGE
        // Large commercial frames already use the normal GX path; do not pay
        // for per-polygon DS span-capture eligibility checks on those frames.
        if (!g_gxOverlayBudgetSkip) {
            // v9a: DS 1-dot polygons (all vertices on one pixel) are drawn only
            // when POLYGON_ATTR bit 13 is set or a vertex W is at or below
            // DISP_1DOT_DEPTH (AA hides opaque dots). Dots the DS would not draw
            // are skipped entirely; drawable dots fall through to the span paths,
            // which reproduce the DS sub-pixel dot coverage exactly.
            bool gxOneDot = false;
            int gxDotX = -1, gxDotY = -1;
            if (n >= 3) {
                int dMinX = g3.verticesOut[p->vertices].x, dMaxX = dMinX;
                int dMinY = g3.verticesOut[p->vertices].y, dMaxY = dMinY;
                for (int j = 1; j < n; ++j) {
                    const int vxj = g3.verticesOut[p->vertices + j].x;
                    const int vyj = g3.verticesOut[p->vertices + j].y;
                    if (vxj < dMinX) dMinX = vxj;
                    if (vxj > dMaxX) dMaxX = vxj;
                    if (vyj < dMinY) dMinY = vyj;
                    if (vyj > dMaxY) dMaxY = vyj;
                }
                gxOneDot = (dMinX == dMaxX && dMinY == dMaxY);
                if (gxOneDot) { gxDotX = dMinX; gxDotY = dMinY; }
                if (gxOneDot) {
                    bool nearDot = false;
                    for (int j = 0; j < n; ++j) {
                        const int32_t vw = g3.verticesOut[p->vertices + j].w;
                        if (vw >= 0 && (vw >> 9) <= (int32_t)oneDotDepth) {
                            nearDot = true;
                            break;
                        }
                    }
                    const bool aaHideDot = (disp3DCnt & BIT(4)) && p->alpha >= 0x3E &&
                                           p->textureFmt != 1 && p->textureFmt != 6;
                    if (!(p->oneDot || nearDot) || aaHideDot)
                        return; // DS would not draw this dot
                }
            }
            // Use the software renderer's actual DS edge coverage, but GX still
            // fills, depth-tests and composites these flat constant attributes.
            // Varying attributes need proper DS interpolation and stay unchanged.
            // v9a: on AA frames opaque untextured polys take the coverage path,
            // which captures per-pixel DS coverage and span colours, so varying
            // vertex colour is allowed there.
            const bool aaOnGx = (disp3DCnt & BIT(4)) != 0;
            const bool aaSpanPoly = aaOnGx && p->alpha >= 0x3E;
            // v9a-iter2b: edge marking (BIT(5)) no longer excludes the span
            // paths. The DS renders full edge chains when edge marking is on
            // ("edgemark fills the hidden edges"), and the GX fan fallback
            // misses those pixels — which broke the wireframe-within-edges
            // invariant. Span coverage matches the plain render exactly.
            // v10a: flat fogged polys (non-wBuffer, AA off) take the span path
            // with exact CPU fog (covers alpha-only fog, which GX fog cannot
            // do). The plain span path also serves the edge-mark ID pass,
            // giving exact DS pixel ownership for neighbour marking.
            const bool gxSpanCpuFog = !idPass && !(disp3DCnt & BIT(4)) && p->fog && fogEnabled && !p->wBuffer;
            bool spanEligible = n >= 3 && p->textureFmt == 0 && p->alpha != 0 && p->mode < 2 &&
                                !p->depthTestEqual && !(fogOk && p->fog && !gxSpanCpuFog) &&
                                (aaSpanPoly || !(disp3DCnt & BIT(4)));
            const Vertex *v0 = &g3.verticesOut[p->vertices];
            for (int j = 1; spanEligible && j < n; ++j) {
                const Vertex *v = &g3.verticesOut[p->vertices + j];
                spanEligible = v->z == v0->z && v->w == v0->w &&
                               (v->color == v0->color || aaSpanPoly);
            }
            if (!idPass && spanEligible && aaSpanPoly && v0->w > 0) {
                // v9a: DS anti-aliasing on GX. Per scanline the software edge
                // machinery yields the exact pixel set, per-pixel coverage and
                // span colours. Interior pixels overwrite like the fan path;
                // edge pixels blend with the backdrop through GX (the same
                // normalized weights as the DS compose), then a second pass
                // repairs the EFB alpha to the DS rules (empty backdrop:
                // alpha = coverage; else alpha = max(dst, src) = opaque).
                int top = 192, bottom = 0;
                for (int j = 0; j < n; ++j) {
                    int y = g3.verticesOut[p->vertices + j].y;
                    if (y < top) top = y;
                    if (y > bottom) bottom = y;
                }
                if (top == bottom) ++bottom;
                polygonTop[i] = top;
                polygonBot[i] = bottom;
                polygonSharesSameIdOpaqueEdge[i] = s_shareIdEdge[i] != 0;
                polyInv[i] = computePolyInvariant(p);
                int y0 = top < 0 ? 0 : top, y1 = bottom > 192 ? 192 : bottom;
                if (y0 > 192) y0 = 192;
                if (y1 < y0) y1 = y0;
                if (curFog) {
                    GX_SetFog(GX_FOG_NONE, 0.0f, 1.0f, 0.0f, 1.0f, fogCol);
                    curFog = 0;
                }
                // The batch loop reaches submit() with indexed vertex arrays;
                // the AA quads below are direct-immediate like the plain span
                // path's, so switch the vertex descriptors first.
                if (indexed) vertexMode(false, false);
                GX_SetZMode(GX_TRUE, GX_LESS, GX_TRUE);
                // (zState is re-initialized to -1 further down; execution only
                // reaches that point when this AA path did not run.)
                const float fwA = (float)(uint32_t)v0->w;
                float dA = p->wBuffer ? (1.0f - wMin / fwA) : gxDepthF(v0->z);
                if (dA < 0.0f) dA = 0.0f;
                if (dA > 0.99998f) dA = 0.99998f;
                // v9a-iter2d: the AA edge filler reproduces the DS rule "an AA
                // edge pixel over an EMPTY backdrop keeps the polygon's full
                // colour". The filler quad (emitted below) is a depth-keyed
                // test for emptiness: it only lands where the EFB still holds
                // the clear plane. That is exact when the clear plane sits at
                // the far plane with transparent alpha and no rear-plane image
                // is active (content clamps to 0.99998, filler 0.999985, clear
                // 0.99999); otherwise skip the filler (iter2c behaviour).
                const bool aaFillerOk = clearDepth == 0x7FFF && clearA8 == 0 && !(disp3DCnt & BIT(14));
                const float aaFillerZ = 0.999985f;
                const bool flatCol = [&]() {
                    for (int j = 1; j < n; ++j)
                        if (g3.verticesOut[p->vertices + j].color != v0->color) return false;
                    return true;
                }();
                const uint32_t flatC6 = v0->color;
                const uint8_t fr = c6to8(flatC6 & 0x3F), fg = c6to8((flatC6 >> 6) & 0x3F),
                              fb6 = c6to8((flatC6 >> 12) & 0x3F);
                gxSpanCapture = true;
                gxSpanFeature = 1;
                bool aaDrewAny = false;
                // v11b (DiiS cross-pollination): GX command-efficiency. The old
                // loop emitted up to 5 GX_Begin/End pairs plus ~8 GX state calls
                // PER ROW; per polygon that is ~1000 Begin/Ends for a tall quad.
                // DiiS's real-Wii profiling shows state-change and Begin/End
                // bytes dominating GX display-list traffic, so emission is
                // restructured in two phases: a counting raster pass, then ONE
                // GX_Begin per pass across all rows. Pixel-level write order is
                // preserved exactly: rows never overlap, and within a row the
                // interior / cov0 / filler / edge / repair pixel sets are
                // disjoint, so grouping per pass cannot reorder any pixel write.
                // drawPolygon is re-run per pass (pure CPU span math); its output
                // is deterministic, so the phase-1 counts match the emissions.
                int interiorTotal = 0, cov0Total = 0, edgeTotal = 0;
                for (int y = y0; y < y1; ++y) {
                    gxSpanBegin = gxSpanEnd = 0;
                    drawPolygon(y, i);
                    const int b = gxSpanBegin, e = gxSpanEnd;
                    if (e <= b) continue;
                    aaDrewAny = true;
                    ++g_gxSpanStats[1];
                    {
                        uint32_t runStart = 0xFFFFFFFFu;
                        for (int x = b; x <= e; ++x) {
                            const bool inRun = (x < e && gxSpanCov[x] == 0x3F);
                            if (inRun && runStart == 0xFFFFFFFFu) runStart = x;
                            if (!inRun && runStart != 0xFFFFFFFFu) {
                                ++interiorTotal;
                                runStart = 0xFFFFFFFFu;
                            }
                        }
                    }
                    for (int x = b; x < e; ++x) {
                        if (gxSpanCov[x] == 0) ++cov0Total;
                        else if (gxSpanCov[x] != 0x3F) ++edgeTotal;
                    }
                    ++g_gxSpanStats[2];
                }
                // Pass 1: interior runs (coverage == 0x3F): overwrite writes.
                if (interiorTotal) {
                    GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
                    GX_SetColorUpdate(GX_TRUE);
                    GX_SetAlphaUpdate(GX_TRUE);
                    GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
                    GX_Begin(GX_QUADS, GX_VTXFMT1, interiorTotal * 4);
                    for (int y = y0; y < y1; ++y) {
                        gxSpanBegin = gxSpanEnd = 0;
                        drawPolygon(y, i);
                        const int b = gxSpanBegin, e = gxSpanEnd;
                        if (e <= b) continue;
                        uint32_t runStart = 0xFFFFFFFFu;
                        for (int x = b; x <= e; ++x) {
                            const bool inRun = (x < e && gxSpanCov[x] == 0x3F);
                            if (inRun && runStart == 0xFFFFFFFFu) runStart = x;
                            if (!inRun && runStart != 0xFFFFFFFFu) {
                                const uint8_t c0r = flatCol ? fr : c6to8(gxSpanPx[runStart] & 0x3F);
                                const uint8_t c0g = flatCol ? fg : c6to8((gxSpanPx[runStart] >> 6) & 0x3F);
                                const uint8_t c0b = flatCol ? fb6 : c6to8((gxSpanPx[runStart] >> 12) & 0x3F);
                                const uint8_t c1r = flatCol ? fr : c6to8(gxSpanPx[x - 1] & 0x3F);
                                const uint8_t c1g = flatCol ? fg : c6to8((gxSpanPx[x - 1] >> 6) & 0x3F);
                                const uint8_t c1b = flatCol ? fb6 : c6to8((gxSpanPx[x - 1] >> 12) & 0x3F);
                                GX_Position3f32((float)runStart, (float)y, -dA);
                                GX_Normal3f32(0, 0, 1);
                                GX_Color4u8(c0r, c0g, c0b, 0xFF);
                                GX_Position3f32((float)x, (float)y, -dA);
                                GX_Normal3f32(0, 0, 1);
                                GX_Color4u8(c1r, c1g, c1b, 0xFF);
                                GX_Position3f32((float)x, (float)(y + 1), -dA);
                                GX_Normal3f32(0, 0, 1);
                                GX_Color4u8(c1r, c1g, c1b, 0xFF);
                                GX_Position3f32((float)runStart, (float)(y + 1), -dA);
                                GX_Normal3f32(0, 0, 1);
                                GX_Color4u8(c0r, c0g, c0b, 0xFF);
                                runStart = 0xFFFFFFFFu;
                            }
                        }
                    }
                    GX_End();
                }
                // Pass 2: zero-coverage chain pixels: full polygon colour at alpha
                // 1/63, depth-keyed (lands only over cleared pixels, #023).
                if (cov0Total && aaFillerOk) {
                    GX_SetZMode(GX_TRUE, GX_LESS, GX_TRUE);
                    GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
                    GX_SetColorUpdate(GX_TRUE);
                    GX_SetAlphaUpdate(GX_TRUE);
                    GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
                    GX_Begin(GX_QUADS, GX_VTXFMT1, cov0Total * 4);
                    for (int y = y0; y < y1; ++y) {
                        gxSpanBegin = gxSpanEnd = 0;
                        drawPolygon(y, i);
                        const int b = gxSpanBegin, e = gxSpanEnd;
                        if (e <= b) continue;
                        for (int x = b; x < e; ++x) {
                            if (gxSpanCov[x] != 0) continue;
                            const uint8_t er = flatCol ? fr : c6to8(gxSpanPx[x] & 0x3F);
                            const uint8_t eg = flatCol ? fg : c6to8((gxSpanPx[x] >> 6) & 0x3F);
                            const uint8_t eb = flatCol ? fb6 : c6to8((gxSpanPx[x] >> 12) & 0x3F);
                            GX_Position3f32((float)x, (float)y, -aaFillerZ);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(er, eg, eb, c6to8(1));
                            GX_Position3f32((float)(x + 1), (float)y, -aaFillerZ);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(er, eg, eb, c6to8(1));
                            GX_Position3f32((float)(x + 1), (float)(y + 1), -aaFillerZ);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(er, eg, eb, c6to8(1));
                            GX_Position3f32((float)x, (float)(y + 1), -aaFillerZ);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(er, eg, eb, c6to8(1));
                        }
                    }
                    GX_End();
                }
                // Pass 3: the AA edge filler (full colour over empty backdrop only).
#if NOODS_GX_AA_FILLER
                if (edgeTotal && aaFillerOk) {
                    GX_SetZMode(GX_TRUE, GX_LESS, GX_FALSE);
                    GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
                    GX_SetColorUpdate(GX_TRUE);
                    GX_SetAlphaUpdate(GX_FALSE);
                    GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
                    GX_Begin(GX_QUADS, GX_VTXFMT1, edgeTotal * 4);
                    for (int y = y0; y < y1; ++y) {
                        gxSpanBegin = gxSpanEnd = 0;
                        drawPolygon(y, i);
                        const int b = gxSpanBegin, e = gxSpanEnd;
                        if (e <= b) continue;
                        for (int x = b; x < e; ++x) {
                            const uint8_t cov = gxSpanCov[x];
                            if (cov == 0x3F || cov == 0) continue;
                            const uint8_t er = flatCol ? fr : c6to8(gxSpanPx[x] & 0x3F);
                            const uint8_t eg = flatCol ? fg : c6to8((gxSpanPx[x] >> 6) & 0x3F);
                            const uint8_t eb = flatCol ? fb6 : c6to8((gxSpanPx[x] >> 12) & 0x3F);
                            GX_Position3f32((float)x, (float)y, -aaFillerZ);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(er, eg, eb, 0xFF);
                            GX_Position3f32((float)(x + 1), (float)y, -aaFillerZ);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(er, eg, eb, 0xFF);
                            GX_Position3f32((float)(x + 1), (float)(y + 1), -aaFillerZ);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(er, eg, eb, 0xFF);
                            GX_Position3f32((float)x, (float)(y + 1), -aaFillerZ);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(er, eg, eb, 0xFF);
                        }
                    }
                    GX_End();
                }
#endif
                // Pass 4: edge pixels (0 < coverage < 0x3F) blend with the
                // backdrop by coverage (LEQUAL so a second polygon's edge
                // coverage unions at equal-depth seams, #067/#068).
                if (edgeTotal) {
                    GX_SetBlendMode(GX_BM_BLEND, GX_BL_SRCALPHA, GX_BL_INVSRCALPHA, GX_LO_CLEAR);
                    GX_SetColorUpdate(GX_TRUE);
                    GX_SetAlphaUpdate(GX_FALSE);
                    GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
                    GX_SetZMode(GX_TRUE, GX_LEQUAL, GX_TRUE);
                    GX_Begin(GX_QUADS, GX_VTXFMT1, edgeTotal * 4);
                    for (int y = y0; y < y1; ++y) {
                        gxSpanBegin = gxSpanEnd = 0;
                        drawPolygon(y, i);
                        const int b = gxSpanBegin, e = gxSpanEnd;
                        if (e <= b) continue;
                        for (int x = b; x < e; ++x) {
                            if (gxSpanCov[x] == 0x3F || gxSpanCov[x] == 0) continue;
                            const uint8_t covA = c6to8(gxSpanCov[x]);
                            const uint8_t er = flatCol ? fr : c6to8(gxSpanPx[x] & 0x3F);
                            const uint8_t eg = flatCol ? fg : c6to8((gxSpanPx[x] >> 6) & 0x3F);
                            const uint8_t eb = flatCol ? fb6 : c6to8((gxSpanPx[x] >> 12) & 0x3F);
                            GX_Position3f32((float)x, (float)y, -dA);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(er, eg, eb, covA);
                            GX_Position3f32((float)(x + 1), (float)y, -dA);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(er, eg, eb, covA);
                            GX_Position3f32((float)(x + 1), (float)(y + 1), -dA);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(er, eg, eb, covA);
                            GX_Position3f32((float)x, (float)(y + 1), -dA);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(er, eg, eb, covA);
                        }
                    }
                    GX_End();
                    // Pass 5: alpha repair: out = cov*(1-dstA) + dstA*dstA, which
                    // yields coverage over an empty backdrop and opaque alpha over
                    // written pixels (DS max rule).
                    GX_SetBlendMode(GX_BM_BLEND, GX_BL_INVDSTALPHA, GX_BL_DSTALPHA, GX_LO_CLEAR);
                    GX_SetColorUpdate(GX_FALSE);
                    GX_SetAlphaUpdate(GX_TRUE);
                    GX_SetZMode(GX_FALSE, GX_ALWAYS, GX_FALSE);
                    GX_Begin(GX_QUADS, GX_VTXFMT1, edgeTotal * 4);
                    for (int y = y0; y < y1; ++y) {
                        gxSpanBegin = gxSpanEnd = 0;
                        drawPolygon(y, i);
                        const int b = gxSpanBegin, e = gxSpanEnd;
                        if (e <= b) continue;
                        for (int x = b; x < e; ++x) {
                            if (gxSpanCov[x] == 0x3F || gxSpanCov[x] == 0) continue;
                            const uint8_t covA = c6to8(gxSpanCov[x]);
                            GX_Position3f32((float)x, (float)y, 0.0f);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(0, 0, 0, covA);
                            GX_Position3f32((float)(x + 1), (float)y, 0.0f);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(0, 0, 0, covA);
                            GX_Position3f32((float)(x + 1), (float)(y + 1), 0.0f);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(0, 0, 0, covA);
                            GX_Position3f32((float)x, (float)(y + 1), 0.0f);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(0, 0, 0, covA);
                        }
                    }
                    GX_End();
                    GX_SetZMode(GX_TRUE, GX_LESS, GX_TRUE);
                }
                gxSpanCapture = false;
                gxSpanFeature = 0;
                ++g_gxSpanStats[0];
                // Nothing covered (e.g. an off-screen degenerate polygon): fall
                // through to the plain span path / fan-dot handling below.
                if (!aaDrewAny) {
                    GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
                    if (indexed) vertexMode(true, false);
                } else {
                // Restore the alpha-compare and blend state the surrounding code expects.
                GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
                if (disp3DCnt & BIT(2)) {
                    const uint8_t ref5 = (uint8_t)(alphaTestRef & 0x1F);
                    if (ref5 >= 31)
                        GX_SetAlphaCompare(GX_NEVER, 0, GX_AOP_AND, GX_ALWAYS, 0);
                    else
                        GX_SetAlphaCompare(GX_GREATER, c6to8(ref5 ? (ref5 * 2 + 1) : 0), GX_AOP_AND, GX_ALWAYS, 0);
                } else {
                    GX_SetAlphaCompare(GX_GREATER, 0, GX_AOP_AND, GX_ALWAYS, 0);
                }
                GX_SetColorUpdate(GX_TRUE);
                GX_SetAlphaUpdate(GX_TRUE);
                if (indexed) vertexMode(true, false);
                return;
                }
            }
#if NOODS_POLY_TRACE
            if (noodsPolyRecNow >= 0 && g_noodsPolyRecs[noodsPolyRecNow].path < 0)
                g_noodsPolyRecs[noodsPolyRecNow].path = spanEligible ? 10 : 0;
#endif
            if (spanEligible && v0->w > 0) {
                int top = 192, bottom = 0;
                for (int j = 0; j < n; ++j) {
                    int y = g3.verticesOut[p->vertices + j].y;
                    if (y < top) top = y;
                    if (y > bottom) bottom = y;
                }
                if (top == bottom) ++bottom;
                polygonTop[i] = top;
                polygonBot[i] = bottom;
                polygonSharesSameIdOpaqueEdge[i] = s_shareIdEdge[i] != 0;
                polyInv[i] = computePolyInvariant(p);
                uint16_t left[192], right[192], oa[192], ob[192];
                int y0 = top < 0 ? 0 : top, y1 = bottom > 192 ? 192 : bottom;
                if (y0 > 192) y0 = 192;
                if (y1 < y0) y1 = y0;
                int rows = 0;
                int ovRows = 0;
                gxSpanCapture = true;
                for (int y = y0; y < y1; ++y) {
                    gxSpanBegin = gxSpanEnd = 0;
                    gxSpanOutlineA = gxSpanOutlineB = 0;
                    drawPolygon(y, i);
                    ++g_gxSpanStats[1];
                    left[y] = gxSpanBegin;
                    right[y] = gxSpanEnd;
                    oa[y] = (uint16_t)gxSpanOutlineA;
                    ob[y] = (uint16_t)gxSpanOutlineB;
                    if (ob[y] > oa[y]) ++ovRows;
                    if (gxSpanEnd > gxSpanBegin) {
                        ++rows;
                        gxSpanDst[y].id = (int16_t)p->id;
                        gxSpanDst[y].x2 = (int16_t)gxSpanRowX2;
                        gxSpanDst[y].x3 = (int16_t)gxSpanRowX3;
                        gxSpanDst[y].horiz = (uint8_t)gxSpanRowHoriz;
                        gxSpanDst[y].zn = (v0->z < 0) ? 1 : 0;
                        gxSpanDst[y].depth = v0->z;
                    }
                }
                gxSpanCapture = false;
                ++g_gxSpanStats[0];
                g_gxSpanStats[2] += rows;
#if NOODS_POLY_TRACE
                if (noodsPolyRecNow >= 0 && rows)
                    g_noodsPolyRecs[noodsPolyRecNow].path = 11;
#endif
                if (rows) {
#if NOODS_V130_GX
                    if (indexed) vertexMode(false, false);
#endif
                    float fw = (float)(uint32_t)v0->w;
                    float d = p->wBuffer ? (1.0f - wMin / fw) : gxDepthF(v0->z);
                    if (d < 0.0f) d = 0.0f;
                    if (d > 0.99998f) d = 0.99998f;
                    if (d < 0.0f) d = 0.0f;
                    uint32_t col = v0->color;
                    uint8_t sa = c6to8(p->alpha);
                    bool spanFogZero = false;
                    if (idPass) {
                        sa = 0xFF;
                    } else if (gxSpanCpuFog) {
                        const uint32_t c6 = gxFogApply6(col | ((uint32_t)p->alpha << 18),
                                                        gxFogDensity((int32_t)gxDepth24(v0->z)));
                        col = c6 & 0x3FFFFu;
                        sa = c6to8((c6 >> 18) & 0x3F);
                        spanFogZero = ((c6 >> 18) & 0x3F) == 0;
                        if (curFog) {
                            GX_SetFog(GX_FOG_NONE, 0.0f, 1.0f, 0.0f, 1.0f, fogCol);
                            curFog = 0;
                        }
                    }
                    // v10a: the ID pass writes the raw 8-bit id<<2 in R (like the
                    // fan path); routing it through c6to8() would mangle ids >= 16.
                    uint8_t r = idPass ? (uint8_t)(p->id << 2) : c6to8(col & 0x3F);
                    uint8_t g = idPass ? 0 : c6to8((col >> 6) & 0x3F);
                    uint8_t b = idPass ? 0 : c6to8((col >> 12) & 0x3F);
                    if (!idPass && spanFogZero) { r = g = b = 0; } // v10e: alpha-0 captures as 0x0000
                    const uint8_t alpha = sa;
                    if (spanFogZero) GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
                    GX_Begin(GX_QUADS, GX_VTXFMT1, (rows - ovRows) * 4);
                    for (int y = y0; y < y1; ++y)
                        if (right[y] > left[y] && ob[y] <= oa[y]) {
                            const float l = left[y], rgt = right[y], t = y, bot = y + 1;
                            GX_Position3f32(l, t, -d);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(r, g, b, alpha);
                            GX_Position3f32(rgt, t, -d);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(r, g, b, alpha);
                            GX_Position3f32(rgt, bot, -d);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(r, g, b, alpha);
                            GX_Position3f32(l, bot, -d);
                            GX_Normal3f32(0, 0, 1);
                            GX_Color4u8(r, g, b, alpha);
                        }
                    GX_End();
                    if (ovRows) {
                        // v15d: DS outline-edge depth override. These pixels lose the depth
                        // compare on hardware (wrapped 24-bit compare over a negative
                        // destination depth), so they are drawn with the test and the
                        // depth writes off; the capture already restricted them to
                        // [x >= x3] and to destination edge pixels.
                        GX_SetZMode(GX_ALWAYS, GX_ALWAYS, GX_FALSE);
                        GX_Begin(GX_QUADS, GX_VTXFMT1, ovRows * 4);
                        for (int y = y0; y < y1; ++y)
                            if (ob[y] > oa[y]) {
                                const float l = oa[y], rgt = ob[y], t = y, bot = y + 1;
                                GX_Position3f32(l, t, -d);
                                GX_Normal3f32(0, 0, 1);
                                GX_Color4u8(r, g, b, alpha);
                                GX_Position3f32(rgt, t, -d);
                                GX_Normal3f32(0, 0, 1);
                                GX_Color4u8(r, g, b, alpha);
                                GX_Position3f32(rgt, bot, -d);
                                GX_Normal3f32(0, 0, 1);
                                GX_Color4u8(r, g, b, alpha);
                                GX_Position3f32(l, bot, -d);
                                GX_Normal3f32(0, 0, 1);
                                GX_Color4u8(r, g, b, alpha);
                            }
                        GX_End();
                        GX_SetZMode(GX_TRUE, GX_LESS, GX_TRUE);
                    }
                    if (spanFogZero) {
                        if (disp3DCnt & BIT(2)) {
                            const uint8_t ref5 = (uint8_t)(alphaTestRef & 0x1F);
                            if (ref5 >= 31)
                                GX_SetAlphaCompare(GX_NEVER, 0, GX_AOP_AND, GX_ALWAYS, 0);
                            else
                                GX_SetAlphaCompare(GX_GREATER, c6to8(ref5 ? (ref5 * 2 + 1) : 0), GX_AOP_AND, GX_ALWAYS, 0);
                        } else {
                            GX_SetAlphaCompare(GX_GREATER, 0, GX_AOP_AND, GX_ALWAYS, 0);
                        }
                    }
#if NOODS_V130_GX
                    if (indexed) vertexMode(true, idPass);
#endif
                }
                return;
            }
            if (gxOneDot && gxDotX >= 0 && gxDotX < 256 && gxDotY >= 0 && gxDotY < 192) {
                // v10f: span-ineligible 1-dot polygons (varying vertex colour
                // or W — #653/#577) would rasterize to nothing in the indexed
                // fan below; stamp the single pixel with vertex 0's colour,
                // as the hardware dot rule requires.
                uint32_t col = v0->color;
                if (p->mode == 2) {
                    const uint32_t tc = rgba5ToRgba6(toonTable[(col & 0x3F) / 2]);
                    if (disp3DCnt & BIT(1)) {
                        const uint32_t hbase = col & 0x3F;
                        uint32_t r = hbase + (tc & 0x3F);
                        uint32_t g = hbase + ((tc >> 6) & 0x3F);
                        uint32_t b = hbase + ((tc >> 12) & 0x3F);
                        if (r > 63) r = 63;
                        if (g > 63) g = 63;
                        if (b > 63) b = 63;
                        col = (col & 0xFFFC0000u) | r | (g << 6) | (b << 12);
                    } else {
                        col = tc;
                    }
                }
                const float fwDot = v0->w ? (float)(uint32_t)v0->w : 1.0f;
                float dDot = p->wBuffer ? (1.0f - wMin / fwDot) : gxDepthF(v0->z);
                if (dDot < 0.0f) dDot = 0.0f;
                if (dDot > 0.99998f) dDot = 0.99998f;
                if (curTev != 0) {
                    GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
                    GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
                    curTev = 0;
                }
#if NOODS_V130_GX
                if (indexed) vertexMode(false, false);
#endif
                const uint8_t a8d = idPass ? 0xFF : c6to8(p->alpha);
                GX_Begin(GX_QUADS, GX_VTXFMT1, 4);
                for (int k = 0; k < 4; ++k) {
                    const float px = (float)gxDotX + ((k == 1 || k == 2) ? 1.0f : 0.0f);
                    const float py = (float)gxDotY + (k >= 2 ? 1.0f : 0.0f);
                    GX_Position3f32(px, py, -dDot);
                    GX_Normal3f32(0, 0, 1);
                    if (idPass)
                        GX_Color4u8((uint8_t)(p->id << 2), 0, 0, 0xFF);
                    else
                        GX_Color4u8(v6to8(col & 0x3F), v6to8((col >> 6) & 0x3F), v6to8((col >> 12) & 0x3F), a8d);
                }
                GX_End();
#if NOODS_V130_GX
                if (indexed) vertexMode(true, idPass);
#endif
                return;
            }
            ++g_gxSpanStats[3];
        }
#endif
#if NOODS_V130_GX
        if (indexed) {
            GX_Begin(GX_TRIANGLEFAN, GX_VTXFMT1, n);
            for (int j = 0; j < n; ++j) {
                const uint16_t index = s_vertexBase[i] + j;
                GX_Position1x16(index);
                GX_Normal1x16(index);
                if (idPass)
                    GX_Color4u8((uint8_t)(p->id << 2), 0, 0, 0xFF);
                else
                    GX_Color1x16(index);
            }
            GX_End();
            return;
        }
#endif
        Vertex *vs[10];
        for (int j = 0; j < n; j++)
            vs[j] = &g3.verticesOut[p->vertices + j];
        if (p->crossed && n >= 4) {
            Vertex *t = vs[2];
            vs[2] = vs[3];
            vs[3] = t;
        }

        uint32_t wMax = 1;
        for (int j = 0; j < n; j++)
            if ((uint32_t)vs[j]->w > wMax) wMax = (uint32_t)vs[j]->w;
        const float fwMax = (float)wMax;
        const float sScale = (ti >= 0) ? 1.0f / (16.0f * p->sizeS) : 0.0f;
        const float tScale = (ti >= 0) ? 1.0f / (16.0f * p->sizeT) : 0.0f;
        g_gxMod6 = (ti >= 0);
        const uint8_t a8 = c6to8(p->alpha);
        // v9a: DS 1-dot polygons. A polygon whose vertices all land on one pixel
        // is drawn only when POLYGON_ATTR bit 13 is set or one vertex W is at or
        // below DISP_1DOT_DEPTH; anti-aliasing accidentally hides opaque dots.
        // A GX fan of a degenerate polygon rasterizes to nothing, so draw the
        // dot as an explicit 1x1 quad with the first vertex's attributes.
        {
            int dMinX = vs[0]->x, dMaxX = vs[0]->x, dMinY = vs[0]->y, dMaxY = vs[0]->y;
            for (int j = 1; j < n; ++j) {
                if (vs[j]->x < dMinX) dMinX = vs[j]->x;
                if (vs[j]->x > dMaxX) dMaxX = vs[j]->x;
                if (vs[j]->y < dMinY) dMinY = vs[j]->y;
                if (vs[j]->y > dMaxY) dMaxY = vs[j]->y;
            }
            if (dMinX == dMaxX && dMinY == dMaxY) {
                bool nearDot = false;
                for (int j = 0; j < n; ++j) {
                    const int32_t vw = vs[j]->w;
                    if (vw >= 0 && (vw >> 9) <= (int32_t)oneDotDepth) {
                        nearDot = true;
                        break;
                    }
                }
                const bool aaHideDot = (disp3DCnt & BIT(4)) && p->alpha >= 0x3E &&
                                       p->textureFmt != 1 && p->textureFmt != 6;
                if ((p->oneDot || nearDot) && !aaHideDot) {
                    const Vertex *v = vs[0];
                    uint32_t col = v->color;
                    if (p->mode == 2) {
                        const uint32_t tc = rgba5ToRgba6(toonTable[(col & 0x3F) / 2]);
                        if (disp3DCnt & BIT(1)) {
                            const uint32_t hbase = col & 0x3F;
                            uint32_t r = hbase + (tc & 0x3F);
                            uint32_t g = hbase + ((tc >> 6) & 0x3F);
                            uint32_t b = hbase + ((tc >> 12) & 0x3F);
                            if (r > 63) r = 63;
                            if (g > 63) g = 63;
                            if (b > 63) b = 63;
                            col = (col & 0xFFFC0000u) | r | (g << 6) | (b << 12);
                        } else {
                            col = tc;
                        }
                    }
                    const float fwDot = v->w ? (float)(uint32_t)v->w : 1.0f;
                    float dDot = p->wBuffer ? (1.0f - wMin / fwDot) : gxDepthF(v->z);
                    if (dDot < 0.0f) dDot = 0.0f;
                    if (dDot > 0.99998f) dDot = 0.99998f;
                    GX_Begin(GX_QUADS, GX_VTXFMT1, 4);
                    for (int k = 0; k < 4; ++k) {
                        const float px = (float)dMinX + ((k == 1 || k == 2) ? 1.0f : 0.0f);
                        const float py = (float)dMinY + (k >= 2 ? 1.0f : 0.0f);
                        GX_Position3f32(px, py, -dDot);
                        GX_Normal3f32((float)v->s * sScale * (fwMax / fwDot), (float)v->t * tScale * (fwMax / fwDot),
                                      fwMax / fwDot);
                        if (idPass)
                            GX_Color4u8((uint8_t)(p->id << 2), 0, 0, 0xFF);
                        else
                            GX_Color4u8(v6to8(col & 0x3F), v6to8((col >> 6) & 0x3F), v6to8((col >> 12) & 0x3F), a8);
                    }
                    GX_End();
                    return;
                }
                // DS would not draw this dot; make sure the fan does not either.
                return;
            }
        }
#if NOODS_GX_EDGE_EXPERIMENT
        int sx = 0, sy = 0;
        const bool expCoverage = (disp3DCnt & (BIT(4) | BIT(5))) && p->alpha == 63 && p->textureFmt != 1 &&
                                 p->textureFmt != 6 && !p->crossed;
        if (expCoverage)
            for (int k = 0; k < n; ++k) {
                sx += vs[k]->x;
                sy += vs[k]->y;
            }
#endif

        GX_Begin(GX_TRIANGLEFAN, GX_VTXFMT1, n);
        for (int j = 0; j < n; j++) {
            const Vertex *v = vs[j];
            const float fw = v->w ? (float)(uint32_t)v->w : 1.0f;
            float d = p->wBuffer ? (1.0f - wMin / fw) : gxDepthF(v->z);
            if (d < 0.0f) d = 0.0f;
            if (d > 0.99998f) d = 0.99998f;
            if (d < 0.0f) d = 0.0f;
            const float q = fwMax / fw;
            uint32_t col = v->color;
            if (p->mode == 2) {
                const uint32_t tc = rgba5ToRgba6(toonTable[(col & 0x3F) / 2]);
                if (disp3DCnt & BIT(1)) {
                    const uint32_t hbase = col & 0x3F;
                    uint32_t r = hbase + (tc & 0x3F);
                    uint32_t g = hbase + ((tc >> 6) & 0x3F);
                    uint32_t b = hbase + ((tc >> 12) & 0x3F);
                    if (r > 63) r = 63;
                    if (g > 63) g = 63;
                    if (b > 63) b = 63;
                    col = (col & 0xFFFC0000u) | r | (g << 6) | (b << 12);
                } else {
                    col = tc;
                }
            }
            float xp = (float)v->x + GX3D_OFS_X, yp = (float)v->y + GX3D_OFS_Y;
#if NOODS_GX_EDGE_EXPERIMENT
            if (expCoverage) {
                xp += v->x * n > sx ? 0.5f : (v->x * n < sx ? -0.5f : 0.0f);
#if NOODS_GX_EDGE_EXPERIMENT == 1
                yp += v->y * n > sy ? 0.5f : (v->y * n < sy ? -0.5f : 0.0f);
#endif
            }
#endif
            GX_Position3f32(xp, yp, -d);
            GX_Normal3f32((float)v->s * sScale * q, (float)v->t * tScale * q, q);
            if (idPass)
                GX_Color4u8((uint8_t)(p->id << 2), 0, 0, 0xFF);
            else
                GX_Color4u8(v6to8(col & 0x3F), v6to8((col >> 6) & 0x3F), v6to8((col >> 12) & 0x3F), a8);
        }
        GX_End();
    };
    (void)curTex;

    // v9a: DS wireframe polygons (POLYGON_ATTR alpha == 0). The software edge
    // machinery yields the exact edge sample set per scanline; GX draws the two
    // edge bands as opaque quads with the span colours. Shadow polys (mode 3)
    // and textured polys are excluded.
    auto submitWire = [&](int i, bool wireIdPass) {
        _Polygon *p = &g3.polygonsOut[i];
        const int n = p->size;
        if (n < 3 || p->mode == 3 || p->alpha != 0 || p->textureFmt != 0) return;
        const Vertex *wv0 = &g3.verticesOut[p->vertices];
        for (int j = 1; j < n; ++j) {
            const Vertex *v = &g3.verticesOut[p->vertices + j];
            if (v->z != wv0->z || v->w != wv0->w) return;
        }
        if (fogOk && p->fog) return;
        int top = 192, bottom = 0;
        for (int j = 0; j < n; ++j) {
            int y = g3.verticesOut[p->vertices + j].y;
            if (y < top) top = y;
            if (y > bottom) bottom = y;
        }
        if (top == bottom) ++bottom;
        polygonTop[i] = top;
        polygonBot[i] = bottom;
        polygonSharesSameIdOpaqueEdge[i] = s_shareIdEdge[i] != 0;
        polyInv[i] = computePolyInvariant(p);
        int y0 = top < 0 ? 0 : top, y1 = bottom > 192 ? 192 : bottom;
        if (y0 > 192) y0 = 192;
        if (y1 < y0) y1 = y0;
        if (curFog) {
            GX_SetFog(GX_FOG_NONE, 0.0f, 1.0f, 0.0f, 1.0f, fogCol);
            curFog = 0;
        }
        const float fwW = (float)(uint32_t)wv0->w;
        float dW = p->wBuffer ? (1.0f - wMin / fwW) : gxDepthF(wv0->z);
        if (dW < 0.0f) dW = 0.0f;
        if (dW > 0.99998f) dW = 0.99998f;
        const bool flatColW = [&]() {
            for (int j = 1; j < n; ++j)
                if (g3.verticesOut[p->vertices + j].color != wv0->color) return false;
            return true;
        }();
        const uint32_t flatC6W = wv0->color;
        const uint8_t wr = wireIdPass ? (uint8_t)(p->id << 2) : c6to8(flatC6W & 0x3F);
        const uint8_t wg = wireIdPass ? 0 : c6to8((flatC6W >> 6) & 0x3F);
        const uint8_t wb = wireIdPass ? 0 : c6to8((flatC6W >> 12) & 0x3F);
        GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
        GX_SetColorUpdate(GX_TRUE);
        GX_SetAlphaUpdate(GX_TRUE);
        GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
        gxSpanCapture = true;
        gxSpanFeature = 2;
        for (int y = y0; y < y1; ++y) {
            gxSpanBegin = gxSpanEnd = 0;
            drawPolygon(y, i);
            const int b = gxSpanBegin, e = gxSpanEnd;
            if (e <= b) continue;
            ++g_gxSpanStats[1];
            const int m1 = (int)gxSpanMid1, m2 = (int)gxSpanMid2;
            // Wireframe bands: [b, m1) and [m2, e) when the DS edge math
            // recorded an interior gap; rows without a gap draw the whole
            // span (thin rows like x3==x2+1 have no gap at all).
            const bool haveGap = (m1 > b && m2 > m1 && m2 < e);
            for (int band = 0; band < 2; ++band) {
                if (band == 1 && !haveGap) continue;
                const int bs = band == 0 ? b : m2;
                const int be2 = band == 0 ? (haveGap ? m1 : e) : e;
                if (be2 <= bs) continue;
                int cnt = 0;
                for (int x = bs; x < be2; ++x) ++cnt;
                GX_Begin(GX_QUADS, GX_VTXFMT1, cnt * 4);
                for (int x = bs; x < be2; ++x) {
                    const uint8_t xr = wireIdPass ? wr : (flatColW ? wr : c6to8(gxSpanPx[x] & 0x3F));
                    const uint8_t xg = wireIdPass ? wg : (flatColW ? wg : c6to8((gxSpanPx[x] >> 6) & 0x3F));
                    const uint8_t xb = wireIdPass ? wb : (flatColW ? wb : c6to8((gxSpanPx[x] >> 12) & 0x3F));
                    GX_Position3f32((float)x, (float)y, -dW);
                    GX_Normal3f32(0, 0, 1);
                    GX_Color4u8(xr, xg, xb, 0xFF);
                    GX_Position3f32((float)(x + 1), (float)y, -dW);
                    GX_Normal3f32(0, 0, 1);
                    GX_Color4u8(xr, xg, xb, 0xFF);
                    GX_Position3f32((float)(x + 1), (float)(y + 1), -dW);
                    GX_Normal3f32(0, 0, 1);
                    GX_Color4u8(xr, xg, xb, 0xFF);
                    GX_Position3f32((float)x, (float)(y + 1), -dW);
                    GX_Normal3f32(0, 0, 1);
                    GX_Color4u8(xr, xg, xb, 0xFF);
                }
                GX_End();
            }
            ++g_gxSpanStats[2];
        }
        gxSpanCapture = false;
        gxSpanFeature = 0;
        ++g_gxSpanStats[0];
        if (disp3DCnt & BIT(2)) {
            const uint8_t ref5 = (uint8_t)(alphaTestRef & 0x1F);
            if (ref5 >= 31)
                GX_SetAlphaCompare(GX_NEVER, 0, GX_AOP_AND, GX_ALWAYS, 0);
            else
                GX_SetAlphaCompare(GX_GREATER, c6to8(ref5 ? (ref5 * 2 + 1) : 0), GX_AOP_AND, GX_ALWAYS, 0);
        } else {
            GX_SetAlphaCompare(GX_GREATER, 0, GX_AOP_AND, GX_ALWAYS, 0);
        }
        GX_SetColorUpdate(GX_TRUE);
        GX_SetAlphaUpdate(GX_TRUE);
    };

    // Opaque polygons first, as the software renderer does.
    GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
    int zState = -1;
#if NOODS_V130_GX
    if (indexed) {
        // Order-preserving opaque batching: coalesce consecutive polygons with
        // identical GX state into a single GX_TRIANGLES primitive.
        static uint16_t batchBase[2048];
        static uint8_t batchN[2048];
        int batchCount = 0;
        uint32_t batchVerts = 0;
        int bTexKey = -2, bTev = -1, bFog = -1, bZ = -1, bTi = -1;
        uint8_t bWs = GX_CLAMP, bWt = GX_CLAMP;

        auto flushBatch = [&]() {
            if (!batchCount) return;
            if (bZ != zState) {
                GX_SetZMode(GX_TRUE, bZ ? GX_EQUAL : GX_LESS, GX_TRUE);
                zState = bZ;
            }
            if (bTi >= 0) {
                if (bTexKey != curTexKey) {
                    TexEntry &e = s_tex[bTi];
                    if (e.wrapS != bWs || e.wrapT != bWt) {
                        GX_InitTexObjWrapMode(&e.obj, bWs, bWt);
                        e.wrapS = bWs;
                        e.wrapT = bWt;
                    }
                    if (e.indexed) {
                        GX_LoadTlut(&e.tlut, GX_TLUT0);
                        ++g_gxIndexedStats[3];
                    }
                    GX_LoadTexObj(&e.obj, GX_TEXMAP0);
                    curTexKey = bTexKey;
                }
                if (bTev != curTev) {
                    GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORD0, GX_TEXMAP0, GX_COLOR0A0);
                    GX_SetTevOp(GX_TEVSTAGE0, (bTev == 2) ? GX_DECAL : GX_MODULATE);
                    curTev = bTev;
                }
            } else if (curTev != 0) {
                GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
                GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
                curTev = 0;
            }
            if (bFog != curFog) {
                if (bFog)
                    GX_SetFog(GX_FOG_ORTHO_LIN, gxFogNear, gxFogFar, 0.0f, 1.0f, fogCol);
                else
                    GX_SetFog(GX_FOG_NONE, 0.0f, 1.0f, 0.0f, 1.0f, fogCol);
                curFog = bFog;
            }
            if (batchCount == 1) {
                const uint16_t base = batchBase[0];
                const int n = batchN[0];
                GX_Begin(GX_TRIANGLEFAN, GX_VTXFMT1, n);
                for (int j = 0; j < n; ++j) {
                    const uint16_t idx = (uint16_t)(base + j);
                    GX_Position1x16(idx);
                    GX_Normal1x16(idx);
                    GX_Color1x16(idx);
                }
                GX_End();
            } else {
                GX_Begin(GX_TRIANGLES, GX_VTXFMT1, (uint16_t)batchVerts);
                for (int k = 0; k < batchCount; ++k) {
                    const uint16_t base = batchBase[k];
                    const int n = batchN[k];
                    for (int j = 1; j + 1 < n; ++j) {
                        const uint16_t i1 = (uint16_t)(base + j);
                        const uint16_t i2 = (uint16_t)(base + j + 1);
                        GX_Position1x16(base);
                        GX_Normal1x16(base);
                        GX_Color1x16(base);
                        GX_Position1x16(i1);
                        GX_Normal1x16(i1);
                        GX_Color1x16(i1);
                        GX_Position1x16(i2);
                        GX_Normal1x16(i2);
                        GX_Color1x16(i2);
                    }
                }
                GX_End();
            }
            batchCount = 0;
            batchVerts = 0;
        };

        for (int i = 0; i < polyCount && i < 2048; i++) {
            _Polygon *p = &g3.polygonsOut[i];
            if (p->alpha < 0x3F || p->textureFmt == 1 || p->textureFmt == 6 || p->mode == 3 || p->size < 3) continue;
            const int zs = p->depthTestEqual ? 1 : 0;
#if NOODS_GX_SPAN_COVERAGE
            if (!g_gxOverlayBudgetSkip) {
                bool spanEligible = p->textureFmt == 0 && p->mode < 2 && !p->depthTestEqual &&
                                    (!(disp3DCnt & BIT(4)) || p->alpha >= 0x3E) &&
                                    !(fogOk && p->fog && (p->wBuffer || (disp3DCnt & BIT(4)) || !fogEnabled)); // v10b: mirror submit()'s CPU-fog admission
                if (spanEligible) {
                    const Vertex *v0 = &g3.verticesOut[p->vertices];
                    for (int j = 1; spanEligible && j < p->size; ++j) {
                        const Vertex *v = &g3.verticesOut[p->vertices + j];
                        spanEligible = v->z == v0->z && v->w == v0->w && v->color == v0->color;
                    }
                    if (spanEligible && v0->w > 0) {
                        flushBatch();
                        if (zs != zState) {
                            GX_SetZMode(GX_TRUE, zs ? GX_LEQUAL : GX_LESS, GX_TRUE);
                            zState = zs;
                        }
                        submit(i);
                        continue;
                    }
                }
                ++g_gxSpanStats[3];
            }
#endif
            {   // v10b: batched GX triangles rasterize degenerate 1-dot polys
                // to nothing; route dots through submit() (fan dot quad).
                const Vertex *dv0 = &g3.verticesOut[p->vertices];
                bool isDotP = true;
                for (int j = 1; j < p->size; ++j) {
                    const Vertex *dv = &g3.verticesOut[p->vertices + j];
                    if (dv->x != dv0->x || dv->y != dv0->y) { isDotP = false; break; }
                }
                if (isDotP) {
                    flushBatch();
                    submit(i);
                    continue;
                }
            }
            const int ti = texIdx[i];
            const uint8_t ws = (ti >= 0) ? (p->repeatS ? (p->flipS ? GX_MIRROR : GX_REPEAT) : GX_CLAMP) : GX_CLAMP;
            const uint8_t wt = (ti >= 0) ? (p->repeatT ? (p->flipT ? GX_MIRROR : GX_REPEAT) : GX_CLAMP) : GX_CLAMP;
            const int key = (ti >= 0) ? ((ti << 4) | (ws << 2) | wt) : -1;
            const int tev = (ti >= 0) ? ((p->mode == 1) ? 2 : 1) : 0;
            const int wantFog = (fogOk && p->fog) ? 1 : 0;
            const uint32_t triVerts = (uint32_t)(p->size - 2) * 3u;
            if (batchCount > 0 &&
                (key != bTexKey || tev != bTev || wantFog != bFog || zs != bZ || batchVerts + triVerts > 65532u)) {
                flushBatch();
            }
            if (batchCount == 0) {
                bTexKey = key;
                bTev = tev;
                bFog = wantFog;
                bZ = zs;
                bTi = ti;
                bWs = ws;
                bWt = wt;
            }
            batchBase[batchCount] = s_vertexBase[i];
            batchN[batchCount] = (uint8_t)p->size;
            ++batchCount;
            batchVerts += triVerts;
        }
        flushBatch();
    } else
#endif
    {
        for (int i = 0; i < polyCount && i < 2048; i++) {
            _Polygon *p = &g3.polygonsOut[i];
            // v9a: wireframe polygons (alpha == 0) draw their edges in list
            // order among the opaque polys; shadow masks/draws (mode 3) and
            // textured polys are excluded.
            if (p->alpha == 0 && p->mode != 3 && p->textureFmt == 0 && p->size >= 3) {
                const int zsw = p->depthTestEqual ? 1 : 0;
                if (zsw != zState) {
                    GX_SetZMode(GX_TRUE, zsw ? GX_LEQUAL : GX_LESS, GX_TRUE);
                    zState = zsw;
                }
                submitWire(i, false);
                continue;
            }
            if (p->alpha < 0x3F || p->textureFmt == 1 || p->textureFmt == 6 || p->mode == 3 || p->size < 3) continue;
            const int zs = p->depthTestEqual ? 1 : 0;
            if (zs != zState) {
                GX_SetZMode(GX_TRUE, zs ? GX_LEQUAL : GX_LESS, GX_TRUE);
                zState = zs;
            }
            submit(i);
        }
    }

    // Stage 1: Hardware GX Shadow Volumes using EFB alpha channel as 1-bit stencil.
    // Runs right after opaque geometry and before translucent polygons, eliminating
    // idPass, Z24X8/R8 readback, and CPU gxDrawShadows().
    if (doHwShadows) {
        ++g_gxDirect3DStats[1];
        if (curFog) {
            GX_SetFog(GX_FOG_NONE, 0.0f, 1.0f, 0.0f, 1.0f, fogCol);
            curFog = 0;
        }
        GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
        GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
        curTev = 0;
        GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
#if NOODS_V130_GX
        vertexMode(false, true);
#endif
        auto drawFullAlpha = [&](uint8_t a, float z, u8 zEn, u8 zCmp) {
            GX_SetColorUpdate(GX_FALSE);
            GX_SetAlphaUpdate(GX_TRUE);
            GX_SetZMode(zEn, zCmp, GX_FALSE);
            GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
            GX_Begin(GX_QUADS, GX_VTXFMT1, 4);
            GX_Position3f32(0, 0, -z);
            GX_Normal3f32(0, 0, 1);
            GX_Color4u8(0, 0, 0, a);
            GX_Position3f32(256, 0, -z);
            GX_Normal3f32(0, 0, 1);
            GX_Color4u8(0, 0, 0, a);
            GX_Position3f32(256, 192, -z);
            GX_Normal3f32(0, 0, 1);
            GX_Color4u8(0, 0, 0, a);
            GX_Position3f32(0, 192, -z);
            GX_Normal3f32(0, 0, 1);
            GX_Color4u8(0, 0, 0, a);
            GX_End();
        };
        auto submitShadowVerts = [&](const _Polygon *p, const float *vx, const float *vy, const float *vd, uint8_t r,
                                     uint8_t g, uint8_t b, uint8_t a) {
            const int n = p->size;
            GX_Begin(GX_TRIANGLEFAN, GX_VTXFMT1, (u16)n);
            for (int j = 0; j < n; j++) {
                GX_Position3f32(vx[j], vy[j], -vd[j]);
                GX_Normal3f32(0, 0, 1);
                GX_Color4u8(r, g, b, a);
            }
            GX_End();
        };

        drawFullAlpha(0, 0.0f, GX_FALSE, GX_ALWAYS);
        bool lastWasMask = false;
        bool hasMask = false;
        for (int s = 0; s < s_shadowPolyCount; s++) {
            const _Polygon *p = &g3.polygonsOut[s_shadowPolys[s]];
            const int n = p->size;
            if (n < 3 || n > 10) continue;
            const bool mask = (p->id == 0);
            if (mask && !lastWasMask) {
                if (hasMask) drawFullAlpha(0, 0.0f, GX_FALSE, GX_ALWAYS);
                hasMask = false;
            }
            lastWasMask = mask;
            if (!mask && (p->alpha == 0 || !hasMask)) continue;

            const Vertex *verts = &g3.verticesOut[p->vertices];
            float vx[10], vy[10], vd[10];
            if (p->wBuffer) {
                for (int j = 0; j < n; j++) {
                    const float fw = verts[j].w ? (float)(uint32_t)verts[j].w : 1.0f;
                    float d = 1.0f - gxWMin / fw;
                    if (d < 0.0f) d = 0.0f;
                    if (d > 0.99998f) d = 0.99998f;
                    vx[j] = (float)verts[j].x;
                    vy[j] = (float)verts[j].y;
                    vd[j] = d;
                }
            } else {
                constexpr float kInv24 = 1.0f / 16777216.0f;
                for (int j = 0; j < n; j++) {
                    float d = gxDepthF(verts[j].z);
                    if (d < 0.0f) d = 0.0f;
                    if (d > 0.99998f) d = 0.99998f;
                    vx[j] = (float)verts[j].x;
                    vy[j] = (float)verts[j].y;
                    vd[j] = d;
                }
            }
            if (p->crossed && n >= 4) {
                float t;
                t = vx[2];
                vx[2] = vx[3];
                vx[3] = t;
                t = vy[2];
                vy[2] = vy[3];
                vy[3] = t;
                t = vd[2];
                vd[2] = vd[3];
                vd[3] = t;
            }

            if (mask) {
                hasMask = true;
                GX_SetColorUpdate(GX_FALSE);
                GX_SetAlphaUpdate(GX_TRUE);
                GX_SetZMode(GX_TRUE, GX_GEQUAL, GX_FALSE);
                GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
                submitShadowVerts(p, vx, vy, vd, 0, 0, 0, 0xFF);
            } else {
                const uint32_t col = verts[0].color;
                const uint8_t sr8 = c6to8(col & 0x3F);
                const uint8_t sg8 = c6to8((col >> 6) & 0x3F);
                const uint8_t sb8 = c6to8((col >> 12) & 0x3F);
                const uint8_t sa8 = blendOn ? c6to8(p->alpha) : 0xFF;
                const u8 zCmp = p->depthTestEqual ? GX_EQUAL : GX_LESS;
                // Pass 2a: modulate EFB.A stencil by shadow alpha
                GX_SetColorUpdate(GX_FALSE);
                GX_SetAlphaUpdate(GX_TRUE);
                GX_SetZMode(GX_TRUE, zCmp, GX_FALSE);
                GX_SetBlendMode(GX_BM_BLEND, GX_BL_DSTALPHA, GX_BL_ZERO, GX_LO_CLEAR);
                submitShadowVerts(p, vx, vy, vd, 0, 0, 0, sa8);
                // Pass 2b: blend shadow RGB onto EFB.RGB using modulated EFB.A
                GX_SetColorUpdate(GX_TRUE);
                GX_SetAlphaUpdate(GX_FALSE);
                GX_SetBlendMode(GX_BM_BLEND, GX_BL_DSTALPHA, GX_BL_INVDSTALPHA, GX_LO_CLEAR);
                submitShadowVerts(p, vx, vy, vd, sr8, sg8, sb8, 0xFF);
                // Pass 2c: clear EFB.A on shaded pixels to prevent self-overlap darkening
                GX_SetColorUpdate(GX_FALSE);
                GX_SetAlphaUpdate(GX_TRUE);
                GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
                submitShadowVerts(p, vx, vy, vd, 0, 0, 0, 0);
            }
            ++g_gx3dDbg[0];
        }

        // Restore EFB alpha for translucent polygons and 2D compositing
        if (clearA8 == 0xFF) {
            drawFullAlpha(0xFF, 0.0f, GX_FALSE, GX_ALWAYS);
        } else {
            drawFullAlpha(clearA8, 0.0f, GX_FALSE, GX_ALWAYS);
            drawFullAlpha(0xFF, clearDVal, GX_TRUE, GX_GREATER);
        }
        GX_SetColorUpdate(GX_TRUE);
        GX_SetAlphaUpdate(GX_TRUE);
        GX_SetAlphaCompare(GX_GREATER, 0, GX_AOP_AND, GX_ALWAYS, 0);
#if NOODS_V130_GX
        vertexMode(indexed, false);
#endif
    }

    // v10a: with blending on and a transparent clear alpha, zero the RGB of
    // alpha-0 pixels (blend ZERO/DSTALPHA: dstRGB *= dstA). The DS stores
    // translucent source colour unblended over empty destinations and ignores
    // the destination RGB there; GX's SRCALPHA blend would otherwise leak the
    // clear colour's RGB into the result (#070/#465/#470 rear-RGB leak).
    if (blendOn && clearA8 == 0) {
        GX_SetZMode(GX_FALSE, GX_ALWAYS, GX_FALSE);
        GX_SetBlendMode(GX_BM_BLEND, GX_BL_ZERO, GX_BL_DSTALPHA, GX_LO_CLEAR);
        GX_SetColorUpdate(GX_TRUE);
        GX_SetAlphaUpdate(GX_FALSE);
        GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
        if (curTev != 0) {
            GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
            GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
            curTev = 0;
        }
#if NOODS_V130_GX
        if (indexed) vertexMode(false, false);
#endif
        GX_Begin(GX_QUADS, GX_VTXFMT1, 4);
        GX_Position3f32(0.0f, 0.0f, 0.0f);
        GX_Normal3f32(0, 0, 1);
        GX_Color4u8(0, 0, 0, 0);
        GX_Position3f32(256.0f, 0.0f, 0.0f);
        GX_Normal3f32(0, 0, 1);
        GX_Color4u8(0, 0, 0, 0);
        GX_Position3f32(256.0f, 192.0f, 0.0f);
        GX_Normal3f32(0, 0, 1);
        GX_Color4u8(0, 0, 0, 0);
        GX_Position3f32(0.0f, 192.0f, 0.0f);
        GX_Normal3f32(0, 0, 1);
        GX_Color4u8(0, 0, 0, 0);
        GX_End();
#if NOODS_V130_GX
        if (indexed) vertexMode(true, false);
#endif
        GX_SetAlphaUpdate(GX_TRUE);
        if (disp3DCnt & BIT(2)) {
            const uint8_t ref5 = (uint8_t)(alphaTestRef & 0x1F);
            if (ref5 >= 31)
                GX_SetAlphaCompare(GX_NEVER, 0, GX_AOP_AND, GX_ALWAYS, 0);
            else
                GX_SetAlphaCompare(GX_GREATER, c6to8(ref5 ? (ref5 * 2 + 1) : 0), GX_AOP_AND, GX_ALWAYS, 0);
        } else {
            GX_SetAlphaCompare(GX_GREATER, 0, GX_AOP_AND, GX_ALWAYS, 0);
        }
    }

    // Translucent polygons in list order: colour pass, then a pass that accumulates coverage
    // in the alpha channel (the 2D compositor uses it to blend the 3D layer).
    int transZState = -1;

#if NOODS_GX_SPAN_COVERAGE
    // v10a: flat no-blend translucent polygons follow the exact DS span rules
    // (hidden-edge fill shrink, >=1px force, via the software capture) instead
    // of the GX fan, whose rasterizer fills hidden edges (#027 class).
    auto transSpanOk = [&](_Polygon *p) -> bool {
        if (p->textureFmt != 0 || p->alpha == 0 || p->alpha >= 0x3F || p->mode >= 2 || p->depthTestEqual)
            return false;
        if (p->fog && p->wBuffer) return false; // CPU fog below is z-depth based
        const Vertex *v0 = &g3.verticesOut[p->vertices];
        if (v0->w <= 0) return false;
        int minX = v0->x, maxX = v0->x, minY = v0->y, maxY = v0->y;
        bool uniformZW = true, uniformCol = true, nearDot = (v0->w >= 0 && (v0->w >> 9) <= (int32_t)oneDotDepth);
        for (int j = 1; j < p->size; ++j) {
            const Vertex *v = &g3.verticesOut[p->vertices + j];
            if (v->z != v0->z || v->w != v0->w) uniformZW = false;
            if (v->color != v0->color) uniformCol = false;
            if (v->w >= 0 && (v->w >> 9) <= (int32_t)oneDotDepth) nearDot = true;
            if (v->x < minX) minX = v->x;
            else if (v->x > maxX) maxX = v->x;
            if (v->y < minY) minY = v->y;
            else if (v->y > maxY) maxY = v->y;
        }
        const bool isDot = (minX == maxX && minY == maxY);
        if (!uniformZW) return false;
        // v10b: a DS 1-dot polygon shows the first vertex's colour, so colour
        // need not be uniform; AA does not hide translucent dots and the GX
        // fan rasterizes degenerate dots to nothing, so dots are admitted
        // through the detour (with the single-pixel fallback) even under AA.
        // Dots the DS would not draw at all (depth limit) stay excluded.
        if (isDot) return p->oneDot || nearDot;
        if (!uniformCol) return false;
        if (disp3DCnt & BIT(4)) return false; // AA translucent keeps the old path
        return true;
    };
    // v10b: shared 1-dot fallback for the translucent span detours: stamp the
    // single pixel row (the detour colours/depth already come from vertex 0).
    auto transDotRow = [&](_Polygon *p, uint16_t *left, uint16_t *right, int y0, int y1) -> bool {
        const Vertex *v0 = &g3.verticesOut[p->vertices];
        int minX = v0->x, maxX = v0->x, minY = v0->y, maxY = v0->y;
        for (int j = 1; j < p->size; ++j) {
            const Vertex *v = &g3.verticesOut[p->vertices + j];
            if (v->x < minX) minX = v->x;
            else if (v->x > maxX) maxX = v->x;
            if (v->y < minY) minY = v->y;
            else if (v->y > maxY) maxY = v->y;
        }
        if (minX != maxX || minY != maxY) return false;
        if (minX < 0 || minX >= 256 || minY < y0 || minY >= y1) return false;
        left[minY] = (uint16_t)minX;
        right[minY] = (uint16_t)(minX + 1);
        return true;
    };
    auto submitTransSpan = [&](int i) {
        _Polygon *p = &g3.polygonsOut[i];
        const Vertex *v0 = &g3.verticesOut[p->vertices];
        int top = 192, bottom = 0;
        for (int j = 0; j < p->size; ++j) {
            int y = g3.verticesOut[p->vertices + j].y;
            if (y < top) top = y;
            if (y > bottom) bottom = y;
        }
        if (top == bottom) ++bottom;
        polygonTop[i] = top;
        polygonBot[i] = bottom;
        polygonSharesSameIdOpaqueEdge[i] = s_shareIdEdge[i] != 0;
        polyInv[i] = computePolyInvariant(p);
        uint16_t left[192], right[192];
        int y0 = top < 0 ? 0 : top, y1 = bottom > 192 ? 192 : bottom;
        if (y0 > 192) y0 = 192;
        if (y1 < y0) y1 = y0;
        int rows = 0;
        gxSpanCapture = true;
        for (int y = y0; y < y1; ++y) {
            gxSpanBegin = gxSpanEnd = 0;
            drawPolygon(y, i);
            left[y] = gxSpanBegin;
            right[y] = gxSpanEnd;
            if (gxSpanEnd > gxSpanBegin) ++rows;
        }
        gxSpanCapture = false;
        if (!rows && !transDotRow(p, left, right, y0, y1)) return;
        if (!rows) rows = 1;
        float fw = (float)(uint32_t)v0->w;
        float d = p->wBuffer ? (1.0f - wMin / fw) : gxDepthF(v0->z);
        if (d < 0.0f) d = 0.0f;
        if (d > 0.99998f) d = 0.99998f;
        if (d < 0.0f) d = 0.0f;
        uint32_t col = v0->color;
        uint8_t sa = c6to8(p->alpha);
        bool fogZero = false;
        if (p->fog && fogEnabled) {
            const uint32_t c6 = gxFogApply6(col | ((uint32_t)p->alpha << 18),
                                            gxFogDensity((int32_t)gxDepth24(v0->z)));
            col = c6 & 0x3FFFFu;
            sa = c6to8((c6 >> 18) & 0x3F);
            fogZero = ((c6 >> 18) & 0x3F) == 0;
            if (curFog) {
                GX_SetFog(GX_FOG_NONE, 0.0f, 1.0f, 0.0f, 1.0f, fogCol);
                curFog = 0;
            }
        }
        const uint8_t r = c6to8(col & 0x3F), g = c6to8((col >> 6) & 0x3F), b = c6to8((col >> 12) & 0x3F);
        if (curTev != 0) {
            GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
            GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
            curTev = 0;
        }
        GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
        GX_SetZMode(GX_TRUE, GX_LESS, p->transNewDepth ? GX_TRUE : GX_FALSE);
        transZState = p->transNewDepth ? 1 : 0;
        GX_SetColorUpdate(GX_TRUE);
        GX_SetAlphaUpdate(GX_TRUE);
        if (fogZero) GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
#if NOODS_V130_GX
        if (indexed) vertexMode(false, false);
#endif
        GX_Begin(GX_QUADS, GX_VTXFMT1, rows * 4);
        for (int y = y0; y < y1; ++y)
            if (right[y] > left[y]) {
                const float l = left[y], rgt = right[y], t = y, bot = y + 1;
                GX_Position3f32(l, t, -d);
                GX_Normal3f32(0, 0, 1);
                GX_Color4u8(r, g, b, sa);
                GX_Position3f32(rgt, t, -d);
                GX_Normal3f32(0, 0, 1);
                GX_Color4u8(r, g, b, sa);
                GX_Position3f32(rgt, bot, -d);
                GX_Normal3f32(0, 0, 1);
                GX_Color4u8(r, g, b, sa);
                GX_Position3f32(l, bot, -d);
                GX_Normal3f32(0, 0, 1);
                GX_Color4u8(r, g, b, sa);
            }
        GX_End();
#if NOODS_V130_GX
        if (indexed) vertexMode(true, false);
#endif
        if (fogZero) {
            if (disp3DCnt & BIT(2)) {
                const uint8_t ref5 = (uint8_t)(alphaTestRef & 0x1F);
                if (ref5 >= 31)
                    GX_SetAlphaCompare(GX_NEVER, 0, GX_AOP_AND, GX_ALWAYS, 0);
                else
                    GX_SetAlphaCompare(GX_GREATER, c6to8(ref5 ? (ref5 * 2 + 1) : 0), GX_AOP_AND, GX_ALWAYS, 0);
            } else {
                GX_SetAlphaCompare(GX_GREATER, 0, GX_AOP_AND, GX_ALWAYS, 0);
            }
        }
    };
    // v10a: blend-on twin of the detour — same capture, but the three GX blend
    // passes (alpha accumulate, SRCALPHA colour, INVDSTALPHA add-back) run on
    // the exact DS spans instead of the GX fan (which drops apex pixels).
    auto submitTransSpanBlend = [&](int i) {
        _Polygon *p = &g3.polygonsOut[i];
        const Vertex *v0 = &g3.verticesOut[p->vertices];
        int top = 192, bottom = 0;
        for (int j = 0; j < p->size; ++j) {
            int y = g3.verticesOut[p->vertices + j].y;
            if (y < top) top = y;
            if (y > bottom) bottom = y;
        }
        if (top == bottom) ++bottom;
        polygonTop[i] = top;
        polygonBot[i] = bottom;
        polygonSharesSameIdOpaqueEdge[i] = s_shareIdEdge[i] != 0;
        polyInv[i] = computePolyInvariant(p);
        uint16_t left[192], right[192];
        int y0 = top < 0 ? 0 : top, y1 = bottom > 192 ? 192 : bottom;
        if (y0 > 192) y0 = 192;
        if (y1 < y0) y1 = y0;
        int rows = 0;
        gxSpanCapture = true;
        for (int y = y0; y < y1; ++y) {
            gxSpanBegin = gxSpanEnd = 0;
            drawPolygon(y, i);
            left[y] = gxSpanBegin;
            right[y] = gxSpanEnd;
            if (gxSpanEnd > gxSpanBegin) ++rows;
        }
        gxSpanCapture = false;
        if (!rows && !transDotRow(p, left, right, y0, y1)) return;
        if (!rows) rows = 1;
        float fw = (float)(uint32_t)v0->w;
        float d = p->wBuffer ? (1.0f - wMin / fw) : gxDepthF(v0->z);
        if (d < 0.0f) d = 0.0f;
        if (d > 0.99998f) d = 0.99998f;
        if (d < 0.0f) d = 0.0f;
        uint32_t col = v0->color;
        uint8_t sa = c6to8(p->alpha);
        bool fogZero = false;
        if (p->fog && fogEnabled) {
            const uint32_t c6 = gxFogApply6(col | ((uint32_t)p->alpha << 18),
                                            gxFogDensity((int32_t)gxDepth24(v0->z)));
            col = c6 & 0x3FFFFu;
            sa = c6to8((c6 >> 18) & 0x3F);
            fogZero = ((c6 >> 18) & 0x3F) == 0;
            if (curFog) {
                GX_SetFog(GX_FOG_NONE, 0.0f, 1.0f, 0.0f, 1.0f, fogCol);
                curFog = 0;
            }
        }
        const uint8_t r = c6to8(col & 0x3F), g = c6to8((col >> 6) & 0x3F), b = c6to8((col >> 12) & 0x3F);
        if (curTev != 0) {
            GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
            GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
            curTev = 0;
        }
        if (fogZero) GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
#if NOODS_V130_GX
        if (indexed) vertexMode(false, false);
#endif
        auto emitSpanQuads = [&]() {
            GX_Begin(GX_QUADS, GX_VTXFMT1, rows * 4);
            for (int y = y0; y < y1; ++y)
                if (right[y] > left[y]) {
                    const float l = left[y], rgt = right[y], t = y, bot = y + 1;
                    GX_Position3f32(l, t, -d);
                    GX_Normal3f32(0, 0, 1);
                    GX_Color4u8(r, g, b, sa);
                    GX_Position3f32(rgt, t, -d);
                    GX_Normal3f32(0, 0, 1);
                    GX_Color4u8(r, g, b, sa);
                    GX_Position3f32(rgt, bot, -d);
                    GX_Normal3f32(0, 0, 1);
                    GX_Color4u8(r, g, b, sa);
                    GX_Position3f32(l, bot, -d);
                    GX_Normal3f32(0, 0, 1);
                    GX_Color4u8(r, g, b, sa);
                }
            GX_End();
        };
        const int zCmpC = p->depthTestEqual ? GX_EQUAL : (p->transNewDepth ? GX_LEQUAL : GX_LESS);
        // v11 (ported from v9a-R2): max(srcA, dstA) skip — see the fan path
        // above. The clear alpha dominating the polygon alpha makes the
        // accumulate and add-back passes no-ops for alpha and the add-back
        // harmful for colour; the SRCALPHA colour pass alone is exact (#072).
        if (clearA8 >= c6to8(p->alpha) && !(p->fog && fogEnabled)) {
            GX_SetZMode(GX_TRUE, GX_LEQUAL, p->transNewDepth ? GX_TRUE : GX_FALSE);
            GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
            GX_SetColorUpdate(GX_FALSE);
            GX_SetAlphaUpdate(GX_FALSE);
            if (p->transNewDepth) emitSpanQuads();
            GX_SetZMode(GX_TRUE, zCmpC, GX_FALSE);
            GX_SetBlendMode(GX_BM_BLEND, GX_BL_SRCALPHA, GX_BL_INVSRCALPHA, GX_LO_CLEAR);
            GX_SetColorUpdate(GX_TRUE);
            GX_SetAlphaUpdate(GX_FALSE);
            emitSpanQuads();
            GX_SetBlendMode(GX_BM_BLEND, GX_BL_INVDSTALPHA, GX_BL_ONE, GX_LO_CLEAR);
            GX_SetAlphaUpdate(GX_TRUE);
        } else {
            GX_SetZMode(GX_TRUE, GX_LEQUAL, p->transNewDepth ? GX_TRUE : GX_FALSE);
            GX_SetBlendMode(GX_BM_BLEND, GX_BL_INVDSTALPHA, GX_BL_ONE, GX_LO_CLEAR);
            GX_SetColorUpdate(GX_FALSE);
            GX_SetAlphaUpdate(GX_TRUE);
            emitSpanQuads();
            GX_SetZMode(GX_TRUE, zCmpC, GX_FALSE);
            GX_SetBlendMode(GX_BM_BLEND, GX_BL_SRCALPHA, GX_BL_INVSRCALPHA, GX_LO_CLEAR);
            GX_SetColorUpdate(GX_TRUE);
            GX_SetAlphaUpdate(GX_FALSE);
            emitSpanQuads();
            GX_SetBlendMode(GX_BM_BLEND, GX_BL_INVDSTALPHA, GX_BL_ONE, GX_LO_CLEAR);
            emitSpanQuads();
            GX_SetAlphaUpdate(GX_TRUE);
        }
#if NOODS_V130_GX
        if (indexed) vertexMode(true, false);
#endif
        if (fogZero) {
            if (disp3DCnt & BIT(2)) {
                const uint8_t ref5 = (uint8_t)(alphaTestRef & 0x1F);
                if (ref5 >= 31)
                    GX_SetAlphaCompare(GX_NEVER, 0, GX_AOP_AND, GX_ALWAYS, 0);
                else
                    GX_SetAlphaCompare(GX_GREATER, c6to8(ref5 ? (ref5 * 2 + 1) : 0), GX_AOP_AND, GX_ALWAYS, 0);
            } else {
                GX_SetAlphaCompare(GX_GREATER, 0, GX_AOP_AND, GX_ALWAYS, 0);
            }
        }
    };
#endif
#if NOODS_V130_GX
    if (indexed && !blendOn) {
        static uint16_t tBatchBase[2048];
        static uint8_t tBatchN[2048];
        int tbCount = 0;
        uint32_t tbVerts = 0;
        int tbTexKey = -2, tbTev = -1, tbFog = -1, tbZ = -1, tbTi = -1;
        uint8_t tbWs = GX_CLAMP, tbWt = GX_CLAMP;

        auto flushTransBatch = [&]() {
            if (!tbCount) return;
            if (tbZ != transZState) {
                GX_SetZMode(GX_TRUE, (tbZ & 2) ? GX_EQUAL : GX_LESS, (tbZ & 1) ? GX_TRUE : GX_FALSE);
                transZState = tbZ;
            }
            if (tbTi >= 0) {
                if (tbTexKey != curTexKey) {
                    TexEntry &e = s_tex[tbTi];
                    if (e.wrapS != tbWs || e.wrapT != tbWt) {
                        GX_InitTexObjWrapMode(&e.obj, tbWs, tbWt);
                        e.wrapS = tbWs;
                        e.wrapT = tbWt;
                    }
                    if (e.indexed) {
                        GX_LoadTlut(&e.tlut, GX_TLUT0);
                        ++g_gxIndexedStats[3];
                    }
                    GX_LoadTexObj(&e.obj, GX_TEXMAP0);
                    curTexKey = tbTexKey;
                }
                if (tbTev != curTev) {
                    GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORD0, GX_TEXMAP0, GX_COLOR0A0);
                    GX_SetTevOp(GX_TEVSTAGE0, (tbTev == 2) ? GX_DECAL : GX_MODULATE);
                    curTev = tbTev;
                }
            } else if (curTev != 0) {
                GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
                GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
                curTev = 0;
            }
            if (tbFog != curFog) {
                if (tbFog)
                    GX_SetFog(GX_FOG_ORTHO_LIN, gxFogNear, gxFogFar, 0.0f, 1.0f, fogCol);
                else
                    GX_SetFog(GX_FOG_NONE, 0.0f, 1.0f, 0.0f, 1.0f, fogCol);
                curFog = tbFog;
            }
            if (tbCount == 1) {
                const uint16_t base = tBatchBase[0];
                const int n = tBatchN[0];
                GX_Begin(GX_TRIANGLEFAN, GX_VTXFMT1, n);
                for (int j = 0; j < n; ++j) {
                    const uint16_t idx = (uint16_t)(base + j);
                    GX_Position1x16(idx);
                    GX_Normal1x16(idx);
                    GX_Color1x16(idx);
                }
                GX_End();
            } else {
                GX_Begin(GX_TRIANGLES, GX_VTXFMT1, (uint16_t)tbVerts);
                for (int k = 0; k < tbCount; ++k) {
                    const uint16_t base = tBatchBase[k];
                    const int n = tBatchN[k];
                    for (int j = 1; j + 1 < n; ++j) {
                        const uint16_t i1 = (uint16_t)(base + j);
                        const uint16_t i2 = (uint16_t)(base + j + 1);
                        GX_Position1x16(base);
                        GX_Normal1x16(base);
                        GX_Color1x16(base);
                        GX_Position1x16(i1);
                        GX_Normal1x16(i1);
                        GX_Color1x16(i1);
                        GX_Position1x16(i2);
                        GX_Normal1x16(i2);
                        GX_Color1x16(i2);
                    }
                }
                GX_End();
            }
            tbCount = 0;
            tbVerts = 0;
        };

        for (int i = 0; i < polyCount && i < 2048; i++) {
            _Polygon *p = &g3.polygonsOut[i];
            if (!(p->alpha < 0x3F || p->textureFmt == 1 || p->textureFmt == 6) || p->mode == 3 || p->size < 3) continue;
            if (p->alpha == 0) continue;
#if NOODS_GX_SPAN_COVERAGE
            if (transSpanOk(p)) {
                flushTransBatch();
                submitTransSpan(i);
                continue;
            }
#endif
            const int tzs = (p->depthTestEqual ? 2 : 0) | (p->transNewDepth ? 1 : 0);
            const int ti = texIdx[i];
            const uint8_t ws = (ti >= 0) ? (p->repeatS ? (p->flipS ? GX_MIRROR : GX_REPEAT) : GX_CLAMP) : GX_CLAMP;
            const uint8_t wt = (ti >= 0) ? (p->repeatT ? (p->flipT ? GX_MIRROR : GX_REPEAT) : GX_CLAMP) : GX_CLAMP;
            const int key = (ti >= 0) ? ((ti << 4) | (ws << 2) | wt) : -1;
            const int tev = (ti >= 0) ? ((p->mode == 1) ? 2 : 1) : 0;
            const int wantFog = (fogOk && p->fog) ? 1 : 0;
            const uint32_t triVerts = (uint32_t)(p->size - 2) * 3u;
            if (tbCount > 0 &&
                (key != tbTexKey || tev != tbTev || wantFog != tbFog || tzs != tbZ || tbVerts + triVerts > 65532u)) {
                flushTransBatch();
            }
            if (tbCount == 0) {
                tbTexKey = key;
                tbTev = tev;
                tbFog = wantFog;
                tbZ = tzs;
                tbTi = ti;
                tbWs = ws;
                tbWt = wt;
            }
            tBatchBase[tbCount] = s_vertexBase[i];
            tBatchN[tbCount] = (uint8_t)p->size;
            ++tbCount;
            tbVerts += triVerts;
        }
        flushTransBatch();
    } else
#endif
        for (int i = 0; i < polyCount && i < 2048; i++) {
            _Polygon *p = &g3.polygonsOut[i];
            if (!(p->alpha < 0x3F || p->textureFmt == 1 || p->textureFmt == 6) || p->mode == 3 || p->size < 3) continue;
            if (p->alpha == 0) continue; // wireframe: not drawn
            if (blendOn) {
#if NOODS_GX_SPAN_COVERAGE
                if (transSpanOk(p)) {
                    submitTransSpanBlend(i);
                    continue;
                }
#endif
                // v10a: the DS stores the source colour UNBLENDED over an empty
                // (alpha-0) destination, but a plain GX SRCALPHA blend darkens
                // it (src*srcA + 0). GX blend factors are linear in dst alpha,
                // so use three passes: (1) accumulate the final alpha first
                // (over empty pixels EFB alpha becomes the source alpha);
                // (2) the normal SRCALPHA blend — exact wherever dst alpha
                // was > 0, darkened over empty; (3) add back src*(1-newDstA)
                // via an INVDSTALPHA factor — over empty pixels this restores
                // the missing src*(1-srcA) exactly, over opaque it adds 0.
                // (For partial dst alpha the add-back is linear where the DS
                // wants 0 — accepted approximation; exact at dstA 0 and 255.)
                const int zCmpC = p->depthTestEqual ? GX_EQUAL : (p->transNewDepth ? GX_LEQUAL : GX_LESS);
                // v11 (ported from v9a-R2): the DS alpha rule is
                // max(srcA, dstA). When the clear alpha already dominates the
                // polygon alpha the result is the clear alpha everywhere —
                // skip the accumulate pass (1) and the INVDSTALPHA add-back
                // pass (3) (the add-back would corrupt the colour over the
                // non-empty clear); the SRCALPHA colour pass alone matches the
                // DS blend (#072). A depth-only pass still runs for
                // translucent polygons that update depth.
                if (clearA8 >= c6to8(p->alpha) && !(p->fog && fogEnabled)) {
                    if (p->transNewDepth) {
                        GX_SetZMode(GX_TRUE, GX_LEQUAL, GX_TRUE);
                        GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
                        GX_SetColorUpdate(GX_FALSE);
                        GX_SetAlphaUpdate(GX_FALSE);
                        submit(i);
                    }
                    GX_SetZMode(GX_TRUE, zCmpC, GX_FALSE);
                    GX_SetBlendMode(GX_BM_BLEND, GX_BL_SRCALPHA, GX_BL_INVSRCALPHA, GX_LO_CLEAR);
                    GX_SetColorUpdate(GX_TRUE);
                    GX_SetAlphaUpdate(GX_FALSE);
                    submit(i);
                    GX_SetBlendMode(GX_BM_BLEND, GX_BL_INVDSTALPHA, GX_BL_ONE, GX_LO_CLEAR);
                    GX_SetAlphaUpdate(GX_TRUE);
                } else {
                    GX_SetZMode(GX_TRUE, GX_LEQUAL, p->transNewDepth ? GX_TRUE : GX_FALSE);
                    GX_SetBlendMode(GX_BM_BLEND, GX_BL_INVDSTALPHA, GX_BL_ONE, GX_LO_CLEAR);
                    GX_SetColorUpdate(GX_FALSE);
                    GX_SetAlphaUpdate(GX_TRUE);
                    submit(i);
                    GX_SetZMode(GX_TRUE, zCmpC, GX_FALSE);
                    GX_SetBlendMode(GX_BM_BLEND, GX_BL_SRCALPHA, GX_BL_INVSRCALPHA, GX_LO_CLEAR);
                    GX_SetColorUpdate(GX_TRUE);
                    GX_SetAlphaUpdate(GX_FALSE);
                    submit(i);
                    GX_SetBlendMode(GX_BM_BLEND, GX_BL_INVDSTALPHA, GX_BL_ONE, GX_LO_CLEAR);
                    GX_SetAlphaUpdate(GX_FALSE);
                    submit(i);
                    GX_SetAlphaUpdate(GX_TRUE);
                }
            } else {
#if NOODS_GX_SPAN_COVERAGE
                if (transSpanOk(p)) {
                    submitTransSpan(i);
                    continue;
                }
#endif
                const int tzs = (p->depthTestEqual ? 2 : 0) | (p->transNewDepth ? 1 : 0);
                if (tzs != transZState) {
                    GX_SetZMode(GX_TRUE, p->depthTestEqual ? GX_EQUAL : GX_LESS,
                                p->transNewDepth ? GX_TRUE : GX_FALSE);
                    transZState = tzs;
                }
                submit(i);
            }
        }

#if NOODS_V161_GX_OVERLAY
    // Last-in-order GX quads reproduce DS-only edge/AA/wireframe effects.
    // They overwrite the normal GX polygon result before the EFB read-back.
    if (g_gxOverlayActive) gx3d_submitOverlay();
#endif

    // ---- read back / live GX texture copy ----
    Wii_GxCopyFilter(false);
#if !NOODS_GX_DIRECT_3D
    DCInvalidateRange(dstCopyBuf, 256 * 192 * 4);
#endif
    GX_SetTexCopySrc(0, 0, 256, 192);
    GX_SetTexCopyDst(256, 192, GX_TF_RGBA8, GX_FALSE);
    GX_CopyTex(dstCopyBuf, GX_FALSE);
    GX_PixModeSync();
    GX_SetFog(GX_FOG_NONE, 0.0f, 1.0f, 0.0f, 1.0f, (GXColor){0, 0, 0, 0});

    // v1.110: shadows. GX has no stencil buffer, so shadow polygons are drawn on the CPU after
    // the read-back. They need the depth and the polygon ID of every pixel: the depth buffer is
    // copied out, and the IDs come from drawing the opaque polygons once more with their ID as
    // the colour. Only done in frames that contain shadow polygons.
    if (doShadows) {
        g_gxEdgeDbg[1]++;
        curFog = 0;
        GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
        GX_SetColorUpdate(GX_TRUE);
        GX_SetAlphaUpdate(GX_FALSE);
        GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
        GX_SetZMode(GX_FALSE, GX_ALWAYS, GX_FALSE);
        GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
        GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
        curTev = 0;
        const uint8_t cid = (uint8_t)(((clearColor >> 24) & 0x3F) << 2);
#if NOODS_V130_GX
        vertexMode(false, true);
#endif
        GX_Begin(GX_QUADS, GX_VTXFMT1, 4);
        GX_Position3f32(0, 0, 0);
        GX_Normal3f32(0, 0, 1);
        GX_Color4u8(cid, 0, 0, 0xFF);
        GX_Position3f32(256, 0, 0);
        GX_Normal3f32(0, 0, 1);
        GX_Color4u8(cid, 0, 0, 0xFF);
        GX_Position3f32(256, 192, 0);
        GX_Normal3f32(0, 0, 1);
        GX_Color4u8(cid, 0, 0, 0xFF);
        GX_Position3f32(0, 192, 0);
        GX_Normal3f32(0, 0, 1);
        GX_Color4u8(cid, 0, 0, 0xFF);
        GX_End();
        GX_SetAlphaCompare(GX_GREATER, 0, GX_AOP_AND, GX_ALWAYS, 0);
        GX_SetZMode(GX_TRUE, GX_LEQUAL, GX_FALSE);
        idPass = true;
        // v10b: the DS edge-bit map is recorded in gxApplyEdgeMark (which can
        // verify frontmost polygons against the ID readback taken below).
        s_edgeBufValid = false;
#if NOODS_V130_GX
        vertexMode(indexed, true);
#endif
        // v1.111: only polygons that share an ID with a shadow matter (the ID is used to stop
        // an object shadowing itself), so only those are drawn again.
        uint64_t shadowIds = 0;
        if (edgeMarkOn) shadowIds = ~0ull; // edge marking needs every opaque polygon's ID
        for (int s = 0; s < s_shadowPolyCount; s++) {
            const _Polygon &sp = g3.polygonsOut[s_shadowPolys[s]];
            if (sp.id != 0) shadowIds |= 1ull << (sp.id & 63);
        }
#ifdef GX3D_FORCE_SHADOW
        shadowIds |= 1ull << 5;
#endif
        for (int i = 0; i < polyCount && i < 2048; i++) {
            _Polygon *p = &g3.polygonsOut[i];
            // v9a: wireframe pixels are opaque-class on the DS and carry poly IDs
            // for edge marking and the shadow equal-ID rule.
            if (p->alpha == 0 && p->mode != 3 && p->textureFmt == 0 && p->size >= 3) {
                if ((shadowIds >> (p->id & 63)) & 1) submitWire(i, true);
                continue;
            }
            if (p->alpha < 0x3F || p->textureFmt == 1 || p->textureFmt == 6 || p->mode == 3 || p->size < 3) continue;
            if (!((shadowIds >> (p->id & 63)) & 1)) continue;
            submit(i);
        }
        idPass = false;
        DCInvalidateRange(s_idBuf, 256 * 192);
        DCInvalidateRange(s_zBuf, 256 * 192 * 4);
        GX_SetTexCopySrc(0, 0, 256, 192);
        GX_SetTexCopyDst(256, 192, GX_CTF_R8, GX_FALSE);
        GX_CopyTex(s_idBuf, GX_FALSE);
        GX_SetTexCopyDst(256, 192, GX_TF_Z24X8, GX_FALSE);
        GX_CopyTex(s_zBuf, GX_FALSE);
        GX_PixModeSync();
    }

    // v1.109: put the corner of the frame buffer back to the display's background, otherwise
    // the 3D image stays there and shows up on screen beside the DS screens. A second copy of
    // the same area with "clear" set does it without touching any drawing state.
    Wii_GxRestoreDisplayState();
    if (s_scratch) {
        GX_SetTexCopySrc(0, 0, 256, 192);
        GX_SetTexCopyDst(256, 192, GX_TF_I4, GX_FALSE);
        GX_CopyTex(s_scratch, GX_TRUE);
        GX_PixModeSync();
    }
#if NOODS_GX_UNLOCK_WAIT
    // The read-back and EFB restore are FIFO-ordered before this fence.
    // Only the emulation thread uses DrawDone; the display uses CopyDisp.
    // Release the command-stream mutex before waiting; when NOODS_GX_DIRECT_3D
    // keeps the frame on GX, defer GX_WaitDrawDone() until the next offscreen
    // GX render or lazy CPU unpack so Broadway and Hollywood overlap.
    GX_SetDrawDone();
#if NOODS_GX_DIRECT_3D && NOODS_GX_DEFER_DRAWDONE
    if (!doShadows) {
        s_gxDrawPending = true;
        Wii_GxUnlock();
    } else {
        s_gxDrawPending = false;
        Wii_GxUnlock();
        GX_WaitDrawDone();
    }
#else
    Wii_GxUnlock();
    GX_WaitDrawDone();
#endif
#else
    GX_Flush();
    GX_DrawDone();
    Wii_GxUnlock();
#endif

#if NOODS_GX_DIRECT_3D
    if (!doShadows) {
    hwDirectTex = dstCopyBuf;
    ++hwDirectTexGen;
    hwClearOpaque = (clearA8 == 0xFF);
    hwCpuUnpacked = false;
    ++g_gxDirect3DStats[0];
    } else
#endif
    {
    ensureFb0();
    unpackEfbRgba8(dstCopyBuf, framebuffer[0], hwLineAlphaClass);
    hwDirectTex = nullptr;
    hwClearOpaque = (clearA8 == 0xFF);
    hwCpuUnpacked = true;
    if (doShadows) {
        gxDrawShadows();
    }
    if (edgeMarkOn) gxApplyEdgeMark();
    }

    PPCIrqState st = PPCIrqLockByMsr();
    for (int i = 0; i < 192 * 2; i++)
        ready[i] = 3;
    PPCIrqUnlockByMsr(st);
}

#if NOODS_GX_HW_TNL
extern uint32_t g_gxHwTnlStats[8];

void Gpu3DRenderer::drawFrameGxHwTnl()
{
    Gpu3D &g3 = core->gpu3D;
    const int batchCount = g3.hwBatchCountOut;
    s_frame++;
    ++g_gx3dDbg[6];

#if NOODS_GX_EMPTY_FAST
#ifndef GX3D_FORCE_SHADOW
    if (batchCount == 0 && !(disp3DCnt & BIT(14))) {
        const uint32_t a5 = gxClearAlpha5(clearColor);
        const uint32_t color = BIT(26) | rgba5ToRgba6(clearColor & 0x7FFFu) | ((a5 ? a5 * 2u + 1u : 0u) << 18);
        const uint8_t cls = ((color & 0xFC0000u) == 0u) ? 0u : (((color & 0xFC0000u) == 0xFC0000u) ? 1u : 2u);
        ensureFb0();
        for (int y = 0; y < 192; ++y) {
            for (int x = 0; x < 256; ++x)
                framebuffer[0][y * 512 + x] = color;
            hwLineAlphaClass[y] = cls;
        }
        hwDirectTex = nullptr;
        hwClearOpaque = (a5 == 31u);
        hwCpuUnpacked = true;
        PPCIrqState irq = PPCIrqLockByMsr();
        for (int i = 0; i < 192 * 2; ++i)
            ready[i] = 3;
        PPCIrqUnlockByMsr(irq);
        ++g_gx3dDbg[5];
        return;
    }
#endif
#endif

    gx3dWaitPendingDrawDone();
    s_copyIdx = (s_copyIdx + 1) % 3;
    uint8_t *dstCopyBuf = allocCopyBuf(s_copyIdx);

    maybeEvictTexturesBeforeFrame();

    const HwBatch *const batches = g3.hwBatchesOut;
    const HwVertex *const allVerts = g3.hwVertsOut;
    const HwPosMtx *const posMtxs = g3.hwPosMtxOut;
    const HwProjMtx *const projMtxs = g3.hwProjMtxOut;
    const HwViewport *const vps = g3.hwVpOut;

    static int16_t hwTexIdx[HW_MAX_BATCHES];
    static uint16_t hwShadowBatches[HW_MAX_BATCHES];
    int shadowBatchCount = 0;
    int shadowMaskCount = 0, shadowDrawCount = 0;
    {
        const HwBatch *lb = nullptr;
        int lastIdx = -1;
        for (int i = 0; i < batchCount; ++i) {
            const HwBatch &b = batches[i];
            if (b.mode == 3 && b.vertCount >= 3 && b.cullMode != 3) {
                hwShadowBatches[shadowBatchCount++] = (uint16_t)i;
                if (b.id == 0)
                    shadowMaskCount++;
                else if (b.alpha != 0)
                    shadowDrawCount++;
            }
            if (b.textureFmt == 0 || b.sizeS < 8 || b.sizeT < 8 || b.cullMode == 3 || b.mode == 3) {
                hwTexIdx[i] = -1;
                continue;
            }
            const bool trans0 = (b.bits & 16u) != 0;
            if (lb && lb->textureAddr == b.textureAddr && lb->paletteAddr == b.paletteAddr && lb->sizeS == b.sizeS &&
                lb->sizeT == b.sizeT && lb->textureFmt == b.textureFmt && ((lb->bits & 16u) != 0) == trans0) {
                hwTexIdx[i] = (int16_t)lastIdx;
                continue;
            }
            _Polygon tmp;
            tmp.textureAddr = b.textureAddr;
            tmp.paletteAddr = b.paletteAddr;
            tmp.sizeS = b.sizeS;
            tmp.sizeT = b.sizeT;
            tmp.textureFmt = b.textureFmt;
            tmp.transparent0 = trans0;
            hwTexIdx[i] = (int16_t)(lastIdx = gxGetTexture(&tmp));
            lb = &b;
        }
    }

    const bool wBuf = g3.hwWBufferOut;
    float wNear = 1.0f;
    if (wBuf && batchCount > 0) {
        // DS W-buffering compares interpolated W (ignoring the Z row); games like
        // Pokemon HG/SS load a dummy zero Z row (m22=m23=0), which otherwise maps
        // every pixel to EFB Z=1.0 and fails GX_LESS against clearDVal=0.99999.
        // Map ndc_z = -wNear / W so EFB_Z = 1 - wNear / W (matching drawFrameGx).
        float wMin = 1e30f, wMax = 0.0f;
        for (int bi = 0; bi < batchCount; ++bi) {
            const HwBatch &bb = batches[bi];
            if (bb.cullMode == 3 || bb.vertCount < 3 || bb.mode == 3) continue;
            const HwProjMtx &pr = projMtxs[bb.projMtxIdx];
            if (pr.type != 0) continue;
            const bool sk = (bb.flags & HW_FLAG_SKINNED) != 0;
            const HwVertex *vs = &allVerts[bb.firstVert];
            const int vn = bb.vertCount;
            constexpr float kInv4096 = 1.0f / 4096.0f;
            if (!sk) {
                const auto &pm = posMtxs[bb.posMtxIdx].m;
                float r20 = pm[2][0], r21 = pm[2][1], r22 = pm[2][2], r23 = pm[2][3];
                if (pr.flipZ) {
                    r20 = -r20;
                    r21 = -r21;
                    r22 = -r22;
                    r23 = -r23;
                } else if (pr.foldIntoPos == 2) {
                    const float p20 = pr.m[2][0], p21 = pr.m[2][1], p22 = pr.m[2][2], p23 = pr.m[2][3];
                    r20 = p20 * pm[0][0] + p21 * pm[1][0] + p22 * pm[2][0];
                    r21 = p20 * pm[0][1] + p21 * pm[1][1] + p22 * pm[2][1];
                    r22 = p20 * pm[0][2] + p21 * pm[1][2] + p22 * pm[2][2];
                    r23 = p20 * pm[0][3] + p21 * pm[1][3] + p22 * pm[2][3] + p23;
                }
                for (int j = 0; j < vn; ++j) {
                    const HwVertex &v = vs[j];
                    const float ez = (r20 * (float)v.x + r21 * (float)v.y + r22 * (float)v.z) * kInv4096 + r23;
                    const float cw = -ez;
                    if (cw > 1e-4f) {
                        if (cw < wMin) wMin = cw;
                        if (cw > wMax) wMax = cw;
                    }
                }
            } else {
                for (int j = 0; j < vn; ++j) {
                    const HwVertex &v = vs[j];
                    const auto &pm = posMtxs[v.mtxIdx].m;
                    const float vx = (float)v.x * kInv4096;
                    const float vy = (float)v.y * kInv4096;
                    const float vz = (float)v.z * kInv4096;
                    float ez = pm[2][0] * vx + pm[2][1] * vy + pm[2][2] * vz + pm[2][3];
                    if (pr.flipZ)
                        ez = -ez;
                    else if (pr.foldIntoPos == 2) {
                        const float ex = pm[0][0] * vx + pm[0][1] * vy + pm[0][2] * vz + pm[0][3];
                        const float ey = pm[1][0] * vx + pm[1][1] * vy + pm[1][2] * vz + pm[1][3];
                        ez = pr.m[2][0] * ex + pr.m[2][1] * ey + pr.m[2][2] * ez + pr.m[2][3];
                    }
                    const float cw = -ez;
                    if (cw > 1e-4f) {
                        if (cw < wMin) wMin = cw;
                        if (cw > wMax) wMax = cw;
                    }
                }
            }
        }
        if (wMax > 0.0f && wMin < 1e29f) {
            wNear = wMin * 0.5f;
            const float wNearFloor = wMax * (1.0f / 16384.0f);
            if (wNear < wNearFloor) wNear = wNearFloor;
            if (wNear < 1e-4f) wNear = 1e-4f;
        }
    }
    const bool doHwShadows = (shadowMaskCount > 0 && shadowDrawCount > 0);

    if (!s_scratch) s_scratch = (uint8_t *)memalign(32, 256 * 192 / 2);

    Wii_GxLock();
    if (s_texDirty) {
        GX_InvalidateTexAll();
        s_texDirty = false;
    }

    // ---- base state + clear quad (ortho 0..256, 0..192) ----
    GX_SetPixelFmt(GX_PF_RGBA6_Z24, GX_ZC_LINEAR);
    GX_SetViewport(0, 0, 256, 192, 0, 1);
    GX_SetScissor(0, 0, 256, 192);
    Mtx44 orthoClear;
    guOrtho(orthoClear, 0, 192, 0, 256, 0, 1);
    GX_LoadProjectionMtx(orthoClear, GX_ORTHOGRAPHIC);
    Mtx ident;
    guMtxIdentity(ident);
    GX_LoadPosMtxImm(ident, GX_PNMTX0);
    GX_SetCurrentMtx(GX_PNMTX0);
    GX_SetZCompLoc(GX_FALSE);
    GX_SetCullMode(GX_CULL_NONE);
    GX_SetClipMode(GX_CLIP_DISABLE);
    GX_SetDither(GX_FALSE);
    GX_SetColorUpdate(GX_TRUE);
    GX_SetAlphaUpdate(GX_TRUE);
    GX_SetDstAlpha(GX_DISABLE, 0);
    GX_SetNumChans(1);
    GX_SetChanCtrl(GX_COLOR0A0, GX_DISABLE, GX_SRC_REG, GX_SRC_VTX, GX_LIGHTNULL, GX_DF_NONE, GX_AF_NONE);
    GX_ClearVtxDesc();
    GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_CLR0, GX_DIRECT);
    GX_SetVtxAttrFmt(GX_VTXFMT1, GX_VA_POS, GX_POS_XYZ, GX_F32, 0);
    GX_SetVtxAttrFmt(GX_VTXFMT1, GX_VA_CLR0, GX_CLR_RGBA, GX_RGBA8, 0);
    GX_SetNumTexGens(1);
    GX_SetTexCoordScaleManually(GX_TEXCOORD0, GX_FALSE, 0, 0);
    GX_SetNumTevStages(1);

    uint8_t clearA8 = 0;
    float clearDVal = 0.99999f;
    {
        const uint32_t cc = clearColor;
        const uint32_t cc6 = rgba5ToRgba6(cc & 0x7FFFu);
        const uint8_t r = c6to8(cc6 & 0x3F), g = c6to8((cc6 >> 6) & 0x3F), b = c6to8((cc6 >> 12) & 0x3F);
        const uint32_t a5 = (cc >> 16) & 0x1F;
        const uint8_t a = c6to8(a5 ? (a5 * 2 + 1) : 0);
        clearA8 = a;
        float d = (wBuf || clearDepth == 0x7FFF) ? 0.99999f : (float)(clearDepth << 9) * (1.0f / 16777216.0f);
        if (d > 0.99999f) d = 0.99999f;
        clearDVal = d;
        GX_SetZMode(GX_TRUE, GX_ALWAYS, GX_TRUE);
        GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
        GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
        GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
        GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
        GX_Begin(GX_QUADS, GX_VTXFMT1, 4);
        GX_Position3f32(0, 0, -d);
        GX_Color4u8(r, g, b, a);
        GX_Position3f32(256, 0, -d);
        GX_Color4u8(r, g, b, a);
        GX_Position3f32(256, 192, -d);
        GX_Color4u8(r, g, b, a);
        GX_Position3f32(0, 192, -d);
        GX_Color4u8(r, g, b, a);
        GX_End();
    }

    // ---- HW T&L XF pipeline setup ----
    auto setHwVtxFormat = [&]() {
        GX_ClearVtxDesc();
        GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
        GX_SetVtxDesc(GX_VA_CLR0, GX_DIRECT);
        GX_SetVtxDesc(GX_VA_TEX0, GX_DIRECT);
        GX_SetVtxAttrFmt(GX_VTXFMT2, GX_VA_POS, GX_POS_XYZ, GX_S16, 12);
        GX_SetVtxAttrFmt(GX_VTXFMT2, GX_VA_CLR0, GX_CLR_RGBA, GX_RGBA8, 0);
        GX_SetVtxAttrFmt(GX_VTXFMT2, GX_VA_TEX0, GX_TEX_ST, GX_S16, 4);
        GX_SetVtxAttrFmt(GX_VTXFMT3, GX_VA_POS, GX_POS_XYZ, GX_F32, 0);
        GX_SetVtxAttrFmt(GX_VTXFMT3, GX_VA_CLR0, GX_CLR_RGBA, GX_RGBA8, 0);
        GX_SetVtxAttrFmt(GX_VTXFMT3, GX_VA_TEX0, GX_TEX_ST, GX_S16, 4);
        GX_SetTexCoordGen(GX_TEXCOORD0, GX_TG_MTX2x4, GX_TG_TEX0, GX_IDENTITY);
        GX_SetTexCoordScaleManually(GX_TEXCOORD0, GX_TRUE, 1, 1);
        GX_SetTexCoordBias(GX_TEXCOORD0, GX_FALSE, GX_FALSE);
        GX_SetClipMode(GX_CLIP_ENABLE);
    };
    setHwVtxFormat();

    const bool blendOn = (disp3DCnt & BIT(3)) != 0;
    bool fogOk = false;
    int curFog = 0;
    float fogStart = 0.0f, fogEnd = 1.0f;
    GXColor fogCol = {0, 0, 0, 0};
    // v5a: fog now also applies to W-buffered scenes. The orthographic ramp is
    // driven by the same normalized-depth coordinate the vertices are emitted with
    // (d = 1 - wMin/fw for W-buffering), so the ramp domain matches the depth
    // buffer domain. Alpha-only fog (BIT(6)) is still skipped because GX fog
    // blends RGBA, which would corrupt RGB when the DS only fogs alpha.
    if ((disp3DCnt & BIT(7)) && !(disp3DCnt & BIT(6))) {
        const int step = 0x400 >> ((disp3DCnt & 0x0F00) >> 8);
        int lo = 0, hi = 31, dmax = fogTable[31];
        if (dmax > 0 && fogTable[0] >= dmax) {
            const float d0 = (float)fogOffset * (1.0f / 32768.0f);
            const uint32_t fc = rgba5ToRgba6(fogColor & 0x7FFF);
            fogCol = (GXColor){c6to8(fc & 0x3F), c6to8((fc >> 6) & 0x3F), c6to8((fc >> 12) & 0x3F), 0xFF};
            fogStart = d0 > 0.0f ? d0 : 0.0f;
            fogEnd = fogStart + (1.0f / 32768.0f);
            fogOk = true;
        } else {
            while (lo < 31 && fogTable[lo + 1] <= fogTable[0])
                lo++;
            while (hi > lo + 1 && fogTable[hi - 1] >= dmax)
                hi--;
            if (dmax > 0 && step > 0) {
                const float d0 = (float)(fogOffset + (lo + 1) * step) * (1.0f / 32768.0f);
                float d1 = (float)(fogOffset + (hi + 1) * step) * (1.0f / 32768.0f);
                d1 = d0 + (d1 - d0) * (127.0f / (float)dmax);
                if (d1 > d0) {
                    const uint32_t fc = rgba5ToRgba6(fogColor & 0x7FFF);
                    fogCol = (GXColor){c6to8(fc & 0x3F), c6to8((fc >> 6) & 0x3F), c6to8((fc >> 12) & 0x3F), 0xFF};
                    fogStart = d0;
                    fogEnd = d1;
                    fogOk = true;
                }
            }
        }
    }

    if (disp3DCnt & BIT(2)) {
        const uint8_t ref5 = (uint8_t)(alphaTestRef & 0x1F);
        if (ref5 >= 31)
            GX_SetAlphaCompare(GX_NEVER, 0, GX_AOP_AND, GX_ALWAYS, 0);
        else
            GX_SetAlphaCompare(GX_GREATER, c6to8(ref5 ? (ref5 * 2 + 1) : 0), GX_AOP_AND, GX_ALWAYS, 0);
    } else {
        GX_SetAlphaCompare(GX_GREATER, 0, GX_AOP_AND, GX_ALWAYS, 0);
    }

    Mtx44 identOrtho;
    memset(identOrtho, 0, sizeof(identOrtho));
    identOrtho[0][0] = 1.0f;
    identOrtho[1][1] = 1.0f;
    identOrtho[2][2] = 1.0f;
    identOrtho[3][3] = 1.0f;

    int curProj = -1, curPos = -1, curVp = -1, curCull = -1;
    int curTexKey = -1, curTev = 0;

    auto submitBatch = [&](const int i, bool shadowOverride, uint32_t shadowRgba) {
        const HwBatch &b = batches[i];
        if (b.cullMode == 3) return;
        int n = b.vertCount;
        u8 gxPrim;
        switch (b.primType) {
        case 0:
            n = (n / 3) * 3;
            if (n < 3) return;
            gxPrim = GX_TRIANGLES;
            break;
        case 1:
            n = n & ~3;
            if (n < 4) return;
            gxPrim = GX_QUADS;
            break;
        case 2:
            if (n < 3) return;
            gxPrim = GX_TRIANGLESTRIP;
            break;
        default:
            n = n & ~1;
            if (n < 4) return;
            gxPrim = GX_TRIANGLESTRIP;
            break;
        }

        if ((int)b.vpIdx != curVp) {
            const HwViewport &vp = vps[b.vpIdx];
            GX_SetViewport((f32)vp.x, (f32)vp.y, (f32)vp.w, (f32)vp.h, 0.0f, 1.0f);
            curVp = b.vpIdx;
        }
        const HwProjMtx &proj = projMtxs[b.projMtxIdx];
        const int cullKey = b.cullMode | (proj.flipZ ? 4 : 0);
        if (cullKey != curCull) {
            static const u8 kCull[3] = {GX_CULL_NONE, GX_CULL_FRONT, GX_CULL_BACK};
            static const u8 kCullFlip[3] = {GX_CULL_NONE, GX_CULL_BACK, GX_CULL_FRONT};
            GX_SetCullMode((proj.flipZ ? kCullFlip : kCull)[b.cullMode]);
            curCull = cullKey;
        }

        const bool skinned = (b.flags & HW_FLAG_SKINNED) != 0;
        auto loadHwProj = [&](const HwProjMtx &pr, u8 gxType) {
            if (wBuf && gxType == GX_PERSPECTIVE) {
                Mtx44 wp;
                memcpy(wp, pr.m, sizeof(Mtx44));
                wp[2][0] = 0.0f;
                wp[2][1] = 0.0f;
                wp[2][2] = 0.0f;
                wp[2][3] = -wNear;
                GX_LoadProjectionMtx(wp, GX_PERSPECTIVE);
            } else {
                GX_LoadProjectionMtx(*(Mtx44 *)pr.m, gxType);
            }
        };
        if (__builtin_expect(!proj.foldIntoPos && !proj.flipZ, 1)) {
            if ((int)b.projMtxIdx != curProj) {
                loadHwProj(proj, proj.type ? GX_ORTHOGRAPHIC : GX_PERSPECTIVE);
                curProj = b.projMtxIdx;
            }
            if (!skinned) {
                if ((int)b.posMtxIdx != curPos) {
                    GX_LoadPosMtxImm(*(Mtx *)posMtxs[b.posMtxIdx].m, GX_PNMTX0);
                    curPos = b.posMtxIdx;
                }
            } else if (curPos != -2) {
                GX_LoadPosMtxImm(ident, GX_PNMTX0);
                curPos = -2;
            }
        } else if (proj.flipZ) {
            if ((int)b.projMtxIdx != curProj) {
                loadHwProj(proj, GX_PERSPECTIVE);
                curProj = b.projMtxIdx;
            }
            if (!skinned) {
                Mtx tmp;
                memcpy(tmp, posMtxs[b.posMtxIdx].m, sizeof(Mtx));
                tmp[2][0] = -tmp[2][0];
                tmp[2][1] = -tmp[2][1];
                tmp[2][2] = -tmp[2][2];
                tmp[2][3] = -tmp[2][3];
                GX_LoadPosMtxImm(tmp, GX_PNMTX0);
                curPos = -3;
            } else if (curPos != -2) {
                GX_LoadPosMtxImm(ident, GX_PNMTX0);
                curPos = -2;
            }
        } else {
            // General projection folded into GX_PNMTX0: identity ortho for an affine one, a unit perspective
            // (m22/m23 carry the depth mapping) for a combined view-projection matrix.
            if (proj.foldIntoPos == 2) {
                if ((int)b.projMtxIdx != curProj) {
                    Mtx44 gp;
                    memset(gp, 0, sizeof(gp));
                    gp[0][0] = 1.0f;
                    gp[1][1] = 1.0f;
                    gp[2][2] = wBuf ? 0.0f : proj.m[3][0];
                    gp[2][3] = wBuf ? -wNear : proj.m[3][1];
                    gp[3][2] = -1.0f;
                    GX_LoadProjectionMtx(gp, GX_PERSPECTIVE);
                    curProj = b.projMtxIdx;
                }
            } else if (curProj != -2) {
                GX_LoadProjectionMtx(identOrtho, GX_ORTHOGRAPHIC);
                curProj = -2;
            }
            if (!skinned) {
                Mtx tmp;
                const auto &pm = posMtxs[b.posMtxIdx].m;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c)
                        tmp[r][c] = proj.m[r][0] * pm[0][c] + proj.m[r][1] * pm[1][c] + proj.m[r][2] * pm[2][c];
                    tmp[r][3] =
                        proj.m[r][0] * pm[0][3] + proj.m[r][1] * pm[1][3] + proj.m[r][2] * pm[2][3] + proj.m[r][3];
                }
                GX_LoadPosMtxImm(tmp, GX_PNMTX0);
                curPos = -3;
            } else if (curPos != -2) {
                GX_LoadPosMtxImm(ident, GX_PNMTX0);
                curPos = -2;
            }
        }

        if (!shadowOverride) {
            const int ti = hwTexIdx[i];
            if (ti >= 0) {
                TexEntry &e = s_tex[ti];
                const uint8_t ws = (b.bits & 1u) ? ((b.bits & 4u) ? GX_MIRROR : GX_REPEAT) : GX_CLAMP;
                const uint8_t wt = (b.bits & 2u) ? ((b.bits & 8u) ? GX_MIRROR : GX_REPEAT) : GX_CLAMP;
                const int key = (ti << 4) | (ws << 2) | wt;
                if (key != curTexKey) {
                    if (e.wrapS != ws || e.wrapT != wt) {
                        GX_InitTexObjWrapMode(&e.obj, ws, wt);
                        e.wrapS = ws;
                        e.wrapT = wt;
                    }
                    if (e.indexed) {
                        GX_LoadTlut(&e.tlut, GX_TLUT0);
                        ++g_gxIndexedStats[3];
                    }
                    GX_LoadTexObj(&e.obj, GX_TEXMAP0);
                    curTexKey = key;
                }
                const int tev = (b.mode == 1) ? 2 : 1;
                if (tev != curTev) {
                    GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORD0, GX_TEXMAP0, GX_COLOR0A0);
                    GX_SetTevOp(GX_TEVSTAGE0, (tev == 2) ? GX_DECAL : GX_MODULATE);
                    curTev = tev;
                }
            } else if (curTev != 0) {
                GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
                GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
                curTev = 0;
            }

            // Same z-space conversion as the polygon path (see gxFogNear/Far there).
#if NOODS_GX_FOG_UNITS
            const float gxFogNear = -fogStart * 32768.0f;
            const float gxFogFar = -fogEnd * 32768.0f;
#else
            const float gxFogNear = fogStart;
            const float gxFogFar = fogEnd;
#endif
            const int wantFog = (fogOk && (b.bits & 128u)) ? 1 : 0;
            if (wantFog != curFog) {
                if (wantFog)
                    GX_SetFog(GX_FOG_ORTHO_LIN, gxFogNear, gxFogFar, 0.0f, 1.0f, fogCol);
                else
                    GX_SetFog(GX_FOG_NONE, 0.0f, 1.0f, 0.0f, 1.0f, fogCol);
                curFog = wantFog;
            }
        }

        const HwVertex *const verts = &allVerts[b.firstVert];
        if (__builtin_expect(!skinned, 1)) {
            GX_Begin(gxPrim, GX_VTXFMT2, (u16)n);
            if (__builtin_expect(!shadowOverride && b.mode != 2, 1)) {
                for (int j = 0; j < n; ++j) {
                    const HwVertex &v = verts[j];
                    GX_Position3s16(v.x, v.y, v.z);
                    GX_Color1u32(v.rgba);
                    GX_TexCoord2s16(v.s, v.t);
                }
            } else if (shadowOverride) {
                for (int j = 0; j < n; ++j) {
                    const HwVertex &v = verts[j];
                    GX_Position3s16(v.x, v.y, v.z);
                    GX_Color1u32(shadowRgba);
                    GX_TexCoord2s16(0, 0);
                }
            } else {
                const uint32_t a8 = c6to8(b.alpha);
                for (int j = 0; j < n; ++j) {
                    const HwVertex &v = verts[j];
                    const uint32_t tc = rgba5ToRgba6(toonTable[v.rgba >> 27]);
                    const uint32_t r8 = c6to8(tc & 0x3Fu);
                    const uint32_t g8 = c6to8((tc >> 6) & 0x3Fu);
                    const uint32_t b8 = c6to8((tc >> 12) & 0x3Fu);
                    GX_Position3s16(v.x, v.y, v.z);
                    GX_Color1u32((r8 << 24) | (g8 << 16) | (b8 << 8) | a8);
                    GX_TexCoord2s16(v.s, v.t);
                }
            }
            GX_End();
        } else {
            ++g_gxHwTnlStats[4];
            constexpr float kInv4096 = 1.0f / 4096.0f;
            const uint32_t a8 = c6to8(b.alpha);
            GX_Begin(gxPrim, GX_VTXFMT3, (u16)n);
            for (int j = 0; j < n; ++j) {
                const HwVertex &v = verts[j];
                const auto &pm = posMtxs[v.mtxIdx].m;
                const float vx = (float)v.x * kInv4096;
                const float vy = (float)v.y * kInv4096;
                const float vz = (float)v.z * kInv4096;
                float ex = pm[0][0] * vx + pm[0][1] * vy + pm[0][2] * vz + pm[0][3];
                float ey = pm[1][0] * vx + pm[1][1] * vy + pm[1][2] * vz + pm[1][3];
                float ez = pm[2][0] * vx + pm[2][1] * vy + pm[2][2] * vz + pm[2][3];
                if (proj.flipZ)
                    ez = -ez;
                else if (proj.foldIntoPos) {
                    const float nx = proj.m[0][0] * ex + proj.m[0][1] * ey + proj.m[0][2] * ez + proj.m[0][3];
                    const float ny = proj.m[1][0] * ex + proj.m[1][1] * ey + proj.m[1][2] * ez + proj.m[1][3];
                    const float nz = proj.m[2][0] * ex + proj.m[2][1] * ey + proj.m[2][2] * ez + proj.m[2][3];
                    ex = nx;
                    ey = ny;
                    ez = nz;
                }
                uint32_t rgba = shadowOverride ? shadowRgba : v.rgba;
                if (!shadowOverride && b.mode == 2) {
                    const uint32_t tc = rgba5ToRgba6(toonTable[v.rgba >> 27]);
                    uint32_t tr = c6to8(tc & 0x3Fu);
                    uint32_t tg = c6to8((tc >> 6) & 0x3Fu);
                    uint32_t tb = c6to8((tc >> 12) & 0x3Fu);
                    if (disp3DCnt & BIT(1)) {
                        const uint32_t hbase = (v.rgba >> 24) & 0xFFu;
                        tr += hbase;
                        tg += hbase;
                        tb += hbase;
                        if (tr > 255) tr = 255;
                        if (tg > 255) tg = 255;
                        if (tb > 255) tb = 255;
                    }
                    rgba = (tr << 24) | (tg << 16) | (tb << 8) | a8;
                }
                GX_Position3f32(ex, ey, ez);
                GX_Color1u32(rgba);
                GX_TexCoord2s16(shadowOverride ? 0 : v.s, shadowOverride ? 0 : v.t);
            }
            GX_End();
        }
    };

    // ---- Pass 1: Opaque batches ----
    GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
    int zState = -1;
    for (int i = 0; i < batchCount; ++i) {
        const HwBatch &b = batches[i];
        if (b.alpha < 0x3F || b.textureFmt == 1 || b.textureFmt == 6 || b.mode == 3 || b.vertCount < 3) continue;
        const int zs = (b.bits & 64u) ? 1 : 0;
        if (zs != zState) {
            GX_SetZMode(GX_TRUE, zs ? GX_LEQUAL : GX_LESS, GX_TRUE);
            zState = zs;
        }
        submitBatch(i, false, 0);
    }

    // ---- Pass 2: Hardware GX Shadow Volumes ----
    if (doHwShadows) {
        ++g_gxDirect3DStats[1];
        if (curFog) {
            GX_SetFog(GX_FOG_NONE, 0.0f, 1.0f, 0.0f, 1.0f, fogCol);
            curFog = 0;
        }
        GX_SetTevOrder(GX_TEVSTAGE0, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLOR0A0);
        GX_SetTevOp(GX_TEVSTAGE0, GX_PASSCLR);
        curTev = 0;
        GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);

        auto drawFullAlphaHw = [&](uint8_t a, float z, u8 zEn, u8 zCmp) {
            GX_SetViewport(0, 0, 256, 192, 0, 1);
            GX_LoadProjectionMtx(orthoClear, GX_ORTHOGRAPHIC);
            GX_LoadPosMtxImm(ident, GX_PNMTX0);
            GX_SetCullMode(GX_CULL_NONE);
            GX_SetClipMode(GX_CLIP_DISABLE);
            GX_ClearVtxDesc();
            GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
            GX_SetVtxDesc(GX_VA_CLR0, GX_DIRECT);
            GX_SetColorUpdate(GX_FALSE);
            GX_SetAlphaUpdate(GX_TRUE);
            GX_SetZMode(zEn, zCmp, GX_FALSE);
            GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
            GX_Begin(GX_QUADS, GX_VTXFMT1, 4);
            GX_Position3f32(0, 0, -z);
            GX_Color4u8(0, 0, 0, a);
            GX_Position3f32(256, 0, -z);
            GX_Color4u8(0, 0, 0, a);
            GX_Position3f32(256, 192, -z);
            GX_Color4u8(0, 0, 0, a);
            GX_Position3f32(0, 192, -z);
            GX_Color4u8(0, 0, 0, a);
            GX_End();
            setHwVtxFormat();
            curProj = -1;
            curPos = -1;
            curVp = -1;
            curCull = -1;
        };

        drawFullAlphaHw(0, 0.0f, GX_FALSE, GX_ALWAYS);
        bool lastWasMask = false;
        bool hasMask = false;
        for (int s = 0; s < shadowBatchCount; ++s) {
            const int bi = hwShadowBatches[s];
            const HwBatch &b = batches[bi];
            const bool mask = (b.id == 0);
            if (mask && !lastWasMask) {
                if (hasMask) drawFullAlphaHw(0, 0.0f, GX_FALSE, GX_ALWAYS);
                hasMask = false;
            }
            lastWasMask = mask;
            if (!mask && (b.alpha == 0 || !hasMask)) continue;

            if (mask) {
                hasMask = true;
                GX_SetColorUpdate(GX_FALSE);
                GX_SetAlphaUpdate(GX_TRUE);
                GX_SetZMode(GX_TRUE, GX_GEQUAL, GX_FALSE);
                GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
                submitBatch(bi, true, 0x000000FFu);
            } else {
                const uint32_t vrgba = allVerts[b.firstVert].rgba;
                const uint32_t sa8 = blendOn ? (vrgba & 0xFFu) : 0xFFu;
                const uint32_t srgb = (vrgba & 0xFFFFFF00u) | 0xFFu;
                const u8 zCmp = (b.bits & 64u) ? GX_LEQUAL : GX_LESS;
                GX_SetColorUpdate(GX_FALSE);
                GX_SetAlphaUpdate(GX_TRUE);
                GX_SetZMode(GX_TRUE, zCmp, GX_FALSE);
                GX_SetBlendMode(GX_BM_BLEND, GX_BL_DSTALPHA, GX_BL_ZERO, GX_LO_CLEAR);
                submitBatch(bi, true, sa8);
                GX_SetColorUpdate(GX_TRUE);
                GX_SetAlphaUpdate(GX_FALSE);
                GX_SetBlendMode(GX_BM_BLEND, GX_BL_DSTALPHA, GX_BL_INVDSTALPHA, GX_LO_CLEAR);
                submitBatch(bi, true, srgb);
                GX_SetColorUpdate(GX_FALSE);
                GX_SetAlphaUpdate(GX_TRUE);
                GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
                submitBatch(bi, true, 0u);
            }
            ++g_gx3dDbg[0];
        }

        if (clearA8 == 0xFF) {
            drawFullAlphaHw(0xFF, 0.0f, GX_FALSE, GX_ALWAYS);
        } else {
            drawFullAlphaHw(clearA8, 0.0f, GX_FALSE, GX_ALWAYS);
            drawFullAlphaHw(0xFF, clearDVal, GX_TRUE, GX_GREATER);
        }
        GX_SetColorUpdate(GX_TRUE);
        GX_SetAlphaUpdate(GX_TRUE);
        GX_SetAlphaCompare(GX_GREATER, 0, GX_AOP_AND, GX_ALWAYS, 0);
    }

    // ---- Pass 3: Translucent batches ----
    int transZState = -1;
    if (!blendOn) GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
    for (int i = 0; i < batchCount; ++i) {
        const HwBatch &b = batches[i];
        if (!(b.alpha < 0x3F || b.textureFmt == 1 || b.textureFmt == 6) || b.mode == 3 || b.vertCount < 3) continue;
        if (b.alpha == 0) continue;
        const bool depthEq = (b.bits & 64u) != 0;
        const bool transNewDepth = (b.bits & 32u) != 0;
        if (blendOn) {
            GX_SetZMode(GX_TRUE, depthEq ? GX_EQUAL : GX_LESS, GX_FALSE);
            GX_SetBlendMode(GX_BM_BLEND, GX_BL_SRCALPHA, GX_BL_INVSRCALPHA, GX_LO_CLEAR);
            GX_SetAlphaUpdate(GX_FALSE);
            submitBatch(i, false, 0);
            GX_SetZMode(GX_TRUE, GX_LEQUAL, transNewDepth ? GX_TRUE : GX_FALSE);
            GX_SetBlendMode(GX_BM_BLEND, GX_BL_INVDSTALPHA, GX_BL_ONE, GX_LO_CLEAR);
            GX_SetColorUpdate(GX_FALSE);
            GX_SetAlphaUpdate(GX_TRUE);
            submitBatch(i, false, 0);
            GX_SetColorUpdate(GX_TRUE);
        } else {
            const int tzs = (depthEq ? 2 : 0) | (transNewDepth ? 1 : 0);
            if (tzs != transZState) {
                GX_SetZMode(GX_TRUE, depthEq ? GX_EQUAL : GX_LESS, transNewDepth ? GX_TRUE : GX_FALSE);
                transZState = tzs;
            }
            submitBatch(i, false, 0);
        }
    }

    // ---- Restore GX state & zero-readback EFB texture copy ----
    GX_SetTexCoordScaleManually(GX_TEXCOORD0, GX_FALSE, 0, 0);
    GX_SetClipMode(GX_CLIP_DISABLE);
    GX_SetCullMode(GX_CULL_NONE);
    GX_SetViewport(0, 0, 256, 192, 0, 1);
    GX_SetFog(GX_FOG_NONE, 0.0f, 1.0f, 0.0f, 1.0f, (GXColor){0, 0, 0, 0});

    Wii_GxCopyFilter(false);
#if !NOODS_GX_DIRECT_3D
    DCInvalidateRange(dstCopyBuf, 256 * 192 * 4);
#endif
    GX_SetTexCopySrc(0, 0, 256, 192);
    GX_SetTexCopyDst(256, 192, GX_TF_RGBA8, GX_FALSE);
    GX_CopyTex(dstCopyBuf, GX_FALSE);
    GX_PixModeSync();

    Wii_GxRestoreDisplayState();
    if (s_scratch) {
        GX_SetTexCopySrc(0, 0, 256, 192);
        GX_SetTexCopyDst(256, 192, GX_TF_I4, GX_FALSE);
        GX_CopyTex(s_scratch, GX_TRUE);
        GX_PixModeSync();
    }
#if NOODS_GX_UNLOCK_WAIT
    GX_SetDrawDone();
#if NOODS_GX_DIRECT_3D && NOODS_GX_DEFER_DRAWDONE
    s_gxDrawPending = true;
    Wii_GxUnlock();
#else
    Wii_GxUnlock();
    GX_WaitDrawDone();
#endif
#else
    GX_Flush();
    GX_DrawDone();
    Wii_GxUnlock();
#endif

#if NOODS_GX_DIRECT_3D
    hwDirectTex = dstCopyBuf;
    ++hwDirectTexGen;
    hwClearOpaque = (clearA8 == 0xFF);
    hwCpuUnpacked = false;
    ++g_gxDirect3DStats[0];
#else
    ensureFb0();
    unpackEfbRgba8(dstCopyBuf, framebuffer[0], hwLineAlphaClass);
    hwDirectTex = nullptr;
    hwClearOpaque = (clearA8 == 0xFF);
    hwCpuUnpacked = true;
#endif

    PPCIrqState st = PPCIrqLockByMsr();
    for (int i = 0; i < 192 * 2; i++)
        ready[i] = 3;
    PPCIrqUnlockByMsr(st);
}
#endif
