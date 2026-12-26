// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <3dgut/renderer/gutRendererParameters.h>
#include <3dgut/utils/cuda/cudaCommon.h>

#if GAUSSIAN_FIBER_REUSE

#include <3dgut/threedgut.cuh>

namespace threedgut {
namespace fiber {

using FiberFeatureElem = uint32_t;

// Canonical equivalence key for ParticleDensity:
//   words[0..2]   position bits
//   words[3]      density bits
//   words[4..7]   quaternion bits, canonicalized so q and -q compare equal
//   words[8..10]  scale bits
// Padding (word 11) is intentionally excluded.
__device__ __forceinline__ void canonicalQuaternionBits(const uint32_t in[4], uint32_t out[4]) {
    int first = -1;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (first < 0 && (in[k] & 0x7fffffffu) != 0u) {
            first = k;
        }
    }
    if (first < 0) {
        // All components are +/-0: both q and -q represent the same (invalid)
        // zero quaternion. Canonicalize signed zeros to +0 so the double cover
        // still collapses.
        out[0] = out[1] = out[2] = out[3] = 0u;
        return;
    }
    const uint32_t mask = (in[first] & 0x80000000u) ? 0x80000000u : 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        // Normalize signed zeros in the canonical key too: literal -q vectors
        // such as (-1, +0, +0, +0) must hash/compare equal to (+1, +0, +0, +0).
        const uint32_t mag = in[k] & 0x7fffffffu;
        out[k]             = (mag == 0u) ? 0u : (in[k] ^ mask);
    }
}

__device__ __forceinline__ bool isFiniteFloatBits(uint32_t bits) {
    return (bits & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ bool isFiniteFeatureBits(uint32_t bits) {
    return isFiniteFloatBits(bits);
}

__device__ __forceinline__ void canonicalDensityWords(const ParticleDensity& density, uint32_t out[11], bool& finite) {
    const uint32_t* words = reinterpret_cast<const uint32_t*>(&density);
    out[0]                = words[0];
    out[1]                = words[1];
    out[2]                = words[2];
    out[3]                = words[3];
    canonicalQuaternionBits(words + 4, out + 4);
    out[8]  = words[8];
    out[9]  = words[9];
    out[10] = words[10];

    bool f = true;
#pragma unroll
    for (int k = 0; k < 11; ++k) {
        f = f && isFiniteFloatBits(out[k]);
    }
    finite = f;
}

__device__ __forceinline__ uint64_t fiberHashWord(uint64_t h, uint32_t value) {
    uint64_t x = static_cast<uint64_t>(value) * 0x9e3779b97f4a7c15ULL;
    x ^= x >> 32;
    h ^= x;
    h = (h << 27) | (h >> 37);
    h = h * 5ULL + 0x52dce729ULL;
    return h;
}

__device__ __forceinline__ uint64_t fiberHashFinalize(uint64_t h) {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

// Same global-depth function as GUTProjector::eval.
__device__ __forceinline__ uint32_t fiberGlobalDepthBits(const float3& position,
                                                         const tcnn::vec3& sensorWorldPosition,
                                                         const tcnn::mat4x3& sensorViewMatrix) {
    return __float_as_uint(
        ::gutParticleGlobalDepth(tcnn::vec3(position.x, position.y, position.z), sensorWorldPosition, sensorViewMatrix));
}

__global__ void fiberHashAndInitIndicesKernel(uint32_t numParticles,
                                              const ParticleDensity* __restrict__ density,
                                              const FiberFeatureElem* __restrict__ features,
                                              uint32_t activeFeatureElems,
                                              uint32_t featureRowStride,
                                              uint64_t* __restrict__ hashes,
                                              uint32_t* __restrict__ indices) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numParticles) {
        return;
    }
    indices[i] = i;

    uint32_t words[11];
    bool finite;
    canonicalDensityWords(density[i], words, finite);

    uint64_t h = 0x243f6a8885a308d3ULL;
#pragma unroll
    for (int k = 0; k < 11; ++k) {
        h = fiberHashWord(h, words[k]);
    }
    const FiberFeatureElem* featureRow = features + static_cast<size_t>(i) * featureRowStride;
    for (uint32_t j = 0; j < activeFeatureElems; ++j) {
        h = fiberHashWord(h, static_cast<uint32_t>(featureRow[j]));
    }
    hashes[i] = fiberHashFinalize(h);
}

// 128-bit multiset digest of (hash, index) pairs for cache validation. The
// digest is order-independent but index-mixed, so reordering equal-content rows
// invalidates the cached fiber table as well.
__device__ __forceinline__ uint64_t fiberDigestMix(uint64_t h, uint32_t index, uint64_t seed) {
    uint64_t x = h ^ (static_cast<uint64_t>(index) * 0x9e3779b97f4a7c15ULL) ^ seed;
    x          = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x          = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void fiberDigestKernel(uint32_t numParticles,
                                  const uint64_t* __restrict__ hashes,
                                  unsigned long long* __restrict__ digest) {
    uint64_t a       = 0;
    uint64_t b       = 0;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numParticles) {
        a = fiberDigestMix(hashes[i], i, 0x243f6a8885a308d3ULL);
        b = fiberDigestMix(hashes[i], i, 0x13198a2e03707344ULL);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, offset);
        b += __shfl_down_sync(0xffffffffu, b, offset);
    }
    __shared__ uint64_t sA[8];
    __shared__ uint64_t sB[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0) {
        sA[warp] = a;
        sB[warp] = b;
    }
    __syncthreads();
    if (warp == 0) {
        a = (lane < (blockDim.x >> 5)) ? sA[lane] : 0;
        b = (lane < (blockDim.x >> 5)) ? sB[lane] : 0;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, offset);
            b += __shfl_down_sync(0xffffffffu, b, offset);
        }
        if (lane == 0) {
            atomicAdd(&digest[0], static_cast<unsigned long long>(a));
            atomicAdd(&digest[1], static_cast<unsigned long long>(b));
        }
    }
}

// Exact key equality for two hash-colliding particles. Feature rows are
// compared in 4-word chunks without per-word early exits so duplicate-heavy
// scenes do not serialize each word behind a branch.
__device__ __forceinline__ bool fiberKeysEqual(uint32_t origA,
                                               uint32_t origB,
                                               const ParticleDensity* __restrict__ density,
                                               const FiberFeatureElem* __restrict__ features,
                                               uint32_t activeFeatureElems,
                                               uint32_t featureRowStride) {
    uint32_t wordsA[11];
    uint32_t wordsB[11];
    bool finiteA, finiteB;
    canonicalDensityWords(density[origA], wordsA, finiteA);
    canonicalDensityWords(density[origB], wordsB, finiteB);
    if (!(finiteA && finiteB)) {
        return false;
    }
    uint32_t densityDiff = 0u;
#pragma unroll
    for (int k = 0; k < 11; ++k) {
        densityDiff |= wordsA[k] ^ wordsB[k];
    }
    if (densityDiff != 0u) {
        return false;
    }

    const FiberFeatureElem* featA = features + static_cast<size_t>(origA) * featureRowStride;
    const FiberFeatureElem* featB = features + static_cast<size_t>(origB) * featureRowStride;
    bool equal                    = true;
    bool finite                   = true;
    uint32_t j                    = 0;
    for (; j + 4u <= activeFeatureElems; j += 4u) {
        const uint32_t a0 = static_cast<uint32_t>(featA[j + 0u]);
        const uint32_t a1 = static_cast<uint32_t>(featA[j + 1u]);
        const uint32_t a2 = static_cast<uint32_t>(featA[j + 2u]);
        const uint32_t a3 = static_cast<uint32_t>(featA[j + 3u]);
        const uint32_t b0 = static_cast<uint32_t>(featB[j + 0u]);
        const uint32_t b1 = static_cast<uint32_t>(featB[j + 1u]);
        const uint32_t b2 = static_cast<uint32_t>(featB[j + 2u]);
        const uint32_t b3 = static_cast<uint32_t>(featB[j + 3u]);
        equal             = equal && (((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3)) == 0u);
        finite            = finite && isFiniteFeatureBits(a0) && isFiniteFeatureBits(a1) && isFiniteFeatureBits(a2) && isFiniteFeatureBits(a3) && isFiniteFeatureBits(b0) && isFiniteFeatureBits(b1) && isFiniteFeatureBits(b2) && isFiniteFeatureBits(b3);
    }
    for (; j < activeFeatureElems; ++j) {
        const uint32_t a = static_cast<uint32_t>(featA[j]);
        const uint32_t b = static_cast<uint32_t>(featB[j]);
        equal            = equal && (a == b);
        finite           = finite && isFiniteFeatureBits(a) && isFiniteFeatureBits(b);
    }
    return equal && finite;
}

__global__ void fiberMarkGroupStartsKernel(uint32_t numParticles,
                                           const uint64_t* __restrict__ sortedHashes,
                                           const uint32_t* __restrict__ sortedOrigIndices,
                                           const ParticleDensity* __restrict__ density,
                                           const FiberFeatureElem* __restrict__ features,
                                           uint32_t activeFeatureElems,
                                           uint32_t featureRowStride,
                                           uint32_t* __restrict__ groupStartFlags) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numParticles) {
        return;
    }

    uint32_t isStart = 1u;
    if (i > 0u && sortedHashes[i] == sortedHashes[i - 1u]) {
        const uint32_t origA = sortedOrigIndices[i];
        const uint32_t origB = sortedOrigIndices[i - 1u];
        if (fiberKeysEqual(origA, origB, density, features, activeFeatureElems, featureRowStride)) {
            isStart = 0u;
        }
    }
    groupStartFlags[i] = isStart;
}

__global__ void fiberFillGroupInfoKernel(uint32_t numParticles,
                                         const uint32_t* __restrict__ groupPrefix,
                                         const uint32_t* __restrict__ sortedOrigIndices,
                                         uint32_t* __restrict__ groupRepOrig,
                                         uint32_t* __restrict__ groupTiedFlags,
                                         uint32_t* __restrict__ groupMultiplicity) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numParticles) {
        return;
    }
    const uint32_t prefix = groupPrefix[i];
    const bool isStart    = (i == 0u) || (prefix != groupPrefix[i - 1u]);
    if (!isStart) {
        return;
    }
    const uint32_t gid     = prefix - 1u;
    groupRepOrig[gid]      = sortedOrigIndices[i];
    groupTiedFlags[gid]    = 0u;
    groupMultiplicity[gid] = 0u;
}

__global__ void fiberCountGroupMembersKernel(uint32_t numParticles,
                                             const uint32_t* __restrict__ groupPrefix,
                                             uint32_t* __restrict__ groupMultiplicity) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numParticles) {
        return;
    }
    const uint32_t gid = groupPrefix[i] - 1u;
    atomicAdd(&groupMultiplicity[gid], 1u);
}

// Compute one global depth key per camera-independent base group. Groups are
// sorted directly (G items instead of N padded positions).
__global__ void fiberComputeGroupDepthKeysKernel(uint32_t numGroups,
                                                 const uint32_t* __restrict__ groupRepOrig,
                                                 const ParticleDensity* __restrict__ density,
                                                 const tcnn::vec3 sensorWorldPosition,
                                                 const tcnn::mat4x3 sensorViewMatrix,
                                                 uint32_t* __restrict__ depthKeys,
                                                 uint32_t* __restrict__ depthGids) {
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= numGroups) {
        return;
    }
    const uint32_t orig = groupRepOrig[g];
    depthKeys[g]        = fiberGlobalDepthBits(density[orig].position, sensorWorldPosition, sensorViewMatrix);
    depthGids[g]        = g;
}

// Conservative equal-depth tie safety: any group whose global depth key is
// shared with any other distinct group is marked tied (and later split into
// singletons), preserving the baseline stable radix-sort order by input index.
__global__ void fiberMarkTiedGroupsKernel(uint32_t numGroups,
                                          const uint32_t* __restrict__ sortedDepthKeys,
                                          const uint32_t* __restrict__ sortedDepthGids,
                                          uint32_t* __restrict__ groupTiedFlags) {
    constexpr uint32_t Invalid = 0xffffffffu;
    const uint32_t i           = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numGroups) {
        return;
    }
    const uint32_t gid = sortedDepthGids[i];
    const uint32_t key = sortedDepthKeys[i];
    // A real depth key equal to the sentinel (e.g. a NaN bit pattern) is
    // conservatively treated as tied and split.
    bool tied = (key == Invalid);
    if (i > 0u && sortedDepthKeys[i - 1u] == key) {
        tied = true;
    }
    if (i + 1u < numGroups && sortedDepthKeys[i + 1u] == key) {
        tied = true;
    }
    if (tied) {
        groupTiedFlags[gid] = 1u;
    }
}

__global__ void fiberBuildRepFlagsKernel(uint32_t numParticles,
                                         const uint32_t* __restrict__ groupPrefix,
                                         const uint32_t* __restrict__ sortedOrigIndices,
                                         const uint32_t* __restrict__ groupRepOrig,
                                         const uint32_t* __restrict__ groupTiedFlags,
                                         uint32_t* __restrict__ repFlags) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numParticles) {
        return;
    }
    const uint32_t orig    = sortedOrigIndices[i];
    const uint32_t gid     = groupPrefix[i] - 1u;
    const bool tied        = groupTiedFlags[gid] != 0u;
    const uint32_t repOrig = tied ? orig : groupRepOrig[gid];
    repFlags[orig]         = (orig == repOrig) ? 1u : 0u;
}

__global__ void fiberBuildFinalMappingKernel(uint32_t numParticles,
                                             const uint32_t* __restrict__ groupPrefix,
                                             const uint32_t* __restrict__ sortedOrigIndices,
                                             const uint32_t* __restrict__ groupRepOrig,
                                             const uint32_t* __restrict__ groupTiedFlags,
                                             const uint32_t* __restrict__ groupMultiplicity,
                                             const uint32_t* __restrict__ repPrefix,
                                             uint32_t* __restrict__ origToFiber,
                                             uint32_t* __restrict__ fiberToOrig,
                                             uint32_t* __restrict__ fiberMultiplicity) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numParticles) {
        return;
    }
    const uint32_t orig = sortedOrigIndices[i];
    const uint32_t gid  = groupPrefix[i] - 1u;
    const bool tied     = groupTiedFlags[gid] != 0u;
    if (tied) {
        const uint32_t fiber     = repPrefix[orig] - 1u;
        origToFiber[orig]        = fiber;
        fiberToOrig[fiber]       = orig;
        fiberMultiplicity[fiber] = 1u;
    } else {
        const uint32_t repOrig = groupRepOrig[gid];
        const uint32_t fiber   = repPrefix[repOrig] - 1u;
        origToFiber[orig]      = fiber;
        if (orig == repOrig) {
            fiberToOrig[fiber]       = repOrig;
            fiberMultiplicity[fiber] = groupMultiplicity[gid];
        }
    }
}

__global__ void fiberGatherDensityKernel(uint32_t numRepresentatives,
                                         const ParticleDensity* __restrict__ srcDensity,
                                         const uint32_t* __restrict__ fiberToOrig,
                                         ParticleDensity* __restrict__ dstDensity) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= numRepresentatives) {
        return;
    }
    dstDensity[r] = srcDensity[fiberToOrig[r]];
}

__global__ void fiberGatherFeaturesKernel(size_t totalElems,
                                          uint32_t featureRowStride,
                                          const FiberFeatureElem* __restrict__ srcFeatures,
                                          const uint32_t* __restrict__ fiberToOrig,
                                          FiberFeatureElem* __restrict__ dstFeatures) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= totalElems) {
        return;
    }
    const size_t r      = idx / featureRowStride;
    const size_t col    = idx - r * featureRowStride;
    const size_t srcRow = static_cast<size_t>(fiberToOrig[r]) * featureRowStride;
    dstFeatures[idx]    = srcFeatures[srcRow + col];
}

__global__ void fiberScatterVisibilityKernel(uint32_t numParticles,
                                             const int* __restrict__ compressedVisibility,
                                             const uint32_t* __restrict__ origToFiber,
                                             int* __restrict__ outVisibility) {
    const uint32_t orig = blockIdx.x * blockDim.x + threadIdx.x;
    if (orig >= numParticles) {
        return;
    }
    outVisibility[orig] = compressedVisibility[origToFiber[orig]];
}

// Cached-table camera validation: compute the current camera's global depth key
// for each cached final fiber representative.
__global__ void fiberCachedFiberDepthKeysKernel(uint32_t numFibers,
                                                const ParticleDensity* __restrict__ compressedDensity,
                                                const tcnn::vec3 sensorWorldPosition,
                                                const tcnn::mat4x3 sensorViewMatrix,
                                                uint32_t* __restrict__ depthKeys,
                                                uint32_t* __restrict__ fiberIds) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= numFibers) {
        return;
    }
    depthKeys[r] = fiberGlobalDepthBits(compressedDensity[r].position, sensorWorldPosition, sensorViewMatrix);
    fiberIds[r]  = r;
}

// A cached final fiber with multiplicity > 1 remains exact only while its
// global depth key is unique among all final fibers. Equal-depth singletons keep
// original-index order through the compressed index ordering, so they are safe.
__global__ void fiberCachedFiberTieCheckKernel(uint32_t numFibers,
                                               const uint32_t* __restrict__ sortedDepthKeys,
                                               const uint32_t* __restrict__ sortedFiberIds,
                                               const uint32_t* __restrict__ fiberMultiplicity,
                                               uint32_t* __restrict__ violationFlag) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0 || i >= numFibers) {
        return;
    }
    if (sortedDepthKeys[i] != sortedDepthKeys[i - 1]) {
        return;
    }
    const uint32_t multiA = fiberMultiplicity[sortedFiberIds[i - 1]];
    const uint32_t multiB = fiberMultiplicity[sortedFiberIds[i]];
    if (multiA > 1u || multiB > 1u) {
        atomicExch(violationFlag, 1u);
    }
}

} // namespace fiber
} // namespace threedgut

#endif // GAUSSIAN_FIBER_REUSE
