// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include <3dgut/kernels/cuda/renderers/gutFiberDedup.cuh>
#include <3dgut/threedgut.cuh>

#include <3dgut/renderer/gutRenderer.h>
#include <3dgut/renderer/gutRendererParameters.h>
#include <3dgut/sensors/sensors.h>

#include <tiny-cuda-nn/common_host.h>

#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>

#include <cstring>
#include <limits>
#include <map>
#include <vector>

using namespace tcnn;

namespace {

using namespace threedgut;

constexpr int featuresDim() {
    return model_ExternalParams::RayFeatureDim;
}

// identify tiles start/end indices in the sorted tile/depth keys buffer
__global__ void computeSortedTileRangeIndices(
    int numKeys,
    const uint64_t* __restrict__ sortedTileDepthKeys,
    uvec2* __restrict__ tileRangeIndices) {

    const int keyIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (keyIdx >= numKeys) {
        return;
    }

    const uint32_t tileIdx = sortedTileDepthKeys[keyIdx] >> 32;
    const bool validTile   = tileIdx != GUTParameters::Tiling::InvalidTileIdx;
    if (keyIdx == 0) {
        if (validTile) {
            tileRangeIndices[tileIdx].x = keyIdx;
        }
    } else {
        const uint32_t prevKeyTileIdx = sortedTileDepthKeys[keyIdx - 1] >> 32;
        if (prevKeyTileIdx != tileIdx) {
            if (prevKeyTileIdx != GUTParameters::Tiling::InvalidTileIdx) {
                tileRangeIndices[prevKeyTileIdx].y = keyIdx;
            }
            if (validTile) {
                tileRangeIndices[tileIdx].x = keyIdx;
            }
        }
    }
    if (validTile && (keyIdx == numKeys - 1)) {
        tileRangeIndices[tileIdx].y = numKeys;
    }
}

// TODO : review this
inline uint32_t higherMsb(uint32_t n) {
    uint32_t msb  = sizeof(n) * 4;
    uint32_t step = msb;
    while (step > 1) {
        step /= 2;
        if (n >> msb) {
            msb += step;
        } else {
            msb -= step;
        }
    }
    if (n >> msb) {
        msb++;
    }
    return msb;
}

} // namespace

// TODO : per-stream n context cache
struct GUTRenderer::GutRenderForwardContext {
    cudaStream_t cudaStream;
    int cudaDeviceIndex;

    GutRenderForwardContext(cudaStream_t iCudaStream, int iCudaDeviceIndex)
        : cudaStream(iCudaStream)
        , cudaDeviceIndex(iCudaDeviceIndex) {
    }

    ~GutRenderForwardContext() {
        const uint64_t processQueueHandle = reinterpret_cast<uint64_t>(cudaStream);
        Logger logger;
        unsortedTileDepthKeys.clear(processQueueHandle, logger);
        sortedTileDepthKeys.clear(processQueueHandle, logger);
        sortedTileRangeIndices.clear(processQueueHandle, logger);
        unsortedTileParticleIdx.clear(processQueueHandle, logger);
        sortedTileParticleIdx.clear(processQueueHandle, logger);
        sortingWorkingBuffer.clear(processQueueHandle, logger);
        particlesTilesCount.clear(processQueueHandle, logger);
        particlesTilesOffset.clear(processQueueHandle, logger);
        particlesProjectedPosition.clear(processQueueHandle, logger);
        particlesProjectedConicOpacity.clear(processQueueHandle, logger);
        particlesProjectedExtent.clear(processQueueHandle, logger);
        particlesGlobalDepth.clear(processQueueHandle, logger);
        particlesPrecomputedFeatures.clear(processQueueHandle, logger);
        particlesProjectedPositionGradient.clear(processQueueHandle, logger);
        particlesProjectedConicOpacityGradient.clear(processQueueHandle, logger);
        particlesGlobalDepthGradient.clear(processQueueHandle, logger);
        particlesPrecomputedFeaturesGradient.clear(processQueueHandle, logger);
        scanningWorkingBuffer.clear(processQueueHandle, logger);
#if GAUSSIAN_FIBER_REUSE
        fiberUnsortedHashes.clear(processQueueHandle, logger);
        fiberSortedHashes.clear(processQueueHandle, logger);
        fiberUnsortedIndices.clear(processQueueHandle, logger);
        fiberSortedIndices.clear(processQueueHandle, logger);
        fiberSortWorkingBuffer.clear(processQueueHandle, logger);
        fiberScanWorkingBuffer.clear(processQueueHandle, logger);
        fiberDigest.clear(processQueueHandle, logger);
        fiberGroupStartFlags.clear(processQueueHandle, logger);
        fiberGroupPrefix.clear(processQueueHandle, logger);
        fiberGroupRepOrig.clear(processQueueHandle, logger);
        fiberGroupTiedFlags.clear(processQueueHandle, logger);
        fiberGroupMultiplicity.clear(processQueueHandle, logger);
        fiberDepthUnsortedKeys.clear(processQueueHandle, logger);
        fiberDepthSortedKeys.clear(processQueueHandle, logger);
        fiberDepthUnsortedGids.clear(processQueueHandle, logger);
        fiberDepthSortedGids.clear(processQueueHandle, logger);
        fiberRepFlags.clear(processQueueHandle, logger);
        fiberRepPrefix.clear(processQueueHandle, logger);
        fiberOrigToFiber.clear(processQueueHandle, logger);
        fiberToOrig.clear(processQueueHandle, logger);
        fiberMultiplicity.clear(processQueueHandle, logger);
        fiberCompressedDensity.clear(processQueueHandle, logger);
        fiberCompressedFeatures.clear(processQueueHandle, logger);
        fiberCompressedVisibility.clear(processQueueHandle, logger);
        fiberCompressedParameters.clear(processQueueHandle, logger);
        fiberValidationFlag.clear(processQueueHandle, logger);
#endif
    }

    CudaBuffer unsortedTileDepthKeys;
    CudaBuffer sortedTileDepthKeys;
    CudaBuffer sortedTileRangeIndices;
    CudaBuffer unsortedTileParticleIdx;
    CudaBuffer sortedTileParticleIdx;
    CudaBuffer sortingWorkingBuffer;

    Status updateTileSortingBuffers(const uvec2& tileGrid, int numKeys, cudaStream_t stream, const Logger& logger) {
        const uint64_t queueHandle = reinterpret_cast<uint64_t>(stream);
        const bool uptodate        = unsortedTileDepthKeys.size() >= sizeof(uint64_t) * numKeys;
        if (!uptodate) {
            CHECK_STATUS_RETURN(unsortedTileDepthKeys.resize(sizeof(uint64_t) * numKeys, queueHandle, logger));
            CHECK_STATUS_RETURN(sortedTileDepthKeys.resize(sizeof(uint64_t) * numKeys, queueHandle, logger));
            CHECK_STATUS_RETURN(unsortedTileParticleIdx.resize(sizeof(uint32_t) * numKeys, queueHandle, logger));
            CHECK_STATUS_RETURN(sortedTileParticleIdx.resize(sizeof(uint32_t) * numKeys, queueHandle, logger));
            size_t sortingWorkingBufferSize = 0;
            CUDA_CHECK_RETURN(
                cub::DeviceRadixSort::SortPairs(
                    nullptr,
                    sortingWorkingBufferSize,
                    static_cast<const uint64_t*>(unsortedTileDepthKeys.data()),
                    static_cast<uint64_t*>(sortedTileDepthKeys.data()),
                    static_cast<const uint32_t*>(unsortedTileParticleIdx.data()),
                    static_cast<uint32_t*>(sortedTileParticleIdx.data()),
                    numKeys,
                    0, 32 + higherMsb(tileGrid.x * tileGrid.y),
                    stream),
                logger);
            CHECK_STATUS_RETURN(sortingWorkingBuffer.resize(sortingWorkingBufferSize, queueHandle, logger));
        }
        if (numKeys) {
            CHECK_STATUS_RETURN(sortedTileRangeIndices.resize(sizeof(uvec2) * tileGrid.x * tileGrid.y, queueHandle, logger));
            CUDA_CHECK_RETURN(cudaMemsetAsync(sortedTileRangeIndices.data(), 0, tileGrid.x * tileGrid.y * sizeof(uvec2), stream), logger);
        }
        return Status();
    }

    CudaBuffer particlesTilesCount;                            ///< number of intersected tiles per particles uint32_t [Nx1]
    CudaBuffer particlesTilesOffset;                           ///< cumulative sum of particle tiles count uint32_t [Nx1]
    CudaBuffer particlesProjectedPosition;                     ///< projected particles center Nx2
    CudaBuffer particlesProjectedConicOpacity;                 ///< projected particles conic and opacity Nx4
    CudaBuffer particlesProjectedExtent;                       ///< projected particles extent Nx2
    CudaBuffer particlesGlobalDepth;                           ///< particles global depth
    CudaBuffer particlesPrecomputedFeatures;                   ///< precomputed particle features float [NxFeaturesDim]
    mutable CudaBuffer particlesProjectedPositionGradient;     ///< projected particles center Nx2
    mutable CudaBuffer particlesProjectedConicOpacityGradient; ///< projected particles conic and opacity Nx4
    mutable CudaBuffer particlesGlobalDepthGradient;           ///< particles global depth
    mutable CudaBuffer particlesPrecomputedFeaturesGradient;   ///< precomputed particle features float [NxFeaturesDim]
    CudaBuffer scanningWorkingBuffer;                          ///< working buffer to compute the cumulative sum of particles/tiles intersections number

    inline Status updateParticlesWorkingBuffers(int numParticles, cudaStream_t cudaStream, const Logger& logger) {
        const bool uptodate = particlesTilesCount.size() >= numParticles * sizeof(uint32_t);
        if (!uptodate) {
            const uint64_t queueHandle = reinterpret_cast<uint64_t>(cudaStream);
            CHECK_STATUS_RETURN(particlesTilesCount.resize(numParticles * sizeof(uint32_t), queueHandle, logger));
            CHECK_STATUS_RETURN(particlesTilesOffset.resize(numParticles * sizeof(uint32_t), queueHandle, logger));
            size_t scanningWorkingBufferSize = 0;
            CUDA_CHECK_RETURN(
                cub::DeviceScan::InclusiveSum(
                    nullptr,
                    scanningWorkingBufferSize,
                    static_cast<const uint32_t*>(particlesTilesCount.data()),
                    static_cast<uint32_t*>(particlesTilesOffset.data()),
                    numParticles,
                    cudaStream),
                logger);
            CHECK_STATUS_RETURN(scanningWorkingBuffer.resize(scanningWorkingBufferSize, queueHandle, logger));
            CHECK_STATUS_RETURN(particlesProjectedPosition.resize(numParticles * sizeof(vec2), queueHandle, logger));
            CHECK_STATUS_RETURN(particlesProjectedConicOpacity.resize(numParticles * sizeof(vec4), queueHandle, logger));
            CHECK_STATUS_RETURN(particlesProjectedExtent.resize(numParticles * sizeof(vec2), queueHandle, logger));
            CHECK_STATUS_RETURN(particlesGlobalDepth.resize(numParticles * sizeof(float), queueHandle, logger));
        }

        return Status();
    }

    inline Status updateParticlesProjectionGradientBuffers(int numParticles, cudaStream_t cudaStream, const Logger& logger) const {
        const uint64_t queueHandle = reinterpret_cast<uint64_t>(cudaStream);

        CHECK_STATUS_RETURN(particlesProjectedPositionGradient.enlarge(numParticles * sizeof(vec2), queueHandle, logger));
        CUDA_CHECK_RETURN(cudaMemsetAsync(particlesProjectedPositionGradient.data(), 0, numParticles * sizeof(vec2), cudaStream), logger);

        CHECK_STATUS_RETURN(particlesProjectedConicOpacityGradient.resize(numParticles * sizeof(vec4), queueHandle, logger));
        CUDA_CHECK_RETURN(cudaMemsetAsync(particlesProjectedConicOpacityGradient.data(), 0, numParticles * sizeof(vec4), cudaStream), logger);

        CHECK_STATUS_RETURN(particlesGlobalDepthGradient.resize(numParticles * sizeof(float), queueHandle, logger));
        CUDA_CHECK_RETURN(cudaMemsetAsync(particlesGlobalDepthGradient.data(), 0, numParticles * sizeof(float), cudaStream), logger);

        return Status();
    }

    inline Status
    updateParticlesFeaturesBuffer(int featuresSize, cudaStream_t cudaStream, const Logger& logger) {
        CHECK_STATUS_RETURN(particlesPrecomputedFeatures.enlarge(featuresSize * sizeof(float), reinterpret_cast<uint64_t>(cudaStream), logger));
        return Status();
    }

    inline Status updateParticlesFeaturesGradientBuffer(uint32_t featuresSize, cudaStream_t cudaStream, const Logger& logger) const {
        const size_t newSize = featuresSize * sizeof(float);
        CHECK_STATUS_RETURN(particlesPrecomputedFeaturesGradient.enlarge(newSize, reinterpret_cast<uint64_t>(cudaStream), logger));
        CUDA_CHECK_RETURN(cudaMemsetAsync(particlesPrecomputedFeaturesGradient.data(), 0, newSize, cudaStream), logger);
        return Status();
    }

#if GAUSSIAN_FIBER_REUSE
    struct FiberDedupResult {
        uint32_t numRepresentatives     = 0;
        const void* densityPtr          = nullptr;
        const void* featuresPtr         = nullptr;
        const uint32_t* multiplicityPtr = nullptr;
        const uint32_t* origToFiberPtr  = nullptr;
        int* visibilityPtr              = nullptr;
    };

    // Cached fiber table (particle-side only; camera changes are revalidated).
    bool fiberCacheValid                  = false;
    uint64_t fiberCacheDigest[2]          = {0u, 0u};
    uint32_t fiberCacheNumRepresentatives = 0;
    uint32_t fiberCacheNumInput           = 0;
    uint32_t fiberCacheActiveFeatureElems = 0;
    TSensorPose fiberCachePose{};
    bool fiberCachePoseValid = false;

    // Camera-independent exact-key groups (hash-sorted order), reused when a
    // camera change invalidates only the depth-tie split of the cached table.
    // Only valid for the content described by fiberCacheValid/digest/N/active
    // metadata; every full runFiberDedup clears it before rebuilding.
    bool fiberBaseGroupsValid   = false;
    uint32_t fiberBaseNumGroups = 0;

    // A cached R == N result has no duplicates to compress; rendering already
    // uses the full current particle buffers, so skip the O(N) digest pass for
    // a bounded window and periodically re-check whether duplicates appeared.
    static constexpr uint32_t kUniqueRecheckInterval = 16u;
    uint32_t fiberUniqueSkipRemaining                = 0u;

    // Last completed compressed forward pipeline (projection, tile bins, sorted
    // tile lists and range indices), reusable when content and camera state are
    // bitwise unchanged.
    bool pipelineCacheValid             = false;
    uint64_t pipelineDigest[2]          = {0u, 0u};
    uint32_t pipelineNumInput           = 0;
    uint32_t pipelineActiveFeatureElems = 0;
    uint32_t pipelineFeatureRowStride   = 0;
    uint32_t pipelineNumFibers          = 0;
    tcnn::ivec2 pipelineResolution      = tcnn::ivec2{0, 0};
    TSensorModel pipelineSensorModel{};
    TSensorState pipelineSensorState{};

    CudaBuffer fiberUnsortedHashes;
    CudaBuffer fiberSortedHashes;
    CudaBuffer fiberUnsortedIndices;
    CudaBuffer fiberSortedIndices;
    CudaBuffer fiberSortWorkingBuffer;
    CudaBuffer fiberScanWorkingBuffer;
    CudaBuffer fiberDigest;
    CudaBuffer fiberGroupStartFlags;
    CudaBuffer fiberGroupPrefix;
    CudaBuffer fiberGroupRepOrig;
    CudaBuffer fiberGroupTiedFlags;
    CudaBuffer fiberGroupMultiplicity;
    CudaBuffer fiberDepthUnsortedKeys;
    CudaBuffer fiberDepthSortedKeys;
    CudaBuffer fiberDepthUnsortedGids;
    CudaBuffer fiberDepthSortedGids;
    CudaBuffer fiberRepFlags;
    CudaBuffer fiberRepPrefix;
    CudaBuffer fiberOrigToFiber;
    CudaBuffer fiberToOrig;
    CudaBuffer fiberMultiplicity;
    CudaBuffer fiberCompressedDensity;
    CudaBuffer fiberCompressedFeatures;
    CudaBuffer fiberCompressedVisibility;
    CudaBuffer fiberCompressedParameters;
    CudaBuffer fiberValidationFlag;

    static inline bool sensorPoseBitwiseEqual(const TSensorPose& a, const TSensorPose& b) {
        return std::memcmp(a.data(), b.data(), 7 * sizeof(float)) == 0;
    }

    template <uint32_t N>
    static inline bool floatVectorBitwiseEqual(const tcnn::vec<N>& a, const tcnn::vec<N>& b) {
        return std::memcmp(a.data(), b.data(), N * sizeof(float)) == 0;
    }

    static inline bool floatBitwiseEqual(float a, float b) {
        return std::memcmp(&a, &b, sizeof(float)) == 0;
    }

    static inline bool sensorStateBitwiseEqual(const TSensorState& a, const TSensorState& b) {
        if (a.startTimestamp != b.startTimestamp || a.endTimestamp != b.endTimestamp) {
            return false;
        }
        return floatVectorBitwiseEqual<7>(a.startPose, b.startPose) && floatVectorBitwiseEqual<7>(a.endPose, b.endPose);
    }

    // Compare only fields belonging to the active camera model (union members
    // and padding bytes outside the active model are not initialized).
    static inline bool sensorModelBitwiseEqual(const TSensorModel& a, const TSensorModel& b) {
        if (a.shutterType != b.shutterType || a.modelType != b.modelType) {
            return false;
        }
        switch (a.modelType) {
        case TSensorModel::OpenCVPinholeModel: {
            const auto& x = a.ocvPinholeParams;
            const auto& y = b.ocvPinholeParams;
            bool equal    = floatVectorBitwiseEqual<2>(x.principalPoint, y.principalPoint);
            equal         = equal && floatVectorBitwiseEqual<2>(x.focalLength, y.focalLength);
            equal         = equal && floatVectorBitwiseEqual<6>(x.radialCoeffs, y.radialCoeffs);
            equal         = equal && floatVectorBitwiseEqual<2>(x.tangentialCoeffs, y.tangentialCoeffs);
            return equal && floatVectorBitwiseEqual<4>(x.thinPrismCoeffs, y.thinPrismCoeffs);
        }
        case TSensorModel::OpenCVFisheyeModel: {
            const auto& x = a.ocvFisheyeParams;
            const auto& y = b.ocvFisheyeParams;
            bool equal    = floatVectorBitwiseEqual<2>(x.principalPoint, y.principalPoint);
            equal         = equal && floatVectorBitwiseEqual<2>(x.focalLength, y.focalLength);
            equal         = equal && floatVectorBitwiseEqual<4>(x.radialCoeffs, y.radialCoeffs);
            return equal && floatBitwiseEqual(x.maxAngle, y.maxAngle);
        }
        case TSensorModel::FThetaModel: {
            const auto& x = a.fthetaParams;
            const auto& y = b.fthetaParams;
            bool equal    = floatVectorBitwiseEqual<2>(x.principalPoint, y.principalPoint);
            equal         = equal && (x.referencePoly == y.referencePoly);
            equal         = equal && floatVectorBitwiseEqual<6>(x.pixeldistToAnglePoly, y.pixeldistToAnglePoly);
            equal         = equal && floatVectorBitwiseEqual<6>(x.angleToPixeldistPoly, y.angleToPixeldistPoly);
            equal         = equal && floatBitwiseEqual(x.maxAngle, y.maxAngle);
            return equal && floatVectorBitwiseEqual<3>(x.linear_cde, y.linear_cde);
        }
        case TSensorModel::EmptyModel: return true;
        default: return false;
        }
    }

    // Reuse the cached compressed pipeline only when every input to the
    // skipped projection/tile-expansion/sort stages is bitwise unchanged.
    inline bool pipelineCacheMatches(const RenderParameters& params,
                                     uint32_t numParticles,
                                     uint32_t activeFeatureElems,
                                     uint32_t featureRowStride,
                                     uint32_t numFibers) const {
        if (!pipelineCacheValid) {
            return false;
        }
        if (pipelineDigest[0] != fiberCacheDigest[0] || pipelineDigest[1] != fiberCacheDigest[1]) {
            return false;
        }
        if (pipelineNumInput != numParticles || pipelineNumFibers != numFibers) {
            return false;
        }
        if (pipelineActiveFeatureElems != activeFeatureElems || pipelineFeatureRowStride != featureRowStride) {
            return false;
        }
        if (pipelineResolution.x != params.resolution.x || pipelineResolution.y != params.resolution.y) {
            return false;
        }
        if (!sensorStateBitwiseEqual(pipelineSensorState, params.sensorState)) {
            return false;
        }
        return sensorModelBitwiseEqual(pipelineSensorModel, params.sensorModel);
    }

    // Revalidate a cached compressed table under a new camera: every cached
    // final fiber with multiplicity > 1 must have a unique global depth key
    // among final fibers. Singletons in equal-depth runs stay safe because the
    // compressed index order preserves original index order.
    inline Status validateFiberCacheForCamera(uint32_t numFibers,
                                              const tcnn::vec3& sensorWorldPosition,
                                              const tcnn::mat4x3& sensorViewMatrix,
                                              cudaStream_t stream,
                                              const Logger& logger,
                                              bool& valid) {
        using namespace threedgut::fiber;

        constexpr uint32_t kBlockSize = 256;
        const uint64_t queueHandle    = reinterpret_cast<uint64_t>(stream);
        const int numItems            = static_cast<int>(numFibers);
        const uint32_t numBlocks      = div_round_up<uint32_t>(numFibers, kBlockSize);
        valid                         = false;

        CHECK_STATUS_RETURN(fiberValidationFlag.enlarge(sizeof(uint32_t), queueHandle, logger));
        CHECK_STATUS_RETURN(fiberDepthUnsortedKeys.enlarge(sizeof(uint32_t) * numFibers, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberDepthSortedKeys.enlarge(sizeof(uint32_t) * numFibers, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberDepthUnsortedGids.enlarge(sizeof(uint32_t) * numFibers, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberDepthSortedGids.enlarge(sizeof(uint32_t) * numFibers, queueHandle, logger));
        CUDA_CHECK_RETURN(cudaMemsetAsync(fiberValidationFlag.data(), 0, sizeof(uint32_t), stream), logger);

        fiberCachedFiberDepthKeysKernel<<<numBlocks, kBlockSize, 0, stream>>>(
            numFibers,
            static_cast<const ParticleDensity*>(fiberCompressedDensity.data()),
            sensorWorldPosition,
            sensorViewMatrix,
            static_cast<uint32_t*>(fiberDepthUnsortedKeys.data()),
            static_cast<uint32_t*>(fiberDepthUnsortedGids.data()));
        CUDA_CHECK_STREAM_RETURN(stream, logger);

        size_t tempBytes = 0;
        CUDA_CHECK_RETURN(
            cub::DeviceRadixSort::SortPairs(nullptr,
                                            tempBytes,
                                            static_cast<const uint32_t*>(fiberDepthUnsortedKeys.data()),
                                            static_cast<uint32_t*>(fiberDepthSortedKeys.data()),
                                            static_cast<const uint32_t*>(fiberDepthUnsortedGids.data()),
                                            static_cast<uint32_t*>(fiberDepthSortedGids.data()),
                                            numItems, 0, 32, stream),
            logger);
        CHECK_STATUS_RETURN(fiberSortWorkingBuffer.enlarge(tempBytes, queueHandle, logger));
        tempBytes = fiberSortWorkingBuffer.size();
        CUDA_CHECK_RETURN(
            cub::DeviceRadixSort::SortPairs(fiberSortWorkingBuffer.data(),
                                            tempBytes,
                                            static_cast<const uint32_t*>(fiberDepthUnsortedKeys.data()),
                                            static_cast<uint32_t*>(fiberDepthSortedKeys.data()),
                                            static_cast<const uint32_t*>(fiberDepthUnsortedGids.data()),
                                            static_cast<uint32_t*>(fiberDepthSortedGids.data()),
                                            numItems, 0, 32, stream),
            logger);

        fiberCachedFiberTieCheckKernel<<<numBlocks, kBlockSize, 0, stream>>>(
            numFibers,
            static_cast<const uint32_t*>(fiberDepthSortedKeys.data()),
            static_cast<const uint32_t*>(fiberDepthSortedGids.data()),
            static_cast<const uint32_t*>(fiberMultiplicity.data()),
            static_cast<uint32_t*>(fiberValidationFlag.data()));
        CUDA_CHECK_STREAM_RETURN(stream, logger);

        uint32_t violation = 0;
        CUDA_CHECK_RETURN(
            cudaMemcpyAsync(&violation, fiberValidationFlag.data(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            logger);
        CUDA_CHECK_RETURN(cudaStreamSynchronize(stream), logger);
        valid = (violation == 0u);
        return Status();
    }

    // Hash every particle and reduce a 128-bit multiset digest for cache
    // validation. The per-particle hashes are reused if the cache misses.
    inline Status runFiberHashAndDigest(uint32_t numParticles,
                                        const void* densityPtr,
                                        const void* featuresPtr,
                                        uint32_t activeFeatureElems,
                                        uint32_t featureRowStride,
                                        uint64_t digestOut[2],
                                        cudaStream_t stream,
                                        const Logger& logger) {
        using namespace threedgut::fiber;

        constexpr uint32_t kBlockSize = 256;
        const uint64_t queueHandle    = reinterpret_cast<uint64_t>(stream);
        const uint32_t numBlocks      = div_round_up<uint32_t>(numParticles, kBlockSize);
        const auto* densityCuda       = static_cast<const ParticleDensity*>(densityPtr);
        const auto* featuresCuda      = static_cast<const FiberFeatureElem*>(featuresPtr);

        CHECK_STATUS_RETURN(fiberUnsortedHashes.enlarge(sizeof(uint64_t) * numParticles, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberUnsortedIndices.enlarge(sizeof(uint32_t) * numParticles, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberDigest.enlarge(2 * sizeof(uint64_t), queueHandle, logger));
        CUDA_CHECK_RETURN(cudaMemsetAsync(fiberDigest.data(), 0, 2 * sizeof(uint64_t), stream), logger);

        fiberHashAndInitIndicesKernel<<<numBlocks, kBlockSize, 0, stream>>>(
            numParticles, densityCuda, featuresCuda, activeFeatureElems, featureRowStride,
            static_cast<uint64_t*>(fiberUnsortedHashes.data()),
            static_cast<uint32_t*>(fiberUnsortedIndices.data()));
        CUDA_CHECK_STREAM_RETURN(stream, logger);
        fiberDigestKernel<<<numBlocks, kBlockSize, 0, stream>>>(
            numParticles,
            static_cast<const uint64_t*>(fiberUnsortedHashes.data()),
            static_cast<unsigned long long*>(fiberDigest.data()));
        CUDA_CHECK_STREAM_RETURN(stream, logger);

        CUDA_CHECK_RETURN(
            cudaMemcpyAsync(digestOut, fiberDigest.data(), 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream),
            logger);
        CUDA_CHECK_RETURN(cudaStreamSynchronize(stream), logger);
        return Status();
    }

    // Resolve camera-dependent depth ties among base groups, then build final
    // representative mappings and gather compressed density/features. Shared by
    // full content rebuilds and fast camera-only re-splits.
    inline Status runFiberFinalizeGroups(uint32_t numParticles,
                                         uint32_t numGroups,
                                         const void* densityPtr,
                                         const void* featuresPtr,
                                         uint32_t featureRowStride,
                                         const tcnn::vec3& sensorWorldPosition,
                                         const tcnn::mat4x3& sensorViewMatrix,
                                         cudaStream_t stream,
                                         const Logger& logger,
                                         FiberDedupResult& result) {
        using namespace threedgut::fiber;

        constexpr uint32_t kBlockSize = 256;
        const uint64_t queueHandle    = reinterpret_cast<uint64_t>(stream);
        const uint32_t numBlocks      = div_round_up<uint32_t>(numParticles, kBlockSize);
        const uint32_t groupBlocks    = div_round_up<uint32_t>(numGroups, kBlockSize);
        const auto* densityCuda       = static_cast<const ParticleDensity*>(densityPtr);
        const auto* featuresCuda      = static_cast<const FiberFeatureElem*>(featuresPtr);

        CHECK_STATUS_RETURN(fiberGroupTiedFlags.enlarge(sizeof(uint32_t) * numGroups, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberDepthUnsortedKeys.enlarge(sizeof(uint32_t) * numGroups, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberDepthSortedKeys.enlarge(sizeof(uint32_t) * numGroups, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberDepthUnsortedGids.enlarge(sizeof(uint32_t) * numGroups, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberDepthSortedGids.enlarge(sizeof(uint32_t) * numGroups, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberRepFlags.enlarge(sizeof(uint32_t) * numParticles, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberRepPrefix.enlarge(sizeof(uint32_t) * numParticles, queueHandle, logger));

        CUDA_CHECK_RETURN(cudaMemsetAsync(fiberGroupTiedFlags.data(), 0, sizeof(uint32_t) * numGroups, stream), logger);
        fiberComputeGroupDepthKeysKernel<<<groupBlocks, kBlockSize, 0, stream>>>(
            numGroups,
            static_cast<const uint32_t*>(fiberGroupRepOrig.data()),
            densityCuda,
            sensorWorldPosition,
            sensorViewMatrix,
            static_cast<uint32_t*>(fiberDepthUnsortedKeys.data()),
            static_cast<uint32_t*>(fiberDepthUnsortedGids.data()));
        CUDA_CHECK_STREAM_RETURN(stream, logger);

        size_t depthSortTempBytes = 0;
        CUDA_CHECK_RETURN(cub::DeviceRadixSort::SortPairs(nullptr,
                                                          depthSortTempBytes,
                                                          static_cast<const uint32_t*>(fiberDepthUnsortedKeys.data()),
                                                          static_cast<uint32_t*>(fiberDepthSortedKeys.data()),
                                                          static_cast<const uint32_t*>(fiberDepthUnsortedGids.data()),
                                                          static_cast<uint32_t*>(fiberDepthSortedGids.data()),
                                                          static_cast<int>(numGroups), 0, 32, stream),
                          logger);
        CHECK_STATUS_RETURN(fiberSortWorkingBuffer.enlarge(depthSortTempBytes, queueHandle, logger));
        {
            size_t tempBytes = fiberSortWorkingBuffer.size();
            CUDA_CHECK_RETURN(
                cub::DeviceRadixSort::SortPairs(fiberSortWorkingBuffer.data(), tempBytes,
                                                static_cast<const uint32_t*>(fiberDepthUnsortedKeys.data()),
                                                static_cast<uint32_t*>(fiberDepthSortedKeys.data()),
                                                static_cast<const uint32_t*>(fiberDepthUnsortedGids.data()),
                                                static_cast<uint32_t*>(fiberDepthSortedGids.data()),
                                                static_cast<int>(numGroups), 0, 32, stream),
                logger);
        }
        fiberMarkTiedGroupsKernel<<<groupBlocks, kBlockSize, 0, stream>>>(
            numGroups,
            static_cast<const uint32_t*>(fiberDepthSortedKeys.data()),
            static_cast<const uint32_t*>(fiberDepthSortedGids.data()),
            static_cast<uint32_t*>(fiberGroupTiedFlags.data()));
        CUDA_CHECK_STREAM_RETURN(stream, logger);

        // Representatives of final fibers ordered by original particle index
        // (preserves baseline stable-radix tie order for split/tied groups).
        fiberBuildRepFlagsKernel<<<numBlocks, kBlockSize, 0, stream>>>(
            numParticles,
            static_cast<const uint32_t*>(fiberGroupPrefix.data()),
            static_cast<const uint32_t*>(fiberSortedIndices.data()),
            static_cast<const uint32_t*>(fiberGroupRepOrig.data()),
            static_cast<const uint32_t*>(fiberGroupTiedFlags.data()),
            static_cast<uint32_t*>(fiberRepFlags.data()));
        CUDA_CHECK_STREAM_RETURN(stream, logger);

        size_t scanTempBytes = 0;
        CUDA_CHECK_RETURN(cub::DeviceScan::InclusiveSum(nullptr,
                                                        scanTempBytes,
                                                        static_cast<const uint32_t*>(fiberRepFlags.data()),
                                                        static_cast<uint32_t*>(fiberRepPrefix.data()),
                                                        static_cast<int>(numParticles), stream),
                          logger);
        CHECK_STATUS_RETURN(fiberScanWorkingBuffer.enlarge(scanTempBytes, queueHandle, logger));
        {
            size_t tempBytes = fiberScanWorkingBuffer.size();
            CUDA_CHECK_RETURN(cub::DeviceScan::InclusiveSum(fiberScanWorkingBuffer.data(), tempBytes,
                                                            static_cast<const uint32_t*>(fiberRepFlags.data()),
                                                            static_cast<uint32_t*>(fiberRepPrefix.data()),
                                                            static_cast<int>(numParticles), stream),
                              logger);
        }

        uint32_t numRepresentatives = 0;
        CUDA_CHECK_RETURN(cudaMemcpyAsync(&numRepresentatives,
                                          static_cast<const uint32_t*>(fiberRepPrefix.data()) + numParticles - 1u,
                                          sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
                          logger);
        CUDA_CHECK_RETURN(cudaStreamSynchronize(stream), logger);
        result.numRepresentatives = numRepresentatives;

        const size_t featureElemBytes = sizeof(uint32_t);
        CHECK_STATUS_RETURN(fiberOrigToFiber.enlarge(sizeof(uint32_t) * numParticles, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberToOrig.enlarge(sizeof(uint32_t) * numRepresentatives, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberMultiplicity.enlarge(sizeof(uint32_t) * numRepresentatives, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberCompressedDensity.enlarge(sizeof(ParticleDensity) * numRepresentatives, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberCompressedFeatures.enlarge(featureElemBytes * featureRowStride * numRepresentatives, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberCompressedVisibility.enlarge(sizeof(int) * numRepresentatives, queueHandle, logger));

        fiberBuildFinalMappingKernel<<<numBlocks, kBlockSize, 0, stream>>>(
            numParticles,
            static_cast<const uint32_t*>(fiberGroupPrefix.data()),
            static_cast<const uint32_t*>(fiberSortedIndices.data()),
            static_cast<const uint32_t*>(fiberGroupRepOrig.data()),
            static_cast<const uint32_t*>(fiberGroupTiedFlags.data()),
            static_cast<const uint32_t*>(fiberGroupMultiplicity.data()),
            static_cast<const uint32_t*>(fiberRepPrefix.data()),
            static_cast<uint32_t*>(fiberOrigToFiber.data()),
            static_cast<uint32_t*>(fiberToOrig.data()),
            static_cast<uint32_t*>(fiberMultiplicity.data()));
        CUDA_CHECK_STREAM_RETURN(stream, logger);

        const uint32_t repBlocks = div_round_up<uint32_t>(numRepresentatives, kBlockSize);
        fiberGatherDensityKernel<<<repBlocks, kBlockSize, 0, stream>>>(
            numRepresentatives, densityCuda,
            static_cast<const uint32_t*>(fiberToOrig.data()),
            static_cast<ParticleDensity*>(fiberCompressedDensity.data()));
        CUDA_CHECK_STREAM_RETURN(stream, logger);

        const size_t totalFeatureElems = static_cast<size_t>(numRepresentatives) * featureRowStride;
        if (totalFeatureElems > 0) {
            const uint32_t featureBlocks = static_cast<uint32_t>(div_round_up<size_t>(totalFeatureElems, kBlockSize));
            fiberGatherFeaturesKernel<<<featureBlocks, kBlockSize, 0, stream>>>(
                totalFeatureElems, featureRowStride, featuresCuda,
                static_cast<const uint32_t*>(fiberToOrig.data()),
                static_cast<FiberFeatureElem*>(fiberCompressedFeatures.data()));
            CUDA_CHECK_STREAM_RETURN(stream, logger);
        }

        result.densityPtr      = fiberCompressedDensity.data();
        result.featuresPtr     = fiberCompressedFeatures.data();
        result.multiplicityPtr = static_cast<const uint32_t*>(fiberMultiplicity.data());
        result.origToFiberPtr  = static_cast<const uint32_t*>(fiberOrigToFiber.data());
        result.visibilityPtr   = static_cast<int*>(fiberCompressedVisibility.data());
        return Status();
    }

    // Camera change path: content digest and camera-independent base groups are
    // unchanged; only depth ties and the final representative table need rebuild.
    inline Status runFiberDedupFromBaseGroups(uint32_t numParticles,
                                              const void* densityPtr,
                                              const void* featuresPtr,
                                              uint32_t featureRowStride,
                                              const tcnn::vec3& sensorWorldPosition,
                                              const tcnn::mat4x3& sensorViewMatrix,
                                              cudaStream_t stream,
                                              const Logger& logger,
                                              FiberDedupResult& result) {
        if (!fiberBaseGroupsValid || fiberBaseNumGroups == 0u || fiberBaseNumGroups >= numParticles) {
            RETURN_ERROR(logger, ErrorCode::BadInput, "[GUTRenderer] cannot rebuild fibers from invalid base group table.");
        }
        return runFiberFinalizeGroups(numParticles,
                                      fiberBaseNumGroups,
                                      densityPtr,
                                      featuresPtr,
                                      featureRowStride,
                                      sensorWorldPosition,
                                      sensorViewMatrix,
                                      stream,
                                      logger,
                                      result);
    }

    inline Status runFiberDedup(uint32_t numParticles,
                                const void* densityPtr,
                                const void* featuresPtr,
                                uint32_t activeFeatureElems,
                                uint32_t featureRowStride,
                                const tcnn::vec3& sensorWorldPosition,
                                const tcnn::mat4x3& sensorViewMatrix,
                                cudaStream_t stream,
                                const Logger& logger,
                                FiberDedupResult& result) {
        using namespace threedgut::fiber;

        constexpr uint32_t kBlockSize = 256;
        const uint64_t queueHandle    = reinterpret_cast<uint64_t>(stream);
        const int numItems            = static_cast<int>(numParticles);
        const uint32_t numBlocks      = div_round_up<uint32_t>(numParticles, kBlockSize);
        const auto* densityCuda       = static_cast<const ParticleDensity*>(densityPtr);
        const auto* featuresCuda      = static_cast<const FiberFeatureElem*>(featuresPtr);

        fiberBaseGroupsValid = false;
        fiberBaseNumGroups   = 0u;

        CHECK_STATUS_RETURN(fiberSortedHashes.enlarge(sizeof(uint64_t) * numParticles, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberSortedIndices.enlarge(sizeof(uint32_t) * numParticles, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberGroupStartFlags.enlarge(sizeof(uint32_t) * numParticles, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberGroupPrefix.enlarge(sizeof(uint32_t) * numParticles, queueHandle, logger));

        // Query CUB temporary storage for the hash sort and prefix scan.
        size_t hashSortTempBytes = 0;
        size_t scanTempBytes     = 0;
        CUDA_CHECK_RETURN(
            cub::DeviceRadixSort::SortPairs(nullptr,
                                            hashSortTempBytes,
                                            static_cast<const uint64_t*>(fiberUnsortedHashes.data()),
                                            static_cast<uint64_t*>(fiberSortedHashes.data()),
                                            static_cast<const uint32_t*>(fiberUnsortedIndices.data()),
                                            static_cast<uint32_t*>(fiberSortedIndices.data()),
                                            numItems, 0, 64, stream),
            logger);
        CUDA_CHECK_RETURN(
            cub::DeviceScan::InclusiveSum(nullptr,
                                          scanTempBytes,
                                          static_cast<const uint32_t*>(fiberGroupStartFlags.data()),
                                          static_cast<uint32_t*>(fiberGroupPrefix.data()),
                                          numItems, stream),
            logger);
        CHECK_STATUS_RETURN(fiberSortWorkingBuffer.enlarge(hashSortTempBytes, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberScanWorkingBuffer.enlarge(scanTempBytes, queueHandle, logger));

        // 1. Sort (hash, original index) pairs with CUB radix sort.
        {
            size_t tempBytes = fiberSortWorkingBuffer.size();
            CUDA_CHECK_RETURN(
                cub::DeviceRadixSort::SortPairs(fiberSortWorkingBuffer.data(), tempBytes,
                                                static_cast<const uint64_t*>(fiberUnsortedHashes.data()),
                                                static_cast<uint64_t*>(fiberSortedHashes.data()),
                                                static_cast<const uint32_t*>(fiberUnsortedIndices.data()),
                                                static_cast<uint32_t*>(fiberSortedIndices.data()),
                                                numItems, 0, 64, stream),
                logger);
        }

        // 2. Mark exact-key group starts (hash collisions fail full key
        //    equality and simply stay split). Non-finite particles are always
        //    starts.
        fiberMarkGroupStartsKernel<<<numBlocks, kBlockSize, 0, stream>>>(
            numParticles,
            static_cast<const uint64_t*>(fiberSortedHashes.data()),
            static_cast<const uint32_t*>(fiberSortedIndices.data()),
            densityCuda, featuresCuda, activeFeatureElems, featureRowStride,
            static_cast<uint32_t*>(fiberGroupStartFlags.data()));
        CUDA_CHECK_STREAM_RETURN(stream, logger);

        // 3. Exclusive group IDs in hash-sorted order == inclusive prefix - 1.
        {
            size_t tempBytes = fiberScanWorkingBuffer.size();
            CUDA_CHECK_RETURN(
                cub::DeviceScan::InclusiveSum(fiberScanWorkingBuffer.data(), tempBytes,
                                              static_cast<const uint32_t*>(fiberGroupStartFlags.data()),
                                              static_cast<uint32_t*>(fiberGroupPrefix.data()),
                                              numItems, stream),
                logger);
        }

        // 4. Early exit for scenes with no duplicates: only the group count is
        //    needed, and no split/rep/gather work is required.
        uint32_t numGroups = 0;
        CUDA_CHECK_RETURN(
            cudaMemcpyAsync(&numGroups,
                            static_cast<const uint32_t*>(fiberGroupPrefix.data()) + numParticles - 1,
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            logger);
        CUDA_CHECK_RETURN(cudaStreamSynchronize(stream), logger);
        if (numGroups == numParticles) {
            result.numRepresentatives = numParticles;
            return Status();
        }

        CHECK_STATUS_RETURN(fiberGroupRepOrig.enlarge(sizeof(uint32_t) * numParticles, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberGroupTiedFlags.enlarge(sizeof(uint32_t) * numParticles, queueHandle, logger));
        CHECK_STATUS_RETURN(fiberGroupMultiplicity.enlarge(sizeof(uint32_t) * numParticles, queueHandle, logger));

        // 5. Collect per-exact-group info and member counts.
        fiberFillGroupInfoKernel<<<numBlocks, kBlockSize, 0, stream>>>(
            numParticles,
            static_cast<const uint32_t*>(fiberGroupPrefix.data()),
            static_cast<const uint32_t*>(fiberSortedIndices.data()),
            static_cast<uint32_t*>(fiberGroupRepOrig.data()),
            static_cast<uint32_t*>(fiberGroupTiedFlags.data()),
            static_cast<uint32_t*>(fiberGroupMultiplicity.data()));
        CUDA_CHECK_STREAM_RETURN(stream, logger);
        fiberCountGroupMembersKernel<<<numBlocks, kBlockSize, 0, stream>>>(
            numParticles,
            static_cast<const uint32_t*>(fiberGroupPrefix.data()),
            static_cast<uint32_t*>(fiberGroupMultiplicity.data()));
        CUDA_CHECK_STREAM_RETURN(stream, logger);

        // 6. Resolve depth ties per group and gather final compressed buffers.
        CHECK_STATUS_RETURN(runFiberFinalizeGroups(numParticles,
                                                   numGroups,
                                                   densityPtr,
                                                   featuresPtr,
                                                   featureRowStride,
                                                   sensorWorldPosition,
                                                   sensorViewMatrix,
                                                   stream,
                                                   logger,
                                                   result));
        fiberBaseNumGroups   = numGroups;
        fiberBaseGroupsValid = true;
        return Status();
    }
#endif // GAUSSIAN_FIBER_REUSE
};

threedgut::GUTRenderer::GUTRenderer(const nlohmann::json& config, const Logger& logger)
    : m_logger(logger) {
}

threedgut::GUTRenderer::~GUTRenderer() {
}

threedgut::Status threedgut::GUTRenderer::validateForwardStream(int cudaDeviceIndex,
                                                                cudaStream_t cudaStream,
                                                                bool fiberReuse) {
#if GAUSSIAN_FIBER_REUSE
    if (fiberReuse && m_fiberContext &&
        (m_fiberContext->cudaStream != cudaStream || m_fiberContext->cudaDeviceIndex != cudaDeviceIndex)) {
        RETURN_ERROR(m_logger, ErrorCode::BadInput,
                     "[GUTRenderer] cannot render forward, invalid fiber forward context on device %d (cached %d), cudaStream = %p.",
                     cudaDeviceIndex, m_fiberContext->cudaDeviceIndex, cudaStream);
    }
#else
    (void)cudaDeviceIndex;
    (void)cudaStream;
    (void)fiberReuse;
#endif
    return Status();
}

threedgut::Status threedgut::GUTRenderer::validateBackwardStream(int cudaDeviceIndex, cudaStream_t cudaStream) {
    if (!m_forwardContext ||
        (m_forwardContext->cudaStream != cudaStream) ||
        (m_forwardContext->cudaDeviceIndex != cudaDeviceIndex)) {
        RETURN_ERROR(m_logger, ErrorCode::BadInput,
                     "[GUTRenderer] cannot render backward, invalid forward context on device %d, cudaStream = %p.",
                     cudaDeviceIndex, cudaStream);
    }
    return Status();
}

threedgut::Status threedgut::GUTRenderer::renderForward(const RenderParameters& params,
                                                        const vec3* sensorRayOriginCudaPtr,
                                                        const vec3* sensorRayDirectionCudaPtr,
                                                        float* worldHitCountCudaPtr,
                                                        float* worldHitDistanceCudaPtr,
                                                        TFeatureDensityElem* featureDensityCudaPtr,
                                                        int* particlesVisibilityCudaPtr,
                                                        Parameters& parameters,
                                                        int cudaDeviceIndex,
                                                        cudaStream_t cudaStream,
                                                        bool fiberReuse,
                                                        bool fiberInputsSame) {

    GutRenderForwardContext* forwardContext = nullptr;
#if GAUSSIAN_FIBER_REUSE
    if (fiberReuse) {
        if (!m_fiberContext) {
            m_fiberContext = std::make_unique<GutRenderForwardContext>(cudaStream, cudaDeviceIndex);
        } else if (m_fiberContext->cudaStream != cudaStream || m_fiberContext->cudaDeviceIndex != cudaDeviceIndex) {
            RETURN_ERROR(m_logger, ErrorCode::BadInput,
                         "[GUTRenderer] cannot render forward, invalid fiber forward context on device %d (cached %d), cudaStream = %p.",
                         cudaDeviceIndex, m_fiberContext->cudaDeviceIndex, cudaStream);
        }
        forwardContext = m_fiberContext.get();
    } else
#endif
    {
        if (!m_forwardContext) {
            m_forwardContext = std::make_unique<GutRenderForwardContext>(cudaStream, cudaDeviceIndex);
        } else {
            // The baseline path historically accepts calls switching CUDA streams
            // (and devices) between synchronized forwards; buffers are reused on
            // the caller-provided stream.
            m_forwardContext->cudaStream      = cudaStream;
            m_forwardContext->cudaDeviceIndex = cudaDeviceIndex;
        }
        forwardContext = m_forwardContext.get();
    }
    auto& ctx = *forwardContext;

    DeviceLaunchesLogger deviceLaunchesLogger(m_logger, cudaDeviceIndex, reinterpret_cast<uint64_t>(cudaStream));
    deviceLaunchesLogger.push("render");

    const uvec2 tileGrid{
        div_round_up<uint32_t>(params.resolution.x, GUTParameters::Tiling::BlockX),
        div_round_up<uint32_t>(params.resolution.y, GUTParameters::Tiling::BlockY),
    };
    const uint32_t numParticles = parameters.values.numParticles;

    // NOTE: to properly support rolling shutter camera, we need to interpolate sensor pose in the kernel
    const TSensorPose sensorPose    = interpolatedSensorPose(params.sensorState.startPose, params.sensorState.endPose, 0.5f); // Transform from world to sensor space
    const TSensorPose sensorPoseInv = sensorPoseInverse(sensorPose);                                                          // Transform from sensor to world space

    uint32_t pipelineParticles             = numParticles;
    int* projectVisibilityPtr              = particlesVisibilityCudaPtr;
    const uint64_t* kernelParameterHandles = parameters.m_dptrParametersBuffer;
    bool reusePipeline                     = false;
#if GAUSSIAN_FIBER_REUSE
    bool fiberCompressed                = false;
    const uint32_t* fiberOrigToFiberPtr = nullptr;
    int* fiberVisibilityTempPtr         = nullptr;

    const uint32_t featureRowStride = parameters.featureRowStride;
    constexpr uint32_t expectedFeatureStride =
        static_cast<uint32_t>(model_ExternalParams::RadianceMaxNumSphCoefficients * 3);
    uint32_t activeFeatureElems = 0;
    {
        const int degree = parameters.values.radianceSphDegree;
        if (degree >= 0) {
            activeFeatureElems = static_cast<uint32_t>(3 * (degree + 1) * (degree + 1));
        }
    }
    constexpr bool fiberBuildSupported =
        (model_ExternalParams::FeatureTransformType == 0) &&
        !PARTICLE_FEATURE_HALF &&
        !FEATURE_OUTPUT_HALF &&
        !FINE_GRAINED_LOAD_BALANCING &&
        (GAUSSIAN_K_BUFFER_SIZE == 0);
    const bool fiberEligible = fiberReuse &&
                               fiberBuildSupported &&
                               (numParticles > 1) &&
                               (featureRowStride == expectedFeatureStride) &&
                               (activeFeatureElems > 0) &&
                               (activeFeatureElems <= featureRowStride);

    bool fiberEnabled                = false;
    bool fiberCacheHit               = false;
    uint32_t fiberNumRepresentatives = numParticles;

    if (fiberEligible) {
        fiberEnabled = true;

        const bool uniqueShortcut = fiberInputsSame && ctx.fiberUniqueSkipRemaining > 0u && ctx.fiberCacheValid &&
                                    ctx.fiberCacheNumRepresentatives == numParticles && ctx.fiberCacheNumInput == numParticles &&
                                    ctx.fiberCacheActiveFeatureElems == activeFeatureElems;
        if (uniqueShortcut) {
            --ctx.fiberUniqueSkipRemaining;
            fiberCacheHit           = true;
            fiberNumRepresentatives = numParticles;
        } else {
            uint64_t digest[2] = {0u, 0u};
            CHECK_STATUS_RETURN(ctx.runFiberHashAndDigest(numParticles,
                                                          parameters.parameters.dptrDensityParameters,
                                                          parameters.parameters.dptrRadianceParameters,
                                                          activeFeatureElems,
                                                          featureRowStride,
                                                          digest,
                                                          cudaStream,
                                                          m_logger));

            bool metadataMatch = ctx.fiberCacheValid &&
                                 ctx.fiberCacheNumInput == numParticles &&
                                 ctx.fiberCacheActiveFeatureElems == activeFeatureElems &&
                                 ctx.fiberCacheDigest[0] == digest[0] &&
                                 ctx.fiberCacheDigest[1] == digest[1];
            if (metadataMatch && ctx.fiberCacheNumRepresentatives < numParticles) {
                const uint32_t cachedR = ctx.fiberCacheNumRepresentatives;
                metadataMatch =
                    ctx.fiberCompressedDensity.size() >= sizeof(ParticleDensity) * cachedR &&
                    ctx.fiberCompressedFeatures.size() >= sizeof(uint32_t) * featureRowStride * cachedR &&
                    ctx.fiberMultiplicity.size() >= sizeof(uint32_t) * cachedR &&
                    ctx.fiberOrigToFiber.size() >= sizeof(uint32_t) * numParticles &&
                    ctx.fiberCompressedVisibility.size() >= sizeof(int) * cachedR;
            }

            bool usedCache = false;
            if (metadataMatch) {
                bool cameraOk = true;
                if (!ctx.fiberCachePoseValid || !GutRenderForwardContext::sensorPoseBitwiseEqual(ctx.fiberCachePose, sensorPose)) {
                    if (ctx.fiberCacheNumRepresentatives < numParticles) {
                        bool valid = false;
                        CHECK_STATUS_RETURN(ctx.validateFiberCacheForCamera(ctx.fiberCacheNumRepresentatives,
                                                                            sensorPoseInv.slice<0, 3>(),
                                                                            sensorPoseToMat(sensorPose),
                                                                            cudaStream,
                                                                            m_logger,
                                                                            valid));
                        cameraOk = valid;
                    }
                    if (cameraOk) {
                        ctx.fiberCachePose      = sensorPose;
                        ctx.fiberCachePoseValid = true;
                    }
                }
                if (cameraOk) {
                    usedCache               = true;
                    fiberCacheHit           = true;
                    fiberNumRepresentatives = ctx.fiberCacheNumRepresentatives;
                    if (fiberNumRepresentatives < numParticles) {
                        fiberCompressed        = true;
                        pipelineParticles      = fiberNumRepresentatives;
                        fiberOrigToFiberPtr    = static_cast<const uint32_t*>(ctx.fiberOrigToFiber.data());
                        fiberVisibilityTempPtr = static_cast<int*>(ctx.fiberCompressedVisibility.data());
                    }
                }
            }

            if (!usedCache) {
                // The recompute path overwrites the shared fiber buffers.
                ctx.fiberCacheValid = false;
                GutRenderForwardContext::FiberDedupResult dedupResult;
                if (metadataMatch && ctx.fiberBaseGroupsValid) {
                    CHECK_STATUS_RETURN(ctx.runFiberDedupFromBaseGroups(numParticles,
                                                                        parameters.parameters.dptrDensityParameters,
                                                                        parameters.parameters.dptrRadianceParameters,
                                                                        featureRowStride,
                                                                        sensorPoseInv.slice<0, 3>(),
                                                                        sensorPoseToMat(sensorPose),
                                                                        cudaStream,
                                                                        m_logger,
                                                                        dedupResult));
                } else {
                    CHECK_STATUS_RETURN(ctx.runFiberDedup(numParticles,
                                                          parameters.parameters.dptrDensityParameters,
                                                          parameters.parameters.dptrRadianceParameters,
                                                          activeFeatureElems,
                                                          featureRowStride,
                                                          sensorPoseInv.slice<0, 3>(),
                                                          sensorPoseToMat(sensorPose),
                                                          cudaStream,
                                                          m_logger,
                                                          dedupResult));
                }
                fiberNumRepresentatives = dedupResult.numRepresentatives;
                if (fiberNumRepresentatives < numParticles) {
                    fiberCompressed                             = true;
                    pipelineParticles                           = fiberNumRepresentatives;
                    fiberOrigToFiberPtr                         = dedupResult.origToFiberPtr;
                    fiberVisibilityTempPtr                      = dedupResult.visibilityPtr;
                    auto compressedParameters                   = parameters.parameters;
                    compressedParameters.dptrDensityParameters  = const_cast<void*>(dedupResult.densityPtr);
                    compressedParameters.dptrRadianceParameters = const_cast<void*>(dedupResult.featuresPtr);
                    compressedParameters.dptrFiberMultiplicity  = const_cast<uint32_t*>(dedupResult.multiplicityPtr);
                    CHECK_STATUS_RETURN(ctx.fiberCompressedParameters.enlarge(
                        sizeof(compressedParameters), reinterpret_cast<uint64_t>(cudaStream), m_logger));
                    CHECK_STATUS_RETURN(ctx.fiberCompressedParameters.setFromHost(
                        &compressedParameters, sizeof(compressedParameters), reinterpret_cast<uint64_t>(cudaStream), m_logger));
                }
                ctx.fiberCacheValid              = true;
                ctx.fiberCacheDigest[0]          = digest[0];
                ctx.fiberCacheDigest[1]          = digest[1];
                ctx.fiberCacheNumRepresentatives = fiberNumRepresentatives;
                ctx.fiberCacheNumInput           = numParticles;
                ctx.fiberCacheActiveFeatureElems = activeFeatureElems;
                ctx.fiberCachePose               = sensorPose;
                ctx.fiberCachePoseValid          = true;
            }

            if (fiberCompressed) {
                kernelParameterHandles = reinterpret_cast<const uint64_t*>(ctx.fiberCompressedParameters.data());
                projectVisibilityPtr   = fiberVisibilityTempPtr;
                reusePipeline          = ctx.pipelineCacheMatches(params, numParticles, activeFeatureElems, featureRowStride, fiberNumRepresentatives);
            }
            ctx.fiberUniqueSkipRemaining = (fiberNumRepresentatives == numParticles) ? GutRenderForwardContext::kUniqueRecheckInterval : 0u;
        }
    }

    if (!fiberEligible) {
        ctx.fiberUniqueSkipRemaining = 0u;
    }

    m_lastFiberStats = {fiberEnabled ? 1u : 0u,
                        fiberCacheHit ? 1u : 0u,
                        numParticles,
                        fiberNumRepresentatives};
#else
    (void)fiberReuse;
    (void)fiberInputsSame;
    m_lastFiberStats = {0u, 0u, numParticles, numParticles};
#endif

#if GAUSSIAN_FIBER_REUSE
    if (!reusePipeline) {
        ctx.pipelineCacheValid = false;
    }
#endif

    if (!reusePipeline) {
        CHECK_STATUS_RETURN(ctx.updateParticlesWorkingBuffers(pipelineParticles, cudaStream, m_logger));
        if (!/*m_settings.perRayFeatures*/ TGUTRendererParams::PerRayParticleFeatures) {
            CHECK_STATUS_RETURN(
                ctx.updateParticlesFeaturesBuffer(pipelineParticles * featuresDim(), cudaStream, m_logger));
        }
    }

    if (!reusePipeline) {
        const auto projectProfile = DeviceLaunchesLogger::ScopePush{deviceLaunchesLogger, "render::project"};
        ::projectOnTiles<<<div_round_up(pipelineParticles, GUTParameters::Tiling::BlockSize), GUTParameters::Tiling::BlockSize, 0, cudaStream>>>(
            tileGrid,
            pipelineParticles,
            params.resolution,
            params.sensorModel,
            // NOTE : the sensor world position is an approximated position for preprocessing gaussian colors
            /*sensorWorldPosition=*/sensorPoseInverse(sensorPose).slice<0, 3>(),
            // NOTE : this sensor to world transform is used to estimate the Z-depth of the particles
            sensorPoseToMat(sensorPose) /** tcnn::mat4(params.objectToWorldTransform)*/,
            params.sensorState,
            (uint32_t*)ctx.particlesTilesCount.data(),
            (tcnn::vec2*)ctx.particlesProjectedPosition.data(),
            (tcnn::vec4*)ctx.particlesProjectedConicOpacity.data(),
            (tcnn::vec2*)ctx.particlesProjectedExtent.data(),
            (float*)ctx.particlesGlobalDepth.data(),
            (float*)ctx.particlesPrecomputedFeatures.data(),
            projectVisibilityPtr,
            kernelParameterHandles);
        CUDA_CHECK_STREAM_RETURN(cudaStream, m_logger);
    }
#if GAUSSIAN_FIBER_REUSE
    if (fiberCompressed) {
        const uint32_t scatterBlocks = div_round_up<uint32_t>(numParticles, 256u);
        ::threedgut::fiber::fiberScatterVisibilityKernel<<<scatterBlocks, 256u, 0, cudaStream>>>(
            numParticles,
            fiberVisibilityTempPtr,
            fiberOrigToFiberPtr,
            particlesVisibilityCudaPtr);
        CUDA_CHECK_STREAM_RETURN(cudaStream, m_logger);
    }
#endif

    if (!reusePipeline) {
        deviceLaunchesLogger.push("render::prepare-expand");

        // inplace cumulative sum over list of number of intersected tiles per particles
        size_t scanningWorkingBufferSize = ctx.scanningWorkingBuffer.size();
        // TODO : check if using not inplace version has perf benefits
        CUDA_CHECK_RETURN(
            cub::DeviceScan::InclusiveSum(
                ctx.scanningWorkingBuffer.data(),
                scanningWorkingBufferSize,
                static_cast<const uint32_t*>(ctx.particlesTilesCount.data()),
                static_cast<uint32_t*>(ctx.particlesTilesOffset.data()),
                pipelineParticles,
                cudaStream),
            m_logger);

        // fetch total number of particle/tile intersections to launch and resize the sorting buffers
        uint32_t numParticleTileIntersections;
        CUDA_CHECK_RETURN(
            cudaMemcpyAsync(&numParticleTileIntersections,
                            static_cast<uint32_t*>(ctx.particlesTilesOffset.data()) + pipelineParticles - 1,
                            sizeof(uint32_t),
                            cudaMemcpyDeviceToHost,
                            cudaStream),
            m_logger);
        cudaStreamSynchronize(cudaStream);

        if (numParticleTileIntersections == 0) {
            return Status();
        }

        // sorting buffers allocation
        CHECK_STATUS_RETURN(
            ctx.updateTileSortingBuffers(tileGrid, numParticleTileIntersections, cudaStream, m_logger));

        deviceLaunchesLogger.pop("render::prepare-expand");

        {
            const auto expandProfile = DeviceLaunchesLogger::ScopePush{deviceLaunchesLogger, "render::expand"};
            ::expandTileProjections<<<div_round_up(pipelineParticles, GUTParameters::Tiling::BlockSize), GUTParameters::Tiling::BlockSize, 0, cudaStream>>>(
                tileGrid,
                pipelineParticles,
                params.resolution,
                params.sensorModel,
                params.sensorState,
                (const uint32_t*)ctx.particlesTilesOffset.data(),
                (const tcnn::vec2*)ctx.particlesProjectedPosition.data(),
                (const tcnn::vec4*)ctx.particlesProjectedConicOpacity.data(),
                (const tcnn::vec2*)ctx.particlesProjectedExtent.data(),
                (const float*)ctx.particlesGlobalDepth.data(),
                kernelParameterHandles,
                (uint64_t*)ctx.unsortedTileDepthKeys.data(),
                (uint32_t*)ctx.unsortedTileParticleIdx.data());
            CUDA_CHECK_STREAM_RETURN(cudaStream, m_logger);
        }

        deviceLaunchesLogger.push("render::sort");

        // Sort complete list of (duplicated) Gaussian indices by keys
        size_t sortingWorkingBufferSize = ctx.sortingWorkingBuffer.size();
        CUDA_CHECK_RETURN(cub::DeviceRadixSort::SortPairs(
                              ctx.sortingWorkingBuffer.data(),
                              sortingWorkingBufferSize,
                              static_cast<const uint64_t*>(ctx.unsortedTileDepthKeys.data()),
                              static_cast<uint64_t*>(ctx.sortedTileDepthKeys.data()),
                              static_cast<const uint32_t*>(ctx.unsortedTileParticleIdx.data()),
                              static_cast<uint32_t*>(ctx.sortedTileParticleIdx.data()),
                              numParticleTileIntersections,
                              0, 32 + higherMsb(tileGrid.x * tileGrid.y), cudaStream),
                          m_logger);

        // Compute the tile range indices in the sorted keys
        linear_kernel(
            computeSortedTileRangeIndices, /*shmem=*/0, cudaStream,
            numParticleTileIntersections,
            static_cast<const uint64_t*>(ctx.sortedTileDepthKeys.data()),
            static_cast<uvec2*>(ctx.sortedTileRangeIndices.data()));
        CUDA_CHECK_STREAM_RETURN(cudaStream, m_logger);

        deviceLaunchesLogger.pop("render::sort");

#if GAUSSIAN_FIBER_REUSE
        if (fiberCompressed) {
            ctx.pipelineCacheValid         = true;
            ctx.pipelineDigest[0]          = ctx.fiberCacheDigest[0];
            ctx.pipelineDigest[1]          = ctx.fiberCacheDigest[1];
            ctx.pipelineNumInput           = numParticles;
            ctx.pipelineActiveFeatureElems = activeFeatureElems;
            ctx.pipelineFeatureRowStride   = featureRowStride;
            ctx.pipelineNumFibers          = fiberNumRepresentatives;
            ctx.pipelineResolution         = params.resolution;
            ctx.pipelineSensorModel        = params.sensorModel;
            ctx.pipelineSensorState        = params.sensorState;
        }
#endif
    }

    {
        const auto renderProfile = DeviceLaunchesLogger::ScopePush{deviceLaunchesLogger, "render::render"};

#if FINE_GRAINED_LOAD_BALANCING
        constexpr uint32_t VirtualTilesPerTile = GUTParameters::Tiling::VirtualTilesPerTile;
        constexpr uint32_t ThreadsPerBlock     = GUTParameters::Tiling::FineGrainedThreadsPerBlock;
        const uint32_t virtual_tiles_total     = tileGrid.x * tileGrid.y * VirtualTilesPerTile;
        ::renderBalanced<<<virtual_tiles_total, ThreadsPerBlock, 0, cudaStream>>>( // ThreadsPerBlock = FineGrainedWarpsPerBlock * WarpSize
            params,
            (const tcnn::uvec2*)ctx.sortedTileRangeIndices.data(),
            (const uint32_t*)ctx.sortedTileParticleIdx.data(),
            (const tcnn::vec3*)sensorRayOriginCudaPtr,
            (const tcnn::vec3*)sensorRayDirectionCudaPtr,
            sensorPoseToMat(sensorPoseInv),
            worldHitCountCudaPtr,
            worldHitDistanceCudaPtr,
            featureDensityCudaPtr,
            (const tcnn::vec2*)ctx.particlesProjectedPosition.data(),
            (const tcnn::vec4*)ctx.particlesProjectedConicOpacity.data(),
            (const float*)ctx.particlesGlobalDepth.data(),
            (const float*)ctx.particlesPrecomputedFeatures.data(),
            kernelParameterHandles,
            tcnn::uvec2{tileGrid.x, tileGrid.y});
#else
        ::render<<<dim3{tileGrid.x, tileGrid.y, 1u}, dim3{GUTParameters::Tiling::BlockX, GUTParameters::Tiling::BlockY, 1u}, 0, cudaStream>>>(
            params, // threedgut::RenderParameters params
            (const tcnn::uvec2*)ctx.sortedTileRangeIndices.data(),
            (const uint32_t*)ctx.sortedTileParticleIdx.data(),
            (const tcnn::vec3*)sensorRayOriginCudaPtr,
            (const tcnn::vec3*)sensorRayDirectionCudaPtr,
            sensorPoseToMat(sensorPoseInv),
            worldHitCountCudaPtr,
            worldHitDistanceCudaPtr,
            featureDensityCudaPtr,
            (const tcnn::vec2*)ctx.particlesProjectedPosition.data(),
            (const tcnn::vec4*)ctx.particlesProjectedConicOpacity.data(),
            (const float*)ctx.particlesGlobalDepth.data(),
            (const float*)ctx.particlesPrecomputedFeatures.data(),
            kernelParameterHandles);
#endif
        CUDA_CHECK_STREAM_RETURN(cudaStream, m_logger);
    }

    return Status();
}

threedgut::Status threedgut::GUTRenderer::renderBackward(const RenderParameters& params,
                                                         const vec3* sensorRayOriginCudaPtr,
                                                         const vec3* sensorRayDirectionCudaPtr,
                                                         const float* worldHitDistanceCudaPtr,
                                                         const float* worldHitDistanceGradientCudaPtr,
                                                         const TFeatureDensityElem* featureDensityCudaPtr,
                                                         const float* featureDensityGradientCudaPtr,
                                                         vec3* worldRayOriginGradientCudaPtr,    // TODO: not implemented yet
                                                         vec3* worldRayDirectionGradientCudaPtr, // TODO: not implemented yet
                                                         Parameters& parameters,
                                                         int cudaDeviceIndex,
                                                         cudaStream_t cudaStream) {

    CHECK_STATUS_RETURN(validateBackwardStream(cudaDeviceIndex, cudaStream));

    DeviceLaunchesLogger deviceLaunchesLogger(m_logger, cudaDeviceIndex, reinterpret_cast<uint64_t>(cudaStream));
    deviceLaunchesLogger.push("render-backward");

    const uvec2 tileGrid{
        div_round_up<uint32_t>(params.resolution.x, GUTParameters::Tiling::BlockX),
        div_round_up<uint32_t>(params.resolution.y, GUTParameters::Tiling::BlockY),
    };
    const uint32_t numParticles = parameters.values.numParticles;

    // NOTE: to properly support rolling shutter camera, we need to interpolate sensor pose in the kernel
    const TSensorPose sensorPose    = interpolatedSensorPose(params.sensorState.startPose, params.sensorState.endPose, 0.5f); // Transform from world to sensor space
    const TSensorPose sensorPoseInv = sensorPoseInverse(sensorPose);                                                          // Transform from sensor to world space

    if (numParticles == 0) {
        LOG_ERROR(m_logger, "[GUTRenderer] number of particles is 0, cannot render backward.");
    }

    if (!/*m_settings.perRayFeatures*/ TGUTRendererParams::PerRayParticleFeatures) {
        CHECK_STATUS_RETURN(
            m_forwardContext->updateParticlesFeaturesGradientBuffer(numParticles * featuresDim(), cudaStream, m_logger));
    }

    if (/*m_settings.renderMode == Settings::Splat*/ TGUTProjectorParams::BackwardProjection) {
        CHECK_STATUS_RETURN(
            m_forwardContext->updateParticlesProjectionGradientBuffers(numParticles, cudaStream, m_logger));
    }

    {
        const auto renderProfile = DeviceLaunchesLogger::ScopePush{deviceLaunchesLogger, "render-backward::render"};
        ::renderBackward<<<dim3{tileGrid.x, tileGrid.y, 1u}, dim3{GUTParameters::Tiling::BlockX, GUTParameters::Tiling::BlockY, 1u}, 0, cudaStream>>>(
            params,
            (const tcnn::uvec2*)m_forwardContext->sortedTileRangeIndices.data(),
            (const uint32_t*)m_forwardContext->sortedTileParticleIdx.data(),
            (const tcnn::vec3*)sensorRayOriginCudaPtr,
            (const tcnn::vec3*)sensorRayDirectionCudaPtr,
            sensorPoseToMat(sensorPoseInv),
            (const float*)worldHitDistanceCudaPtr,         //
            (const float*)worldHitDistanceGradientCudaPtr, // TODO: not implemented yet
            featureDensityCudaPtr,
            featureDensityGradientCudaPtr,
            (tcnn::vec3*)worldRayOriginGradientCudaPtr,    // TODO: not implemented yet
            (tcnn::vec3*)worldRayDirectionGradientCudaPtr, // TODO: not implemented yet
            (const tcnn::vec2*)m_forwardContext->particlesProjectedPosition.data(),
            (const tcnn::vec4*)m_forwardContext->particlesProjectedConicOpacity.data(),
            (const float*)m_forwardContext->particlesGlobalDepth.data(),
            (const float*)m_forwardContext->particlesPrecomputedFeatures.data(),
            parameters.m_dptrParametersBuffer,
            (tcnn::vec2*)m_forwardContext->particlesProjectedPositionGradient.data(),
            (tcnn::vec4*)m_forwardContext->particlesProjectedConicOpacityGradient.data(),
            (float*)m_forwardContext->particlesGlobalDepthGradient.data(),
            (float*)m_forwardContext->particlesPrecomputedFeaturesGradient.data(),
            parameters.m_dptrGradientsBuffer);
        CUDA_CHECK_STREAM_RETURN(cudaStream, m_logger);
    }

    if (!/*m_settings.perRayFeatures*/ TGUTRendererParams::PerRayParticleFeatures) {
        const auto projectProfile = DeviceLaunchesLogger::ScopePush{deviceLaunchesLogger, "render-backward::project"};
        ::projectBackward<<<div_round_up(numParticles, GUTParameters::Tiling::BlockSize), GUTParameters::Tiling::BlockSize, 0, cudaStream>>>(
            tileGrid,
            numParticles,
            params.resolution,
            params.sensorModel,
            // NOTE : the sensor world position is an approximated position for preprocessing gaussian colors
            /*sensorWorldPosition=*/sensorPoseInverse(sensorPose).slice<0, 3>(),
            // NOTE : this sensor to world transform is used to estimate the Z-depth of the particles
            sensorPoseToMat(sensorPose),
            (const uint32_t*)m_forwardContext->particlesTilesCount.data(),
            parameters.m_dptrParametersBuffer,
            (const tcnn::vec2*)m_forwardContext->particlesProjectedPositionGradient.data(),
            (const tcnn::vec4*)m_forwardContext->particlesProjectedConicOpacityGradient.data(),
            (const float*)m_forwardContext->particlesGlobalDepthGradient.data(),
            (const float*)m_forwardContext->particlesPrecomputedFeatures.data(),
            (const float*)m_forwardContext->particlesPrecomputedFeaturesGradient.data(),
            parameters.m_dptrGradientsBuffer);
        CUDA_CHECK_STREAM_RETURN(cudaStream, m_logger);
    }

    return Status();
}
