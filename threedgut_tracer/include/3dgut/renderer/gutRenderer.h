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

#pragma once

#include <3dgut/renderer/renderParameters.h>
#include <3dgut/utils/cuda/cudaBuffer.h>

#include <json/json.hpp>

#include <cstdint>
#include <memory>

#ifndef GAUSSIAN_FIBER_REUSE
#define GAUSSIAN_FIBER_REUSE 0
#endif

#ifndef FEATURE_OUTPUT_HALF
#define FEATURE_OUTPUT_HALF 0
#endif
#if FEATURE_OUTPUT_HALF
#include <cuda_fp16.h>
using TFeatureDensityElem = __half;
#else
using TFeatureDensityElem = float;
#endif

namespace threedgut {

class GUTRenderer {
public:
    struct GutRenderForwardContext;

    struct Parameters {
        struct {
            uint32_t numParticles;
            int radianceSphDegree;
        } values;

        struct {
            void* dptrValuesBuffer;
            void* dptrDensityParameters;
            void* dptrRadianceParameters;
#if GAUSSIAN_FIBER_REUSE
            // Optional array [R] of per-representative multiplicities (nullptr when fiber reuse inactive).
            void* dptrFiberMultiplicity;
#endif
        } parameters;

        struct {
            void* dptrDensityGradients;
            void* dptrRadianceGradients;
        } gradients;

        threedgut::CudaBuffer parametersBuffer;
        threedgut::CudaBuffer gradientsBuffer;
        threedgut::CudaBuffer valuesBuffer;

        uint64_t* m_dptrParametersBuffer = nullptr;
        uint64_t* m_dptrGradientsBuffer  = nullptr;
#if GAUSSIAN_FIBER_REUSE
        // Number of feature elements per particle row in dptrRadianceParameters (set per trace call).
        uint32_t featureRowStride = 0;
#endif
    };

    struct FiberStats {
        uint32_t enabled   = 0;
        uint32_t cacheHit  = 0;
        uint32_t numInput  = 0;
        uint32_t numFibers = 0;
    };

private:
    Logger m_logger;
    std::unique_ptr<GutRenderForwardContext> m_forwardContext;
#if GAUSSIAN_FIBER_REUSE
    // Inference-only fiber reuse state. Compressed inference writes different
    // tile indices/features than the full-particle forward, so keeping it in a
    // separate context preserves buffers needed by a pending backward pass.
    std::unique_ptr<GutRenderForwardContext> m_fiberContext;
#endif
    FiberStats m_lastFiberStats;

public:
    GUTRenderer(const nlohmann::json& config, const Logger& logger);
    virtual ~GUTRenderer();

    /// Diagnostics of the most recent forward call.
    FiberStats lastFiberStats() const { return m_lastFiberStats; }

    /// Validate stream/device ownership before SplatRaster stages shared
    /// parameter uploads. The baseline path accepts stream switches; the
    /// fiber-reuse inference context keeps its creating stream.
    Status validateForwardStream(int cudaDeviceIndex, cudaStream_t cudaStream, bool fiberReuse = false);

    /// Validate that a backward call matches the baseline forward context
    /// before SplatRaster stages shared gradient uploads.
    Status validateBackwardStream(int cudaDeviceIndex, cudaStream_t cudaStream);

    /// march the scene according to the given camera and composite the result into the given cuda arrays
    Status renderForward(const RenderParameters& params,
                         const tcnn::vec3* sensorRayOriginCudaPtr,
                         const tcnn::vec3* sensorRayDirectionCudaPtr,
                         float* worldHitCountCudaPtr,
                         float* worldHitDistanceCudaPtr,
                         TFeatureDensityElem* featureDensityCudaPtr,
                         int* particlesVisibilityCudaPtr,
                         Parameters& parameters,
                         int cudaDeviceIndex,
                         cudaStream_t cudaStream,
                         bool fiberReuse      = false,
                         bool fiberInputsSame = false);

    Status renderBackward(const RenderParameters& params,
                          const tcnn::vec3* sensorRayOriginCudaPtr,
                          const tcnn::vec3* sensorRayDirectionCudaPtr,
                          const float* worldHitDistanceCudaPtr,
                          const float* worldHitDistanceGradientCudaPtr,
                          const TFeatureDensityElem* featureDensityCudaPtr,
                          const float* featureDensityGradientCudaPtr,
                          tcnn::vec3* worldRayOriginGradientCudaPtr,
                          tcnn::vec3* worldRayDirectionGradientCudaPtr,
                          Parameters& parameters,
                          int cudaDeviceIndex,
                          cudaStream_t cudaStream);
};

} // namespace threedgut
