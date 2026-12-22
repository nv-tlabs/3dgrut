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

#include <3dgut/kernels/cuda/common/cudaMath.cuh>
#include <3dgut/kernels/cuda/common/random.cuh>
#include <3dgut/kernels/cuda/sensors/cameraProjections.cuh>
#include <3dgut/renderer/renderParameters.h>

template <int FeatN>
struct RayPayload {
    static constexpr uint32_t FeatDim = FeatN;

    threedgut::TTimestamp timestamp;
    tcnn::vec3 origin;
    tcnn::vec3 direction;
    tcnn::vec2 tMinMax;
    float hitT;
    float transmittance;
    enum {
        Default = 0,
        Valid   = 1 << 0,
        Alive   = 1 << 2,
        // BackHit             = 1 << 3,
        // BackHitProxySurface = 1 << 4,
        // FrontHit            = 1 << 5,
    };
    uint32_t flags;
    uint32_t idx;
    tcnn::vec<FeatN> features;

#if GAUSSIAN_ENABLE_HIT_COUNT
    uint32_t hitN;
#endif

    __device__ __forceinline__ bool isAlive() const {
        return flags & Alive;
    }

    __device__ __forceinline__ void kill() {
        flags &= ~Alive;
    }

    __device__ __forceinline__ bool isValid() const {
        return flags & Valid;
    }

    // __device__ __forceinline__ bool isFrontHit() const {
    //     return flags & FrontHit;
    // }

    // __device__ __forceinline__ void hitFront() {
    //     flags |= FrontHit;
    // }

    __device__ __forceinline__ void countHit(uint32_t count = 1) {
#if GAUSSIAN_ENABLE_HIT_COUNT
        hitN += count;
#endif
    }
};

// Sensor-to-world transform for the ray of a given pixel.
// Rolling shutter: every row (or column) is exposed at its own time, so its rays use the pose interpolated at that time.
// The relative time matches the one used by projectPointWithShutter, so particles are shaded where they are projected.
// Global shutter: all the pixels share the given transform.
__device__ __inline__ tcnn::mat4x3 pixelSensorToWorldTransform(const threedgut::RenderParameters& params,
                                                               const tcnn::uvec2& pixel,
                                                               const tcnn::mat4x3& sensorToWorldTransform) {
    if (params.sensorModel.shutterType == threedgut::TSensorModel::GlobalShutter) {
        return sensorToWorldTransform;
    }
    const float alpha = threedgut::relativeShutterTime(
        params.sensorModel, params.resolution, tcnn::vec2{pixel.x + 0.5f, pixel.y + 0.5f});
    return threedgut::sensorPoseToMat(threedgut::sensorPoseInverse(
        threedgut::interpolatedSensorPose(params.sensorState.startPose, params.sensorState.endPose, alpha)));
}

template <typename RayPayloadT>
__device__ __inline__ RayPayloadT initializeRay(const threedgut::RenderParameters& params,
                                                const tcnn::vec3* __restrict__ sensorRayOriginPtr,
                                                const tcnn::vec3* __restrict__ sensorRayDirectionPtr,
                                                const tcnn::mat4x3& sensorToWorldTransform) {
    const uint32_t x = threadIdx.x + blockDim.x * blockIdx.x;
    const uint32_t y = threadIdx.y + blockDim.y * blockIdx.y;

    RayPayloadT ray;
    ray.flags = RayPayloadT::Default;
    if ((x >= params.resolution.x) || (y >= params.resolution.y)) {
        return ray;
    }
    ray.idx           = x + params.resolution.x * y;
    ray.hitT          = 0.0f;
    ray.transmittance = 1.0f;
    ray.features      = tcnn::vec<RayPayloadT::FeatDim>::zero();

    const tcnn::mat4x3 rayToWorldTransform = pixelSensorToWorldTransform(params, tcnn::uvec2{x, y}, sensorToWorldTransform);

    ray.origin    = rayToWorldTransform * tcnn::vec4(sensorRayOriginPtr[ray.idx], 1.0f);
    ray.direction = tcnn::mat3(rayToWorldTransform) * sensorRayDirectionPtr[ray.idx];

    ray.tMinMax   = params.objectAABB.ray_intersect(ray.origin, ray.direction);
    ray.tMinMax.x = fmaxf(ray.tMinMax.x, 0.0f);

    if (ray.tMinMax.y > ray.tMinMax.x) {
        ray.flags |= RayPayloadT::Valid | RayPayloadT::Alive;
    }

#if GAUSSIAN_ENABLE_HIT_COUNT
    ray.hitN = 0;
#endif

    return ray;
}

// Output element type for the feature+density buffer.
// FEATURE_OUTPUT_HALF=1: write __half (fp16) to halve memory bandwidth.
// FEATURE_OUTPUT_HALF=0: write float (fp32, default).
#ifndef FEATURE_OUTPUT_HALF
#define FEATURE_OUTPUT_HALF 0
#endif

#if FEATURE_OUTPUT_HALF
#include <cuda_fp16.h>
using TFeatureDensityElem = __half;
#else
using TFeatureDensityElem = float;
#endif

// Initialize ray based on given pixel coordinates (load-balanced mode)
template <typename RayPayloadT>
__device__ __inline__ RayPayloadT initializeRayPerPixel(const threedgut::RenderParameters& params,
                                                        const tcnn::uvec2& pixel,
                                                        const tcnn::vec3* __restrict__ sensorRayOriginPtr,
                                                        const tcnn::vec3* __restrict__ sensorRayDirectionPtr,
                                                        const tcnn::mat4x3& sensorToWorldTransform) {
    RayPayloadT ray;
    ray.flags = RayPayloadT::Default;

    if ((pixel.x >= params.resolution.x) || (pixel.y >= params.resolution.y)) {
        return ray;
    }

    ray.idx           = pixel.x + params.resolution.x * pixel.y;
    ray.hitT          = 0.0f;
    ray.transmittance = 1.0f;
    ray.features      = tcnn::vec<RayPayloadT::FeatDim>::zero();

    const tcnn::mat4x3 rayToWorldTransform = pixelSensorToWorldTransform(params, pixel, sensorToWorldTransform);

    ray.origin    = rayToWorldTransform * tcnn::vec4(sensorRayOriginPtr[ray.idx], 1.0f);
    ray.direction = tcnn::mat3(rayToWorldTransform) * sensorRayDirectionPtr[ray.idx];

    ray.tMinMax   = params.objectAABB.ray_intersect(ray.origin, ray.direction);
    ray.tMinMax.x = fmaxf(ray.tMinMax.x, 0.0f);

    if (ray.tMinMax.y > ray.tMinMax.x) {
        ray.flags |= RayPayloadT::Valid | RayPayloadT::Alive;
    }

#if GAUSSIAN_ENABLE_HIT_COUNT
    ray.hitN = 0;
#endif

    return ray;
}

template <typename TRayPayload>
__device__ __inline__ void finalizeRay(const TRayPayload& ray,
                                       const threedgut::RenderParameters& params,
                                       const tcnn::vec3* __restrict__ sensorRayOriginPtr,
                                       float* __restrict__ worldCountPtr,
                                       float* __restrict__ worldHitDistancePtr,
                                       TFeatureDensityElem* __restrict__ featureDensityPtr,
                                       const tcnn::mat4x3& sensorToWorldTransform) {
    if (!ray.isValid()) {
        return;
    }

    static_assert(RAY_FEATURE_DIM == TRayPayload::FeatDim, "RAY_FEATURE_DIM must equal TRayPayload::FeatDim");
    const uint32_t base = ray.idx * (RAY_FEATURE_DIM + 1);
#if FEATURE_OUTPUT_HALF
#pragma unroll
    for (int i = 0; i < TRayPayload::FeatDim; ++i) {
        featureDensityPtr[base + i] = __float2half(ray.features[i]);
    }
    featureDensityPtr[base + RAY_FEATURE_DIM] = __float2half(1.0f - ray.transmittance);
#else
#pragma unroll
    for (int i = 0; i < TRayPayload::FeatDim; ++i) {
        featureDensityPtr[base + i] = ray.features[i];
    }
    featureDensityPtr[base + RAY_FEATURE_DIM] = (1.0f - ray.transmittance);
#endif

    worldHitDistancePtr[ray.idx] = ray.hitT;

#if GAUSSIAN_ENABLE_HIT_COUNT
    worldCountPtr[ray.idx] = (float)ray.hitN;
#endif
}
