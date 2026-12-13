// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <3dgut/threedgut.cuh>

#if FEATURE_TRANSFORM_TYPE == 0 && !FEATURE_OUTPUT_HALF

// One warp per pixel. Lanes evaluate intersections together, then each lane
// composites the same ordered hits with a different Gaussian omitted.
__global__ void scoreRGB(threedgut::RenderParameters params,
                         uint32_t tilesX,
                         const tcnn::uvec2* tileRanges,
                         const uint32_t* sortedIndices,
                         const tcnn::vec3* origins,
                         const tcnn::vec3* directions,
                         tcnn::mat4x3 sensorToWorld,
                         const tcnn::vec3* features,
                         const uint64_t* parameterMemoryHandles,
                         const float* featureDensity,
                         bool whiteBackground,
                         double* scores) {
    using Tiling        = threedgut::GUTParameters::Tiling;
    const uint32_t lane = threadIdx.x;
    const tcnn::uvec2 pixel{blockIdx.x * blockDim.y + threadIdx.y, blockIdx.y};
    const auto initial = initializeRayPerPixel<TGUTRenderer::TRayPayload>(params, pixel, origins, directions, sensorToWorld);
    if (!initial.isAlive()) {
        return;
    }
    const auto range = tileRanges[(pixel.y / Tiling::BlockY) * tilesX + pixel.x / Tiling::BlockX];
    model_::Particles particles;
    particles.initializeDensity({parameterMemoryHandles});

    // Each pass scores up to 32 accepted hits. An omission can expose more
    // hits than the full render, so each lane needs its own termination point.
    for (uint32_t first = 0; first < range.y - range.x; first += Tiling::WarpSize) {
        auto ray       = initial;
        int removed    = -1;
        uint32_t count = 0;
        for (uint32_t base = range.x; base < range.y; base += Tiling::WarpSize) {
            const uint32_t index = base + lane;
            const uint32_t id    = index < range.y ? sortedIndices[index] : threedgut::GUTParameters::InvalidParticleIdx;
            float alpha = 0.f, depth = 0.f;
            float3 scratch;
            const bool accepted = id != threedgut::GUTParameters::InvalidParticleIdx &&
                                  particles.densityHit(initial.origin, initial.direction, particles.fetchDensityParameters(id), alpha, depth, scratch) &&
                                  depth > initial.tMinMax.x && depth < initial.tMinMax.y;
            // Visit accepted intersections in the forward pass's sorted tile order.
            uint32_t hits = __ballot_sync(Tiling::WarpMask, accepted);
            while (hits) {
                const int source = __ffs(hits) - 1;
                TGUTRenderer::HitParticle hit;
                hit.idx   = __shfl_sync(Tiling::WarpMask, id, source);
                hit.alpha = __shfl_sync(Tiling::WarpMask, alpha, source);
                hit.hitT  = __shfl_sync(Tiling::WarpMask, depth, source);
                if (ray.isAlive()) {
                    if (count == first + lane) {
                        removed = hit.idx;
                    } else {
                        TGUTRenderer::processHitParticle(ray, hit, particles, features, nullptr);
                    }
                }
                ++count;
                hits &= hits - 1;
            }
            if (!__any_sync(Tiling::WarpMask, ray.isAlive())) {
                break;
            }
        }

        if (removed >= 0) {
            const float* full = featureDensity + initial.idx * 4;
            // Match finalizeRay's FP32 opacity and the trainer's background blend.
            const float background = whiteBackground ? 1.f - full[3] : 0.f;
            const float residual   = whiteBackground ? 1.f - (1.f - ray.transmittance) : 0.f;
            double error           = 0.;
            for (int channel = 0; channel < 3; ++channel) {
                const double delta = double(full[channel] + background) - double(ray.features[channel] + residual);
                error += delta * delta;
            }
            atomicAdd(scores + removed, error);
        }
        // A lane that never reached its omission followed the full ray to completion.
        if (!__all_sync(Tiling::WarpMask, removed >= 0)) {
            break;
        }
    }
}

#endif
