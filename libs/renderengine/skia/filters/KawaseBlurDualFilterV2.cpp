/*
 * Copyright 2025 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#define ATRACE_TAG ATRACE_TAG_GRAPHICS

#include "KawaseBlurDualFilterV2.h"

#include <SkAlphaType.h>
#include <SkBlendMode.h>
#include <SkCanvas.h>
#include <SkColorType.h>
#include <SkData.h>
#include <SkImage.h>
#include <SkImageInfo.h>
#include <SkM44.h>
#include <SkPaint.h>
#include <SkRRect.h>
#include <SkRect.h>
#include <SkRuntimeEffect.h>
#include <SkShader.h>
#include <SkSize.h>
#include <SkString.h>
#include <SkSurface.h>
#include <SkTileMode.h>
#include <common/ThreadStateCrashLogger.h>
#include <common/trace.h>
#include <include/gpu/GpuTypes.h>
#include <include/gpu/ganesh/SkSurfaceGanesh.h>
#include <log/log.h>

#include <algorithm>
#include <cmath>

#include <android-base/properties.h>
#include <common/FlagManager.h>
#include "RuntimeEffectManager.h"
#include "renderengine/RenderEngine.h"

namespace android {
namespace renderengine {
namespace skia {

// Samples each vertex of a diamond using a total of 4 samples.
// This shader is used for the initial 4x down-sampling pass, with the sampling offset
// handpicked to minimize aliasing.

const SkString kEffectSource_KawaseBlurDualFilterV2_QuarterResDownSampleBlurEffect(R"(
    uniform shader child;

    const float2 STEP_0 = float2( 0.25, 0.25);
    const float2 STEP_1 = float2( 0.25, -0.25);
    const float2 STEP_2 = float2(-0.25, -0.25);
    const float2 STEP_3 = float2(-0.25, 0.25);

    half4 main(float2 xy) {
        half3 c = child.eval(xy + STEP_0).rgb;
        c += child.eval(xy + STEP_1).rgb;
        c += child.eval(xy + STEP_2).rgb;
        c += child.eval(xy + STEP_3).rgb;

        return half4(c * 0.25, 1.0);
    }
)");

// Samples each vertex of a diamond plus the center pixel, using a total of 5 samples.
// This shader is used for the 2x down-sampling passes after the initial pass.
const SkString kEffectSource_KawaseBlurDualFilterV2_HalfResDownSampleBlurEffect(R"(
    uniform shader child;

    const float2 STEP_0 = float2( 0.5, 0.5);
    const float2 STEP_1 = float2( 0.5, -0.5);
    const float2 STEP_2 = float2(-0.5, -0.5);
    const float2 STEP_3 = float2(-0.5, 0.5);

    half4 main(float2 xy) {
        half3 c = child.eval(xy).rgb * 4.0;
        c += child.eval(xy + STEP_0).rgb;
        c += child.eval(xy + STEP_1).rgb;
        c += child.eval(xy + STEP_2).rgb;
        c += child.eval(xy + STEP_3).rgb;

        return half4(c * 0.125, 1.0);
    }
)");

// A shader to sample each vertex of a unit regular heptagon, plus the original fragment
// coordinate, using a total of 8 samples.
const SkString kEffectSource_KawaseBlurDualFilterV2_UpSampleBlurEffect(R"(
    uniform shader child;
    uniform float in_blurOffset;
    uniform float in_crossFade;
    uniform float in_weightedCrossFade;

    const float2 STEP_0 = float2( 1.0, 0.0);
    const float2 STEP_1 = float2( 0.623489802,  0.781831482);
    const float2 STEP_2 = float2(-0.222520934,  0.974927912);
    const float2 STEP_3 = float2(-0.900968868,  0.433883739);
    const float2 STEP_4 = float2( 0.900968868, -0.433883739);
    const float2 STEP_5 = float2(-0.222520934, -0.974927912);
    const float2 STEP_6 = float2(-0.623489802, -0.781831482);

    half4 main(float2 xy) {
        half3 c = child.eval(xy).rgb;

        c += child.eval(xy + STEP_0 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_1 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_2 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_3 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_4 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_5 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_6 * in_blurOffset).rgb;

        return half4(c * in_weightedCrossFade, in_crossFade);
    }
)");

// Separable 9-tap hardware-bilinear 1D Gaussian (covers 17 consecutive half-res texels [-8, +8]
// with zero skipped texels) used for low blur radii (1..16px) at 0.5x resolution so thin text and
// icons remain strictly unimodal (zero heptagonal ring ghosting and zero mosaic).
const SkString kEffectSource_KawaseBlurDualFilterV2_SeparableGaussianBlurEffect(R"(
    uniform shader child;
    uniform float2 in_axis;
    uniform float in_w0;
    uniform float4 in_offsets;
    uniform float4 in_weights;

    half4 main(float2 xy) {
        half3 c = child.eval(xy).rgb * half(in_w0);
        c += (child.eval(xy + in_axis * in_offsets.x).rgb +
              child.eval(xy - in_axis * in_offsets.x).rgb) * half(in_weights.x);
        c += (child.eval(xy + in_axis * in_offsets.y).rgb +
              child.eval(xy - in_axis * in_offsets.y).rgb) * half(in_weights.y);
        c += (child.eval(xy + in_axis * in_offsets.z).rgb +
              child.eval(xy - in_axis * in_offsets.z).rgb) * half(in_weights.z);
        c += (child.eval(xy + in_axis * in_offsets.w).rgb +
              child.eval(xy - in_axis * in_offsets.w).rgb) * half(in_weights.w);
        return half4(c, 1.0);
    }
)");

KawaseBlurDualFilterV2::KawaseBlurDualFilterV2(RuntimeEffectManager& effectManager,
                                               const SkiaCapture& capture,
                                               AutoBackendTexture::CleanupManager& cleanupMgr)
      : BlurFilter(effectManager), mTextureCleanupMgr(cleanupMgr), mCapture(capture) {
    mQuarterResDownSampleBlurEffect =
            effectManager.mKnownEffects[kKawaseBlurDualFilterV2_QuarterResDownSampleBlurEffect];
    mHalfResDownSampleBlurEffect =
            effectManager.mKnownEffects[kKawaseBlurDualFilterV2_HalfResDownSampleBlurEffect];
    mUpSampleBlurEffect = effectManager.mKnownEffects[kKawaseBlurDualFilterV2_UpSampleBlurEffect];
    mSeparableGaussianBlurEffect =
            effectManager.mKnownEffects[kKawaseBlurDualFilterV2_SeparableGaussianBlurEffect];
}

void KawaseBlurDualFilterV2::blurInto(const sk_sp<SkSurface>& drawSurface, const int destWidth,
                                      const sk_sp<SkImage>& readImage, const SkIRect& srcRect,
                                      const bool inputEdgesNeedClamp, const float radius,
                                      const float alpha, const sk_sp<SkRuntimeEffect>& blurEffect,
                                      const char* label) const {
    const float scale = static_cast<float>(destWidth) / static_cast<float>(srcRect.width());
    SkMatrix blurMatrix = SkMatrix::Scale(scale, scale);
    blurInto(drawSurface,
             readImage->makeShader(SkTileMode::kClamp, SkTileMode::kClamp,
                                   SkSamplingOptions(SkFilterMode::kLinear, SkMipmapMode::kNone)),
             srcRect, blurMatrix, inputEdgesNeedClamp, radius, alpha, blurEffect, label);
}

void KawaseBlurDualFilterV2::blurInto(const sk_sp<SkSurface>& drawSurface, sk_sp<SkShader> input,
                                      const SkIRect& srcRect, const SkMatrix& srcRectToInputMatrix,
                                      const bool inputEdgesNeedClamp, const float radius,
                                      const float alpha, const sk_sp<SkRuntimeEffect>& blurEffect,
                                      const char* label) const {
    // Using preallocated textures that may be larger than the current blur region could lead to
    // bilinear filtering sampling beyond the desired bounds. This is prevented by insetting srcRect
    // slightly more than 0.5 texel (with a tiny epsilon to avoid rounding ambiguity on some
    // drivers. The epsilon of 0.0001 is lifted from Skia).
    if (inputEdgesNeedClamp) {
        constexpr float insetFactor = 0.5001f;
        SkRect insetRect = SkRect::Make(srcRect).makeInset(insetFactor, insetFactor);
        if (insetRect.width() < 0) {
            const float centerX = insetRect.centerX();
            insetRect.fLeft = centerX;
            insetRect.fRight = centerX;
        }
        if (insetRect.height() < 0) {
            const float centerY = insetRect.centerY();
            insetRect.fTop = centerY;
            insetRect.fBottom = centerY;
        }
        input = SkShaders::CoordClamp(input, insetRect);
    }
    input = input->makeWithLocalMatrix(srcRectToInputMatrix);

    SkPaint paint;
    if (blurEffect == mUpSampleBlurEffect) {
        if (radius == 0) {
            paint.setShader(std::move(input));
            paint.setAlphaf(alpha);
        } else {
            SkRuntimeShaderBuilder blurBuilder(blurEffect);
            blurBuilder.child("child") = std::move(input);
            if (blurEffect == mUpSampleBlurEffect) {
                blurBuilder.uniform("in_crossFade") = alpha;
                blurBuilder.uniform("in_weightedCrossFade") = alpha * 0.125f;
                blurBuilder.uniform("in_blurOffset") = radius;
            }
            paint.setShader(blurBuilder.makeShader(nullptr));
        }
    } else {
        SkRuntimeShaderBuilder blurBuilder(blurEffect);
        blurBuilder.child("child") = std::move(input);
        paint.setShader(blurBuilder.makeShader(nullptr));
    }
    paint.setBlendMode(alpha == 1.0f ? SkBlendMode::kSrc : SkBlendMode::kSrcOver);

    SkiaCapture::OffscreenState captureState;
    SkCanvas* canvas = mCapture.tryOffscreenCapture(drawSurface.get(), &captureState);
    if (CC_UNLIKELY(mCapture.isCaptureRunning())) {
        canvas->drawAnnotation(SkRect::MakeEmpty(), label, nullptr);
    }

    canvas->drawPaint(paint);

    mCapture.endOffscreenCapture(&captureState);
}

// Calculates the parameters for the multi-pass Kawase-like dual filtering blur.
KawaseBlurDualFilterV2::FilterParams KawaseBlurDualFilterV2::calculateFilterParams(
        uint32_t blurRadius, int minUpsampleLevel) {
    const float radius = blurRadius * 0.57735f;
    const float filterDepth = std::min(kMaxDownscaleSurfaces - 1.0f, radius * kInputScale / 2.5f);
    const int filterPasses =
            std::min(kMaxDownscaleSurfaces - 1, static_cast<int>(ceil(filterDepth)));

    float sumSquaredR = 0;
    float sumSquaredStep = 0;
    for (int i = 0; i < filterPasses; i++) {
        const float alpha = std::min(1.0f, filterDepth - i);
        sumSquaredR += powf(powf(2.0f, i - 1) * alpha * M_SQRT2, 2.0f);
        if (i >= minUpsampleLevel) {
            sumSquaredStep += powf(powf(2.0f, i) * alpha, 2.0f);
        }
    }
    float step = sqrt(std::max(0.0f, powf(radius * kInputScale, 2) - sumSquaredR) /
                      (sumSquaredStep == 0 ? 1.0f : sumSquaredStep));

    return {filterPasses, filterDepth, step};
}

sk_sp<SkImage> KawaseBlurDualFilterV2::generateTemporaryImage(
        SkiaGpuContext* context, const DisplaySettings& display, const uint32_t blurRadius,
        const sk_sp<SkImage> input, const SkRect& blurRect, LayerSwapChain* swapChain) const {
    return generateTemporaryImageWithSnapshots(context, display, blurRadius, input, blurRect,
                                               swapChain, nullptr, nullptr);
}

sk_sp<SkImage> KawaseBlurDualFilterV2::generateTemporaryImageWithSnapshots(
        SkiaGpuContext* context, const DisplaySettings& display, const uint32_t blurRadius,
        const sk_sp<SkImage> input, const SkRect& blurRect, LayerSwapChain* swapChain,
        sk_sp<SkImage>* outQuarterResSnapshot, sk_sp<SkImage>* outHalfResSnapshot) const {
    LOG_ALWAYS_FATAL_IF(input == nullptr,
                        "%s: generateTemporaryImage called with null input image!", __func__);

    const FilterParams params = calculateFilterParams(blurRadius);
    const int filterPasses = params.passes;
    const float filterDepth = params.depth;
    const float step = params.step;

    SFTRACE_INT("KawaseBlur_FilterPasses", filterPasses);
    SFTRACE_INT("KawaseBlur_RequestedRadius", blurRadius);

    // Ensure that no (partial) pixels outside the blurRect are included in the blur.
    SkIRect targetBlurRect;
    blurRect.roundIn(&targetBlurRect);

    auto makeSurface = [&](float scale, const char* label) -> sk_sp<SkSurface> {
        const int newW =
                std::max(1, static_cast<int>(static_cast<float>(targetBlurRect.width()) / scale));
        const int newH =
                std::max(1, static_cast<int>(static_cast<float>(targetBlurRect.height()) / scale));
        sk_sp<SkSurface> surface =
                context->createRenderTarget(input->imageInfo().makeWH(newW, newH), label);
        if (!surface) {
            ALOGE("KDV2: Failed to create surface for blurring! (scale=%f, label=%s)", scale,
                  label);
        }
        return surface;
    };

    auto makeImageInfo = [&](float scale) -> SkImageInfo {
        const int newW =
                std::max(1, static_cast<int>(static_cast<float>(targetBlurRect.width()) / scale));
        const int newH =
                std::max(1, static_cast<int>(static_cast<float>(targetBlurRect.height()) / scale));
        return input->imageInfo().makeWH(newW, newH);
    };

    const bool isProtected =
            swapChain ? swapChain->mCurrentIsProtected : context->supportsProtectedContent();
    const bool isGraphite = context->getBackend_onlyUseForCriticalWorkarounds() ==
            RenderEngine::SkiaBackend::Graphite;

    // Preallocate on Graphite (always) or Ganesh (protected context only)
    bool usesPreallocatedTextures = swapChain != nullptr && (isGraphite || isProtected);

    std::array<std::shared_ptr<AutoBackendTexture::LocalRef>, kMaxSurfaces> localTextures;
    if (usesPreallocatedTextures) {
        const auto& textures =
                isProtected ? swapChain->mProtectedTextures : swapChain->mUnprotectedTextures;
        if (textures[0] == nullptr) {
            ALOGW("Preallocated textures are missing. Falling back to synchronous rendering.");
            usesPreallocatedTextures = false;
        } else {
            if (!swapChain->mScratchModeOnly) {
                for (int i = 0; i < kMaxSurfaces; i++) {
                    localTextures[i] = textures[i];
                }
            } else {
                // In scratch mode (secondary blurs during multi-blur), borrow the 4 idle surfaces
                // without touching index 0 (primary blur's downscaled input) or index
                // 4 + ((mIdx + 1) % 2) (primary blur's active readback lag buffer).
                // Crucially, use the dead lag buffer (4 + mIdx) as localTextures[0] because it is
                // scaled at 4x, matching the exact resolution needed for full-screen windows!
                localTextures[0] = textures[4 + swapChain->mIdx];
                localTextures[1] = textures[1];
                localTextures[2] = textures[2];
                localTextures[3] = textures[3];
                localTextures[4] = nullptr;
                localTextures[5] = nullptr;
            }
        }
    }

    // Pipeline (async off-critical-path rendering) only if the flag is enabled
    // and not in scratch mode
    const bool usesPipelinedRendering = usesPreallocatedTextures && !swapChain->mScratchModeOnly &&
            !display.skipBlurTracking && supportsPipelining();
    SFTRACE_INT("KawaseBlur_Pipelined", usesPipelinedRendering ? 1 : 0);

    // High-resolution 0.5x fast-path strictly for low blur radii (0 < blurRadius <= 16):
    // Eliminates AOSP V2's raw 1/4-res pixel block leak when filterDepth < 1.0 while avoiding
    // expensive dual-pipeline execution at r=17..25 (at r >= 17, filterDepth >= 0.98 and the
    // 1/4-res Dual-Kawase pyramid already executes a full smooth 1/4->1/8->1/4 pass).
    const bool useLowRadiusHalfRes = !usesPreallocatedTextures && !usesPipelinedRendering &&
            blurRadius > 0 && blurRadius <= 16 && targetBlurRect.width() >= 16 &&
            targetBlurRect.height() >= 16;
    if (useLowRadiusHalfRes) {
        sk_sp<SkSurface> halfSurfA = makeSurface(2.0f, "DualKawaseV2_LowRadiusHalfA");
        if (halfSurfA) {
            SkMatrix halfMatrix = SkMatrix::Translate(-blurRect.fLeft, -blurRect.fTop);
            halfMatrix.postScale(0.5f, 0.5f);
            const auto sourceShader = input->makeShader(
                    SkTileMode::kClamp, SkTileMode::kClamp,
                    SkSamplingOptions(SkFilterMode::kLinear, SkMipmapMode::kNone));
            blurInto(halfSurfA, std::move(sourceShader), targetBlurRect, halfMatrix, false, 0,
                     1.0f, mHalfResDownSampleBlurEffect, "LowRadiusHalfDownsample");
            if (outHalfResSnapshot != nullptr) {
                *outHalfResSnapshot = halfSurfA->makeImageSnapshot();
            }
            sk_sp<SkImage> halfInput = outHalfResSnapshot != nullptr
                    ? *outHalfResSnapshot
                    : halfSurfA->makeTemporaryImage();
            if (sk_sp<SkImage> blurred = blurLowRadiusHalfRes(context, halfInput, blurRadius)) {
                return blurred;
            }
        }
    }

    // Render into surfaces downscaled by 1x, 2x, 4x and 8x from the initial downscale.
    sk_sp<SkSurface> surfaces[kMaxSurfaces];
    SkImageInfo imageInfos[kMaxSurfaces];
    const int requiredSurfaces =
            usesPreallocatedTextures ? (usesPipelinedRendering ? 6 : 4) : (filterPasses + 1);

    if (!usesPreallocatedTextures) {
        for (int i = 0; i < kMaxSurfaces; i++) {
            surfaces[i] = filterPasses >= i
                    ? makeSurface(kScales[i], "DualKawaseV2_NonPreallocBlurStep")
                    : nullptr;
            imageInfos[i] = surfaces[i] != nullptr ? surfaces[i]->imageInfo() : SkImageInfo();
        }
    } else {
        for (int i = 0; i < kMaxSurfaces; i++) {
            if (i < requiredSurfaces) {
                LOG_ALWAYS_FATAL_IF(!localTextures[i],
                                    "KDV2: Required preallocated texture at index %d is null!", i);
                surfaces[i] = localTextures[i]->getOrCreateSurface(display.outputDataspace);
            } else {
                surfaces[i] = nullptr;
            }
            imageInfos[i] = makeImageInfo(kScales[i]);
        }
    }

    for (int i = 0; i < requiredSurfaces; i++) {
        LOG_ALWAYS_FATAL_IF(!surfaces[i],
                            "KDV2: Failed to create or retrieve required surface at index %d for "
                            "blurring!",
                            i);
    }

    // Start by downscaling and doing the first blur pass
    {
        // For sampling Skia's API expects the inverse of what logically seems appropriate. In this
        // case one may expect Translate(blurRect.fLeft, blurRect.fTop) * Scale(kInverseInputScale)
        // but instead we must do the inverse.
        SkMatrix blurMatrix = SkMatrix::Translate(-blurRect.fLeft, -blurRect.fTop);
        blurMatrix.postScale(kInputScale, kInputScale);
        const auto sourceShader =
                input->makeShader(SkTileMode::kClamp, SkTileMode::kClamp,
                                  SkSamplingOptions(SkFilterMode::kLinear, SkMipmapMode::kNone));
        blurInto(surfaces[0], std::move(sourceShader), targetBlurRect, blurMatrix,
                 usesPreallocatedTextures,
                 0, // unused blur radius. The blur effect hardcodes the radius.
                 1.0f, mQuarterResDownSampleBlurEffect, "QuarterResDownsample");
    }

    // Relocate tracking variables across async barriers. If we are not running asynchronously,
    // execute synchronously to save memory/latency.
    if (!usesPipelinedRendering) {
        if (outQuarterResSnapshot != nullptr && surfaces[0] != nullptr) {
            *outQuarterResSnapshot = surfaces[0]->makeImageSnapshot();
        }
        // Large-radius 1/8-res fast-path: engage at blurRadius >= 72px (all 3 cascade levels
        // saturated at alpha=1.0, sigma >= 30px) with variance-compensated step so skipping i=0
        // produces mathematically identical blur depth to 1/4-res with zero transition jump.
        const bool useEighthResFastPath =
                blurRadius >= 72 && filterPasses >= 2 && surfaces[1] != nullptr &&
                imageInfos[1].width() >= 16 && imageInfos[1].height() >= 16;
        const int minUpsampleLevel = useEighthResFastPath ? 1 : 0;
        const float effectiveStep = useEighthResFastPath
                ? calculateFilterParams(blurRadius, minUpsampleLevel).step
                : step;
        executeCascadeBlur(surfaces, imageInfos, filterPasses, filterDepth, effectiveStep,
                           usesPreallocatedTextures, minUpsampleLevel);
        return surfaces[minUpsampleLevel]->makeTemporaryImage();
    }

    // Update configuration state variables to be consumed by the async swap chains.
    {
        auto& chain = *swapChain;
        chain.mFilterPasses = filterPasses;
        chain.mFilterDepth = filterDepth;
        chain.mStep = step;
        chain.mCurrentIsProtected = isProtected;
        chain.mCurrentOutputDataspace = display.outputDataspace;
        for (int k = 0; k < kMaxSurfaces; ++k) {
            chain.mCurrentImageInfos[k] = imageInfos[k];
        }
        chain.mNeedsPropagation = true;
    }

    // Prime both trailing lag textures on the first frame to avoid rendering empty black blurs.
    auto& chain = *swapChain;
    if (!chain.mInitialChainAcquired) {
        executeCascadeBlur(surfaces, imageInfos, filterPasses, filterDepth, step,
                           usesPreallocatedTextures);

        // Prime both double-buffered trailing lag textures with the first frame's blur.
        blurInto(surfaces[4], imageInfos[0].width(), surfaces[0]->makeTemporaryImage(),
                 imageInfos[0].bounds(), true, 0, 1.0f, mUpSampleBlurEffect, "UpsamplePriming1");
        blurInto(surfaces[5], imageInfos[0].width(), surfaces[0]->makeTemporaryImage(),
                 imageInfos[0].bounds(), true, 0, 1.0f, mUpSampleBlurEffect, "UpsamplePriming2");

        chain.mInitialChainAcquired = true;
        chain.mNeedsPropagation = false; // Avoid duplicate work on swap chains this round
        const uint8_t safeLagId = (chain.mIdx + 1) % 2;
        return surfaces[4 + safeLagId] ? surfaces[4 + safeLagId]->makeTemporaryImage()
                                       : surfaces[0]->makeTemporaryImage();
    }

    // Return the safe alternating read-back frame slot to bypass the current
    // frame's composition wait.
    uint8_t safeLagId = (chain.mIdx + 1) % 2;
    sk_sp<SkImage> readyTex = surfaces[4 + safeLagId]
            ? surfaces[4 + safeLagId]->makeTemporaryImage()
            : surfaces[0]->makeTemporaryImage();

    return readyTex;
}

sk_sp<SkImage> KawaseBlurDualFilterV2::blurLowRadiusHalfRes(
        SkiaGpuContext* context, const sk_sp<SkImage>& halfResInput,
        const uint32_t blurRadius) const {
    if (!context || !halfResInput || !mSeparableGaussianBlurEffect || blurRadius == 0 ||
        blurRadius > 16) {
        return nullptr;
    }
    // Match exact 2D-simulated 1x Gaussian variance of 1/4-res Dual-Kawase at r=17 (64.2 px^2,
    // sigma_1x = 8.01px) so r=1..16 -> r=17..96 is C1 continuous with zero blur-depth jump.
    // HalfResDownsample + 1x bilinear upsample already contributes ~1.50 px^2 baseline 1x variance.
    const float ratio = static_cast<float>(blurRadius) / 17.0f;
    const float targetVar1x = 64.2f * ratio * ratio;
    const float extraVarHalf = (targetVar1x - 1.50f) * 0.25f;
    if (extraVarHalf <= 0.01f) {
        // For r=1..2, HalfResDownsample itself provides smooth micro-blur that BlurFilter
        // crossfades against sharp 1x input via mMaxCrossFadeRadius (zero ghosting, zero extra pass).
        return halfResInput;
    }

    float sigmaHalf = std::sqrt(extraVarHalf);
    // Compensate slight tail truncation of the 17-texel [-8, +8] kernel above sigmaHalf > 2.4
    // so r=16 lands at sigma_1x = 7.54px directly beneath r=17's 8.01px.
    if (sigmaHalf > 2.4f) {
        const float d = sigmaHalf - 2.4f;
        sigmaHalf *= (1.0f + 0.075f * d * d);
    }

    // Precompute exact 17-texel discrete Gaussian weights and collapse symmetric adjacent pairs
    // into 4 hardware-bilinear fetches per side (9 fetches total, zero skipped texels -> 0% ghosting).
    float raw[9];
    const float invTwoSigmaSq = -0.5f / (sigmaHalf * sigmaHalf);
    raw[0] = 1.0f;
    float sum = 1.0f;
    for (int k = 1; k <= 8; ++k) {
        raw[k] = std::exp(static_cast<float>(k * k) * invTwoSigmaSq);
        sum += 2.0f * raw[k];
    }
    const float invSum = 1.0f / sum;
    for (int k = 0; k <= 8; ++k) {
        raw[k] *= invSum;
    }

    float offs[4];
    float ws[4];
    for (int p = 0; p < 4; ++p) {
        const int k1 = 2 * p + 1;
        const int k2 = 2 * p + 2;
        const float wp = raw[k1] + raw[k2];
        ws[p] = wp;
        offs[p] = (wp > 1e-6f) ? (static_cast<float>(k1) + raw[k2] / wp) : static_cast<float>(k1);
    }

    sk_sp<SkSurface> halfSurfH =
            context->createRenderTarget(halfResInput->imageInfo(), "DualKawaseV2_LowRadiusSepH");
    sk_sp<SkSurface> halfSurfV =
            context->createRenderTarget(halfResInput->imageInfo(), "DualKawaseV2_LowRadiusSepV");
    if (!halfSurfH || !halfSurfV) {
        return nullptr;
    }

    const SkSamplingOptions linearSampling(SkFilterMode::kLinear, SkMipmapMode::kNone);
    auto runAxisPass = [&](const sk_sp<SkSurface>& dst, const sk_sp<SkImage>& src,
                           const SkV2 axis, const char* label) {
        SkRuntimeShaderBuilder builder(mSeparableGaussianBlurEffect);
        builder.child("child") =
                src->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, linearSampling);
        builder.uniform("in_axis") = axis;
        builder.uniform("in_w0") = raw[0];
        builder.uniform("in_offsets") = SkV4{offs[0], offs[1], offs[2], offs[3]};
        builder.uniform("in_weights") = SkV4{ws[0], ws[1], ws[2], ws[3]};

        SkPaint paint;
        paint.setShader(builder.makeShader(nullptr));
        paint.setBlendMode(SkBlendMode::kSrc);

        SkiaCapture::OffscreenState captureState;
        SkCanvas* canvas = mCapture.tryOffscreenCapture(dst.get(), &captureState);
        if (CC_UNLIKELY(mCapture.isCaptureRunning())) {
            canvas->drawAnnotation(SkRect::MakeEmpty(), label, nullptr);
        }
        canvas->drawPaint(paint);
        mCapture.endOffscreenCapture(&captureState);
    };

    runAxisPass(halfSurfH, halfResInput, SkV2{1.0f, 0.0f}, "LowRadiusHalfSepH");
    runAxisPass(halfSurfV, halfSurfH->makeTemporaryImage(), SkV2{0.0f, 1.0f}, "LowRadiusHalfSepV");
    return halfSurfV->makeTemporaryImage();
}

sk_sp<SkImage> KawaseBlurDualFilterV2::generateTemporaryImageFromHalfRes(
        SkiaGpuContext* context, const DisplaySettings& /* display */, const uint32_t blurRadius,
        const sk_sp<SkImage>& halfResInput, const SkRect& /* blurRect */) const {
    if (!halfResInput || blurRadius == 0 || blurRadius > 16) {
        return nullptr;
    }
    SFTRACE_INT("KawaseBlur_FilterPasses", 2);
    SFTRACE_INT("KawaseBlur_RequestedRadius", blurRadius);
    return blurLowRadiusHalfRes(context, halfResInput, blurRadius);
}

sk_sp<SkImage> KawaseBlurDualFilterV2::generateTemporaryImageFromQuarterRes(
        SkiaGpuContext* context, const DisplaySettings& /* display */, const uint32_t blurRadius,
        const sk_sp<SkImage>& quarterResInput, const SkRect& blurRect) const {
    if (!quarterResInput || blurRadius < 17) {
        return nullptr;
    }
    const FilterParams params = calculateFilterParams(blurRadius);
    const int filterPasses = params.passes;
    const float filterDepth = params.depth;
    const float step = params.step;
    if (filterPasses <= 0) {
        return quarterResInput;
    }
    SFTRACE_INT("KawaseBlur_FilterPasses", filterPasses);
    SFTRACE_INT("KawaseBlur_RequestedRadius", blurRadius);

    SkIRect targetBlurRect;
    blurRect.roundIn(&targetBlurRect);

    auto makeSurface = [&](float scale, const char* label) -> sk_sp<SkSurface> {
        const int newW =
                std::max(1, static_cast<int>(static_cast<float>(targetBlurRect.width()) / scale));
        const int newH =
                std::max(1, static_cast<int>(static_cast<float>(targetBlurRect.height()) / scale));
        return context->createRenderTarget(quarterResInput->imageInfo().makeWH(newW, newH), label);
    };

    const int eighthW =
            std::max(1, static_cast<int>(static_cast<float>(targetBlurRect.width()) / kScales[1]));
    const int eighthH =
            std::max(1, static_cast<int>(static_cast<float>(targetBlurRect.height()) / kScales[1]));
    const bool useEighthResFastPath =
            blurRadius >= 72 && filterPasses >= 2 && eighthW >= 16 && eighthH >= 16;
    const int minUpsampleLevel = useEighthResFastPath ? 1 : 0;
    const float effectiveStep = useEighthResFastPath
            ? calculateFilterParams(blurRadius, minUpsampleLevel).step
            : step;

    sk_sp<SkSurface> surfaces[kMaxSurfaces];
    SkImageInfo imageInfos[kMaxSurfaces];
    imageInfos[0] = quarterResInput->imageInfo();
    for (int i = minUpsampleLevel; i <= filterPasses; i++) {
        surfaces[i] = makeSurface(kScales[i], "DualKawaseV2_CachedQResStep");
        if (!surfaces[i]) {
            return nullptr;
        }
        imageInfos[i] = surfaces[i]->imageInfo();
    }

    // Downsample directly from immutable cached 1/4-res image into level 1 (1/8-res).
    blurInto(surfaces[1], imageInfos[1].width(), quarterResInput, quarterResInput->bounds(), false,
             0, 1.0f, mHalfResDownSampleBlurEffect, "HalfResDownsampleFromCache");
    for (int i = 1; i < filterPasses; i++) {
        blurInto(surfaces[i + 1], imageInfos[i + 1].width(), surfaces[i]->makeTemporaryImage(),
                 imageInfos[i].bounds(), false, 0, 1.0f, mHalfResDownSampleBlurEffect,
                 "HalfResDownsample");
    }

    if (minUpsampleLevel == 0 && filterDepth < 1.0f) {
        SkPaint copyPaint;
        copyPaint.setBlendMode(SkBlendMode::kSrc);
        surfaces[0]->getCanvas()->drawImage(quarterResInput, 0, 0, SkSamplingOptions(), &copyPaint);
    }

    for (int i = filterPasses - 1; i >= minUpsampleLevel; i--) {
        blurInto(surfaces[i], imageInfos[i].width(), surfaces[i + 1]->makeTemporaryImage(),
                 imageInfos[i + 1].bounds(), false, effectiveStep,
                 std::min(1.0f, filterDepth - i), mUpSampleBlurEffect, "Upsample");
    }
    return surfaces[minUpsampleLevel]->makeTemporaryImage();
}

void KawaseBlurDualFilterV2::firstFrame(LayerSwapChain* swapChain) {
    if (!swapChain) return;
    swapChain->mInitialChainAcquired = false;
}

bool KawaseBlurDualFilterV2::swapChains(LayerSwapChain* swapChain) {
    if (!swapChain) return false;
    auto& chain = *swapChain;
    if (!chain.mNeedsPropagation) return false;

    sk_sp<SkSurface> cascadeNodes[kMaxSurfaces];
    const auto& texBlocks =
            chain.mCurrentIsProtected ? chain.mProtectedTextures : chain.mUnprotectedTextures;
    for (int i = 0; i < kMaxSurfaces; i++) {
        if (texBlocks[i]) {
            cascadeNodes[i] = texBlocks[i]->getOrCreateSurface(chain.mCurrentOutputDataspace);
        }
    }

    if (!cascadeNodes[0]) return false;

    uint8_t writeId = 4 + chain.mIdx;

    // Perform the full cascade blur execution asynchronously, completely outside
    // of the critical path.
    for (int i = 0; i < chain.mFilterPasses; i++) {
        if (!cascadeNodes[i] || !cascadeNodes[i + 1]) break;
        blurInto(cascadeNodes[i + 1], chain.mCurrentImageInfos[i + 1].width(),
                 cascadeNodes[i]->makeTemporaryImage(), chain.mCurrentImageInfos[i].bounds(), true,
                 0, 1.0f, mHalfResDownSampleBlurEffect, "HalfResDownsampleAsync");
    }

    // If filterPasses == 0 (e.g., during fade-out animations to radius 0), neither loop executes.
    // Ensure the trailing lag buffer is updated with the current frame's unblurred input instead of
    // freezing.
    if (chain.mFilterPasses == 0) {
        if (cascadeNodes[writeId] && cascadeNodes[0]) {
            blurInto(cascadeNodes[writeId], chain.mCurrentImageInfos[0].width(),
                     cascadeNodes[0]->makeTemporaryImage(), chain.mCurrentImageInfos[0].bounds(),
                     true, 0, 1.0f, mUpSampleBlurEffect, "ZeroPassLagPrimeAsync");
        }
    }

    for (int i = chain.mFilterPasses - 1; i >= 0; i--) {
        if (!cascadeNodes[i] || !cascadeNodes[i + 1]) break;

        // Redirect the final upsample step directly to the target trailing lag buffer slot to
        // save an extra GPU copy pass.
        sk_sp<SkSurface> targetSurface = (i == 0) ? cascadeNodes[writeId] : cascadeNodes[i];
        LOG_ALWAYS_FATAL_IF(!targetSurface,
                            "KDV2: Target surface for upsample is null (writeId=%u, idx=%u)!",
                            writeId, chain.mIdx);

        const float alpha = std::min(1.0f, chain.mFilterDepth - i);

        // When redirecting the final upsample pass (i == 0) to the trailing lag buffer (writeId),
        // if alpha < 1.0f, blurInto selects SkBlendMode::kSrcOver. Because writeId contains stale
        // blur data from 2 frames ago, blending over it without clearing causes progressive
        // ghosting. To prevent this, prime writeId with the current frame's unblurred input
        // (cascadeNodes[0]) first!
        if (i == 0 && alpha < 1.0f && cascadeNodes[0]) {
            blurInto(targetSurface, chain.mCurrentImageInfos[0].width(),
                     cascadeNodes[0]->makeTemporaryImage(), chain.mCurrentImageInfos[0].bounds(),
                     true, 0, 1.0f, mUpSampleBlurEffect, "UpsampleLagPrimeAsync");
        }

        blurInto(targetSurface, chain.mCurrentImageInfos[i].width(),
                 cascadeNodes[i + 1]->makeTemporaryImage(),
                 chain.mCurrentImageInfos[i + 1].bounds(), true, chain.mStep, alpha,
                 mUpSampleBlurEffect, "UpsampleAsync");
    }

    chain.mIdx = (chain.mIdx + 1) % 2;
    chain.mNeedsPropagation = false;
    return true;
}

bool KawaseBlurDualFilterV2::areBuffersPreallocated(const SkiaGpuContext* context,
                                                    ui::Size displaySize,
                                                    LayerSwapChain* chain) const {
    if (chain == nullptr) return false;
    const bool isProtected = context->supportsProtectedContent();

    // Lie about buffers be preallocated if on the unprotected context in GaneshGL, so that callers
    // don't need to be aware of this nuance of not being supported.
    if (!isProtected &&
        context->getBackend_onlyUseForCriticalWorkarounds() == RenderEngine::SkiaBackend::Ganesh) {
        return true;
    }

    const auto& preallocatedTextures =
            isProtected ? chain->mProtectedTextures : chain->mUnprotectedTextures;
    if (preallocatedTextures[0] == nullptr) {
        return false;
    }

    const ui::Size preallocatedDisplaySize =
            isProtected ? chain->mProtectedDisplaySize : chain->mUnprotectedDisplaySize;
    return displaySize.width <= preallocatedDisplaySize.width &&
            displaySize.height <= preallocatedDisplaySize.height;
}

std::vector<std::shared_ptr<AutoBackendTexture::LocalRef>> KawaseBlurDualFilterV2::allocateBuffers(
        SkiaGpuContext* context, ui::Size size, bool isProtected) {
    std::vector<std::shared_ptr<AutoBackendTexture::LocalRef>> textures;
    if (!isProtected &&
        context->getBackend_onlyUseForCriticalWorkarounds() == RenderEngine::SkiaBackend::Ganesh) {
        return textures;
    }

    const uint64_t usageFlags = isProtected ? kProtectedUsageFlags : kUnprotectedUsageFlags;
    const int32_t side = std::max(size.width, size.height);

    const PixelFormat format = PIXEL_FORMAT_RGBA_8888;

    textures.reserve(kMaxSurfaces);
    size_t totalBytes = 0;
    for (int i = 0; i < kMaxSurfaces; i++) {
        const int newW = std::max(1, static_cast<int>(static_cast<float>(side) / kScales[i]));
        const int newH = std::max(1, static_cast<int>(static_cast<float>(side) / kScales[i]));

        sp<GraphicBuffer> buffer = sp<GraphicBuffer>::make(newW, newH, format, 1, usageFlags,
                                                           "KawaseBlurDualFilterV2");
        if (buffer == nullptr || buffer->initCheck() != OK) {
            ALOGE("Failed to allocate GraphicBuffer for blur pass %d!", i);
            return {};
        }
        std::unique_ptr<SkiaBackendTexture> backendTexture =
                context->makeBackendTexture(buffer->toAHardwareBuffer(), true);
        if (backendTexture == nullptr) {
            ALOGE("Failed to create backend texture for blur pass %d!", i);
            return {};
        }
        auto localRef = std::make_shared<AutoBackendTexture::LocalRef>(std::move(backendTexture),
                                                                       mTextureCleanupMgr);
        textures.push_back(std::move(localRef));
        totalBytes += newW * newH * bytesPerPixel(format);
    }
    ALOGD("Lazily (re)allocated %zu bytes of %s memory for intermediate blur surfaces (%dx%d "
          "display)",
          totalBytes, isProtected ? "protected" : "unprotected", size.width, size.height);
    return textures;
}

void KawaseBlurDualFilterV2::executeCascadeBlur(sk_sp<SkSurface> surfaces[],
                                                const SkImageInfo imageInfos[],
                                                const int filterPasses, const float filterDepth,
                                                const float step,
                                                const bool usesPreallocatedTextures,
                                                const int minUpsampleLevel) const {
    for (int i = 0; i < filterPasses; i++) {
        if (!surfaces[i + 1]) break;
        blurInto(surfaces[i + 1], imageInfos[i + 1].width(), surfaces[i]->makeTemporaryImage(),
                 imageInfos[i].bounds(), usesPreallocatedTextures, 0, 1.0f,
                 mHalfResDownSampleBlurEffect, "HalfResDownsample");
    }
    for (int i = filterPasses - 1; i >= minUpsampleLevel; i--) {
        if (!surfaces[i] || !surfaces[i + 1]) break;
        // Always use mUpSampleBlurEffect so in_crossFade = min(1, filterDepth - i) and step
        // blend every pyramid level continuously with zero pop when filterPasses increments.
        blurInto(surfaces[i], imageInfos[i].width(), surfaces[i + 1]->makeTemporaryImage(),
                 imageInfos[i + 1].bounds(), usesPreallocatedTextures, step,
                 std::min(1.0f, filterDepth - i), mUpSampleBlurEffect, "Upsample");
    }
}

} // namespace skia
} // namespace renderengine
} // namespace android
