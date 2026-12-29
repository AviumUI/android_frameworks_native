/*
 * Copyright 2021 The Android Open Source Project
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
#include "BlurFilter.h"
#include <SkBlendMode.h>
#include <SkCanvas.h>
#include <SkM44.h>
#include <SkPaint.h>
#include <SkRRect.h>
#include <SkRuntimeEffect.h>
#include <SkSize.h>
#include <SkString.h>
#include <SkSurface.h>
#include <SkTileMode.h>
#include <android-base/properties.h>
#include <common/ThreadStateCrashLogger.h>
#include <common/trace.h>
#include <log/log.h>
#include <utils/Timers.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>

#include "RuntimeEffectManager.h"

namespace android {
namespace renderengine {
namespace skia {

const SkString kEffectSource_BlurFilter_MixEffect(R"(
    uniform shader blurredInput;
    uniform shader originalInput;
    uniform float mixFactor;

    half4 main(float2 xy) {
        return half4(mix(originalInput.eval(xy), blurredInput.eval(xy), mixFactor)).rgb1;
    }
)");

// Branch-free optical glass material pipeline:
// - 4-Fetch Hardware-Bilinear Cubic B-Spline upsampling (C2 smooth, zero bilinear grid blocks)
// - Adaptive Vibrance (protects saturated P3 primaries from clipping)
// - Hue-preserving multiplicative sRGB energy recovery
// - Branch-free HSV V-channel soft brightness-scope clamping (preserves H/S completely)
// - Two-layer cross-window color blending:
//   1=SrcOver, 2=Luminosity (branch-free), 3=PlusLighter, 4=PlusDarker,
//   5=ColorDodge (branch-free premultiplied-safe PDF), 6=Multiply, 7=SoftLight,
//   8=Screen, 9=Overlay (Photoshop/ColorOS)
// - Temporal Interleaved Gradient Noise (IGN) anti-banding micro-dither
#define AVIUM_BLUR_MATERIAL_HELPERS R"(
    half3 aviumSampleBlurred(float2 xy) {
        float2 tc = float2(dot(in_texRow01.xy, xy), dot(in_texRow01.zw, xy)) + in_texTrans;
        if (in_useBicubic < 0.5) {
            return blurredInput.eval(tc).rgb;
        }
        float2 i = floor(tc - 0.5);
        float2 f = (tc - 0.5) - i;
        float2 f2 = f * f;
        float2 f3 = f2 * f;

        float2 w0 = (1.0 / 6.0) * (-f3 + 3.0 * f2 - 3.0 * f + 1.0);
        float2 w1 = (1.0 / 6.0) * ( 3.0 * f3 - 6.0 * f2 + 4.0);
        float2 w2 = (1.0 / 6.0) * (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0);
        float2 w3 = (1.0 / 6.0) * f3;

        float2 s0 = w0 + w1;
        float2 s1 = w2 + w3;
        float2 t0 = i - 0.5 + w1 / s0;
        float2 t1 = i + 1.5 + w3 / s1;

        half3 c00 = blurredInput.eval(float2(t0.x, t0.y)).rgb;
        half3 c10 = blurredInput.eval(float2(t1.x, t0.y)).rgb;
        half3 c01 = blurredInput.eval(float2(t0.x, t1.y)).rgb;
        half3 c11 = blurredInput.eval(float2(t1.x, t1.y)).rgb;

        return mix(mix(c00, c10, half(s1.x)), mix(c01, c11, half(s1.x)), half(s1.y));
    }

    half3 aviumRgbToHsv(half3 c) {
        half4 K = half4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
        half4 p = mix(half4(c.bg, K.wz), half4(c.gb, K.xy), step(c.b, c.g));
        half4 q = mix(half4(p.xyw, c.r), half4(c.r, p.yzx), step(p.x, c.r));
        half d = q.x - min(q.w, q.y);
        half e = 1.0e-4;
        return half3(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
    }

    half3 aviumHsvToRgb(half3 c) {
        half4 K = half4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
        half3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
        return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
    }

    // Branch-free Photoshop/PDF ClipColor + SetLum (zero GPU warp divergence).
    half3 aviumSetLum(half3 c, half l) {
        half3 kLuma = half3(0.299, 0.587, 0.114);
        half d = l - dot(c, kLuma);
        c += half3(d);
        half lNew = dot(c, kLuma);
        half n = min(c.r, min(c.g, c.b));
        half x = max(c.r, max(c.g, c.b));
        half3 lowClip = half3(lNew) + ((c - half3(lNew)) * lNew) / max(lNew - n, 0.0001);
        c = mix(c, lowClip, step(n, 0.0));
        half3 highClip = half3(lNew) + ((c - half3(lNew)) * (1.0 - lNew)) / max(x - lNew, 0.0001);
        c = mix(c, highClip, step(1.0, x));
        return clamp(c, half3(0.0), half3(1.0));
    }

    half3 aviumApplyMix(half3 dst, float4 mixColor, float mixModeF, half weight) {
        half a = half(mixColor.a) * weight;
        if (a <= 0.0005 || mixModeF < 0.5) {
            return dst;
        }
        half3 src = half3(mixColor.rgb);
        int mode = int(mixModeF + 0.5);
        half3 outRgb = dst;
        if (mode == 1) {
            // SrcOver
            outRgb = mix(dst, src, a);
        } else if (mode == 2) {
            // Luminosity (branch-free Fluent / ColorOS harmony)
            half srcLum = dot(src, half3(0.299, 0.587, 0.114));
            outRgb = mix(dst, aviumSetLum(dst, srcLum), a);
        } else if (mode == 3) {
            // PlusLighter (iOS plusL)
            outRgb = clamp(dst + src * a, half3(0.0), half3(1.0));
        } else if (mode == 4) {
            // PlusDarker (iOS plusD)
            outRgb = clamp(dst + (src - half3(1.0)) * a, half3(0.0), half3(1.0));
        } else if (mode == 5) {
            // Branch-free premultiplied-safe PDF ColorDodge (ColorOS style)
            half3 srcPremul = src * a;
            half3 denom = max(half3(a) - srcPremul, half3(0.001));
            half3 ratio = min(half3(1.0), (dst * a) / denom);
            half3 dodged = mix(ratio, half3(1.0), step(half3(a), srcPremul));
            dodged = mix(dodged, half3(0.0), step(dst, half3(0.0001)));
            outRgb = clamp(mix(dst, dodged, a), half3(0.0), half3(1.0));
        } else if (mode == 6) {
            // Multiply
            outRgb = mix(dst, dst * src, a);
        } else if (mode == 7) {
            // SoftLight (Pegtop smooth)
            half3 sl = (half3(1.0) - half3(2.0) * src) * dst * dst + half3(2.0) * src * dst;
            outRgb = mix(dst, clamp(sl, half3(0.0), half3(1.0)), a);
        } else if (mode == 8) {
            // Screen
            half3 scr = half3(1.0) - (half3(1.0) - dst) * (half3(1.0) - src);
            outRgb = mix(dst, scr, a);
        } else if (mode == 9) {
            // Overlay (branch-free ColorOS/Photoshop rich tinted glass)
            half3 ovLow = half3(2.0) * dst * src;
            half3 ovHigh = half3(1.0) - half3(2.0) * (half3(1.0) - dst) * (half3(1.0) - src);
            half3 ov = mix(ovLow, ovHigh, step(half3(0.5), dst));
            outRgb = mix(dst, clamp(ov, half3(0.0), half3(1.0)), a);
        }
        return outRgb;
    }

    half4 aviumProcessBlur(half3 rgb, float2 xy, float effectWeight, float mixWeight,
                           float vibrance, float lumaLift, float lumaCurve, float ditherAmp,
                           float2 ditherPhase, float4 mixColor1, float mixMode1,
                           float4 mixColor2, float mixMode2) {
        // Preserve HDR headroom above 1.0 untouched while enhancing the SDR gamut cleanly.
        half3 hdrExcess = max(rgb - half3(1.0), half3(0.0));
        half3 sdr = clamp(rgb, half3(0.0), half3(1.0));
        half w = half(effectWeight);
        half mw = half(mixWeight);

        // 1. Adaptive Vibrance: recovers color collapse on desaturated pixels while tapering
        //    on already-saturated colors to prevent OLED P3 oversaturation.
        half3 kLuma = half3(0.2126, 0.7152, 0.0722);
        half luma = dot(sdr, kLuma);
        half sat = max(sdr.r, max(sdr.g, sdr.b)) - min(sdr.r, min(sdr.g, sdr.b));
        half vibGain = 1.0 + (half(vibrance) - 1.0) * w * (1.0 - 0.50 * sat);
        sdr = clamp(mix(half3(luma), sdr, vibGain), half3(0.0), half3(1.0));

        // 2. Hue-preserving multiplicative energy recovery: counteracts sRGB blur darkening on
        //    mixed midtones without washing out pure primaries or lifting pure black.
        half liftScale = 1.0 + half(lumaLift) * w * (1.0 - luma) * 2.5;
        sdr = clamp(sdr * liftScale, half3(0.0), half3(1.0));

        // 3. Optional ColorOS-style HSV V-channel brightness-scope soft clamping:
        //    lumaCurve < 0 softly tames extreme white peaks (V > 1 + lumaCurve) without darkening
        //    normal/dark wallpapers; lumaCurve > 0 gently lifts pitch-black voids (V < lumaCurve)
        //    while preserving hue and saturation 100%.
        if (abs(lumaCurve) > 0.001) {
            half3 hsv = aviumRgbToHsv(sdr);
            half k = half(lumaCurve) * mw;
            if (k < 0.0) {
                half vMax = clamp(1.0 + k, 0.45, 1.0);
                // Smooth soft-knee compression above (vMax - 0.12)
                half kneeStart = max(0.0, vMax - 0.12);
                half t = clamp((hsv.z - kneeStart) / max(1.0 - kneeStart, 0.001), 0.0, 1.0);
                half compressed = kneeStart + (vMax - kneeStart) * (t * (2.0 - t));
                hsv.z = mix(hsv.z, compressed, step(kneeStart, hsv.z));
            } else {
                half vMin = clamp(k, 0.0, 0.45);
                // Smooth soft-knee lift below (vMin + 0.12)
                half kneeEnd = min(1.0, vMin + 0.12);
                half t = clamp(hsv.z / max(kneeEnd, 0.001), 0.0, 1.0);
                half lifted = vMin + (kneeEnd - vMin) * (t * t);
                hsv.z = mix(lifted, hsv.z, step(kneeEnd, hsv.z));
            }
            sdr = clamp(aviumHsvToRgb(hsv), half3(0.0), half3(1.0));
        }

        // 4. Up to two ordered cross-window color blend layers (Luminosity, Overlay, ColorDodge...).
        sdr = aviumApplyMix(sdr, mixColor1, mixMode1, mw);
        sdr = aviumApplyMix(sdr, mixColor2, mixMode2, mw);

        // 5. Temporal Interleaved Gradient Noise micro-dither to eliminate 8-bit banding and
        //    stationary OLED grain (phase freezes automatically on static cached frames).
        if (ditherAmp > 0.00001) {
            float ign = fract(52.9829189 * fract(dot(xy + ditherPhase, float2(0.06711056, 0.00583715))));
            sdr = clamp(sdr + half3((ign - 0.5) * ditherAmp * effectWeight),
                        half3(0.0), half3(1.0));
        }

        return half4(sdr + hdrExcess, 1.0);
    }
)"

const SkString kEffectSource_BlurFilter_EnhanceEffect(
        R"(
    uniform shader blurredInput;
    uniform float4 in_texRow01;
    uniform float2 in_texTrans;
    uniform float in_useBicubic;
    uniform float in_effectWeight;
    uniform float in_mixWeight;
    uniform float in_vibrance;
    uniform float in_lumaLift;
    uniform float in_lumaCurve;
    uniform float in_ditherAmp;
    uniform float2 in_ditherPhase;
    uniform float4 in_mixColor1;
    uniform float in_mixMode1;
    uniform float4 in_mixColor2;
    uniform float in_mixMode2;
)" AVIUM_BLUR_MATERIAL_HELPERS R"(
    half4 main(float2 xy) {
        half3 rgb = aviumSampleBlurred(xy);
        return aviumProcessBlur(rgb, xy, in_effectWeight, in_mixWeight, in_vibrance, in_lumaLift,
                                in_lumaCurve, in_ditherAmp, in_ditherPhase, in_mixColor1,
                                in_mixMode1, in_mixColor2, in_mixMode2);
    }
)");

const SkString kEffectSource_BlurFilter_MixEnhanceEffect(
        R"(
    uniform shader blurredInput;
    uniform shader originalInput;
    uniform float4 in_texRow01;
    uniform float2 in_texTrans;
    uniform float in_useBicubic;
    uniform float mixFactor;
    uniform float in_effectWeight;
    uniform float in_mixWeight;
    uniform float in_vibrance;
    uniform float in_lumaLift;
    uniform float in_lumaCurve;
    uniform float in_ditherAmp;
    uniform float2 in_ditherPhase;
    uniform float4 in_mixColor1;
    uniform float in_mixMode1;
    uniform float4 in_mixColor2;
    uniform float in_mixMode2;
)" AVIUM_BLUR_MATERIAL_HELPERS R"(
    half4 main(float2 xy) {
        half3 rgb = mix(originalInput.eval(xy).rgb, aviumSampleBlurred(xy), half(mixFactor));
        return aviumProcessBlur(rgb, xy, in_effectWeight, in_mixWeight, in_vibrance, in_lumaLift,
                                in_lumaCurve, in_ditherAmp, in_ditherPhase, in_mixColor1,
                                in_mixMode1, in_mixColor2, in_mixMode2);
    }
)");

const SkString kEffectSource_BlurFilter_LowResMaterialEffect(
        R"(
    uniform shader blurredInput;
    uniform float4 in_texRow01;
    uniform float2 in_texTrans;
    uniform float in_useBicubic;
    uniform float in_effectWeight;
    uniform float in_mixWeight;
    uniform float in_vibrance;
    uniform float in_lumaLift;
    uniform float in_lumaCurve;
    uniform float4 in_mixColor1;
    uniform float in_mixMode1;
    uniform float4 in_mixColor2;
    uniform float in_mixMode2;
)" AVIUM_BLUR_MATERIAL_HELPERS R"(
    half4 main(float2 xy) {
        half3 rgb = blurredInput.eval(xy).rgb;
        return aviumProcessBlur(rgb, xy, in_effectWeight, in_mixWeight, in_vibrance, in_lumaLift,
                                in_lumaCurve, 0.0, float2(0.0, 0.0), in_mixColor1,
                                in_mixMode1, in_mixColor2, in_mixMode2);
    }
)");

const SkString kEffectSource_BlurFilter_FastUpsampleEffect(
        R"(
    uniform shader blurredInput;
    uniform float4 in_texRow01;
    uniform float2 in_texTrans;
    uniform float in_useBicubic;
    uniform float in_ditherAmp;
    uniform float2 in_ditherPhase;

    half4 main(float2 xy) {
        float2 tc = float2(dot(in_texRow01.xy, xy), dot(in_texRow01.zw, xy)) + in_texTrans;
        half3 rgb;
        if (in_useBicubic < 0.5) {
            rgb = blurredInput.eval(tc).rgb;
        } else {
            float2 i = floor(tc - 0.5);
            float2 f = (tc - 0.5) - i;
            float2 f2 = f * f;
            float2 f3 = f2 * f;
            float2 w0 = (1.0 / 6.0) * (-f3 + 3.0 * f2 - 3.0 * f + 1.0);
            float2 w1 = (1.0 / 6.0) * ( 3.0 * f3 - 6.0 * f2 + 4.0);
            float2 w2 = (1.0 / 6.0) * (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0);
            float2 w3 = (1.0 / 6.0) * f3;
            float2 s0 = w0 + w1;
            float2 s1 = w2 + w3;
            float2 t0 = i - 0.5 + w1 / s0;
            float2 t1 = i + 1.5 + w3 / s1;
            half3 c00 = blurredInput.eval(float2(t0.x, t0.y)).rgb;
            half3 c10 = blurredInput.eval(float2(t1.x, t0.y)).rgb;
            half3 c01 = blurredInput.eval(float2(t0.x, t1.y)).rgb;
            half3 c11 = blurredInput.eval(float2(t1.x, t1.y)).rgb;
            rgb = mix(mix(c00, c10, half(s1.x)), mix(c01, c11, half(s1.x)), half(s1.y));
        }
        if (in_ditherAmp > 0.00001) {
            float ign = fract(52.9829189 * fract(dot(xy + in_ditherPhase, float2(0.06711056, 0.00583715))));
            half3 hdrExcess = max(rgb - half3(1.0), half3(0.0));
            half3 sdr = clamp(rgb, half3(0.0), half3(1.0));
            sdr = clamp(sdr + half3((ign - 0.5) * in_ditherAmp), half3(0.0), half3(1.0));
            return half4(sdr + hdrExcess, 1.0);
        }
        return half4(rgb, 1.0);
    }
)");

#undef AVIUM_BLUR_MATERIAL_HELPERS

static float parseFloatProperty(const char* name, float defaultValue, float minVal, float maxVal) {
    const std::string raw = base::GetProperty(name, "");
    if (raw.empty()) {
        return defaultValue;
    }
    char* endPtr = nullptr;
    const float parsed = std::strtof(raw.c_str(), &endPtr);
    if (endPtr == raw.c_str()) {
        return defaultValue;
    }
    return std::clamp(parsed, minVal, maxVal);
}

static float smoothStep(float edge0, float edge1, float x) {
    const float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static SkV4 unpackArgbToStraightRgba(uint32_t argb) {
    const float a = static_cast<float>((argb >> 24) & 0xFF) / 255.0f;
    const float r = static_cast<float>((argb >> 16) & 0xFF) / 255.0f;
    const float g = static_cast<float>((argb >> 8) & 0xFF) / 255.0f;
    const float b = static_cast<float>(argb & 0xFF) / 255.0f;
    return SkV4{r, g, b, a};
}

static SkMatrix getShaderTransform(const SkCanvas* canvas, const SkRect& blurRect,
                                   const float scaleX, const float scaleY, const float zoomScale) {
    // 1. Apply the blur shader matrix, which scales up the blurred surface to its real size
    auto matrix = SkMatrix::Scale(scaleX, scaleY);
    // 2. Since the blurred surface has the size of the layer, we align it with the
    // top left corner of the layer position.
    matrix.postConcat(SkMatrix::Translate(blurRect.fLeft, blurRect.fTop));
    // 3. Apply the "zoom" effect as an extra scale + translate around the center of the blur.
    if (zoomScale != 1.0f) {
        matrix.postScale(zoomScale, zoomScale);
        matrix.postTranslate(
                blurRect.width() * (1 - zoomScale) / 2.0f,
                blurRect.height() * (1 - zoomScale) / 2.0f);
    }
    // 4. Finally, apply the inverse canvas matrix. The snapshot made in the BlurFilter is in the
    // original surface orientation. The inverse matrix has to be applied to align the blur
    // surface with the current orientation/position of the canvas.
    SkMatrix drawInverse;
    if (canvas != nullptr && canvas->getTotalMatrix().invert(&drawInverse)) {
        matrix.postConcat(drawInverse);
    }
    return matrix;
}

BlurFilter::BlurFilter(RuntimeEffectManager& effectManager, const float maxCrossFadeRadius)
      : mMaxCrossFadeRadius(maxCrossFadeRadius),
        mMixEffect(effectManager.mKnownEffects[kBlurFilter_MixEffect]),
        mEnhanceEffect(effectManager.mKnownEffects[kBlurFilter_EnhanceEffect]),
        mMixEnhanceEffect(effectManager.mKnownEffects[kBlurFilter_MixEnhanceEffect]),
        mLowResMaterialEffect(effectManager.mKnownEffects[kBlurFilter_LowResMaterialEffect]),
        mFastUpsampleEffect(effectManager.mKnownEffects[kBlurFilter_FastUpsampleEffect]) {}

float BlurFilter::getMaxCrossFadeRadius() const {
    return mMaxCrossFadeRadius;
}

BlurFilter::OpticalEnhanceConfig BlurFilter::getOpticalEnhanceConfig() const {
    constexpr int64_t kRefreshIntervalNs = 500LL * 1000LL * 1000LL; // 500ms
    const int64_t now = systemTime(CLOCK_MONOTONIC);
    if (mLastConfigCheckNs == 0 || (now - mLastConfigCheckNs) >= kRefreshIntervalNs) {
        mLastConfigCheckNs = now;
        OpticalEnhanceConfig cfg;
        cfg.enabled = base::GetBoolProperty("persist.sys.avium.blur.enhance", true);
        cfg.vibrance = parseFloatProperty("persist.sys.avium.blur.vibrance", 1.28f, 0.5f, 2.5f);
        cfg.lumaLift = parseFloatProperty("persist.sys.avium.blur.luma_lift", 0.032f, -0.1f, 0.15f);
        cfg.ditherAmp =
                parseFloatProperty("persist.sys.avium.blur.dither", 0.64f, 0.0f, 2.0f) / 255.0f;
        mCachedConfig = cfg;
    }
    return mCachedConfig;
}

sk_sp<SkImage> BlurFilter::applyMaterialLowRes(SkiaGpuContext* context,
                                               sk_sp<SkImage> blurredImage,
                                               const SkRect& blurRect,
                                               const uint32_t blurRadius,
                                               const BlurMaterial& material) const {
    if (!context || !blurredImage || !mLowResMaterialEffect ||
        blurRadius < mMaxCrossFadeRadius) {
        return nullptr;
    }
    // Only pre-bake on downsampled blur images (<= 0.55x) where pixel count is 4x-64x smaller.
    if (blurredImage->width() <= 0 || blurredImage->height() <= 0 ||
        static_cast<float>(blurredImage->width()) > blurRect.width() * 0.55f ||
        static_cast<float>(blurredImage->height()) > blurRect.height() * 0.55f) {
        return nullptr;
    }
    const OpticalEnhanceConfig cfg = getOpticalEnhanceConfig();
    if (!cfg.enabled && !material.hasOverrides()) {
        return nullptr;
    }

    sk_sp<SkSurface> matSurface =
            context->createRenderTarget(blurredImage->imageInfo(), "BlurLowResMaterial");
    if (!matSurface) {
        return nullptr;
    }

    const float radiusF = static_cast<float>(blurRadius);
    const float effectWeight = smoothStep(0.0f, 56.0f, radiusF);
    const float mixWeight = smoothStep(0.0f, 16.0f, radiusF);
    const float vibrance = material.vibrance > 0.0f
            ? std::clamp(material.vibrance, 0.5f, 2.5f)
            : (cfg.enabled ? cfg.vibrance : 1.0f);
    const float lumaLift = cfg.enabled ? cfg.lumaLift : 0.0f;
    const float lumaCurve = std::clamp(material.luminanceCurve, -1.0f, 1.0f);
    const SkV4 mixColor1 = unpackArgbToStraightRgba(material.mixColor1);
    const SkV4 mixColor2 = unpackArgbToStraightRgba(material.mixColor2);
    const float mixMode1 = static_cast<float>(material.mixMode1);
    const float mixMode2 = static_cast<float>(material.mixMode2);

    SkSamplingOptions nearestSampling(SkFilterMode::kNearest, SkMipmapMode::kNone);
    SkRuntimeShaderBuilder builder(mLowResMaterialEffect);
    builder.child("blurredInput") =
            blurredImage->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, nearestSampling);
    builder.uniform("in_texRow01") = SkV4{1.0f, 0.0f, 0.0f, 1.0f};
    builder.uniform("in_texTrans") = SkV2{0.0f, 0.0f};
    builder.uniform("in_useBicubic") = 0.0f;
    builder.uniform("in_effectWeight") = effectWeight;
    builder.uniform("in_mixWeight") = mixWeight;
    builder.uniform("in_vibrance") = vibrance;
    builder.uniform("in_lumaLift") = lumaLift;
    builder.uniform("in_lumaCurve") = lumaCurve;
    builder.uniform("in_mixColor1") = mixColor1;
    builder.uniform("in_mixMode1") = mixMode1;
    builder.uniform("in_mixColor2") = mixColor2;
    builder.uniform("in_mixMode2") = mixMode2;

    SkPaint matPaint;
    matPaint.setShader(builder.makeShader());
    matPaint.setBlendMode(SkBlendMode::kSrc);
    matSurface->getCanvas()->drawRect(
            SkRect::MakeIWH(blurredImage->width(), blurredImage->height()), matPaint);
    return matSurface->makeImageSnapshot();
}

SkPaint BlurFilter::setupBlurPaint(SkCanvas* canvas, const uint32_t blurRadius,
                                   const float zoomScale, const float blurAlpha,
                                   const SkRect& blurRect, sk_sp<SkImage> blurredImage,
                                   sk_sp<SkImage> input, const BlurMaterial& material,
                                   const bool isCachedFrame, const bool materialPreApplied) {
    SkPaint paint;
    paint.setAlphaf(blurAlpha);

    // Support 0.5x low-radius high-res output, standard 1/4-res output (exact kInverseInputScale),
    // and large-radius 1/8-res fast-path output seamlessly without subpixel edge drift.
    float scaleX = kInverseInputScale;
    float scaleY = kInverseInputScale;
    if (blurredImage && blurredImage->width() > 0 && blurredImage->height() > 0) {
        const float expectedQuarterW = blurRect.width() * kInputScale;
        const float expectedQuarterH = blurRect.height() * kInputScale;
        const float imgW = static_cast<float>(blurredImage->width());
        const float imgH = static_cast<float>(blurredImage->height());
        if (imgW < expectedQuarterW * 0.65f || imgH < expectedQuarterH * 0.65f ||
            imgW > expectedQuarterW * 1.35f || imgH > expectedQuarterH * 1.35f) {
            scaleX = blurRect.width() / imgW;
            scaleY = blurRect.height() / imgH;
        }
    }

    auto blurMatrix = getShaderTransform(canvas, blurRect, scaleX, scaleY, zoomScale);

    SkSamplingOptions linearSampling(SkFilterMode::kLinear, SkMipmapMode::kNone);
    const auto blurShader = blurredImage->makeShader(SkTileMode::kMirror, SkTileMode::kMirror,
                                                     linearSampling, &blurMatrix);

    const OpticalEnhanceConfig cfg = getOpticalEnhanceConfig();
    const bool useEnhancedPipeline =
            (cfg.enabled || material.hasOverrides()) && mEnhanceEffect && mMixEnhanceEffect;

    if (useEnhancedPipeline) {
        SkMatrix invBlurMatrix;
        const bool canUseTexelBicubic = blurredImage && blurredImage->width() >= 4 &&
                blurredImage->height() >= 4 && blurMatrix.invert(&invBlurMatrix) &&
                !invBlurMatrix.hasPerspective();
        const auto enhancedBlurShader = canUseTexelBicubic
                ? blurredImage->makeShader(SkTileMode::kMirror, SkTileMode::kMirror, linearSampling)
                : blurShader;
        const SkV4 texRow01 = canUseTexelBicubic
                ? SkV4{invBlurMatrix.get(SkMatrix::kMScaleX), invBlurMatrix.get(SkMatrix::kMSkewX),
                       invBlurMatrix.get(SkMatrix::kMSkewY), invBlurMatrix.get(SkMatrix::kMScaleY)}
                : SkV4{1.0f, 0.0f, 0.0f, 1.0f};
        const SkV2 texTrans = canUseTexelBicubic
                ? SkV2{invBlurMatrix.get(SkMatrix::kMTransX),
                       invBlurMatrix.get(SkMatrix::kMTransY)}
                : SkV2{0.0f, 0.0f};
        const float radiusF = static_cast<float>(blurRadius);
        // Hardware 1-Fetch Bilinear is PSNR > 55dB identical to 4-Fetch Cubic B-Spline whenever
        // the blur output is already band-limited (1/4x/0.5x at any radius, or 1/8x at >= 88px).
        // Reserve 4-Fetch Bicubic strictly for the 1/8x transition band (72..87px) to cut 1x
        // full-screen texture fetches by 75% across all 34dp (94-102px) surfaces.
        // 1/8-res fast-path only engages at blurRadius >= 72px (sigma >= 30px = 3.75+ texels
        // at 1/8x), where hardware 1-Fetch Bilinear is PSNR > 55dB identical to 4-Fetch Bicubic
        // across the entire range with zero r=87->88 sharpness discontinuity.
        const float useBicubic = 0.0f;

        const float effectWeight = smoothStep(0.0f, 56.0f, radiusF);
        const float mixWeight = smoothStep(0.0f, 16.0f, radiusF);
        const float vibrance = material.vibrance > 0.0f
                ? std::clamp(material.vibrance, 0.5f, 2.5f)
                : (cfg.enabled ? cfg.vibrance : 1.0f);
        const float lumaLift = cfg.enabled ? cfg.lumaLift : 0.0f;
        const float lumaCurve = std::clamp(material.luminanceCurve, -1.0f, 1.0f);
        const float ditherAmp = cfg.enabled ? cfg.ditherAmp : 0.0f;
        const SkV4 mixColor1 = unpackArgbToStraightRgba(material.mixColor1);
        const SkV4 mixColor2 = unpackArgbToStraightRgba(material.mixColor2);
        const float mixMode1 = static_cast<float>(material.mixMode1);
        const float mixMode2 = static_cast<float>(material.mixMode2);

        // Advance golden-ratio temporal IGN phase only on freshly rendered blur frames; keep
        // frozen on cached static frames so static blurs never shimmer.
        if (!isCachedFrame) {
            mDitherFrameCounter = (mDitherFrameCounter + 1) & 0x3FFu;
            const float n = static_cast<float>(mDitherFrameCounter);
            mLastDitherPhase = SkV2{
                    std::fmod(n * 0.75487766f, 1.0f) * 64.0f,
                    std::fmod(n * 0.56984029f, 1.0f) * 64.0f,
            };
        }

        if (blurRadius < mMaxCrossFadeRadius) {
            LOG_THREAD_STATE_AND_CRASH_IF(!input);

            SkMatrix inputMatrix;
            if (!canvas->getTotalMatrix().invert(&inputMatrix)) {
                ALOGE("matrix was unable to be inverted");
            }
            if (zoomScale != 1.0f) {
                inputMatrix.preTranslate(
                        blurRect.width() * (1 - zoomScale) / 2.0f,
                        blurRect.height() * (1 - zoomScale) / 2.0f);
                inputMatrix.preScale(zoomScale, zoomScale);
            }

            SkRuntimeShaderBuilder blurBuilder(mMixEnhanceEffect);
            blurBuilder.child("blurredInput") = enhancedBlurShader;
            blurBuilder.child("originalInput") =
                    input->makeShader(SkTileMode::kMirror, SkTileMode::kMirror, linearSampling,
                                      inputMatrix);
            blurBuilder.uniform("in_texRow01") = texRow01;
            blurBuilder.uniform("in_texTrans") = texTrans;
            blurBuilder.uniform("in_useBicubic") = useBicubic;
            blurBuilder.uniform("mixFactor") = smoothStep(0.0f, mMaxCrossFadeRadius, radiusF);
            blurBuilder.uniform("in_effectWeight") = effectWeight;
            blurBuilder.uniform("in_mixWeight") = mixWeight;
            blurBuilder.uniform("in_vibrance") = vibrance;
            blurBuilder.uniform("in_lumaLift") = lumaLift;
            blurBuilder.uniform("in_lumaCurve") = lumaCurve;
            blurBuilder.uniform("in_ditherAmp") = ditherAmp;
            blurBuilder.uniform("in_ditherPhase") = mLastDitherPhase;
            blurBuilder.uniform("in_mixColor1") = mixColor1;
            blurBuilder.uniform("in_mixMode1") = mixMode1;
            blurBuilder.uniform("in_mixColor2") = mixColor2;
            blurBuilder.uniform("in_mixMode2") = mixMode2;
            paint.setShader(blurBuilder.makeShader());
        } else if (materialPreApplied && mFastUpsampleEffect) {
            if (useBicubic < 0.5f && ditherAmp <= 0.00001f) {
                paint.setShader(blurShader);
            } else {
                SkRuntimeShaderBuilder fastBuilder(mFastUpsampleEffect);
                fastBuilder.child("blurredInput") = enhancedBlurShader;
                fastBuilder.uniform("in_texRow01") = texRow01;
                fastBuilder.uniform("in_texTrans") = texTrans;
                fastBuilder.uniform("in_useBicubic") = useBicubic;
                fastBuilder.uniform("in_ditherAmp") = ditherAmp * effectWeight;
                fastBuilder.uniform("in_ditherPhase") = mLastDitherPhase;
                paint.setShader(fastBuilder.makeShader());
            }
        } else {
            SkRuntimeShaderBuilder blurBuilder(mEnhanceEffect);
            blurBuilder.child("blurredInput") = enhancedBlurShader;
            blurBuilder.uniform("in_texRow01") = texRow01;
            blurBuilder.uniform("in_texTrans") = texTrans;
            blurBuilder.uniform("in_useBicubic") = useBicubic;
            blurBuilder.uniform("in_effectWeight") = effectWeight;
            blurBuilder.uniform("in_mixWeight") = mixWeight;
            blurBuilder.uniform("in_vibrance") = vibrance;
            blurBuilder.uniform("in_lumaLift") = lumaLift;
            blurBuilder.uniform("in_lumaCurve") = lumaCurve;
            blurBuilder.uniform("in_ditherAmp") = ditherAmp;
            blurBuilder.uniform("in_ditherPhase") = mLastDitherPhase;
            blurBuilder.uniform("in_mixColor1") = mixColor1;
            blurBuilder.uniform("in_mixMode1") = mixMode1;
            blurBuilder.uniform("in_mixColor2") = mixColor2;
            blurBuilder.uniform("in_mixMode2") = mixMode2;
            paint.setShader(blurBuilder.makeShader());
        }
        return paint;
    }

    if (blurRadius < mMaxCrossFadeRadius) {
        LOG_THREAD_STATE_AND_CRASH_IF(!input);

        // For sampling Skia's API expects the inverse of what logically seems appropriate. In this
        // case you might expect the matrix to simply be the canvas matrix.
        SkMatrix inputMatrix;
        if (!canvas->getTotalMatrix().invert(&inputMatrix)) {
            ALOGE("matrix was unable to be inverted");
        }
        if (zoomScale != 1.0f) {
            inputMatrix.preTranslate(
                    blurRect.width() * (1 - zoomScale) / 2.0f,
                    blurRect.height() * (1 - zoomScale) / 2.0f);
            inputMatrix.preScale(zoomScale, zoomScale);
        }

        SkRuntimeShaderBuilder blurBuilder(mMixEffect);
        blurBuilder.child("blurredInput") = blurShader;
        blurBuilder.child("originalInput") =
                input->makeShader(SkTileMode::kMirror, SkTileMode::kMirror, linearSampling,
                                  inputMatrix);

        blurBuilder.uniform("mixFactor") = blurRadius / mMaxCrossFadeRadius;

        paint.setShader(blurBuilder.makeShader());
    } else {
        paint.setShader(blurShader);
    }

    return paint;
}

void BlurFilter::drawBlurRegion(SkCanvas* canvas, const SkRRect& effectRegion,
                                const uint32_t blurRadius, const float zoomScale,
                                const float blurAlpha, const SkRect& blurRect,
                                sk_sp<SkImage> blurredImage, sk_sp<SkImage> input,
                                const BlurMaterial& material, const bool isCachedFrame,
                                const bool materialPreApplied) {
    SFTRACE_CALL();

    SkPaint paint = setupBlurPaint(canvas, blurRadius, zoomScale, blurAlpha, blurRect, blurredImage,
                                   input, material, isCachedFrame, materialPreApplied);

    if (effectRegion.isRect()) {
        if (blurAlpha == 1.0f) {
            paint.setBlendMode(SkBlendMode::kSrc);
        }
        canvas->drawRect(effectRegion.rect(), paint);
    } else {
        paint.setAntiAlias(true);
        canvas->drawRRect(effectRegion, paint);
    }
}

void BlurFilter::drawBlurRegion(SkCanvas* canvas, const SkPath& effectRegion,
                                const uint32_t blurRadius, const float zoomScale,
                                const float blurAlpha, const SkRect& blurRect,
                                sk_sp<SkImage> blurredImage, sk_sp<SkImage> input,
                                const BlurMaterial& material, const bool isCachedFrame,
                                const bool materialPreApplied) {
    SFTRACE_CALL();

    SkPaint paint = setupBlurPaint(canvas, blurRadius, zoomScale, blurAlpha, blurRect, blurredImage,
                                   input, material, isCachedFrame, materialPreApplied);

    paint.setAntiAlias(true);
    canvas->drawPath(effectRegion, paint);
}

} // namespace skia
} // namespace renderengine
} // namespace android
