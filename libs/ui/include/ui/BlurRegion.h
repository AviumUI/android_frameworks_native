/*
 * Copyright 2020 The Android Open Source Project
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

#pragma once

#include <inttypes.h>
#include <iosfwd>
#include <iostream>
#include <vector>

#include <math/HashCombine.h>

namespace android {

enum class BlurMixMode : uint8_t {
    None = 0,
    SrcOver = 1,
    Luminosity = 2,
    PlusLighter = 3,
    PlusDarker = 4,
    ColorDodge = 5,
    Multiply = 6,
    SoftLight = 7,
    Screen = 8,
    Overlay = 9,
};

struct BlurMaterial {
    // Adaptive vibrance multiplier override. <= 0.0f uses the system optical enhancement default.
    float vibrance = 0.0f;
    // Dynamic range compression curve in [-1.0, 1.0].
    // > 0.0 lifts shadows and softens highlights (light frosted glass);
    // < 0.0 compresses harsh bright peaks (dark frosted glass).
    float luminanceCurve = 0.0f;
    // Up to two ordered color-blending layers composited directly over the blurred backdrop
    // in a single RenderEngine pass. Colors are packed ARGB8888 (0xAARRGGBB).
    uint32_t mixColor1 = 0;
    uint8_t mixMode1 = static_cast<uint8_t>(BlurMixMode::None);
    uint32_t mixColor2 = 0;
    uint8_t mixMode2 = static_cast<uint8_t>(BlurMixMode::None);

    inline bool hasCustomMix() const {
        return (mixMode1 != static_cast<uint8_t>(BlurMixMode::None) && ((mixColor1 >> 24) != 0)) ||
                (mixMode2 != static_cast<uint8_t>(BlurMixMode::None) && ((mixColor2 >> 24) != 0));
    }

    inline bool hasOverrides() const {
        return vibrance > 0.0f || luminanceCurve != 0.0f || hasCustomMix();
    }

    inline bool operator==(const BlurMaterial& other) const {
        return vibrance == other.vibrance && luminanceCurve == other.luminanceCurve &&
                mixColor1 == other.mixColor1 && mixMode1 == other.mixMode1 &&
                mixColor2 == other.mixColor2 && mixMode2 == other.mixMode2;
    }

    inline bool operator!=(const BlurMaterial& other) const { return !(*this == other); }
};

struct BlurRegion {
    uint32_t blurRadius;
    float cornerRadiusTLX;
    float cornerRadiusTLY;
    float cornerRadiusTRX;
    float cornerRadiusTRY;
    float cornerRadiusBLX;
    float cornerRadiusBLY;
    float cornerRadiusBRX;
    float cornerRadiusBRY;
    float alpha;
    int left;
    int top;
    int right;
    int bottom;
    std::vector<uint8_t> pathData;
    BlurMaterial material = {};

    inline bool operator==(const BlurRegion& other) const {
        return blurRadius == other.blurRadius && cornerRadiusTLX == other.cornerRadiusTLX &&
                cornerRadiusTLY == other.cornerRadiusTLY &&
                cornerRadiusTRX == other.cornerRadiusTRX &&
                cornerRadiusTRY == other.cornerRadiusTRY &&
                cornerRadiusBLX == other.cornerRadiusBLX &&
                cornerRadiusBLY == other.cornerRadiusBLY &&
                cornerRadiusBRX == other.cornerRadiusBRX &&
                cornerRadiusBRY == other.cornerRadiusBRY && alpha == other.alpha &&
                left == other.left && top == other.top && right == other.right &&
                bottom == other.bottom && pathData == other.pathData &&
                material == other.material;
    }

    inline bool operator!=(const BlurRegion& other) const { return !(*this == other); }
};

namespace {
// A newline character followed by N*4 spaces.
static inline constexpr std::string IndentedNewline(uint8_t indent) {
    return "\n" + std::string(static_cast<size_t>(indent * 4), ' ');
}
} // namespace

static inline void PrintTo(const BlurRegion& blurRegion, ::std::ostream* os,
                           const uint8_t currentIndent = 0) {
    const std::string newline = IndentedNewline(currentIndent + 1);
    *os << "BlurRegion {";
    *os << newline << ".blurRadius = " << blurRegion.blurRadius;
    *os << newline << ".cornerRadiusTLX = " << blurRegion.cornerRadiusTLX;
    *os << newline << ".cornerRadiusTLY = " << blurRegion.cornerRadiusTLY;
    *os << newline << ".cornerRadiusTRX = " << blurRegion.cornerRadiusTRX;
    *os << newline << ".cornerRadiusTRY = " << blurRegion.cornerRadiusTRY;
    *os << newline << ".cornerRadiusBLX = " << blurRegion.cornerRadiusBLX;
    *os << newline << ".cornerRadiusBLY = " << blurRegion.cornerRadiusBLY;
    *os << newline << ".cornerRadiusBRX = " << blurRegion.cornerRadiusBRX;
    *os << newline << ".cornerRadiusBRY = " << blurRegion.cornerRadiusBRY;
    *os << newline << ".alpha = " << blurRegion.alpha;
    *os << newline << ".left = " << blurRegion.left;
    *os << newline << ".top = " << blurRegion.top;
    *os << newline << ".right = " << blurRegion.right;
    *os << newline << ".bottom = " << blurRegion.bottom;
    *os << newline << ".pathDataSize = " << blurRegion.pathData.size();
    if (blurRegion.material.hasOverrides()) {
        *os << newline << ".material.vibrance = " << blurRegion.material.vibrance;
        *os << newline << ".material.luminanceCurve = " << blurRegion.material.luminanceCurve;
        *os << newline << ".material.mixColor1 = " << blurRegion.material.mixColor1;
        *os << newline << ".material.mixMode1 = "
            << static_cast<uint32_t>(blurRegion.material.mixMode1);
        *os << newline << ".material.mixColor2 = " << blurRegion.material.mixColor2;
        *os << newline << ".material.mixMode2 = "
            << static_cast<uint32_t>(blurRegion.material.mixMode2);
    }
    *os << IndentedNewline(currentIndent) << "}";
}

// copied from skia/src/core/SkBlurMask.cpp
inline float convertBlurUserRadiusToSigma(float radius) {
    return radius > 0 ? 0.57735f * radius + 0.5f : 0.0f;
}
// copied from skia/src/core/SkBlurEngine.h
inline float convertBlurSigmaToKernelRadius(float sigma) {
    return sigma <= 0.03f ? 0 : ceilf(3.f * sigma);
}

} // namespace android

namespace std {
template <>
struct hash<android::BlurMaterial> {
    size_t operator()(const android::BlurMaterial& material) const {
        return android::hashCombine(material.vibrance, material.luminanceCurve,
                                    material.mixColor1, material.mixMode1,
                                    material.mixColor2, material.mixMode2);
    }
};

template <>
struct hash<android::BlurRegion> {
    size_t operator()(const android::BlurRegion& region) const {
        std::string_view sv(reinterpret_cast<const char*>(region.pathData.data()),
                            region.pathData.size());
        return android::hashCombine(region.blurRadius, region.cornerRadiusTLX,
                                    region.cornerRadiusTLY, region.cornerRadiusTRX,
                                    region.cornerRadiusTRY, region.cornerRadiusBLX,
                                    region.cornerRadiusBLY, region.cornerRadiusBRX,
                                    region.cornerRadiusBRY, region.alpha, region.left, region.top,
                                    region.right, region.bottom, std::hash<std::string_view>{}(sv),
                                    std::hash<android::BlurMaterial>{}(region.material));
    }
};
} // namespace std