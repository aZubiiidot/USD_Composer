#include "dds_cache.hpp"
#include "utf8_path.hpp"

#include "bc7enc.h"
#include "rgbcx.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace uc_dds {

namespace {

constexpr uint32_t DDS_MAGIC = 0x20534444u; // "DDS "
constexpr uint32_t DX10_FOURCC = 0x30315844u; // "DX10"

constexpr uint32_t DDSD_CAPS        = 0x00000001u;
constexpr uint32_t DDSD_HEIGHT      = 0x00000002u;
constexpr uint32_t DDSD_WIDTH       = 0x00000004u;
constexpr uint32_t DDSD_PIXELFORMAT = 0x00001000u;
constexpr uint32_t DDSD_MIPMAPCOUNT = 0x00020000u;
constexpr uint32_t DDSD_LINEARSIZE  = 0x00080000u;

constexpr uint32_t DDPF_FOURCC      = 0x00000004u;

constexpr uint32_t DDSCAPS_COMPLEX  = 0x00000008u;
constexpr uint32_t DDSCAPS_TEXTURE  = 0x00001000u;
constexpr uint32_t DDSCAPS_MIPMAP   = 0x00400000u;

constexpr uint32_t D3D10_RESOURCE_DIMENSION_TEXTURE2D = 3u;

#pragma pack(push, 1)
struct DdsPixelFormat {
    uint32_t dwSize;
    uint32_t dwFlags;
    uint32_t dwFourCC;
    uint32_t dwRGBBitCount;
    uint32_t dwRBitMask;
    uint32_t dwGBitMask;
    uint32_t dwBBitMask;
    uint32_t dwABitMask;
};

struct DdsHeader {
    uint32_t dwSize;
    uint32_t dwFlags;
    uint32_t dwHeight;
    uint32_t dwWidth;
    uint32_t dwPitchOrLinearSize;
    uint32_t dwDepth;
    uint32_t dwMipMapCount;
    uint32_t dwReserved1[11];
    DdsPixelFormat ddspf;
    uint32_t dwCaps;
    uint32_t dwCaps2;
    uint32_t dwCaps3;
    uint32_t dwCaps4;
    uint32_t dwReserved2;
};

struct DdsHeaderDxt10 {
    uint32_t dxgiFormat;
    uint32_t resourceDimension;
    uint32_t miscFlag;
    uint32_t arraySize;
    uint32_t miscFlags2;
};
#pragma pack(pop)

static_assert(sizeof(DdsHeader) == 124, "DdsHeader must be 124 bytes");
static_assert(sizeof(DdsHeaderDxt10) == 20, "DdsHeaderDxt10 must be 20 bytes");

std::once_flag g_enc_init_once;
float g_srgb_to_linear_lut[256];

void ensure_encoders_initialized() {
    std::call_once(g_enc_init_once, []() {
        bc7enc_compress_block_init();
        rgbcx::init(rgbcx::bc1_approx_mode::cBC1Ideal);
        for (int i = 0; i < 256; ++i) {
            float c = static_cast<float>(i) / 255.0f;
            if (c <= 0.04045f) {
                g_srgb_to_linear_lut[i] = c / 12.92f;
            } else {
                g_srgb_to_linear_lut[i] = std::pow((c + 0.055f) / 1.055f, 2.4f);
            }
        }
    });
}

inline uint8_t linear_to_srgb_u8(float x) {
    if (x <= 0.0f) return 0;
    if (x >= 1.0f) return 255;
    float s = (x <= 0.0031308f)
        ? (x * 12.92f)
        : (1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f);
    int v = static_cast<int>(std::lround(s * 255.0f));
    return static_cast<uint8_t>(std::clamp(v, 0, 255));
}

inline uint8_t float_to_u8(float x) {
    int v = static_cast<int>(std::lround(std::clamp(x, 0.0f, 1.0f) * 255.0f));
    return static_cast<uint8_t>(std::clamp(v, 0, 255));
}

constexpr uint32_t MAX_DDS_DIM = 32768u;

int seek64(std::FILE* fp, int64_t offset, int origin) {
#ifdef _WIN32
    return _fseeki64(fp, offset, origin);
#else
    return fseeko(fp, static_cast<off_t>(offset), origin);
#endif
}

int64_t tell64(std::FILE* fp) {
#ifdef _WIN32
    return _ftelli64(fp);
#else
    return static_cast<int64_t>(ftello(fp));
#endif
}

std::FILE* open_file_rb(const std::string& path) {
#ifdef _WIN32
    std::filesystem::path p = uc_path::utf8_to_fs_path(path);
    return _wfopen(p.c_str(), L"rb");
#else
    return std::fopen(path.c_str(), "rb");
#endif
}

std::FILE* open_file_wb(const std::filesystem::path& p) {
#ifdef _WIN32
    return _wfopen(p.c_str(), L"wb");
#else
    return std::fopen(p.c_str(), "wb");
#endif
}

std::filesystem::path utf8_to_path(const std::string& s) {
    return uc_path::utf8_to_fs_path(s);
}

void resample_bilinear(
    const uint8_t* src,
    uint32_t sw,
    uint32_t sh,
    uint32_t channels,
    uint8_t* dst,
    uint32_t dw,
    uint32_t dh,
    bool is_srgb
) {
    for (uint32_t y = 0; y < dh; ++y) {
        float fy = (dh > 1) ? (static_cast<float>(y) + 0.5f) * static_cast<float>(sh) / static_cast<float>(dh) - 0.5f : 0.0f;
        fy = std::clamp(fy, 0.0f, static_cast<float>(sh - 1));
        uint32_t y0 = static_cast<uint32_t>(std::floor(fy));
        uint32_t y1 = std::min(y0 + 1u, sh - 1u);
        float ty = fy - static_cast<float>(y0);

        for (uint32_t x = 0; x < dw; ++x) {
            float fx = (dw > 1) ? (static_cast<float>(x) + 0.5f) * static_cast<float>(sw) / static_cast<float>(dw) - 0.5f : 0.0f;
            fx = std::clamp(fx, 0.0f, static_cast<float>(sw - 1));
            uint32_t x0 = static_cast<uint32_t>(std::floor(fx));
            uint32_t x1 = std::min(x0 + 1u, sw - 1u);
            float tx = fx - static_cast<float>(x0);

            const uint8_t* p00 = src + (static_cast<size_t>(y0) * sw + x0) * channels;
            const uint8_t* p10 = src + (static_cast<size_t>(y0) * sw + x1) * channels;
            const uint8_t* p01 = src + (static_cast<size_t>(y1) * sw + x0) * channels;
            const uint8_t* p11 = src + (static_cast<size_t>(y1) * sw + x1) * channels;
            uint8_t* out = dst + (static_cast<size_t>(y) * dw + x) * channels;

            for (uint32_t c = 0; c < channels; ++c) {
                float v00 = (is_srgb && c < 3) ? g_srgb_to_linear_lut[p00[c]] : (p00[c] / 255.0f);
                float v10 = (is_srgb && c < 3) ? g_srgb_to_linear_lut[p10[c]] : (p10[c] / 255.0f);
                float v01 = (is_srgb && c < 3) ? g_srgb_to_linear_lut[p01[c]] : (p01[c] / 255.0f);
                float v11 = (is_srgb && c < 3) ? g_srgb_to_linear_lut[p11[c]] : (p11[c] / 255.0f);
                float top = v00 + (v10 - v00) * tx;
                float bot = v01 + (v11 - v01) * tx;
                float val = top + (bot - top) * ty;
                out[c] = (is_srgb && c < 3) ? linear_to_srgb_u8(val) : float_to_u8(val);
            }
        }
    }
}

void downsample_box_2x2(
    const uint8_t* src,
    uint32_t sw,
    uint32_t sh,
    uint32_t channels,
    uint8_t* dst,
    uint32_t dw,
    uint32_t dh,
    bool is_srgb,
    bool is_normal
) {
    for (uint32_t y = 0; y < dh; ++y) {
        uint32_t sy0 = std::min(y * 2u, sh - 1u);
        uint32_t sy1 = std::min(sy0 + 1u, sh - 1u);
        for (uint32_t x = 0; x < dw; ++x) {
            uint32_t sx0 = std::min(x * 2u, sw - 1u);
            uint32_t sx1 = std::min(sx0 + 1u, sw - 1u);

            const uint8_t* p00 = src + (static_cast<size_t>(sy0) * sw + sx0) * channels;
            const uint8_t* p10 = src + (static_cast<size_t>(sy0) * sw + sx1) * channels;
            const uint8_t* p01 = src + (static_cast<size_t>(sy1) * sw + sx0) * channels;
            const uint8_t* p11 = src + (static_cast<size_t>(sy1) * sw + sx1) * channels;
            uint8_t* out = dst + (static_cast<size_t>(y) * dw + x) * channels;

            if (is_normal && channels >= 2) {
                auto decode_n = [&](const uint8_t* p, float& nx, float& ny, float& nz) {
                    nx = (static_cast<float>(p[0]) / 255.0f) * 2.0f - 1.0f;
                    ny = (static_cast<float>(p[1]) / 255.0f) * 2.0f - 1.0f;
                    if (channels >= 3 && p[2] > 0) {
                        nz = (static_cast<float>(p[2]) / 255.0f) * 2.0f - 1.0f;
                    } else {
                        float z2 = 1.0f - nx * nx - ny * ny;
                        nz = (z2 > 0.0f) ? std::sqrt(z2) : 0.0f;
                    }
                };
                float nx0, ny0, nz0, nx1, ny1, nz1, nx2, ny2, nz2, nx3, ny3, nz3;
                decode_n(p00, nx0, ny0, nz0);
                decode_n(p10, nx1, ny1, nz1);
                decode_n(p01, nx2, ny2, nz2);
                decode_n(p11, nx3, ny3, nz3);
                float sx = (nx0 + nx1 + nx2 + nx3) * 0.25f;
                float sy = (ny0 + ny1 + ny2 + ny3) * 0.25f;
                float sz = (nz0 + nz1 + nz2 + nz3) * 0.25f;
                float len = std::sqrt(sx * sx + sy * sy + sz * sz);
                if (len > 1e-6f) {
                    sx /= len;
                    sy /= len;
                    sz /= len;
                } else {
                    sx = 0.0f; sy = 0.0f; sz = 1.0f;
                }
                out[0] = float_to_u8(sx * 0.5f + 0.5f);
                out[1] = float_to_u8(sy * 0.5f + 0.5f);
                if (channels >= 3) out[2] = float_to_u8(sz * 0.5f + 0.5f);
                if (channels >= 4) {
                    out[3] = static_cast<uint8_t>((p00[3] + p10[3] + p01[3] + p11[3] + 2u) >> 2);
                }
            } else {
                for (uint32_t c = 0; c < channels; ++c) {
                    if (is_srgb && c < 3) {
                        float avg = 0.25f * (
                            g_srgb_to_linear_lut[p00[c]] +
                            g_srgb_to_linear_lut[p10[c]] +
                            g_srgb_to_linear_lut[p01[c]] +
                            g_srgb_to_linear_lut[p11[c]]
                        );
                        out[c] = linear_to_srgb_u8(avg);
                    } else {
                        uint32_t sum = static_cast<uint32_t>(p00[c]) + p10[c] + p01[c] + p11[c];
                        out[c] = static_cast<uint8_t>((sum + 2u) >> 2);
                    }
                }
            }
        }
    }
}

void encode_mip_bcn(
    const uint8_t* pixels,
    uint32_t w,
    uint32_t h,
    uint32_t channels,
    uint32_t dxgi_format,
    const bc7enc_compress_block_params& bc7_params,
    std::vector<uint8_t>& out_blocks
) {
    uint32_t bx_count = (w + 3u) / 4u;
    uint32_t by_count = (h + 3u) / 4u;
    uint32_t b_bytes = dds_block_bytes(dxgi_format);
    uint64_t total_blocks = static_cast<uint64_t>(bx_count) * by_count;
    out_blocks.resize(static_cast<size_t>(total_blocks * b_bytes));

    const int64_t n_blocks = static_cast<int64_t>(total_blocks);

    if (dxgi_format == DXGI_FORMAT_BC4_UNORM) {
        #pragma omp parallel for schedule(dynamic, 32) if(n_blocks >= 64)
        for (int64_t idx = 0; idx < n_blocks; ++idx) {
            uint32_t bx = static_cast<uint32_t>(idx % bx_count);
            uint32_t by = static_cast<uint32_t>(idx / bx_count);
            uint8_t blk[16];
            for (uint32_t py = 0; py < 4u; ++py) {
                uint32_t sy = std::min(by * 4u + py, h - 1u);
                for (uint32_t px = 0; px < 4u; ++px) {
                    uint32_t sx = std::min(bx * 4u + px, w - 1u);
                    blk[py * 4u + px] = pixels[(static_cast<size_t>(sy) * w + sx) * channels];
                }
            }
            rgbcx::encode_bc4(out_blocks.data() + static_cast<size_t>(idx) * 8u, blk, 1u);
        }
    } else if (dxgi_format == DXGI_FORMAT_BC5_UNORM) {
        #pragma omp parallel for schedule(dynamic, 32) if(n_blocks >= 64)
        for (int64_t idx = 0; idx < n_blocks; ++idx) {
            uint32_t bx = static_cast<uint32_t>(idx % bx_count);
            uint32_t by = static_cast<uint32_t>(idx / bx_count);
            uint8_t blk[16 * 2];
            for (uint32_t py = 0; py < 4u; ++py) {
                uint32_t sy = std::min(by * 4u + py, h - 1u);
                for (uint32_t px = 0; px < 4u; ++px) {
                    uint32_t sx = std::min(bx * 4u + px, w - 1u);
                    const uint8_t* sp = pixels + (static_cast<size_t>(sy) * w + sx) * channels;
                    size_t di = (py * 4u + px) * 2u;
                    blk[di + 0] = sp[0];
                    blk[di + 1] = (channels >= 2) ? sp[1] : 128u;
                }
            }
            rgbcx::encode_bc5(out_blocks.data() + static_cast<size_t>(idx) * 16u, blk, 0u, 1u, 2u);
        }
    } else {
        #pragma omp parallel for schedule(dynamic, 16) if(n_blocks >= 32)
        for (int64_t idx = 0; idx < n_blocks; ++idx) {
            uint32_t bx = static_cast<uint32_t>(idx % bx_count);
            uint32_t by = static_cast<uint32_t>(idx / bx_count);
            uint8_t blk[16 * 4];
            for (uint32_t py = 0; py < 4u; ++py) {
                uint32_t sy = std::min(by * 4u + py, h - 1u);
                for (uint32_t px = 0; px < 4u; ++px) {
                    uint32_t sx = std::min(bx * 4u + px, w - 1u);
                    const uint8_t* sp = pixels + (static_cast<size_t>(sy) * w + sx) * channels;
                    size_t di = (py * 4u + px) * 4u;
                    if (channels == 4u) {
                        blk[di + 0] = sp[0];
                        blk[di + 1] = sp[1];
                        blk[di + 2] = sp[2];
                        blk[di + 3] = sp[3];
                    } else if (channels == 1u) {
                        blk[di + 0] = sp[0];
                        blk[di + 1] = sp[0];
                        blk[di + 2] = sp[0];
                        blk[di + 3] = 255u;
                    } else {
                        blk[di + 0] = sp[0];
                        blk[di + 1] = (channels >= 2) ? sp[1] : sp[0];
                        blk[di + 2] = (channels >= 3) ? sp[2] : sp[0];
                        blk[di + 3] = 255u;
                    }
                }
            }
            bc7enc_compress_block(out_blocks.data() + static_cast<size_t>(idx) * 16u, blk, &bc7_params);
        }
    }
}

} // namespace

uint32_t dds_block_bytes(uint32_t dxgi_format) {
    switch (dxgi_format) {
        case DXGI_FORMAT_BC4_UNORM:
            return 8u;
        case DXGI_FORMAT_BC5_UNORM:
        case DXGI_FORMAT_BC7_UNORM:
        case DXGI_FORMAT_BC7_UNORM_SRGB:
            return 16u;
        default:
            return 0u;
    }
}

uint64_t dds_mip_byte_size(uint32_t width, uint32_t height, uint32_t dxgi_format) {
    uint32_t b_bytes = dds_block_bytes(dxgi_format);
    if (b_bytes == 0u || width == 0u || height == 0u || width > MAX_DDS_DIM || height > MAX_DDS_DIM) {
        return 0u;
    }
    uint64_t bx = (static_cast<uint64_t>(width) + 3u) / 4u;
    uint64_t by = (static_cast<uint64_t>(height) + 3u) / 4u;
    if (bx > 0u && by > (std::numeric_limits<uint64_t>::max() / b_bytes) / bx) {
        return 0u;
    }
    return bx * by * b_bytes;
}

bool is_opaque_grayscale_rgba8(const uint8_t* rgba8, uint32_t width, uint32_t height) {
    if (!rgba8 || width == 0u || height == 0u) return false;
    const int64_t total = static_cast<int64_t>(width) * height;
    int non_gray = 0;
    #pragma omp parallel for reduction(+:non_gray) if(total >= 16384)
    for (int64_t i = 0; i < total; ++i) {
        if (non_gray > 0) continue;
        const uint8_t* p = rgba8 + static_cast<size_t>(i) * 4u;
        if (p[0] != p[1] || p[0] != p[2] || p[3] != 255u) {
            non_gray = 1;
        }
    }
    return non_gray == 0;
}

bool dds_encode_to_file(
    const std::string& out_path,
    const uint8_t* pixels,
    uint32_t width,
    uint32_t height,
    uint32_t channels,
    const std::string& format_mode,
    bool is_srgb,
    bool mark_flip_y,
    std::string& out_error
) {
    if (!pixels || width == 0u || height == 0u) {
        out_error = "Invalid image dimensions or null pixel pointer";
        return false;
    }
    if (channels != 1u && channels != 4u) {
        out_error = "Expected 1-channel (R8) or 4-channel (RGBA8) pixel buffer";
        return false;
    }

    ensure_encoders_initialized();

    uint32_t dxgi_format = DXGI_FORMAT_BC7_UNORM;
    bool is_normal = false;

    if (format_mode == "bc4" || format_mode == "BC4") {
        dxgi_format = DXGI_FORMAT_BC4_UNORM;
    } else if (format_mode == "bc5" || format_mode == "BC5" || format_mode == "normal") {
        dxgi_format = DXGI_FORMAT_BC5_UNORM;
        is_normal = true;
    } else if (format_mode == "bc7" || format_mode == "BC7") {
        dxgi_format = is_srgb ? DXGI_FORMAT_BC7_UNORM_SRGB : DXGI_FORMAT_BC7_UNORM;
    } else if (format_mode == "auto" || format_mode.empty()) {
        if (channels == 1u || is_opaque_grayscale_rgba8(pixels, width, height)) {
            dxgi_format = DXGI_FORMAT_BC4_UNORM;
        } else {
            dxgi_format = is_srgb ? DXGI_FORMAT_BC7_UNORM_SRGB : DXGI_FORMAT_BC7_UNORM;
        }
    } else {
        out_error = "Unsupported format_mode: " + format_mode;
        return false;
    }

    // Mandatory 4x4 base-level alignment for block compression
    uint32_t base_w = std::max(4u, (width + 3u) & ~3u);
    uint32_t base_h = std::max(4u, (height + 3u) & ~3u);

    std::vector<uint8_t> aligned_buf;
    const uint8_t* mip0_ptr = pixels;
    if (base_w != width || base_h != height) {
        aligned_buf.resize(static_cast<size_t>(base_w) * base_h * channels);
        resample_bilinear(pixels, width, height, channels, aligned_buf.data(), base_w, base_h, is_srgb && !is_normal && dxgi_format != DXGI_FORMAT_BC4_UNORM);
        mip0_ptr = aligned_buf.data();
    }

    uint32_t mip_count = 1u;
    {
        uint32_t mw = base_w;
        uint32_t mh = base_h;
        while (mw > 1u || mh > 1u) {
            mw = std::max(1u, mw >> 1u);
            mh = std::max(1u, mh >> 1u);
            ++mip_count;
        }
    }

    bc7enc_compress_block_params bc7_params;
    bc7enc_compress_block_params_init(&bc7_params);
    if (is_srgb) {
        bc7enc_compress_block_params_init_perceptual_weights(&bc7_params);
    } else {
        bc7enc_compress_block_params_init_linear_weights(&bc7_params);
    }
    bc7_params.m_uber_level = 0;

    DdsHeader hdr{};
    hdr.dwSize = sizeof(DdsHeader);
    hdr.dwFlags = DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT | DDSD_MIPMAPCOUNT | DDSD_LINEARSIZE;
    hdr.dwHeight = base_h;
    hdr.dwWidth = base_w;
    hdr.dwPitchOrLinearSize = static_cast<uint32_t>(dds_mip_byte_size(base_w, base_h, dxgi_format));
    hdr.dwDepth = 1u;
    hdr.dwMipMapCount = mip_count;
    hdr.dwReserved1[0] = mark_flip_y ? UC_DDS_FLIP_Y_MARKER : 0u;
    hdr.ddspf.dwSize = sizeof(DdsPixelFormat);
    hdr.ddspf.dwFlags = DDPF_FOURCC;
    hdr.ddspf.dwFourCC = DX10_FOURCC;
    hdr.dwCaps = DDSCAPS_TEXTURE | DDSCAPS_MIPMAP | DDSCAPS_COMPLEX;

    DdsHeaderDxt10 dx10{};
    dx10.dxgiFormat = dxgi_format;
    dx10.resourceDimension = D3D10_RESOURCE_DIMENSION_TEXTURE2D;
    dx10.miscFlag = 0u;
    dx10.arraySize = 1u;
    dx10.miscFlags2 = 0u;

    std::filesystem::path dst_p = utf8_to_path(out_path);
    static std::atomic<uint64_t> s_tmp_seq{0};
    const uint64_t seq_id = s_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
#ifdef _WIN32
    const unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
#else
    const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
    const size_t tid_hash = std::hash<std::thread::id>{}(std::this_thread::get_id());
    std::ostringstream tmp_oss;
    tmp_oss << out_path << "." << pid << "." << tid_hash << "." << seq_id << ".tmp";
    std::filesystem::path tmp_p = utf8_to_path(tmp_oss.str());

    std::error_code ec;
    if (dst_p.has_parent_path()) {
        std::filesystem::create_directories(dst_p.parent_path(), ec);
    }

    std::FILE* fp = open_file_wb(tmp_p);
    if (!fp) {
        out_error = "Failed to open temporary DDS file for writing: " + tmp_p.string();
        return false;
    }

    bool ok = true;
    ok = ok && (std::fwrite(&DDS_MAGIC, sizeof(DDS_MAGIC), 1, fp) == 1);
    ok = ok && (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
    ok = ok && (std::fwrite(&dx10, sizeof(dx10), 1, fp) == 1);

    std::vector<uint8_t> cur_pixels;
    std::vector<uint8_t> next_pixels;
    std::vector<uint8_t> encoded_blocks;

    uint32_t mw = base_w;
    uint32_t mh = base_h;
    const uint8_t* src_ptr = mip0_ptr;

    for (uint32_t m = 0; m < mip_count && ok; ++m) {
        encode_mip_bcn(src_ptr, mw, mh, channels, dxgi_format, bc7_params, encoded_blocks);
        if (std::fwrite(encoded_blocks.data(), 1, encoded_blocks.size(), fp) != encoded_blocks.size()) {
            ok = false;
            break;
        }
        if (m + 1u < mip_count) {
            uint32_t nw = std::max(1u, mw >> 1u);
            uint32_t nh = std::max(1u, mh >> 1u);
            next_pixels.resize(static_cast<size_t>(nw) * nh * channels);
            downsample_box_2x2(
                src_ptr, mw, mh, channels,
                next_pixels.data(), nw, nh,
                is_srgb && !is_normal && dxgi_format != DXGI_FORMAT_BC4_UNORM,
                is_normal
            );
            cur_pixels.swap(next_pixels);
            src_ptr = cur_pixels.data();
            mw = nw;
            mh = nh;
        }
    }

    std::fclose(fp);
    if (!ok) {
        std::filesystem::remove(tmp_p, ec);
        out_error = "Failed while writing DDS payload";
        return false;
    }

#ifdef _WIN32
    if (!MoveFileExW(tmp_p.c_str(), dst_p.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        DWORD err = GetLastError();
        std::filesystem::remove(tmp_p, ec);
        out_error = "Atomic MoveFileExW failed (winerr=" + std::to_string(err) + ")";
        return false;
    }
#else
    std::filesystem::rename(tmp_p, dst_p, ec);
    if (ec) {
        std::filesystem::remove(tmp_p, ec);
        out_error = "Atomic rename failed: " + ec.message();
        return false;
    }
#endif

    return true;
}

bool dds_encode_rgba_mips_to_bytes(
    const uint8_t* pixels,
    uint32_t width,
    uint32_t height,
    uint32_t channels,
    const std::string& format_mode,
    bool is_srgb,
    std::vector<DdsMipLevel>& out_mips,
    std::string& out_error
) {
    out_mips.clear();
    if (!pixels || width == 0u || height == 0u) {
        out_error = "Invalid image dimensions or null pixel pointer";
        return false;
    }
    if (channels != 1u && channels != 4u) {
        out_error = "Expected 1-channel (R8) or 4-channel (RGBA8) pixel buffer";
        return false;
    }

    ensure_encoders_initialized();

    uint32_t dxgi_format = DXGI_FORMAT_BC7_UNORM;
    bool is_normal = false;

    if (format_mode == "bc4" || format_mode == "BC4") {
        dxgi_format = DXGI_FORMAT_BC4_UNORM;
    } else if (format_mode == "bc5" || format_mode == "BC5" || format_mode == "normal") {
        dxgi_format = DXGI_FORMAT_BC5_UNORM;
        is_normal = true;
    } else if (format_mode == "bc7" || format_mode == "BC7") {
        dxgi_format = is_srgb ? DXGI_FORMAT_BC7_UNORM_SRGB : DXGI_FORMAT_BC7_UNORM;
    } else if (format_mode == "auto" || format_mode.empty()) {
        if (channels == 1u || is_opaque_grayscale_rgba8(pixels, width, height)) {
            dxgi_format = DXGI_FORMAT_BC4_UNORM;
        } else {
            dxgi_format = is_srgb ? DXGI_FORMAT_BC7_UNORM_SRGB : DXGI_FORMAT_BC7_UNORM;
        }
    } else {
        out_error = "Unsupported format_mode: " + format_mode;
        return false;
    }

    uint32_t base_w = std::max(4u, (width + 3u) & ~3u);
    uint32_t base_h = std::max(4u, (height + 3u) & ~3u);

    std::vector<uint8_t> aligned_buf;
    const uint8_t* mip0_ptr = pixels;
    if (base_w != width || base_h != height) {
        aligned_buf.resize(static_cast<size_t>(base_w) * base_h * channels);
        resample_bilinear(
            pixels, width, height, channels,
            aligned_buf.data(), base_w, base_h,
            is_srgb && !is_normal && dxgi_format != DXGI_FORMAT_BC4_UNORM
        );
        mip0_ptr = aligned_buf.data();
    }

    uint32_t mip_count = 1u;
    {
        uint32_t mw = base_w;
        uint32_t mh = base_h;
        while (mw > 1u || mh > 1u) {
            mw = std::max(1u, mw >> 1u);
            mh = std::max(1u, mh >> 1u);
            ++mip_count;
        }
    }

    bc7enc_compress_block_params bc7_params;
    bc7enc_compress_block_params_init(&bc7_params);
    if (is_srgb) {
        bc7enc_compress_block_params_init_perceptual_weights(&bc7_params);
    } else {
        bc7enc_compress_block_params_init_linear_weights(&bc7_params);
    }
    bc7_params.m_uber_level = 0;

    out_mips.resize(mip_count);
    std::vector<uint8_t> cur_pixels;
    std::vector<uint8_t> next_pixels;

    uint32_t mw = base_w;
    uint32_t mh = base_h;
    const uint8_t* src_ptr = mip0_ptr;

    for (uint32_t m = 0; m < mip_count; ++m) {
        out_mips[m].width = mw;
        out_mips[m].height = mh;
        encode_mip_bcn(src_ptr, mw, mh, channels, dxgi_format, bc7_params, out_mips[m].data);
        if (m + 1u < mip_count) {
            uint32_t nw = std::max(1u, mw >> 1u);
            uint32_t nh = std::max(1u, mh >> 1u);
            next_pixels.resize(static_cast<size_t>(nw) * nh * channels);
            downsample_box_2x2(
                src_ptr, mw, mh, channels,
                next_pixels.data(), nw, nh,
                is_srgb && !is_normal && dxgi_format != DXGI_FORMAT_BC4_UNORM,
                is_normal
            );
            cur_pixels.swap(next_pixels);
            src_ptr = cur_pixels.data();
            mw = nw;
            mh = nh;
        }
    }

    return true;
}

DdsHeaderInfo dds_probe_header(const std::string& dds_path) {
    DdsHeaderInfo info;
    std::FILE* fp = open_file_rb(dds_path);
    if (!fp) return info;

    uint32_t magic = 0;
    DdsHeader hdr{};
    DdsHeaderDxt10 dx10{};
    bool read_ok =
        (std::fread(&magic, sizeof(magic), 1, fp) == 1) &&
        (std::fread(&hdr, sizeof(hdr), 1, fp) == 1) &&
        (std::fread(&dx10, sizeof(dx10), 1, fp) == 1);
    std::fclose(fp);

    if (!read_ok || magic != DDS_MAGIC) return info;
    if (hdr.dwSize != sizeof(DdsHeader) || hdr.ddspf.dwSize != sizeof(DdsPixelFormat)) return info;
    if ((hdr.ddspf.dwFlags & DDPF_FOURCC) == 0u || hdr.ddspf.dwFourCC != DX10_FOURCC) return info;
    if (dds_block_bytes(dx10.dxgiFormat) == 0u) return info;
    if (hdr.dwWidth == 0u || hdr.dwHeight == 0u || hdr.dwWidth > MAX_DDS_DIM || hdr.dwHeight > MAX_DDS_DIM) return info;

    uint32_t max_dim_wh = std::max(hdr.dwWidth, hdr.dwHeight);
    uint32_t max_possible_mips = 1u;
    while ((max_dim_wh >> max_possible_mips) > 0u && max_possible_mips < 16u) {
        ++max_possible_mips;
    }
    uint32_t mip_count = std::min(max_possible_mips, std::max(1u, hdr.dwMipMapCount));
    uint64_t total_bytes = 0u;
    uint32_t mw = hdr.dwWidth;
    uint32_t mh = hdr.dwHeight;
    for (uint32_t m = 0; m < mip_count; ++m) {
        total_bytes += dds_mip_byte_size(mw, mh, dx10.dxgiFormat);
        mw = std::max(1u, mw >> 1u);
        mh = std::max(1u, mh >> 1u);
    }

    info.valid = true;
    info.width = hdr.dwWidth;
    info.height = hdr.dwHeight;
    info.mip_count = mip_count;
    info.dxgi_format = dx10.dxgiFormat;
    info.is_srgb = (dx10.dxgiFormat == DXGI_FORMAT_BC7_UNORM_SRGB);
    info.has_ucdy_flip_y = (hdr.dwReserved1[0] == UC_DDS_FLIP_Y_MARKER);
    info.expected_data_bytes = total_bytes;
    return info;
}

DdsReadResult dds_read_mip_payloads(const std::string& dds_path, uint32_t max_dim) {
    DdsReadResult res;
    std::FILE* fp = open_file_rb(dds_path);
    if (!fp) {
        res.error = "Failed to open DDS file: " + dds_path;
        return res;
    }

    uint32_t magic = 0;
    DdsHeader hdr{};
    DdsHeaderDxt10 dx10{};
    bool read_ok =
        (std::fread(&magic, sizeof(magic), 1, fp) == 1) &&
        (std::fread(&hdr, sizeof(hdr), 1, fp) == 1) &&
        (std::fread(&dx10, sizeof(dx10), 1, fp) == 1);

    if (!read_ok || magic != DDS_MAGIC || hdr.dwSize != sizeof(DdsHeader) ||
        hdr.ddspf.dwSize != sizeof(DdsPixelFormat) ||
        (hdr.ddspf.dwFlags & DDPF_FOURCC) == 0u || hdr.ddspf.dwFourCC != DX10_FOURCC ||
        dds_block_bytes(dx10.dxgiFormat) == 0u ||
        hdr.dwWidth == 0u || hdr.dwHeight == 0u ||
        hdr.dwWidth > MAX_DDS_DIM || hdr.dwHeight > MAX_DDS_DIM) {
        std::fclose(fp);
        res.error = "Invalid or unsupported DX10 BCn DDS header";
        return res;
    }

    if (seek64(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        res.error = "fseek failed probing DDS file size";
        return res;
    }
    const int64_t raw_file_sz = tell64(fp);
    if (raw_file_sz < 148) {
        std::fclose(fp);
        res.error = "Truncated DDS file (< 148 bytes)";
        return res;
    }
    const uint64_t file_size = static_cast<uint64_t>(raw_file_sz);

    uint32_t max_dim_wh = std::max(hdr.dwWidth, hdr.dwHeight);
    uint32_t max_possible_mips = 1u;
    while ((max_dim_wh >> max_possible_mips) > 0u && max_possible_mips < 16u) {
        ++max_possible_mips;
    }
    uint32_t mip_count = std::min(max_possible_mips, std::max(1u, hdr.dwMipMapCount));
    uint32_t m0 = 0u;
    uint32_t mw = hdr.dwWidth;
    uint32_t mh = hdr.dwHeight;
    uint64_t skip_bytes = 0u;

    if (max_dim > 0u) {
        while (m0 + 1u < mip_count && std::max(mw, mh) > max_dim) {
            const uint64_t msz = dds_mip_byte_size(mw, mh, dx10.dxgiFormat);
            if (msz == 0u || msz > (std::numeric_limits<uint64_t>::max() - skip_bytes)) {
                std::fclose(fp);
                res.error = "DDS mip size overflow while skipping levels";
                return res;
            }
            skip_bytes += msz;
            mw = std::max(1u, mw >> 1u);
            mh = std::max(1u, mh >> 1u);
            ++m0;
        }
    }

    uint64_t sum_mips = 0u;
    {
        uint32_t cw_chk = mw;
        uint32_t ch_chk = mh;
        for (uint32_t m = m0; m < mip_count; ++m) {
            const uint64_t sz = dds_mip_byte_size(cw_chk, ch_chk, dx10.dxgiFormat);
            if (sz == 0u || sz > (std::numeric_limits<uint64_t>::max() - sum_mips)) {
                std::fclose(fp);
                res.error = "DDS mip byte size invalid or overflowed";
                return res;
            }
            sum_mips += sz;
            cw_chk = std::max(1u, cw_chk >> 1u);
            ch_chk = std::max(1u, ch_chk >> 1u);
        }
    }
    if (skip_bytes > file_size - 148ull || sum_mips > (file_size - 148ull - skip_bytes)) {
        std::fclose(fp);
        res.error = "DDS file truncated relative to header mip dimensions";
        return res;
    }

    if (seek64(fp, static_cast<int64_t>(148ull + skip_bytes), SEEK_SET) != 0) {
        std::fclose(fp);
        res.error = "fseek failed while skipping oversized mip levels";
        return res;
    }

    res.valid = true;
    res.width = mw;
    res.height = mh;
    res.dxgi_format = dx10.dxgiFormat;
    res.is_srgb = (dx10.dxgiFormat == DXGI_FORMAT_BC7_UNORM_SRGB);
    res.has_ucdy_flip_y = (hdr.dwReserved1[0] == UC_DDS_FLIP_Y_MARKER);
    res.start_mip = m0;
    res.total_mips = mip_count;
    res.skipped_bytes = skip_bytes;

    uint32_t cw = mw;
    uint32_t ch = mh;
    for (uint32_t m = m0; m < mip_count; ++m) {
        uint64_t sz = dds_mip_byte_size(cw, ch, dx10.dxgiFormat);
        DdsMipLevel lvl;
        lvl.width = cw;
        lvl.height = ch;
        lvl.data.resize(static_cast<size_t>(sz));
        if (std::fread(lvl.data.data(), 1, lvl.data.size(), fp) != lvl.data.size()) {
            std::fclose(fp);
            res.valid = false;
            res.mips.clear();
            res.error = "Unexpected EOF reading DDS mip level";
            return res;
        }
        res.mips.push_back(std::move(lvl));
        cw = std::max(1u, cw >> 1u);
        ch = std::max(1u, ch >> 1u);
    }

    std::fclose(fp);
    return res;
}

} // namespace uc_dds
