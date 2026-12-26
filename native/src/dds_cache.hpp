#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace uc_dds {

constexpr uint32_t DXGI_FORMAT_BC4_UNORM      = 80u;
constexpr uint32_t DXGI_FORMAT_BC5_UNORM      = 83u;
constexpr uint32_t DXGI_FORMAT_BC7_UNORM      = 98u;
constexpr uint32_t DXGI_FORMAT_BC7_UNORM_SRGB = 99u;

// 'UCDY' in little-endian: marks textures pre-flipped in Y for OpenGL/CUDA UV origin.
constexpr uint32_t UC_DDS_FLIP_Y_MARKER = 0x59444355u;

struct DdsHeaderInfo {
    bool valid = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_count = 0;
    uint32_t dxgi_format = 0;
    bool is_srgb = false;
    bool has_ucdy_flip_y = false;
    uint64_t expected_data_bytes = 0;
};

struct DdsMipLevel {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> data;
};

struct DdsReadResult {
    bool valid = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t dxgi_format = 0;
    bool is_srgb = false;
    bool has_ucdy_flip_y = false;
    uint32_t start_mip = 0;
    uint32_t total_mips = 0;
    uint64_t skipped_bytes = 0;
    std::vector<DdsMipLevel> mips;
    std::string error;
};

// Returns block byte size (8 for BC4, 16 for BC5/BC7, 0 if unsupported).
uint32_t dds_block_bytes(uint32_t dxgi_format);

// Computes byte size of a single mip level (width x height) for the given DXGI BCn format.
uint64_t dds_mip_byte_size(uint32_t width, uint32_t height, uint32_t dxgi_format);

// Fast check whether an RGBA8 buffer is opaque grayscale (R == G == B && A == 255).
bool is_opaque_grayscale_rgba8(const uint8_t* rgba8, uint32_t width, uint32_t height);

// Encodes an 8-bit image (channels == 1 or 4) to a mipmapped DX10 DDS file atomically (.tmp -> rename).
// format_mode: "bc4", "bc5", "bc7", or "auto" (auto picks bc4 if opaque grayscale, else bc7).
// Enforces 4x4 base-level alignment (resampling bilinearly if needed), linear-space sRGB mip filtering
// when is_srgb == true, and per-mip normal vector renormalization when format_mode == "bc5".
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
);

// Encodes an 8-bit image (channels == 1 or 4) to mipmapped BCn buffers in memory (0 disk writes).
// format_mode: "bc4", "bc5", "bc7", or "auto".
bool dds_encode_rgba_mips_to_bytes(
    const uint8_t* pixels,
    uint32_t width,
    uint32_t height,
    uint32_t channels,
    const std::string& format_mode,
    bool is_srgb,
    std::vector<DdsMipLevel>& out_mips,
    std::string& out_error
);

// Probes only the 148-byte DX10 DDS header without reading mip payloads.
DdsHeaderInfo dds_probe_header(const std::string& dds_path);

// Reads mip payloads starting at the first mip level m0 where max(w_m0, h_m0) <= max_dim
// (or all mips if max_dim == 0), using 64-bit fseek to skip larger mips on disk.
DdsReadResult dds_read_mip_payloads(const std::string& dds_path, uint32_t max_dim);

} // namespace uc_dds
