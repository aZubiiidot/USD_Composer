#include "optix_internal.hpp"
#include "dds_cache.hpp"
#include "utf8_path.hpp"
#ifdef UC_HAS_MDL
#include "mdl_compiler.hpp"
#endif

#include <optix_stack_size.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_set>

#ifndef GL_TEXTURE_2D_ARRAY
#define GL_TEXTURE_2D_ARRAY 0x8C1A
#endif
#ifndef GL_TEXTURE_INTERNAL_FORMAT
#define GL_TEXTURE_INTERNAL_FORMAT 0x1003
#endif
#ifndef GL_R16F
#define GL_R16F 0x822D
#endif
#ifndef GL_R32F
#define GL_R32F 0x822E
#endif
#ifndef GL_RG16F
#define GL_RG16F 0x822F
#endif
#ifndef GL_RG32F
#define GL_RG32F 0x8230
#endif
#ifndef GL_RGB16F
#define GL_RGB16F 0x881B
#endif
#ifndef GL_RGB32F
#define GL_RGB32F 0x8815
#endif
#ifndef GL_RGBA16F
#define GL_RGBA16F 0x881A
#endif
#ifndef GL_RGBA32F
#define GL_RGBA32F 0x8814
#endif
#ifndef GL_COMPRESSED_RG_RGTC2
#define GL_COMPRESSED_RG_RGTC2 0x8DBD
#endif

namespace uc_optix {

namespace {

template <typename T>
struct SbtRecord {
    alignas(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};

bool read_file_bytes(const std::string& path, std::vector<char>& out) {
    std::ifstream ifs(uc_path::utf8_to_fs_path(path), std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    std::streamsize sz = ifs.tellg();
    if (sz <= 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    return static_cast<bool>(ifs.read(out.data(), sz));
}

static inline float half_bits_to_float(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16u;
    uint32_t exp = (h >> 10u) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 127u - 15u + 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | (exp << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13u);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }
    float res = 0.0f;
    std::memcpy(&res, &out, sizeof(float));
    return res;
}

std::string sanitize_log(const char* s) {
    if (!s) return {};
    std::string out;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
        unsigned char c = *p;
        out.push_back((c == '\n' || c == '\r' || c == '\t' || (c >= 0x20 && c <= 0x7E)) ? static_cast<char>(c) : '?');
    }
    return out;
}

#ifdef UC_HAS_MDL
std::string parse_ptx_func_name_from_header(const std::string& trimmed_line) {
    size_t pos = trimmed_line.find(".func");
    if (pos == std::string::npos) return {};
    pos += 5;
    while (pos < trimmed_line.size() && (trimmed_line[pos] == ' ' || trimmed_line[pos] == '\t')) ++pos;
    if (pos < trimmed_line.size() && trimmed_line[pos] == '(') {
        int depth = 0;
        while (pos < trimmed_line.size()) {
            if (trimmed_line[pos] == '(') ++depth;
            else if (trimmed_line[pos] == ')') {
                --depth;
                if (depth == 0) { ++pos; break; }
            }
            ++pos;
        }
        while (pos < trimmed_line.size() && (trimmed_line[pos] == ' ' || trimmed_line[pos] == '\t')) ++pos;
    }
    size_t start = pos;
    while (pos < trimmed_line.size()) {
        char c = trimmed_line[pos];
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '$') ++pos;
        else break;
    }
    return trimmed_line.substr(start, pos - start);
}

std::string merge_mdl_ptx(const std::string& runtime_ptx, const std::string& mdl_ptx) {
    int max_maj = 6, max_min = 3;
    std::string target_line = ".target sm_75";
    auto scan_header = [&](const std::string& src) {
        std::istringstream iss(src);
        std::string line;
        int checked = 0;
        while (std::getline(iss, line) && checked < 64) {
            ++checked;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind(".version", 0) == 0) {
                int maj = 0, min = 0;
                if (std::sscanf(line.c_str(), ".version %d.%d", &maj, &min) == 2) {
                    if (maj > max_maj || (maj == max_maj && min > max_min)) {
                        max_maj = maj; max_min = min;
                    }
                }
            } else if (line.rfind(".target", 0) == 0) {
                target_line = line;
            }
        }
    };
    scan_header(runtime_ptx);
    scan_header(mdl_ptx);

    std::unordered_set<std::string> defined_rt_funcs;
    {
        std::istringstream iss(runtime_ptx);
        std::string line;
        while (std::getline(iss, line)) {
            size_t first = line.find_first_not_of(" \t");
            if (first == std::string::npos) continue;
            std::string tr = line.substr(first);
            if (tr.rfind(".visible .func", 0) == 0 || tr.rfind(".func", 0) == 0) {
                std::string fn = parse_ptx_func_name_from_header(tr);
                if (!fn.empty()) defined_rt_funcs.insert(fn);
            }
        }
    }

    std::ostringstream out;
    out << ".version " << max_maj << "." << max_min << "\n";
    out << target_line << "\n";
    out << ".address_size 64\n\n";

    {
        std::istringstream iss(runtime_ptx);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind(".version", 0) == 0 || line.rfind(".target", 0) == 0 || line.rfind(".address_size", 0) == 0) {
                continue;
            }
            out << line << "\n";
        }
    }
    out << "\n// --- Merged NVIDIA MDL SDK PTX ---\n";
    {
        std::istringstream iss(mdl_ptx);
        std::string line;
        bool skipping_extern = false;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (skipping_extern) {
                if (line.find(';') != std::string::npos) skipping_extern = false;
                continue;
            }
            if (line.rfind(".version", 0) == 0 || line.rfind(".target", 0) == 0 || line.rfind(".address_size", 0) == 0) {
                continue;
            }
            size_t first = line.find_first_not_of(" \t");
            std::string tr = (first != std::string::npos) ? line.substr(first) : "";
            if (tr.rfind(".extern .func", 0) == 0 || tr.rfind(".extern\t.func", 0) == 0) {
                std::string fn = parse_ptx_func_name_from_header(tr);
                if (!fn.empty() && defined_rt_funcs.count(fn) > 0) {
                    if (line.find(';') == std::string::npos) skipping_extern = true;
                    continue;
                }
            }
            out << line << "\n";
        }
    }
    return out.str();
}
#endif

void invert_3x3_rowmajor(const float* m4, InstXformData& out) {
    // m4 is row-major 4x4 USD transform (world = local @ M)
    const double a00 = m4[0], a01 = m4[1], a02 = m4[2];
    const double a10 = m4[4], a11 = m4[5], a12 = m4[6];
    const double a20 = m4[8], a21 = m4[9], a22 = m4[10];

    out.world_m3_cols[0] = make_float4(static_cast<float>(a00), static_cast<float>(a10), static_cast<float>(a20), 0.0f);
    out.world_m3_cols[1] = make_float4(static_cast<float>(a01), static_cast<float>(a11), static_cast<float>(a21), 0.0f);
    out.world_m3_cols[2] = make_float4(static_cast<float>(a02), static_cast<float>(a12), static_cast<float>(a22), 0.0f);

    out.obj_to_world_rows[0] = make_float4(m4[0], m4[4], m4[8],  m4[12]);
    out.obj_to_world_rows[1] = make_float4(m4[1], m4[5], m4[9],  m4[13]);
    out.obj_to_world_rows[2] = make_float4(m4[2], m4[6], m4[10], m4[14]);
    out.obj_to_world_rows[3] = make_float4(0.0f,  0.0f,  0.0f,   1.0f);

    const double c00 = a11 * a22 - a12 * a21;
    const double c01 = -(a10 * a22 - a12 * a20);
    const double c02 = a10 * a21 - a11 * a20;

    const double c10 = -(a01 * a22 - a02 * a21);
    const double c11 = a00 * a22 - a02 * a20;
    const double c12 = -(a00 * a21 - a01 * a20);

    const double c20 = a01 * a12 - a02 * a11;
    const double c21 = -(a00 * a12 - a02 * a10);
    const double c22 = a00 * a11 - a01 * a10;

    const double det = a00 * c00 + a01 * c01 + a02 * c02;
    if (std::fabs(det) < 1e-12) {
        out.norm_m3_rows[0] = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
        out.norm_m3_rows[1] = make_float4(0.0f, 1.0f, 0.0f, 0.0f);
        out.norm_m3_rows[2] = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
        out.world_to_obj_rows[0] = make_float4(1.0f, 0.0f, 0.0f, -m4[12]);
        out.world_to_obj_rows[1] = make_float4(0.0f, 1.0f, 0.0f, -m4[13]);
        out.world_to_obj_rows[2] = make_float4(0.0f, 0.0f, 1.0f, -m4[14]);
        out.world_to_obj_rows[3] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }
    const double inv_det = 1.0 / det;
    // inv(M3)[r][c] = adj[r][c] / det = cofactor[c][r] / det
    out.norm_m3_rows[0] = make_float4(static_cast<float>(c00 * inv_det), static_cast<float>(c10 * inv_det), static_cast<float>(c20 * inv_det), 0.0f);
    out.norm_m3_rows[1] = make_float4(static_cast<float>(c01 * inv_det), static_cast<float>(c11 * inv_det), static_cast<float>(c21 * inv_det), 0.0f);
    out.norm_m3_rows[2] = make_float4(static_cast<float>(c02 * inv_det), static_cast<float>(c12 * inv_det), static_cast<float>(c22 * inv_det), 0.0f);

    // inv(M3^T) rows = columns of inv(M3); translation w = -inv(M3^T) * t
    const double tx = m4[12], ty = m4[13], tz = m4[14];
    const double w00 = c00 * inv_det, w01 = c01 * inv_det, w02 = c02 * inv_det;
    const double w10 = c10 * inv_det, w11 = c11 * inv_det, w12 = c12 * inv_det;
    const double w20 = c20 * inv_det, w21 = c21 * inv_det, w22 = c22 * inv_det;
    out.world_to_obj_rows[0] = make_float4(static_cast<float>(w00), static_cast<float>(w01), static_cast<float>(w02), static_cast<float>(-(w00 * tx + w01 * ty + w02 * tz)));
    out.world_to_obj_rows[1] = make_float4(static_cast<float>(w10), static_cast<float>(w11), static_cast<float>(w12), static_cast<float>(-(w10 * tx + w11 * ty + w12 * tz)));
    out.world_to_obj_rows[2] = make_float4(static_cast<float>(w20), static_cast<float>(w21), static_cast<float>(w22), static_cast<float>(-(w20 * tx + w21 * ty + w22 * tz)));
    out.world_to_obj_rows[3] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
}

}  // namespace

OptixSceneManager::~OptixSceneManager() {
    cleanup();
}

void OptixSceneManager::free_proto_slot(ProtoGasSlot& slot) {
    if (slot.d_v4) { cudaFree(reinterpret_cast<void*>(slot.d_v4)); slot.d_v4 = 0; }
    if (slot.d_prev_v4) { cudaFree(reinterpret_cast<void*>(slot.d_prev_v4)); slot.d_prev_v4 = 0; }
    if (slot.d_n4) { cudaFree(reinterpret_cast<void*>(slot.d_n4)); slot.d_n4 = 0; }
    if (slot.d_t4) { cudaFree(reinterpret_cast<void*>(slot.d_t4)); slot.d_t4 = 0; }
    if (slot.d_uv1) { cudaFree(reinterpret_cast<void*>(slot.d_uv1)); slot.d_uv1 = 0; }
    if (slot.d_mats9) { cudaFree(reinterpret_cast<void*>(slot.d_mats9)); slot.d_mats9 = 0; }
    if (slot.d_gas) { cudaFree(reinterpret_cast<void*>(slot.d_gas)); slot.d_gas = 0; }
    if (slot.d_update_tmp) { cudaFree(reinterpret_cast<void*>(slot.d_update_tmp)); slot.d_update_tmp = 0; }
    slot.gas_bytes = 0;
    slot.update_tmp_bytes = 0;
    slot.gas_handle = 0;
    slot.num_tris = 0;
    slot.has_uv1 = false;
    slot.prev_v4_dirty = false;
}

void OptixSceneManager::release_all_read_gl_texs() {
    unmap_all_read_gl_texs();
    for (auto& kv : read_texs_) {
        if (kv.second.tex_obj) {
            cudaDestroyTextureObject(kv.second.tex_obj);
            kv.second.tex_obj = 0;
        }
        if (kv.second.resource) {
            cudaGraphicsUnregisterResource(kv.second.resource);
            kv.second.resource = nullptr;
        }
    }
    read_texs_.clear();
}

void OptixSceneManager::unmap_all_read_gl_texs() {
    if (!session_ || !session_->ctx_state().initialized()) return;
    cudaStream_t st = session_->ctx_state().stream();
    for (auto& kv : read_texs_) {
        if (kv.second.tex_obj) {
            cudaDestroyTextureObject(kv.second.tex_obj);
            kv.second.tex_obj = 0;
        }
        if (kv.second.is_mapped && kv.second.resource) {
            cudaGraphicsUnmapResources(1, &kv.second.resource, st);
            kv.second.is_mapped = false;
        }
    }
}

void OptixSceneManager::clear_prototypes() {
    for (auto& kv : protos_) {
        free_proto_slot(kv.second);
    }
    protos_.clear();
    proto_order_.clear();
    proto_id_to_slot_.clear();
    proto_table_dirty_ = true;
    num_instances_ = 0;
    ias_handle_ = 0;
}

void OptixSceneManager::destroy_pt_pipeline() {
    if (d_active_pixels_) { cudaFree(reinterpret_cast<void*>(d_active_pixels_)); d_active_pixels_ = 0; }
    if (d_launch_params_) { cudaFree(reinterpret_cast<void*>(d_launch_params_)); d_launch_params_ = 0; }
    if (d_rg_sbt_) { cudaFree(reinterpret_cast<void*>(d_rg_sbt_)); d_rg_sbt_ = 0; }
    if (d_rg_restir_init_sbt_) { cudaFree(reinterpret_cast<void*>(d_rg_restir_init_sbt_)); d_rg_restir_init_sbt_ = 0; }
    if (d_rg_restir_reuse_sbt_) { cudaFree(reinterpret_cast<void*>(d_rg_restir_reuse_sbt_)); d_rg_restir_reuse_sbt_ = 0; }
    if (d_ms_sbt_) { cudaFree(reinterpret_cast<void*>(d_ms_sbt_)); d_ms_sbt_ = 0; }
    if (d_hg_sbt_) { cudaFree(reinterpret_cast<void*>(d_hg_sbt_)); d_hg_sbt_ = 0; }
    hg_sbt_capacity_ = 0;
    restir_ping_ = 0;
    std::memset(&sbt_, 0, sizeof(sbt_));

    destroy_mdl_pipeline_objects();
    if (pt_pipeline_) { optixPipelineDestroy(pt_pipeline_); pt_pipeline_ = nullptr; }
    if (pg_hg_rad_) { optixProgramGroupDestroy(pg_hg_rad_); pg_hg_rad_ = nullptr; }
    if (pg_hg_sh_) { optixProgramGroupDestroy(pg_hg_sh_); pg_hg_sh_ = nullptr; }
    if (pg_ms_rad_) { optixProgramGroupDestroy(pg_ms_rad_); pg_ms_rad_ = nullptr; }
    if (pg_ms_sh_) { optixProgramGroupDestroy(pg_ms_sh_); pg_ms_sh_ = nullptr; }
    if (pg_rg_) { optixProgramGroupDestroy(pg_rg_); pg_rg_ = nullptr; }
    if (pg_rg_restir_init_) { optixProgramGroupDestroy(pg_rg_restir_init_); pg_rg_restir_init_ = nullptr; }
    if (pg_rg_restir_reuse_) { optixProgramGroupDestroy(pg_rg_restir_reuse_); pg_rg_restir_reuse_ = nullptr; }
    if (pt_module_) { optixModuleDestroy(pt_module_); pt_module_ = nullptr; }
    if (vbo_mod_) {
        cuModuleUnload(vbo_mod_);
        vbo_mod_ = nullptr;
        fn_copy_vbo_ = nullptr;
        fn_oidn_prep_ = nullptr;
        fn_oidn_unpack_ = nullptr;
        fn_pack_prev_nd_ = nullptr;
    }
    if (svgf_mod_) {
        cuModuleUnload(svgf_mod_);
        svgf_mod_ = nullptr;
        fn_svgf_temporal_ = nullptr;
        fn_svgf_atrous_ = nullptr;
        fn_svgf_remod_ = nullptr;
    }
    svgf_ping_ = 0;
    release_oidn_buffers();
}

void OptixSceneManager::free_restir_buffers() {
    if (!session_) return;
    cudaDeviceSynchronize();
    session_->free_restir_buffers();
}

void OptixSceneManager::release_oidn_buffers() {
    if (session_ && session_->ctx_state().initialized()) {
        cudaDeviceSynchronize();
    }
    if (d_oidn_col_) { cudaFree(reinterpret_cast<void*>(d_oidn_col_)); d_oidn_col_ = 0; }
    if (d_oidn_alb_) { cudaFree(reinterpret_cast<void*>(d_oidn_alb_)); d_oidn_alb_ = 0; }
    if (d_oidn_nrm_) { cudaFree(reinterpret_cast<void*>(d_oidn_nrm_)); d_oidn_nrm_ = 0; }
    if (d_oidn_out_) { cudaFree(reinterpret_cast<void*>(d_oidn_out_)); d_oidn_out_ = 0; }
    if (d_oidn_rgba_) { cudaFree(reinterpret_cast<void*>(d_oidn_rgba_)); d_oidn_rgba_ = 0; }
    oidn_pixels_cap_ = 0;
}

void OptixSceneManager::free_light_buffers() {
    if (d_lights_) { cudaFree(reinterpret_cast<void*>(d_lights_)); d_lights_ = 0; }
    lights_capacity_ = 0;
    if (d_light_cdf_) { cudaFree(reinterpret_cast<void*>(d_light_cdf_)); d_light_cdf_ = 0; }
    light_cdf_capacity_ = 0;
    cached_host_lights_.clear();
    cached_num_lights_ = 0;
}

bool OptixSceneManager::upload_lights_and_cdf(
    const std::vector<uc_optix::OptixLight>& lights,
    cudaStream_t st,
    std::string& out_error
) {
    const uint32_t nl = static_cast<uint32_t>(lights.size());
    if (nl == 0u) {
        cached_num_lights_ = 0u;
        cached_host_lights_.clear();
        return true;
    }
    const size_t lbytes = static_cast<size_t>(nl) * sizeof(uc_optix::OptixLight);
    const size_t cbytes = static_cast<size_t>(nl + 1u) * sizeof(float);
    if (d_lights_ && d_light_cdf_ && nl == cached_num_lights_
        && cached_host_lights_.size() == nl
        && std::memcmp(lights.data(), cached_host_lights_.data(), lbytes) == 0) {
        return true;
    }

    if (lbytes > lights_capacity_) {
        if (d_lights_) { cudaFree(reinterpret_cast<void*>(d_lights_)); d_lights_ = 0; lights_capacity_ = 0; }
        void* p = nullptr;
        cudaError_t cerr = cudaMalloc(&p, lbytes);
        if (cerr != cudaSuccess) {
            out_error = std::string("cudaMalloc(d_lights) failed: ") + cudaGetErrorString(cerr);
            return false;
        }
        d_lights_ = reinterpret_cast<CUdeviceptr>(p);
        lights_capacity_ = lbytes;
    }
    if (cbytes > light_cdf_capacity_) {
        if (d_light_cdf_) { cudaFree(reinterpret_cast<void*>(d_light_cdf_)); d_light_cdf_ = 0; light_cdf_capacity_ = 0; }
        void* p = nullptr;
        cudaError_t cerr = cudaMalloc(&p, cbytes);
        if (cerr != cudaSuccess) {
            out_error = std::string("cudaMalloc(d_light_cdf) failed: ") + cudaGetErrorString(cerr);
            return false;
        }
        d_light_cdf_ = reinterpret_cast<CUdeviceptr>(p);
        light_cdf_capacity_ = cbytes;
    }

    std::vector<float> cdf(nl + 1u, 0.0f);
    double total_p = 0.0;
    std::vector<double> powers(nl, 0.0);
    for (uint32_t i = 0; i < nl; ++i) {
        const auto& lt = lights[i];
        double lum = 0.2126 * std::max<double>(lt.color_size.x, 0.0)
                   + 0.7152 * std::max<double>(lt.color_size.y, 0.0)
                   + 0.0722 * std::max<double>(lt.color_size.z, 0.0);
        double p = lum * std::max<double>(lt.intensity, 0.0);
        if (lt.type == 0) {
            p *= (lt.is_dome_virtual ? 8.0 : 20.0);
        } else if (lt.spot_size.y < 89.0f) {
            double c_ang = std::max(0.1, std::min(89.0, static_cast<double>(lt.spot_size.y)));
            double cone_frac = std::max(0.08, 1.0 - std::cos(c_ang * 0.017453292519943295));
            p *= cone_frac;
        }
        if (!std::isfinite(p) || p < 0.0) p = 0.0;
        powers[i] = p;
        total_p += p;
    }
    if (total_p > 1e-12) {
        double acc = 0.0;
        for (uint32_t i = 0; i < nl; ++i) {
            acc += powers[i];
            cdf[i + 1u] = static_cast<float>(acc / total_p);
        }
    } else {
        for (uint32_t i = 0; i < nl; ++i) {
            cdf[i + 1u] = static_cast<float>(i + 1u) / static_cast<float>(nl);
        }
    }
    cdf[nl] = 1.0f;

    cudaError_t cerr = cudaMemcpyAsync(reinterpret_cast<void*>(d_lights_), lights.data(), lbytes, cudaMemcpyHostToDevice, st);
    if (cerr != cudaSuccess) {
        out_error = std::string("cudaMemcpyAsync(d_lights) failed: ") + cudaGetErrorString(cerr);
        return false;
    }
    cerr = cudaMemcpyAsync(reinterpret_cast<void*>(d_light_cdf_), cdf.data(), cbytes, cudaMemcpyHostToDevice, st);
    if (cerr != cudaSuccess) {
        out_error = std::string("cudaMemcpyAsync(d_light_cdf) failed: ") + cudaGetErrorString(cerr);
        return false;
    }
    cached_host_lights_ = lights;
    cached_num_lights_ = nl;
    return true;
}

void OptixSceneManager::cleanup() {
    clear_mdl_materials();
    clear_native_textures();
    release_all_read_gl_texs();
    clear_prototypes();
    free_light_buffers();
    if (d_proto_geoms_) { cudaFree(reinterpret_cast<void*>(d_proto_geoms_)); d_proto_geoms_ = 0; proto_geoms_capacity_ = 0; }
    if (d_instances_) { cudaFree(reinterpret_cast<void*>(d_instances_)); d_instances_ = 0; instances_capacity_ = 0; }
    if (d_inst_xforms_) { cudaFree(reinterpret_cast<void*>(d_inst_xforms_)); d_inst_xforms_ = 0; inst_xforms_capacity_ = 0; }
    if (d_ias_) { cudaFree(reinterpret_cast<void*>(d_ias_)); d_ias_ = 0; ias_bytes_ = 0; }
    if (d_ias_tmp_) { cudaFree(reinterpret_cast<void*>(d_ias_tmp_)); d_ias_tmp_ = 0; ias_tmp_bytes_ = 0; }
    destroy_pt_pipeline();
    session_ = nullptr;
}

bool OptixSceneManager::init(
    OptixInteropSession* session,
    const std::string& pt_module_path,
    const std::string& vbo_sync_ptx_path,
    std::string& out_error
) {
    if (!session || !session->ctx_state().initialized()) {
        out_error = "OptixInteropSession must be initialized before OptixSceneManager";
        return false;
    }
    session_ = session;
    return build_pt_pipeline(pt_module_path, vbo_sync_ptx_path, out_error);
}

bool OptixSceneManager::build_pt_pipeline(
    const std::string& pt_module_path,
    const std::string& vbo_sync_ptx_path,
    std::string& out_error
) {
    if (pt_pipeline_) return true;
    const auto& cs = session_->ctx_state();
    OptixDeviceContext ctx = cs.optix_ctx();

    std::vector<char> mod_bytes;
    if (!read_file_bytes(pt_module_path, mod_bytes)) {
        out_error = "Failed to read OptiX PT module: " + pt_module_path;
        return false;
    }

    OptixModuleCompileOptions mod_opts = {};
    mod_opts.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    mod_opts.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
    mod_opts.debugLevel = cs.validation_enabled() ? OPTIX_COMPILE_DEBUG_LEVEL_MODERATE : OPTIX_COMPILE_DEBUG_LEVEL_NONE;

    OptixPipelineCompileOptions pipe_opts = {};
    pipe_opts.usesMotionBlur = 0;
    pipe_opts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY;
    pipe_opts.numPayloadValues = 6;
    pipe_opts.numAttributeValues = 2;
    pipe_opts.exceptionFlags = cs.validation_enabled() ? OPTIX_EXCEPTION_FLAG_STACK_OVERFLOW : OPTIX_EXCEPTION_FLAG_NONE;
    pipe_opts.pipelineLaunchParamsVariableName = "params";
    pipe_opts.pipelineLaunchParamsSizeInBytes = sizeof(OptixLaunchParams);
    pipe_opts.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

    pt_mod_opts_ = mod_opts;
    pt_pipe_opts_ = pipe_opts;
    {
        size_t sep = pt_module_path.find_last_of("/\\");
        mdl_runtime_ptx_path_ = (sep != std::string::npos)
            ? (pt_module_path.substr(0, sep + 1) + "mdl_tex_runtime.ptx")
            : std::string("mdl_tex_runtime.ptx");
    }

    char log_buf[4096] = {};
    size_t log_sz = sizeof(log_buf);
    OptixResult ores = optixModuleCreate(ctx, &mod_opts, &pipe_opts, mod_bytes.data(), mod_bytes.size(), log_buf, &log_sz, &pt_module_);
    if (ores != OPTIX_SUCCESS && pt_module_path.size() > 8 && pt_module_path.ends_with(".optixir")) {
        std::string ptx_cand = pt_module_path.substr(0, pt_module_path.size() - 8) + ".ptx";
        std::vector<char> ptx_bytes;
        if (read_file_bytes(ptx_cand, ptx_bytes)) {
            std::memset(log_buf, 0, sizeof(log_buf));
            log_sz = sizeof(log_buf);
            ores = optixModuleCreate(ctx, &mod_opts, &pipe_opts, ptx_bytes.data(), ptx_bytes.size(), log_buf, &log_sz, &pt_module_);
        }
    }
    if (ores != OPTIX_SUCCESS) {
        out_error = std::string("optixModuleCreate(PT) failed: ") + optixGetErrorName(ores) + " | " + sanitize_log(log_buf);
        destroy_pt_pipeline();
        return false;
    }

    OptixProgramGroupOptions pg_opts = {};
    auto make_pg = [&](OptixProgramGroupDesc& d, OptixProgramGroup& out_pg, const char* label) -> bool {
        std::memset(log_buf, 0, sizeof(log_buf));
        log_sz = sizeof(log_buf);
        OptixResult r = optixProgramGroupCreate(ctx, &d, 1, &pg_opts, log_buf, &log_sz, &out_pg);
        if (r != OPTIX_SUCCESS) {
            out_error = std::string("optixProgramGroupCreate(") + label + ") failed: " + optixGetErrorName(r) + " | " + sanitize_log(log_buf);
            return false;
        }
        return true;
    };

    OptixProgramGroupDesc rg_d = {};
    rg_d.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    rg_d.raygen.module = pt_module_;
    rg_d.raygen.entryFunctionName = "__raygen__pt";
    if (!make_pg(rg_d, pg_rg_, "rg")) { destroy_pt_pipeline(); return false; }

    OptixProgramGroupDesc rg_ri = {};
    rg_ri.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    rg_ri.raygen.module = pt_module_;
    rg_ri.raygen.entryFunctionName = "__raygen__restir_init";
    if (!make_pg(rg_ri, pg_rg_restir_init_, "rg_restir_init")) { destroy_pt_pipeline(); return false; }

    OptixProgramGroupDesc rg_rr = {};
    rg_rr.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    rg_rr.raygen.module = pt_module_;
    rg_rr.raygen.entryFunctionName = "__raygen__restir_reuse";
    if (!make_pg(rg_rr, pg_rg_restir_reuse_, "rg_restir_reuse")) { destroy_pt_pipeline(); return false; }

    OptixProgramGroupDesc ms_r = {};
    ms_r.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    ms_r.miss.module = pt_module_;
    ms_r.miss.entryFunctionName = "__miss__radiance";
    if (!make_pg(ms_r, pg_ms_rad_, "ms_rad")) { destroy_pt_pipeline(); return false; }

    OptixProgramGroupDesc ms_s = {};
    ms_s.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    ms_s.miss.module = pt_module_;
    ms_s.miss.entryFunctionName = "__miss__shadow";
    if (!make_pg(ms_s, pg_ms_sh_, "ms_sh")) { destroy_pt_pipeline(); return false; }

    OptixProgramGroupDesc hg_r = {};
    hg_r.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg_r.hitgroup.moduleCH = pt_module_;
    hg_r.hitgroup.entryFunctionNameCH = "__closesthit__radiance";
    hg_r.hitgroup.moduleAH = pt_module_;
    hg_r.hitgroup.entryFunctionNameAH = "__anyhit__cutout";
    if (!make_pg(hg_r, pg_hg_rad_, "hg_rad")) { destroy_pt_pipeline(); return false; }

    OptixProgramGroupDesc hg_s = {};
    hg_s.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg_s.hitgroup.moduleCH = pt_module_;
    hg_s.hitgroup.entryFunctionNameCH = "__closesthit__shadow";
    hg_s.hitgroup.moduleAH = pt_module_;
    hg_s.hitgroup.entryFunctionNameAH = "__anyhit__shadow_cutout";
    if (!make_pg(hg_s, pg_hg_sh_, "hg_sh")) { destroy_pt_pipeline(); return false; }

    if (!relink_pt_pipeline_with_mdl(out_error)) {
        destroy_pt_pipeline();
        return false;
    }

    // Fixed Raygen & Miss SBT records
    SbtRecord<RayGenSbtData> rg_rec = {};
    optixSbtRecordPackHeader(pg_rg_, &rg_rec);
    SbtRecord<RayGenSbtData> rg_ri_rec = {};
    optixSbtRecordPackHeader(pg_rg_restir_init_, &rg_ri_rec);
    SbtRecord<RayGenSbtData> rg_rr_rec = {};
    optixSbtRecordPackHeader(pg_rg_restir_reuse_, &rg_rr_rec);
    SbtRecord<MissSbtData> ms_recs[2] = {};
    optixSbtRecordPackHeader(pg_ms_rad_, &ms_recs[0]);
    optixSbtRecordPackHeader(pg_ms_sh_, &ms_recs[1]);

    void* p_rg = nullptr; void* p_ri = nullptr; void* p_rr = nullptr;
    void* p_ms = nullptr; void* p_lp = nullptr; void* p_ap = nullptr;
    if (cudaMalloc(&p_rg, sizeof(rg_rec)) != cudaSuccess
        || cudaMalloc(&p_ri, sizeof(rg_ri_rec)) != cudaSuccess
        || cudaMalloc(&p_rr, sizeof(rg_rr_rec)) != cudaSuccess
        || cudaMalloc(&p_ms, sizeof(ms_recs)) != cudaSuccess
        || cudaMalloc(&p_lp, sizeof(OptixLaunchParams)) != cudaSuccess
        || cudaMalloc(&p_ap, sizeof(uint32_t)) != cudaSuccess) {
        if (p_rg) cudaFree(p_rg);
        if (p_ri) cudaFree(p_ri);
        if (p_rr) cudaFree(p_rr);
        if (p_ms) cudaFree(p_ms);
        if (p_lp) cudaFree(p_lp);
        if (p_ap) cudaFree(p_ap);
        out_error = "cudaMalloc failed for PT pipeline SBT / params";
        destroy_pt_pipeline();
        return false;
    }
    d_rg_sbt_ = reinterpret_cast<CUdeviceptr>(p_rg);
    d_rg_restir_init_sbt_ = reinterpret_cast<CUdeviceptr>(p_ri);
    d_rg_restir_reuse_sbt_ = reinterpret_cast<CUdeviceptr>(p_rr);
    d_ms_sbt_ = reinterpret_cast<CUdeviceptr>(p_ms);
    d_launch_params_ = reinterpret_cast<CUdeviceptr>(p_lp);
    d_active_pixels_ = reinterpret_cast<CUdeviceptr>(p_ap);
    cudaMemcpy(p_rg, &rg_rec, sizeof(rg_rec), cudaMemcpyHostToDevice);
    cudaMemcpy(p_ri, &rg_ri_rec, sizeof(rg_ri_rec), cudaMemcpyHostToDevice);
    cudaMemcpy(p_rr, &rg_rr_rec, sizeof(rg_rr_rec), cudaMemcpyHostToDevice);
    cudaMemcpy(p_ms, ms_recs, sizeof(ms_recs), cudaMemcpyHostToDevice);

    sbt_.raygenRecord = d_rg_sbt_;
    sbt_.missRecordBase = d_ms_sbt_;
    sbt_.missRecordStrideInBytes = sizeof(SbtRecord<MissSbtData>);
    sbt_.missRecordCount = 2;

    // Load vbo_sync module (.fatbin / .ptx) for zero-copy deforming VBO copy
    if (!vbo_sync_ptx_path.empty()) {
        std::vector<char> mod_buf;
        if (!read_file_bytes(vbo_sync_ptx_path, mod_buf)) {
            out_error = "Failed to read vbo_sync module: " + vbo_sync_ptx_path;
            cleanup();
            return false;
        }
        mod_buf.push_back('\0');
        CUresult cu_res = cuModuleLoadData(&vbo_mod_, mod_buf.data());
        if (cu_res != CUDA_SUCCESS) {
            const char* err_name = nullptr;
            cuGetErrorName(cu_res, &err_name);
            out_error = std::string("cuModuleLoadData(vbo_sync) failed: ") + (err_name ? err_name : "unknown");
            cleanup();
            return false;
        }
        cu_res = cuModuleGetFunction(&fn_copy_vbo_, vbo_mod_, "copy_vbo_pos_norm_kernel");
        if (cu_res != CUDA_SUCCESS || !fn_copy_vbo_) {
            out_error = "cuModuleGetFunction(copy_vbo_pos_norm_kernel) failed";
            cleanup();
            return false;
        }
        cuModuleGetFunction(&fn_oidn_prep_, vbo_mod_, "oidn_prepare_aovs_kernel");
        cuModuleGetFunction(&fn_oidn_unpack_, vbo_mod_, "oidn_unpack_rgba_kernel");
        cuModuleGetFunction(&fn_pack_prev_nd_, vbo_mod_, "pack_prev_normal_depth_kernel");

        // Load sibling cuda_svgf.fatbin (Minifazis 5.3 CUDA Temporal SVGF)
        size_t sep = vbo_sync_ptx_path.find_last_of("/\\");
        std::string svgf_path = (sep != std::string::npos)
            ? (vbo_sync_ptx_path.substr(0, sep + 1) + "cuda_svgf.fatbin")
            : std::string("cuda_svgf.fatbin");
        std::vector<char> svgf_buf;
        if (read_file_bytes(svgf_path, svgf_buf)) {
            svgf_buf.push_back('\0');
            if (cuModuleLoadData(&svgf_mod_, svgf_buf.data()) == CUDA_SUCCESS) {
                cuModuleGetFunction(&fn_svgf_temporal_, svgf_mod_, "svgf_temporal_accumulate_kernel");
                cuModuleGetFunction(&fn_svgf_atrous_, svgf_mod_, "svgf_atrous_step_kernel");
                cuModuleGetFunction(&fn_svgf_remod_, svgf_mod_, "svgf_remodulate_kernel");
            }
        }
    }

    return true;
}

bool OptixSceneManager::upload_prototype(
    uint64_t proto_id,
    const float* v4,
    const float* n4,
    const float* t4,
    const float* mats9,
    uint32_t num_tris,
    bool is_deforming,
    std::string& out_error,
    int32_t mdl_mat_slot,
    const float* uv1
) {
    if (!session_ || !session_->ctx_state().initialized()) {
        out_error = "OptixSceneManager not initialized";
        return false;
    }
    if (num_tris == 0 || !v4 || !n4 || !t4 || !mats9) {
        out_error = "Invalid prototype geometry buffers";
        return false;
    }

    auto it = protos_.find(proto_id);
    if (it != protos_.end()) {
        free_proto_slot(it->second);
    } else {
        it = protos_.emplace(proto_id, ProtoGasSlot{}).first;
    }
    ProtoGasSlot& slot = it->second;
    slot.proto_id = proto_id;
    slot.num_tris = num_tris;
    slot.mdl_mat_slot = mdl_mat_slot;
    slot.is_deforming = is_deforming;

    const size_t vert_bytes = static_cast<size_t>(num_tris) * 3u * sizeof(float4);
    const size_t uv1_bytes = static_cast<size_t>(num_tris) * 3u * sizeof(float2);
    const size_t mat_bytes = 20u * sizeof(float4);

    void* pv4 = nullptr; void* pn4 = nullptr; void* pt4 = nullptr; void* pm9 = nullptr;
    if (cudaMalloc(&pv4, vert_bytes) != cudaSuccess
        || cudaMalloc(&pn4, vert_bytes) != cudaSuccess
        || cudaMalloc(&pt4, vert_bytes) != cudaSuccess
        || cudaMalloc(&pm9, mat_bytes) != cudaSuccess) {
        if (pv4) cudaFree(pv4);
        if (pn4) cudaFree(pn4);
        if (pt4) cudaFree(pt4);
        if (pm9) cudaFree(pm9);
        free_proto_slot(slot);
        protos_.erase(proto_id);
        proto_table_dirty_ = true;
        out_error = "cudaMalloc failed for prototype attributes";
        return false;
    }
    slot.d_v4 = reinterpret_cast<CUdeviceptr>(pv4);
    slot.d_n4 = reinterpret_cast<CUdeviceptr>(pn4);
    slot.d_t4 = reinterpret_cast<CUdeviceptr>(pt4);
    slot.d_mats9 = reinterpret_cast<CUdeviceptr>(pm9);
    slot.d_uv1 = 0;
    slot.has_uv1 = false;
    slot.d_prev_v4 = 0;
    slot.prev_v4_dirty = false;

    cudaStream_t st = session_->ctx_state().stream();
    cudaMemcpyAsync(pv4, v4, vert_bytes, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(pn4, n4, vert_bytes, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(pt4, t4, vert_bytes, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(pm9, mats9, mat_bytes, cudaMemcpyHostToDevice, st);
    if (uv1 != nullptr) {
        void* puv1 = nullptr;
        if (cudaMalloc(&puv1, uv1_bytes) != cudaSuccess) {
            out_error = "cudaMalloc failed for prototype secondary UV (uv1)";
            free_proto_slot(slot);
            protos_.erase(proto_id);
            proto_table_dirty_ = true;
            return false;
        }
        slot.d_uv1 = reinterpret_cast<CUdeviceptr>(puv1);
        slot.has_uv1 = true;
        cudaMemcpyAsync(puv1, uv1, uv1_bytes, cudaMemcpyHostToDevice, st);
    }
    if (is_deforming) {
        void* ppv4 = nullptr;
        if (cudaMalloc(&ppv4, vert_bytes) == cudaSuccess) {
            slot.d_prev_v4 = reinterpret_cast<CUdeviceptr>(ppv4);
            cudaMemcpyAsync(ppv4, v4, vert_bytes, cudaMemcpyHostToDevice, st);
        }
    }

    // Build Hardware GAS directly from d_v4 (float3 pos, stride = sizeof(float4))
    uint32_t tri_flags[1] = {OPTIX_GEOMETRY_FLAG_NONE};
    CUdeviceptr v_bufs[1] = {slot.d_v4};
    OptixBuildInput bi = {};
    bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    bi.triangleArray.vertexStrideInBytes = sizeof(float4);
    bi.triangleArray.numVertices = num_tris * 3u;
    bi.triangleArray.vertexBuffers = v_bufs;
    bi.triangleArray.flags = tri_flags;
    bi.triangleArray.numSbtRecords = 1;

    OptixAccelBuildOptions accel_opts = {};
    accel_opts.operation = OPTIX_BUILD_OPERATION_BUILD;
    accel_opts.buildFlags = is_deforming
        ? (OPTIX_BUILD_FLAG_PREFER_FAST_BUILD | OPTIX_BUILD_FLAG_ALLOW_UPDATE)
        : (OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION);

    OptixAccelBufferSizes sizes = {};
    OptixDeviceContext ctx = session_->ctx_state().optix_ctx();
    OptixResult ores = optixAccelComputeMemoryUsage(ctx, &accel_opts, &bi, 1, &sizes);
    if (ores != OPTIX_SUCCESS) {
        out_error = std::string("optixAccelComputeMemoryUsage(GAS) failed: ") + optixGetErrorName(ores);
        free_proto_slot(slot);
        protos_.erase(proto_id);
        proto_table_dirty_ = true;
        return false;
    }

    void* p_tmp = nullptr;
    void* p_gas_raw = nullptr;
    if (cudaMalloc(&p_tmp, std::max<size_t>(sizes.tempSizeInBytes, 64)) != cudaSuccess
        || cudaMalloc(&p_gas_raw, std::max<size_t>(sizes.outputSizeInBytes, 64)) != cudaSuccess) {
        if (p_tmp) cudaFree(p_tmp);
        if (p_gas_raw) cudaFree(p_gas_raw);
        out_error = "cudaMalloc failed for GAS build buffers";
        free_proto_slot(slot);
        protos_.erase(proto_id);
        proto_table_dirty_ = true;
        return false;
    }

    if (!is_deforming) {
        uint64_t* d_comp_sz = nullptr;
        if (cudaMalloc(&d_comp_sz, sizeof(uint64_t)) != cudaSuccess || !d_comp_sz) {
            cudaFree(p_tmp);
            cudaFree(p_gas_raw);
            out_error = "cudaMalloc failed for GAS compacted size";
            free_proto_slot(slot);
            protos_.erase(proto_id);
            proto_table_dirty_ = true;
            return false;
        }
        OptixAccelEmitDesc emit = {};
        emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
        emit.result = reinterpret_cast<CUdeviceptr>(d_comp_sz);

        ores = optixAccelBuild(
            ctx, st, &accel_opts, &bi, 1,
            reinterpret_cast<CUdeviceptr>(p_tmp), sizes.tempSizeInBytes,
            reinterpret_cast<CUdeviceptr>(p_gas_raw), sizes.outputSizeInBytes,
            &slot.gas_handle, &emit, 1
        );
        cudaStreamSynchronize(st);
        cudaFree(p_tmp);

        if (ores != OPTIX_SUCCESS) {
            cudaFree(d_comp_sz);
            cudaFree(p_gas_raw);
            out_error = std::string("optixAccelBuild(static GAS) failed: ") + optixGetErrorName(ores);
            free_proto_slot(slot);
            protos_.erase(proto_id);
            proto_table_dirty_ = true;
            return false;
        }
        uint64_t comp_sz = 0;
        cudaMemcpy(&comp_sz, d_comp_sz, sizeof(uint64_t), cudaMemcpyDeviceToHost);
        cudaFree(d_comp_sz);

        if (comp_sz > 0 && comp_sz < sizes.outputSizeInBytes) {
            void* p_comp = nullptr;
            if (cudaMalloc(&p_comp, comp_sz) == cudaSuccess) {
                if (optixAccelCompact(ctx, st, slot.gas_handle, reinterpret_cast<CUdeviceptr>(p_comp), comp_sz, &slot.gas_handle) == OPTIX_SUCCESS) {
                    cudaStreamSynchronize(st);
                    cudaFree(p_gas_raw);
                    slot.d_gas = reinterpret_cast<CUdeviceptr>(p_comp);
                    slot.gas_bytes = comp_sz;
                } else {
                    cudaFree(p_comp);
                    slot.d_gas = reinterpret_cast<CUdeviceptr>(p_gas_raw);
                    slot.gas_bytes = sizes.outputSizeInBytes;
                }
            } else {
                slot.d_gas = reinterpret_cast<CUdeviceptr>(p_gas_raw);
                slot.gas_bytes = sizes.outputSizeInBytes;
            }
        } else {
            slot.d_gas = reinterpret_cast<CUdeviceptr>(p_gas_raw);
            slot.gas_bytes = sizes.outputSizeInBytes;
        }
    } else {
        ores = optixAccelBuild(
            ctx, st, &accel_opts, &bi, 1,
            reinterpret_cast<CUdeviceptr>(p_tmp), sizes.tempSizeInBytes,
            reinterpret_cast<CUdeviceptr>(p_gas_raw), sizes.outputSizeInBytes,
            &slot.gas_handle, nullptr, 0
        );
        cudaStreamSynchronize(st);
        cudaFree(p_tmp);
        if (ores != OPTIX_SUCCESS) {
            cudaFree(p_gas_raw);
            out_error = std::string("optixAccelBuild(deforming GAS) failed: ") + optixGetErrorName(ores);
            free_proto_slot(slot);
            protos_.erase(proto_id);
            proto_table_dirty_ = true;
            return false;
        }
        slot.d_gas = reinterpret_cast<CUdeviceptr>(p_gas_raw);
        slot.gas_bytes = sizes.outputSizeInBytes;
        if (sizes.tempUpdateSizeInBytes > 0) {
            void* p_ut = nullptr;
            if (cudaMalloc(&p_ut, sizes.tempUpdateSizeInBytes) == cudaSuccess) {
                slot.d_update_tmp = reinterpret_cast<CUdeviceptr>(p_ut);
                slot.update_tmp_bytes = sizes.tempUpdateSizeInBytes;
            }
        }
    }

    proto_table_dirty_ = true;
    return true;
}

bool OptixSceneManager::update_prototype_materials(
    uint64_t proto_id,
    const float* mats20,
    uint32_t num_tris,
    std::string& out_error,
    int32_t mdl_mat_slot
) {
    out_error.clear();
    if (!session_ || !session_->ctx_state().initialized()) {
        out_error = "OptixSceneManager not initialized";
        return false;
    }
    auto it = protos_.find(proto_id);
    if (it == protos_.end()) {
        out_error = "Prototype id not found";
        return false;
    }
    ProtoGasSlot& slot = it->second;
    if (num_tris == 0 || !mats20 || !slot.d_mats9 || slot.num_tris != num_tris) {
        out_error = "Prototype material update shape/buffer mismatch";
        return false;
    }
    cudaStream_t st = session_->ctx_state().stream();
    cudaError_t cerr = cudaMemcpyAsync(
        reinterpret_cast<void*>(slot.d_mats9),
        mats20,
        20u * sizeof(float4),
        cudaMemcpyHostToDevice,
        st
    );
    if (cerr != cudaSuccess) {
        out_error = std::string("cudaMemcpyAsync(update_prototype_materials) failed: ") + cudaGetErrorString(cerr);
        return false;
    }
    if (slot.mdl_mat_slot != mdl_mat_slot) {
        slot.mdl_mat_slot = mdl_mat_slot;
        proto_table_dirty_ = true;
    }
    return true;
}

void OptixSceneManager::remove_prototype(uint64_t proto_id) {
    auto it = protos_.find(proto_id);
    if (it != protos_.end()) {
        cudaDeviceSynchronize();
        free_proto_slot(it->second);
        protos_.erase(it);
        ias_handle_ = 0;
        num_instances_ = 0;
        cur_inst_mats_.clear();
        prev_inst_mats_.clear();
        proto_table_dirty_ = true;
    }
}

bool OptixSceneManager::update_deforming_prototype_from_vbos(
    uint64_t proto_id,
    uint32_t vbo_pos,
    uint32_t vbo_norm,
    std::string& out_error
) {
    auto it = protos_.find(proto_id);
    if (it == protos_.end()) {
        out_error = "Prototype ID not uploaded";
        return false;
    }
    ProtoGasSlot& slot = it->second;
    if (!slot.is_deforming || !slot.gas_handle || slot.num_tris == 0) {
        out_error = "Prototype is not updatable/deforming";
        return false;
    }
    if (!fn_copy_vbo_) {
        out_error = "vbo_sync CUDA kernel not loaded";
        return false;
    }

    uint64_t pos_ptr = 0, nrm_ptr = 0;
    size_t pos_bytes = 0, nrm_bytes = 0;
    if (!session_->map_gl_buffer(vbo_pos, pos_ptr, pos_bytes, out_error)) {
        return false;
    }
    if (vbo_norm) {
        if (!session_->map_gl_buffer(vbo_norm, nrm_ptr, nrm_bytes, out_error)) {
            std::string dummy;
            session_->unmap_gl_buffer(vbo_pos, dummy);
            return false;
        }
    }

    const uint32_t num_verts = slot.num_tris * 3u;
    const size_t req_bytes = static_cast<size_t>(num_verts) * 3u * sizeof(float);
    if (pos_bytes < req_bytes || (vbo_norm && nrm_bytes < req_bytes)) {
        std::string dummy;
        session_->unmap_gl_buffer(vbo_pos, dummy);
        if (vbo_norm) session_->unmap_gl_buffer(vbo_norm, dummy);
        out_error = "Mapped GL VBO smaller than prototype vertex count";
        return false;
    }

    cudaStream_t st = session_->ctx_state().stream();
    if (slot.d_prev_v4) {
        cudaMemcpyAsync(
            reinterpret_cast<void*>(slot.d_prev_v4),
            reinterpret_cast<const void*>(slot.d_v4),
            static_cast<size_t>(num_verts) * sizeof(float4),
            cudaMemcpyDeviceToDevice,
            st
        );
        slot.prev_v4_dirty = true;
    }
    void* arg_pos = reinterpret_cast<void*>(pos_ptr);
    void* arg_nrm = reinterpret_cast<void*>(nrm_ptr);
    void* arg_dv4 = reinterpret_cast<void*>(slot.d_v4);
    void* arg_dn4 = reinterpret_cast<void*>(slot.d_n4);
    uint32_t arg_nv = num_verts;
    void* kargs[5] = {&arg_pos, &arg_nrm, &arg_dv4, &arg_dn4, &arg_nv};

    CUresult cures = cuLaunchKernel(
        fn_copy_vbo_,
        (num_verts + 127u) / 128u, 1, 1,
        128u, 1, 1,
        0,
        static_cast<CUstream>(st),
        kargs,
        nullptr
    );

    std::string unmap_err;
    session_->unmap_gl_buffer(vbo_pos, unmap_err);
    if (vbo_norm) session_->unmap_gl_buffer(vbo_norm, unmap_err);

    if (cures != CUDA_SUCCESS) {
        out_error = "cuLaunchKernel(copy_vbo_pos_norm_kernel) failed";
        return false;
    }

    // Hardware in-place RT Core GAS refit (OPTIX_BUILD_OPERATION_UPDATE)
    uint32_t tri_flags[1] = {OPTIX_GEOMETRY_FLAG_NONE};
    CUdeviceptr v_bufs[1] = {slot.d_v4};
    OptixBuildInput bi = {};
    bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    bi.triangleArray.vertexStrideInBytes = sizeof(float4);
    bi.triangleArray.numVertices = num_verts;
    bi.triangleArray.vertexBuffers = v_bufs;
    bi.triangleArray.flags = tri_flags;
    bi.triangleArray.numSbtRecords = 1;

    OptixAccelBuildOptions accel_opts = {};
    accel_opts.operation = OPTIX_BUILD_OPERATION_UPDATE;
    accel_opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_BUILD | OPTIX_BUILD_FLAG_ALLOW_UPDATE;

    if (!slot.d_update_tmp || slot.update_tmp_bytes == 0) {
        OptixAccelBufferSizes sizes = {};
        optixAccelComputeMemoryUsage(session_->ctx_state().optix_ctx(), &accel_opts, &bi, 1, &sizes);
        size_t need = std::max<size_t>(sizes.tempUpdateSizeInBytes, 64);
        void* p_ut = nullptr;
        if (cudaMalloc(&p_ut, need) != cudaSuccess) {
            out_error = "cudaMalloc failed for GAS update temp";
            return false;
        }
        slot.d_update_tmp = reinterpret_cast<CUdeviceptr>(p_ut);
        slot.update_tmp_bytes = need;
    }

    OptixResult ores = optixAccelBuild(
        session_->ctx_state().optix_ctx(),
        st,
        &accel_opts,
        &bi,
        1,
        slot.d_update_tmp,
        slot.update_tmp_bytes,
        slot.d_gas,
        slot.gas_bytes,
        &slot.gas_handle,
        nullptr,
        0
    );
    if (ores != OPTIX_SUCCESS) {
        out_error = std::string("optixAccelBuild(UPDATE GAS) failed: ") + optixGetErrorName(ores);
        return false;
    }
    return true;
}

bool OptixSceneManager::rebuild_sbt_and_proto_table(std::string& out_error) {
    if (!proto_table_dirty_) return true;

    proto_order_.clear();
    proto_id_to_slot_.clear();
    proto_order_.reserve(protos_.size());
    for (const auto& kv : protos_) {
        proto_id_to_slot_[kv.first] = static_cast<uint32_t>(proto_order_.size());
        proto_order_.push_back(kv.first);
    }

    const size_t n_p = proto_order_.size();
    if (n_p == 0) {
        sbt_.hitgroupRecordBase = 0;
        sbt_.hitgroupRecordStrideInBytes = sizeof(SbtRecord<HitGroupSbtData>);
        sbt_.hitgroupRecordCount = 0;
        proto_table_dirty_ = false;
        return true;
    }

    std::vector<ProtoGeomData> h_pg(n_p);
    std::vector<SbtRecord<HitGroupSbtData>> h_hg(n_p * RAY_TYPE_COUNT);
    for (size_t i = 0; i < n_p; ++i) {
        const ProtoGasSlot& slot = protos_.at(proto_order_[i]);
        h_pg[i].v4 = reinterpret_cast<float4*>(slot.d_v4);
        h_pg[i].prev_v4 = slot.d_prev_v4 ? reinterpret_cast<float4*>(slot.d_prev_v4) : reinterpret_cast<float4*>(slot.d_v4);
        h_pg[i].n4 = reinterpret_cast<float4*>(slot.d_n4);
        h_pg[i].t4 = reinterpret_cast<float4*>(slot.d_t4);
        h_pg[i].mats9 = reinterpret_cast<float4*>(slot.d_mats9);
        h_pg[i].uv1 = slot.has_uv1 ? reinterpret_cast<const float2*>(slot.d_uv1) : nullptr;
        h_pg[i].num_tris = slot.num_tris;
        h_pg[i].mdl_mat_slot = slot.mdl_mat_slot;
        h_pg[i].has_uv1 = slot.has_uv1 ? 1 : 0;
        h_pg[i].pg_pad0 = 0;

        auto& rec_rad = h_hg[i * RAY_TYPE_COUNT + RAY_TYPE_RADIANCE];
        std::memset(&rec_rad, 0, sizeof(rec_rad));
        optixSbtRecordPackHeader(pg_hg_rad_, &rec_rad);
        rec_rad.data.material_id = static_cast<uint32_t>(i);

        auto& rec_sh = h_hg[i * RAY_TYPE_COUNT + RAY_TYPE_SHADOW];
        std::memset(&rec_sh, 0, sizeof(rec_sh));
        optixSbtRecordPackHeader(pg_hg_sh_, &rec_sh);
        rec_sh.data.material_id = static_cast<uint32_t>(i);
    }

    const size_t pg_bytes = n_p * sizeof(ProtoGeomData);
    if (pg_bytes > proto_geoms_capacity_) {
        if (d_proto_geoms_) cudaFree(reinterpret_cast<void*>(d_proto_geoms_));
        void* p = nullptr;
        if (cudaMalloc(&p, pg_bytes) != cudaSuccess) {
            out_error = "cudaMalloc failed for ProtoGeomData table";
            return false;
        }
        d_proto_geoms_ = reinterpret_cast<CUdeviceptr>(p);
        proto_geoms_capacity_ = pg_bytes;
    }

    const size_t hg_bytes = h_hg.size() * sizeof(SbtRecord<HitGroupSbtData>);
    if (hg_bytes > hg_sbt_capacity_) {
        if (d_hg_sbt_) cudaFree(reinterpret_cast<void*>(d_hg_sbt_));
        void* p = nullptr;
        if (cudaMalloc(&p, hg_bytes) != cudaSuccess) {
            out_error = "cudaMalloc failed for HitGroup SBT table";
            return false;
        }
        d_hg_sbt_ = reinterpret_cast<CUdeviceptr>(p);
        hg_sbt_capacity_ = hg_bytes;
    }

    cudaStream_t st = session_->ctx_state().stream();
    cudaMemcpyAsync(reinterpret_cast<void*>(d_proto_geoms_), h_pg.data(), pg_bytes, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(reinterpret_cast<void*>(d_hg_sbt_), h_hg.data(), hg_bytes, cudaMemcpyHostToDevice, st);

    sbt_.hitgroupRecordBase = d_hg_sbt_;
    sbt_.hitgroupRecordStrideInBytes = sizeof(SbtRecord<HitGroupSbtData>);
    sbt_.hitgroupRecordCount = static_cast<unsigned int>(h_hg.size());

    proto_table_dirty_ = false;
    return true;
}

bool OptixSceneManager::update_instances(
    const uint64_t* proto_ids,
    const float* matrices_4x4,
    uint32_t num_instances,
    std::string& out_error
) {
    if (!session_ || !session_->ctx_state().initialized()) {
        out_error = "OptixSceneManager not initialized";
        return false;
    }
    if (!rebuild_sbt_and_proto_table(out_error)) {
        return false;
    }
    if (num_instances == 0 || !proto_ids || !matrices_4x4) {
        num_instances_ = 0;
        ias_handle_ = 0;
        return true;
    }

    std::vector<OptixInstance> h_insts(num_instances);
    std::vector<InstXformData> h_xforms(num_instances);
    const bool have_prev = (prev_num_instances_ == num_instances && prev_inst_mats_.size() == static_cast<size_t>(num_instances) * 16u);
    cur_inst_mats_.assign(matrices_4x4, matrices_4x4 + static_cast<size_t>(num_instances) * 16u);

    for (uint32_t i = 0; i < num_instances; ++i) {
        auto sit = proto_id_to_slot_.find(proto_ids[i]);
        if (sit == proto_id_to_slot_.end()) {
            out_error = "Instance references unknown prototype ID";
            return false;
        }
        const uint32_t slot_idx = sit->second;
        const ProtoGasSlot& pslot = protos_.at(proto_ids[i]);
        const float* m4 = matrices_4x4 + static_cast<size_t>(i) * 16u;
        const float* pm4 = have_prev ? (prev_inst_mats_.data() + static_cast<size_t>(i) * 16u) : m4;

        OptixInstance& oi = h_insts[i];
        std::memset(&oi, 0, sizeof(oi));
        // Convert USD row-major matrix (world = local @ M) to OptiX 3x4 row-major (M^T[:3, :])
        oi.transform[0] = m4[0]; oi.transform[1] = m4[4]; oi.transform[2]  = m4[8];  oi.transform[3]  = m4[12];
        oi.transform[4] = m4[1]; oi.transform[5] = m4[5]; oi.transform[6]  = m4[9];  oi.transform[7]  = m4[13];
        oi.transform[8] = m4[2]; oi.transform[9] = m4[6]; oi.transform[10] = m4[10]; oi.transform[11] = m4[14];
        oi.instanceId = i;
        oi.visibilityMask = 255u;
        oi.sbtOffset = slot_idx * RAY_TYPE_COUNT;
        oi.flags = OPTIX_INSTANCE_FLAG_NONE;
        oi.traversableHandle = pslot.gas_handle;

        invert_3x3_rowmajor(m4, h_xforms[i]);
        h_xforms[i].prev_world_rows[0] = make_float4(pm4[0], pm4[4], pm4[8],  pm4[12]);
        h_xforms[i].prev_world_rows[1] = make_float4(pm4[1], pm4[5], pm4[9],  pm4[13]);
        h_xforms[i].prev_world_rows[2] = make_float4(pm4[2], pm4[6], pm4[10], pm4[14]);
    }
    inst_prev_dirty_ = true;

    const size_t ibytes = static_cast<size_t>(num_instances) * sizeof(OptixInstance);
    const size_t xbytes = static_cast<size_t>(num_instances) * sizeof(InstXformData);
    if (ibytes > instances_capacity_) {
        if (d_instances_) cudaFree(reinterpret_cast<void*>(d_instances_));
        void* p = nullptr;
        if (cudaMalloc(&p, ibytes) != cudaSuccess) {
            out_error = "cudaMalloc failed for OptixInstance buffer";
            return false;
        }
        d_instances_ = reinterpret_cast<CUdeviceptr>(p);
        instances_capacity_ = ibytes;
    }
    if (xbytes > inst_xforms_capacity_) {
        if (d_inst_xforms_) cudaFree(reinterpret_cast<void*>(d_inst_xforms_));
        void* p = nullptr;
        if (cudaMalloc(&p, xbytes) != cudaSuccess) {
            out_error = "cudaMalloc failed for InstXformData buffer";
            return false;
        }
        d_inst_xforms_ = reinterpret_cast<CUdeviceptr>(p);
        inst_xforms_capacity_ = xbytes;
    }

    cudaStream_t st = session_->ctx_state().stream();
    cudaMemcpyAsync(reinterpret_cast<void*>(d_instances_), h_insts.data(), ibytes, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(reinterpret_cast<void*>(d_inst_xforms_), h_xforms.data(), xbytes, cudaMemcpyHostToDevice, st);

    OptixBuildInput bi = {};
    bi.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    bi.instanceArray.instances = d_instances_;
    bi.instanceArray.numInstances = num_instances;

    OptixAccelBuildOptions accel_opts = {};
    accel_opts.operation = OPTIX_BUILD_OPERATION_BUILD;
    accel_opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;

    OptixAccelBufferSizes sizes = {};
    OptixDeviceContext ctx = session_->ctx_state().optix_ctx();
    OptixResult ores = optixAccelComputeMemoryUsage(ctx, &accel_opts, &bi, 1, &sizes);
    if (ores != OPTIX_SUCCESS) {
        out_error = std::string("optixAccelComputeMemoryUsage(IAS) failed: ") + optixGetErrorName(ores);
        return false;
    }

    if (sizes.outputSizeInBytes > ias_bytes_) {
        if (d_ias_) cudaFree(reinterpret_cast<void*>(d_ias_));
        void* p = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(sizes.outputSizeInBytes, 64)) != cudaSuccess) {
            out_error = "cudaMalloc failed for IAS output buffer";
            return false;
        }
        d_ias_ = reinterpret_cast<CUdeviceptr>(p);
        ias_bytes_ = std::max<size_t>(sizes.outputSizeInBytes, 64);
    }
    if (sizes.tempSizeInBytes > ias_tmp_bytes_) {
        if (d_ias_tmp_) cudaFree(reinterpret_cast<void*>(d_ias_tmp_));
        void* p = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(sizes.tempSizeInBytes, 64)) != cudaSuccess) {
            out_error = "cudaMalloc failed for IAS temp buffer";
            return false;
        }
        d_ias_tmp_ = reinterpret_cast<CUdeviceptr>(p);
        ias_tmp_bytes_ = std::max<size_t>(sizes.tempSizeInBytes, 64);
    }

    ores = optixAccelBuild(
        ctx, st, &accel_opts, &bi, 1,
        d_ias_tmp_, sizes.tempSizeInBytes,
        d_ias_, sizes.outputSizeInBytes,
        &ias_handle_, nullptr, 0
    );
    if (ores != OPTIX_SUCCESS) {
        out_error = std::string("optixAccelBuild(IAS) failed: ") + optixGetErrorName(ores);
        return false;
    }

    num_instances_ = num_instances;
    return true;
}

bool OptixSceneManager::map_read_gl_tex(
    const std::string& key,
    uint32_t tex_id,
    uint32_t gl_target,
    bool clamp_edge,
    bool point_filter,
    cudaTextureObject_t& out_tex,
    std::string& out_error
) {
    out_tex = 0;
    if (tex_id == 0) return true;

    GLint ifmt = 0;
    glBindTexture(static_cast<GLenum>(gl_target), static_cast<GLuint>(tex_id));
    glGetTexLevelParameteriv(static_cast<GLenum>(gl_target), 0, GL_TEXTURE_INTERNAL_FORMAT, &ifmt);
    glBindTexture(static_cast<GLenum>(gl_target), 0);
    const bool is_float = (
        ifmt == GL_R16F || ifmt == GL_R32F ||
        ifmt == GL_RG16F || ifmt == GL_RG32F ||
        ifmt == GL_RGB16F || ifmt == GL_RGB32F ||
        ifmt == GL_RGBA16F || ifmt == GL_RGBA32F
    );
    const bool is_bc5 = (ifmt == GL_COMPRESSED_RG_RGTC2);

    auto it = read_texs_.find(key);
    if (it != read_texs_.end()) {
        if (it->second.tex_id != tex_id || it->second.target != static_cast<GLenum>(gl_target)
            || it->second.is_float_fmt != is_float || it->second.is_bc5_fmt != is_bc5
            || it->second.clamp_edge != clamp_edge
            || it->second.point_filter != point_filter) {
            if (it->second.tex_obj) cudaDestroyTextureObject(it->second.tex_obj);
            if (it->second.is_mapped && it->second.resource) {
                cudaGraphicsUnmapResources(1, &it->second.resource, session_->ctx_state().stream());
            }
            if (it->second.resource) cudaGraphicsUnregisterResource(it->second.resource);
            read_texs_.erase(it);
            it = read_texs_.end();
        }
    }

    if (it == read_texs_.end()) {
        GLReadTexInteropSlot slot;
        slot.tex_id = tex_id;
        slot.target = static_cast<GLenum>(gl_target);
        slot.is_float_fmt = is_float;
        slot.is_bc5_fmt = is_bc5;
        slot.clamp_edge = clamp_edge;
        slot.point_filter = point_filter;
        cudaError_t cerr = cudaGraphicsGLRegisterImage(
            &slot.resource,
            static_cast<GLuint>(tex_id),
            static_cast<GLenum>(gl_target),
            cudaGraphicsRegisterFlagsReadOnly
        );
        if (cerr != cudaSuccess) {
            out_error = std::string("cudaGraphicsGLRegisterImage(read:") + key + ") failed: " + cudaGetErrorString(cerr);
            return false;
        }
        it = read_texs_.emplace(key, slot).first;
    }

    GLReadTexInteropSlot& slot = it->second;
    cudaStream_t st = session_->ctx_state().stream();
    if (!slot.is_mapped) {
        cudaError_t cerr = cudaGraphicsMapResources(1, &slot.resource, st);
        if (cerr != cudaSuccess) {
            out_error = std::string("cudaGraphicsMapResources(read:") + key + ") failed: " + cudaGetErrorString(cerr);
            return false;
        }
        slot.is_mapped = true;
    }

    if (!slot.tex_obj) {
        cudaMipmappedArray_t mip_arr = nullptr;
        cudaError_t cerr = cudaGraphicsResourceGetMappedMipmappedArray(&mip_arr, slot.resource);
        if (cerr != cudaSuccess || !mip_arr) {
            out_error = std::string("cudaGraphicsResourceGetMappedMipmappedArray(") + key + ") failed: " + cudaGetErrorString(cerr);
            return false;
        }
        cudaResourceDesc res_desc = {};
        res_desc.resType = cudaResourceTypeMipmappedArray;
        res_desc.res.mipmap.mipmap = mip_arr;

        cudaTextureDesc tex_desc = {};
        tex_desc.addressMode[0] = clamp_edge ? cudaAddressModeClamp : cudaAddressModeWrap;
        tex_desc.addressMode[1] = clamp_edge ? cudaAddressModeClamp : cudaAddressModeWrap;
        tex_desc.filterMode = point_filter ? cudaFilterModePoint : cudaFilterModeLinear;
        tex_desc.readMode = is_float ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
        tex_desc.normalizedCoords = 1;
        tex_desc.maxMipmapLevelClamp = 0.0f;

        cerr = cudaCreateTextureObject(&slot.tex_obj, &res_desc, &tex_desc, nullptr);
        if (cerr != cudaSuccess) {
            out_error = std::string("cudaCreateTextureObject(") + key + ") failed: " + cudaGetErrorString(cerr);
            return false;
        }
    }

    out_tex = slot.tex_obj;
    return true;
}

bool OptixSceneManager::render_frame(
    const OptixLaunchParams& host_params_base,
    const std::vector<uc_optix::OptixLight>& host_lights,
    uint32_t color_tex_id,
    uint32_t albedo_tex_id,
    uint32_t gbuf_tex_id,
    uint32_t diff_arr_tex,
    uint32_t norm_arr_tex,
    uint32_t rough_arr_tex,
    uint32_t opacity_arr_tex,
    uint32_t dome_map_tex,
    uint32_t dome_cdf_tex,
    uint32_t& out_active_pixels,
    std::string& out_error,
    uint32_t rect_arr_tex,
    uint32_t ies_lut_tex
) {
    out_active_pixels = 0;
    if (!session_ || !session_->ctx_state().initialized() || !pt_pipeline_) {
        out_error = "OptixSceneManager not initialized";
        return false;
    }
    if (!rebuild_sbt_and_proto_table(out_error)) {
        return false;
    }

    const uint32_t w = host_params_base.width;
    const uint32_t h = host_params_base.height;
    if (!session_->ensure_linear_aovs(w, h, out_error)) {
        return false;
    }
    if (color_tex_id && !session_->register_gl_image("color", color_tex_id, w, h, out_error)) return false;
    if (albedo_tex_id && !session_->register_gl_image("albedo", albedo_tex_id, w, h, out_error)) return false;
    if (gbuf_tex_id && !session_->register_gl_image("gbuf", gbuf_tex_id, w, h, out_error)) return false;

    OptixLaunchParams lp = host_params_base;
    lp.color_out = reinterpret_cast<float4*>(session_->color_dev_ptr());
    lp.albedo_out = reinterpret_cast<float4*>(session_->albedo_dev_ptr());
    lp.normal_depth_out = reinterpret_cast<float4*>(session_->normal_depth_dev_ptr());
    lp.motion_out = reinterpret_cast<ushort4*>(session_->motion_dev_ptr());
    lp.prev_normal_depth_out = reinterpret_cast<uint2*>(session_->prev_normal_depth_dev_ptr());
    lp.traversable = static_cast<uint64_t>(ias_handle_);
    lp.proto_geoms = reinterpret_cast<const ProtoGeomData*>(d_proto_geoms_);
    lp.inst_xforms = reinterpret_cast<const InstXformData*>(d_inst_xforms_);
    lp.active_pixels_out = reinterpret_cast<uint32_t*>(d_active_pixels_);

    if (!map_read_gl_tex("diff_arr", diff_arr_tex, GL_TEXTURE_2D_ARRAY, false, false, lp.diff_tex_array, out_error)
        || !map_read_gl_tex("norm_arr", norm_arr_tex, GL_TEXTURE_2D_ARRAY, false, false, lp.norm_tex_array, out_error)
        || !map_read_gl_tex("rough_arr", rough_arr_tex, GL_TEXTURE_2D_ARRAY, false, false, lp.rough_tex_array, out_error)
        || !map_read_gl_tex("op_arr", opacity_arr_tex, GL_TEXTURE_2D_ARRAY, true, false, lp.opacity_tex_array, out_error)
        || !map_read_gl_tex("dome_map", dome_map_tex, GL_TEXTURE_2D, false, false, lp.dome_map_tex, out_error)
        || !map_read_gl_tex("dome_cdf", dome_cdf_tex, GL_TEXTURE_2D, true, true, lp.dome_cdf_tex, out_error)
        || !map_read_gl_tex("rect_arr", rect_arr_tex, GL_TEXTURE_2D_ARRAY, false, false, lp.rect_tex_array, out_error)
        || !map_read_gl_tex("ies_lut", ies_lut_tex, GL_TEXTURE_2D, true, true, lp.ies_lut_tex, out_error)) {
        unmap_all_read_gl_texs();
        return false;
    }
    lp.has_diff_array = (diff_arr_tex && lp.diff_tex_array) ? 1 : 0;
    lp.has_norm_array = (norm_arr_tex && lp.norm_tex_array) ? 1 : 0;
    lp.has_rough_array = (rough_arr_tex && lp.rough_tex_array) ? 1 : 0;
    lp.has_opacity_array = (opacity_arr_tex && lp.opacity_tex_array) ? 1 : 0;
    lp.has_dome_map = (host_params_base.has_dome_map && lp.dome_map_tex) ? 1 : 0;
    lp.has_dome_cdf = (host_params_base.has_dome_cdf && lp.dome_cdf_tex) ? 1 : 0;
    lp.has_rect_tex_array = (rect_arr_tex && lp.rect_tex_array) ? 1 : 0;
    lp.has_ies_lut = (ies_lut_tex && lp.ies_lut_tex) ? 1 : 0;
    lp.tile_texs = (num_tile_texs_ > 0 && d_tile_texs_)
        ? reinterpret_cast<const cudaTextureObject_t*>(d_tile_texs_)
        : nullptr;
    lp.num_tile_texs = (lp.tile_texs != nullptr) ? num_tile_texs_ : 0u;
    lp.udim_lut = (udim_lut_size_ > 0 && d_udim_lut_)
        ? reinterpret_cast<const int32_t*>(d_udim_lut_)
        : nullptr;
    lp.udim_lut_size = (lp.udim_lut != nullptr) ? udim_lut_size_ : 0u;
    lp.tile_is_bc5 = (lp.tile_texs != nullptr && d_tile_is_bc5_)
        ? reinterpret_cast<const uint8_t*>(d_tile_is_bc5_)
        : nullptr;
    {
        auto nit = read_texs_.find("norm_arr");
        lp.norm_array_is_bc5 = (lp.has_norm_array == 1 && nit != read_texs_.end() && nit->second.is_bc5_fmt) ? 1u : 0u;
    }
    if (lp.sample_index == 0u) {
        restir_accum_count_ = 0u;
    }
    lp.restir_accum_count = restir_accum_count_;

    lp.mdl_materials = (num_mdl_materials_ > 0 && d_mdl_materials_)
        ? reinterpret_cast<const UcMdlMaterialRecord*>(d_mdl_materials_)
        : nullptr;
    lp.num_mdl_materials = (lp.mdl_materials != nullptr) ? num_mdl_materials_ : 0u;
    lp.mdl_tex_handler = (lp.mdl_materials != nullptr && d_mdl_tex_handler_)
        ? reinterpret_cast<const UcMdlTexHandler*>(d_mdl_tex_handler_)
        : nullptr;

    if (lp.enable_restir != 0) {
        if (!session_->ensure_restir_buffers(w, h, out_error)) {
            unmap_all_read_gl_texs();
            return false;
        }
        lp.di_res_in = reinterpret_cast<const ReSTIRDIReservoir*>(session_->di_res_dev_ptr(restir_ping_));
        lp.di_init = reinterpret_cast<ReSTIRDIReservoir*>(session_->di_init_dev_ptr());
        lp.di_res_out = reinterpret_cast<ReSTIRDIReservoir*>(session_->di_res_dev_ptr(1 - restir_ping_));
        lp.gi_res_in = reinterpret_cast<const ReSTIRGIReservoir*>(session_->gi_res_dev_ptr(restir_ping_));
        lp.gi_init = reinterpret_cast<ReSTIRGIReservoir*>(session_->gi_init_dev_ptr());
        lp.gi_res_out = reinterpret_cast<ReSTIRGIReservoir*>(session_->gi_res_dev_ptr(1 - restir_ping_));
        lp.restir_surfaces = reinterpret_cast<ReSTIRSurface*>(session_->restir_surfaces_dev_ptr());
        lp.demod_out = reinterpret_cast<ushort4*>(session_->demod_dev_ptr());
        lp.spec_albedo_out = reinterpret_cast<ushort4*>(session_->spec_albedo_dev_ptr());
    } else {
        session_->free_restir_buffers();
    }

    cudaStream_t st = session_->ctx_state().stream();
    if (has_mdl_tex_handler_ && d_mdl_tex_handler_) {
        const uint32_t want_dis_tex = (lp.show_textures == 0u) ? 1u : 0u;
        if (host_mdl_tex_handler_.disable_textures != want_dis_tex) {
            host_mdl_tex_handler_.disable_textures = want_dis_tex;
            cudaMemcpyAsync(
                reinterpret_cast<void*>(d_mdl_tex_handler_),
                &host_mdl_tex_handler_,
                sizeof(UcMdlTexHandler),
                cudaMemcpyHostToDevice,
                st
            );
        }
    }
    if (!upload_lights_and_cdf(host_lights, st, out_error)) {
        unmap_all_read_gl_texs();
        return false;
    }
    lp.d_lights = (cached_num_lights_ > 0u && d_lights_)
        ? reinterpret_cast<const OptixLight*>(d_lights_)
        : nullptr;
    lp.d_light_cdf = (cached_num_lights_ > 0u && d_light_cdf_)
        ? reinterpret_cast<const float*>(d_light_cdf_)
        : nullptr;
    lp.num_lights = cached_num_lights_;
    lp.light_cdf_valid = (lp.d_lights != nullptr && lp.d_light_cdf != nullptr && cached_num_lights_ > 0u) ? 1u : 0u;

    cudaMemsetAsync(reinterpret_cast<void*>(d_active_pixels_), 0, sizeof(uint32_t), st);
    cudaError_t cerr = cudaMemcpyAsync(reinterpret_cast<void*>(d_launch_params_), &lp, sizeof(OptixLaunchParams), cudaMemcpyHostToDevice, st);
    if (cerr != cudaSuccess) {
        unmap_all_read_gl_texs();
        out_error = std::string("cudaMemcpyAsync(PT params) failed: ") + cudaGetErrorString(cerr);
        return false;
    }

    OptixResult ores = OPTIX_SUCCESS;
    if (lp.enable_restir != 0 && d_rg_restir_init_sbt_ && d_rg_restir_reuse_sbt_) {
        sbt_.raygenRecord = d_rg_restir_init_sbt_;
        ores = optixLaunch(pt_pipeline_, st, d_launch_params_, sizeof(OptixLaunchParams), &sbt_, w, h, 1);
        if (ores == OPTIX_SUCCESS) {
            sbt_.raygenRecord = d_rg_restir_reuse_sbt_;
            ores = optixLaunch(pt_pipeline_, st, d_launch_params_, sizeof(OptixLaunchParams), &sbt_, w, h, 1);
            restir_ping_ = 1 - restir_ping_;
        }
        sbt_.raygenRecord = d_rg_sbt_;
    } else {
        sbt_.raygenRecord = d_rg_sbt_;
        ores = optixLaunch(pt_pipeline_, st, d_launch_params_, sizeof(OptixLaunchParams), &sbt_, w, h, 1);
    }
    unmap_all_read_gl_texs();
    if (ores != OPTIX_SUCCESS) {
        out_error = std::string("optixLaunch(PT) failed: ") + optixGetErrorName(ores);
        return false;
    }
    if (lp.enable_restir != 0) {
        ++restir_accum_count_;
    }

    if (color_tex_id && !session_->copy_linear_to_gl_image("color", session_->color_dev_ptr(), w, h, out_error)) return false;
    if (albedo_tex_id && !session_->copy_linear_to_gl_image("albedo", session_->albedo_dev_ptr(), w, h, out_error)) return false;
    if (gbuf_tex_id && !session_->copy_linear_to_gl_image("gbuf", session_->normal_depth_dev_ptr(), w, h, out_error)) return false;

    // Minifazis 5.1: snapshot current frame state for next frame's motion vectors & disocclusion
    if (fn_pack_prev_nd_) {
        uint64_t gbuf_p = session_->normal_depth_dev_ptr();
        uint64_t prev_p = session_->prev_normal_depth_dev_ptr();
        uint32_t npix_u = w * h;
        void* p_args[] = {&gbuf_p, &prev_p, &npix_u};
        cuLaunchKernel(fn_pack_prev_nd_, (npix_u + 255u) / 256u, 1, 1, 256, 1, 1, 0, st, p_args, nullptr);
    } else {
        session_->snapshot_prev_normal_depth(out_error);
    }
    for (auto& kv : protos_) {
        ProtoGasSlot& pslot = kv.second;
        if (pslot.prev_v4_dirty && pslot.d_prev_v4 && pslot.d_v4 && pslot.num_tris > 0) {
            cudaMemcpyAsync(
                reinterpret_cast<void*>(pslot.d_prev_v4),
                reinterpret_cast<const void*>(pslot.d_v4),
                static_cast<size_t>(pslot.num_tris) * 3u * sizeof(float4),
                cudaMemcpyDeviceToDevice,
                st
            );
            pslot.prev_v4_dirty = false;
        }
    }
    if (inst_prev_dirty_ && num_instances_ > 0 && cur_inst_mats_.size() == static_cast<size_t>(num_instances_) * 16u) {
        prev_inst_mats_ = cur_inst_mats_;
        prev_num_instances_ = num_instances_;
        std::vector<InstXformData> h_sync(num_instances_);
        for (uint32_t i = 0; i < num_instances_; ++i) {
            const float* m4 = cur_inst_mats_.data() + static_cast<size_t>(i) * 16u;
            invert_3x3_rowmajor(m4, h_sync[i]);
            h_sync[i].prev_world_rows[0] = make_float4(m4[0], m4[4], m4[8],  m4[12]);
            h_sync[i].prev_world_rows[1] = make_float4(m4[1], m4[5], m4[9],  m4[13]);
            h_sync[i].prev_world_rows[2] = make_float4(m4[2], m4[6], m4[10], m4[14]);
        }
        cudaMemcpyAsync(
            reinterpret_cast<void*>(d_inst_xforms_),
            h_sync.data(),
            static_cast<size_t>(num_instances_) * sizeof(InstXformData),
            cudaMemcpyHostToDevice,
            st
        );
        inst_prev_dirty_ = false;
    }

    cudaMemcpyAsync(&out_active_pixels, reinterpret_cast<void*>(d_active_pixels_), sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    cerr = cudaStreamSynchronize(st);
    if (cerr != cudaSuccess) {
        out_error = std::string("cudaStreamSynchronize(PT) failed: ") + cudaGetErrorString(cerr);
        return false;
    }
    return true;
}

bool OptixSceneManager::prepare_oidn_aovs(
    uint32_t width,
    uint32_t height,
    uint64_t& out_col_ptr,
    uint64_t& out_alb_ptr,
    uint64_t& out_nrm_ptr,
    uint64_t& out_out_ptr,
    std::string& out_error
) {
    out_col_ptr = out_alb_ptr = out_nrm_ptr = out_out_ptr = 0;
    if (!session_ || !session_->ctx_state().initialized() || !fn_oidn_prep_ || !fn_oidn_unpack_) {
        out_error = "OIDN GPU AOV kernels not initialized";
        return false;
    }
    if (width == 0 || height == 0 || session_->aov_width() != width || session_->aov_height() != height) {
        out_error = "AOV resolution mismatch for zero-copy OIDN";
        return false;
    }
    size_t npix = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (npix > oidn_pixels_cap_) {
        if (d_oidn_col_) { cudaFree(reinterpret_cast<void*>(d_oidn_col_)); d_oidn_col_ = 0; }
        if (d_oidn_alb_) { cudaFree(reinterpret_cast<void*>(d_oidn_alb_)); d_oidn_alb_ = 0; }
        if (d_oidn_nrm_) { cudaFree(reinterpret_cast<void*>(d_oidn_nrm_)); d_oidn_nrm_ = 0; }
        if (d_oidn_out_) { cudaFree(reinterpret_cast<void*>(d_oidn_out_)); d_oidn_out_ = 0; }
        if (d_oidn_rgba_) { cudaFree(reinterpret_cast<void*>(d_oidn_rgba_)); d_oidn_rgba_ = 0; }
        oidn_pixels_cap_ = 0;

        const size_t f3_bytes = npix * 3u * sizeof(float);
        const size_t h4_bytes = npix * sizeof(ushort4);
        void* p_col = nullptr; void* p_alb = nullptr; void* p_nrm = nullptr; void* p_out = nullptr; void* p_rgba = nullptr;
        if (cudaMalloc(&p_col, f3_bytes) != cudaSuccess
            || cudaMalloc(&p_alb, f3_bytes) != cudaSuccess
            || cudaMalloc(&p_nrm, f3_bytes) != cudaSuccess
            || cudaMalloc(&p_out, f3_bytes) != cudaSuccess
            || cudaMalloc(&p_rgba, h4_bytes) != cudaSuccess) {
            if (p_col) cudaFree(p_col);
            if (p_alb) cudaFree(p_alb);
            if (p_nrm) cudaFree(p_nrm);
            if (p_out) cudaFree(p_out);
            if (p_rgba) cudaFree(p_rgba);
            out_error = "cudaMalloc failed for zero-copy OIDN buffers";
            return false;
        }
        d_oidn_col_ = reinterpret_cast<CUdeviceptr>(p_col);
        d_oidn_alb_ = reinterpret_cast<CUdeviceptr>(p_alb);
        d_oidn_nrm_ = reinterpret_cast<CUdeviceptr>(p_nrm);
        d_oidn_out_ = reinterpret_cast<CUdeviceptr>(p_out);
        d_oidn_rgba_ = reinterpret_cast<CUdeviceptr>(p_rgba);
        oidn_pixels_cap_ = npix;
    }

    uint64_t src_col = session_->color_dev_ptr();
    uint64_t src_alb = session_->albedo_dev_ptr();
    uint64_t src_gbuf = session_->normal_depth_dev_ptr();
    uint32_t npix_u = static_cast<uint32_t>(npix);
    void* kargs[] = {&src_col, &src_alb, &src_gbuf, &d_oidn_col_, &d_oidn_alb_, &d_oidn_nrm_, &npix_u};
    cudaStream_t st = session_->ctx_state().stream();
    unsigned int threads = 256u;
    unsigned int blocks = (npix_u + threads - 1u) / threads;
    CUresult kr = cuLaunchKernel(fn_oidn_prep_, blocks, 1, 1, threads, 1, 1, 0, st, kargs, nullptr);
    if (kr != CUDA_SUCCESS) {
        out_error = "cuLaunchKernel(oidn_prepare_aovs_kernel) failed";
        return false;
    }
    cudaStreamSynchronize(st);

    out_col_ptr = static_cast<uint64_t>(d_oidn_col_);
    out_alb_ptr = static_cast<uint64_t>(d_oidn_alb_);
    out_nrm_ptr = static_cast<uint64_t>(d_oidn_nrm_);
    out_out_ptr = static_cast<uint64_t>(d_oidn_out_);
    return true;
}

bool OptixSceneManager::finish_oidn_to_gl(
    uint32_t oidn_gl_tex_id,
    uint32_t width,
    uint32_t height,
    std::string& out_error
) {
    if (!session_ || !session_->ctx_state().initialized() || !fn_oidn_unpack_ || !d_oidn_out_ || !d_oidn_rgba_) {
        out_error = "OIDN unpack buffers not initialized";
        return false;
    }
    size_t npix = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (npix == 0 || npix > oidn_pixels_cap_) {
        out_error = "OIDN buffer size mismatch";
        return false;
    }
    if (oidn_gl_tex_id == 0) {
        out_error = "Invalid GL OIDN texture ID";
        return false;
    }

    uint32_t npix_u = static_cast<uint32_t>(npix);
    void* kargs[] = {&d_oidn_out_, &d_oidn_rgba_, &npix_u};
    cudaStream_t st = session_->ctx_state().stream();
    unsigned int threads = 256u;
    unsigned int blocks = (npix_u + threads - 1u) / threads;
    CUresult kr = cuLaunchKernel(fn_oidn_unpack_, blocks, 1, 1, threads, 1, 1, 0, st, kargs, nullptr);
    if (kr != CUDA_SUCCESS) {
        out_error = "cuLaunchKernel(oidn_unpack_rgba_kernel) failed";
        return false;
    }
    if (!session_->register_gl_image("oidn", oidn_gl_tex_id, width, height, out_error)) {
        return false;
    }
    if (!session_->copy_linear_to_gl_image("oidn", static_cast<uint64_t>(d_oidn_rgba_), width, height, out_error)) {
        return false;
    }
    cudaStreamSynchronize(st);
    return true;
}

bool OptixSceneManager::read_motion_buffer(uint32_t width, uint32_t height, float* out_rgba4, std::string& out_error) {
    if (!session_ || !session_->ctx_state().initialized() || !session_->motion_dev_ptr()) {
        out_error = "Motion buffer not initialized";
        return false;
    }
    if (width != session_->aov_width() || height != session_->aov_height() || !out_rgba4) {
        out_error = "Motion buffer dimension mismatch";
        return false;
    }
    const size_t n4 = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    std::vector<uint16_t> tmp(n4);
    cudaError_t cerr = cudaMemcpy(
        tmp.data(),
        reinterpret_cast<const void*>(session_->motion_dev_ptr()),
        n4 * sizeof(uint16_t),
        cudaMemcpyDeviceToHost
    );
    if (cerr != cudaSuccess) {
        out_error = std::string("cudaMemcpy(read_motion_buffer) failed: ") + cudaGetErrorString(cerr);
        return false;
    }
    for (size_t i = 0; i < n4; ++i) {
        out_rgba4[i] = half_bits_to_float(tmp[i]);
    }
    return true;
}

bool OptixSceneManager::read_restir_buffers(
    uint32_t width,
    uint32_t height,
    float* out_demod4,
    float* out_spec4,
    std::string& out_error
) {
    if (!session_ || !session_->ctx_state().initialized() || !session_->demod_dev_ptr() || !session_->spec_albedo_dev_ptr()) {
        out_error = "ReSTIR buffers not initialized";
        return false;
    }
    if (width != session_->aov_width() || height != session_->aov_height() || !out_demod4 || !out_spec4) {
        out_error = "ReSTIR buffer dimension mismatch";
        return false;
    }
    const size_t n4 = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    const size_t hbytes = n4 * sizeof(uint16_t);
    std::vector<uint16_t> tmp_d(n4), tmp_s(n4);
    if (cudaMemcpy(tmp_d.data(), reinterpret_cast<const void*>(session_->demod_dev_ptr()), hbytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(tmp_s.data(), reinterpret_cast<const void*>(session_->spec_albedo_dev_ptr()), hbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        out_error = "cudaMemcpy(read_restir_buffers) failed";
        return false;
    }
    for (size_t i = 0; i < n4; ++i) {
        out_demod4[i] = half_bits_to_float(tmp_d[i]);
        out_spec4[i] = half_bits_to_float(tmp_s[i]);
    }
    return true;
}

bool OptixSceneManager::run_cuda_svgf(
    uint32_t out_gl_tex_id,
    uint32_t width,
    uint32_t height,
    bool has_prev_frame,
    bool reset_history,
    bool use_restir_demod,
    std::string& out_error,
    uint32_t sample_count,
    bool interactive_mode
) {
    if (!session_ || !session_->ctx_state().initialized()
        || !fn_svgf_temporal_ || !fn_svgf_atrous_ || !fn_svgf_remod_) {
        out_error = "CUDA SVGF kernels not loaded";
        return false;
    }
    if (width == 0 || height == 0 || session_->aov_width() != width || session_->aov_height() != height) {
        out_error = "SVGF AOV dimension mismatch";
        return false;
    }
    if (!session_->ensure_svgf_buffers(width, height, out_error)) {
        return false;
    }

    cudaStream_t st = session_->ctx_state().stream();
    const int cur_hist = svgf_ping_;
    const int nxt_hist = 1 - svgf_ping_;
    uint64_t demod_ptr = (use_restir_demod && session_->demod_dev_ptr()) ? session_->demod_dev_ptr() : 0ull;
    uint64_t spec_alb_ptr = (use_restir_demod && session_->spec_albedo_dev_ptr()) ? session_->spec_albedo_dev_ptr() : 0ull;
    uint64_t color_ptr = session_->color_dev_ptr();
    uint64_t alb_ptr = session_->albedo_dev_ptr();
    uint64_t gbuf_ptr = session_->normal_depth_dev_ptr();
    uint64_t mot_ptr = session_->motion_dev_ptr();
    uint64_t prev_nd_ptr = session_->svgf_prev_nd_dev_ptr();
    uint64_t hist_i_in = session_->svgf_hist_illum_dev_ptr(cur_hist);
    uint64_t hist_m_in = session_->svgf_hist_mom_dev_ptr(cur_hist);
    uint64_t hist_i_out = session_->svgf_hist_illum_dev_ptr(nxt_hist);
    uint64_t hist_m_out = session_->svgf_hist_mom_dev_ptr(nxt_hist);
    uint64_t ping0 = session_->svgf_ping_dev_ptr(0);
    uint64_t ping1 = session_->svgf_ping_dev_ptr(1);
    uint64_t out_ptr = session_->svgf_out_dev_ptr();

    int i_has_demod = demod_ptr ? 1 : 0;
    int i_has_prev = has_prev_frame ? 1 : 0;
    int i_reset = reset_history ? 1 : 0;
    uint32_t w_u = width;
    uint32_t h_u = height;
    uint32_t sc_u = sample_count;
    int i_inter = interactive_mode ? 1 : 0;

    unsigned int bx = (w_u + 15u) / 16u;
    unsigned int by = (h_u + 15u) / 16u;

    void* t_args[] = {
        &demod_ptr, &color_ptr, &alb_ptr, &gbuf_ptr, &mot_ptr, &prev_nd_ptr,
        &hist_i_in, &hist_m_in, &hist_i_out, &hist_m_out, &ping0,
        &w_u, &h_u, &i_has_demod, &i_has_prev, &i_reset, &sc_u, &i_inter
    };
    if (cuLaunchKernel(fn_svgf_temporal_, bx, by, 1, 16, 16, 1, 0, st, t_args, nullptr) != CUDA_SUCCESS) {
        out_error = "cuLaunchKernel(svgf_temporal_accumulate_kernel) failed";
        return false;
    }

    int steps[4] = {1, 2, 4, 8};
    int num_passes = 4;
    if (!interactive_mode) {
        if (sample_count >= 24u) {
            steps[0] = 1; steps[1] = 2;
            num_passes = 2;
        } else if (sample_count >= 8u) {
            steps[0] = 1; steps[1] = 2; steps[2] = 4;
            num_passes = 3;
        }
    }
    uint64_t src_p = ping0;
    uint64_t dst_p = ping1;
    for (int pass = 0; pass < num_passes; ++pass) {
        int step_sz = steps[pass];
        void* a_args[] = {&src_p, &gbuf_ptr, &alb_ptr, &spec_alb_ptr, &dst_p, &w_u, &h_u, &step_sz};
        if (cuLaunchKernel(fn_svgf_atrous_, bx, by, 1, 16, 16, 1, 0, st, a_args, nullptr) != CUDA_SUCCESS) {
            out_error = "cuLaunchKernel(svgf_atrous_step_kernel) failed";
            return false;
        }
        uint64_t tmp = src_p;
        src_p = dst_p;
        dst_p = tmp;
    }
    uint32_t npix_u = w_u * h_u;
    void* r_args[] = {&src_p, &alb_ptr, &color_ptr, &out_ptr, &npix_u};
    if (cuLaunchKernel(fn_svgf_remod_, (npix_u + 255u) / 256u, 1, 1, 256, 1, 1, 0, st, r_args, nullptr) != CUDA_SUCCESS) {
        out_error = "cuLaunchKernel(svgf_remodulate_kernel) failed";
        return false;
    }

    // Snapshot current packed normal/depth from render_frame() so next SVGF temporal pass can validate 2x2 taps
    uint64_t cur_packed_nd = session_->prev_normal_depth_dev_ptr();
    if (prev_nd_ptr && cur_packed_nd) {
        cudaMemcpyAsync(
            reinterpret_cast<void*>(prev_nd_ptr),
            reinterpret_cast<const void*>(cur_packed_nd),
            static_cast<size_t>(npix_u) * sizeof(uint2),
            cudaMemcpyDeviceToDevice,
            st
        );
    }

    if (out_gl_tex_id != 0) {
        if (!session_->register_gl_image("svgf", out_gl_tex_id, width, height, out_error)) {
            return false;
        }
        if (!session_->copy_linear_to_gl_image("svgf", out_ptr, width, height, out_error)) {
            return false;
        }
    }
    svgf_ping_ = nxt_hist;
    cudaStreamSynchronize(st);
    return true;
}

bool OptixSceneManager::read_svgf_buffer(uint32_t width, uint32_t height, float* out_rgba4, std::string& out_error) {
    if (!session_ || !session_->ctx_state().initialized() || !session_->svgf_out_dev_ptr()) {
        out_error = "CUDA SVGF buffer not initialized";
        return false;
    }
    if (width != session_->aov_width() || height != session_->aov_height() || !out_rgba4) {
        out_error = "SVGF buffer dimension mismatch";
        return false;
    }
    const size_t n4 = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    std::vector<uint16_t> tmp(n4);
    if (cudaMemcpy(tmp.data(), reinterpret_cast<const void*>(session_->svgf_out_dev_ptr()), n4 * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        out_error = "cudaMemcpy(read_svgf_buffer) failed";
        return false;
    }
    for (size_t i = 0; i < n4; ++i) {
        out_rgba4[i] = half_bits_to_float(tmp[i]);
    }
    return true;
}

bool OptixSceneManager::has_native_tile(const std::string& key) const {
    auto it = native_tiles_.find(key);
    return it != native_tiles_.end() && it->second.tex_obj != 0;
}

static void free_native_tile_slot(NativeCudaTileSlot& slot, bool sync_first = true) {
    if (sync_first && (slot.tex_obj || slot.cu_arr || slot.mip_arr)) {
        cudaDeviceSynchronize();
    }
    if (slot.tex_obj) { cudaDestroyTextureObject(slot.tex_obj); slot.tex_obj = 0; }
    if (slot.cu_arr) { cudaFreeArray(slot.cu_arr); slot.cu_arr = nullptr; }
    if (slot.mip_arr) { cudaFreeMipmappedArray(slot.mip_arr); slot.mip_arr = nullptr; }
    slot.width = 0;
    slot.height = 0;
    slot.channels = 0;
    slot.mip_levels = 0;
    slot.dxgi_fmt = 0;
    slot.vram_bytes = 0;
    slot.is_srgb = false;
}

static bool replace_tile_table_entry(
    std::vector<cudaTextureObject_t>& host_tile_texs,
    std::vector<uint8_t>& host_tile_is_bc5,
    CUdeviceptr d_tile_texs,
    CUdeviceptr d_tile_is_bc5,
    cudaTextureObject_t old_tex,
    cudaTextureObject_t new_tex,
    uint8_t new_is_bc5
) {
    if (old_tex == 0 || old_tex == new_tex) return false;
    bool changed = false;
    for (size_t i = 0; i < host_tile_texs.size(); ++i) {
        if (host_tile_texs[i] == old_tex) {
            host_tile_texs[i] = new_tex;
            if (i < host_tile_is_bc5.size()) {
                host_tile_is_bc5[i] = new_is_bc5;
            }
            changed = true;
        }
    }
    if (changed) {
        if (d_tile_texs && !host_tile_texs.empty()) {
            cudaMemcpy(
                reinterpret_cast<void*>(d_tile_texs),
                host_tile_texs.data(),
                host_tile_texs.size() * sizeof(cudaTextureObject_t),
                cudaMemcpyHostToDevice
            );
        }
        if (d_tile_is_bc5 && host_tile_is_bc5.size() == host_tile_texs.size() && !host_tile_is_bc5.empty()) {
            cudaMemcpy(
                reinterpret_cast<void*>(d_tile_is_bc5),
                host_tile_is_bc5.data(),
                host_tile_is_bc5.size() * sizeof(uint8_t),
                cudaMemcpyHostToDevice
            );
        }
    }
    return changed;
}

static bool upload_dds_to_tile_slot(
    NativeCudaTileSlot& slot,
    const std::string& dds_path,
    uint32_t max_dim,
    bool clamp_edge,
    bool is_srgb_view,
    std::string& out_error
) {
    uc_dds::DdsReadResult dds = uc_dds::dds_read_mip_payloads(dds_path, max_dim);
    if (!dds.valid || dds.mips.empty()) {
        out_error = "dds_read_mip_payloads failed: " + (dds.error.empty() ? dds_path : dds.error);
        return false;
    }
    const uint32_t base_w = dds.mips[0].width;
    const uint32_t base_h = dds.mips[0].height;
    if (base_w == 0u || base_h == 0u || (base_w % 4u) != 0u || (base_h % 4u) != 0u) {
        out_error = "DDS base dimensions must be non-zero multiples of 4";
        return false;
    }

    cudaChannelFormatDesc fmt = {};
    uint32_t block_bytes = 0u;
    uint32_t channels = 0u;
    bool effective_srgb = false;
    if (dds.dxgi_format == uc_dds::DXGI_FORMAT_BC4_UNORM) {
        fmt = cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKindUnsignedBlockCompressed4);
        block_bytes = 8u;
        channels = 1u;
    } else if (dds.dxgi_format == uc_dds::DXGI_FORMAT_BC5_UNORM) {
        fmt = cudaCreateChannelDesc(8, 8, 0, 0, cudaChannelFormatKindUnsignedBlockCompressed5);
        block_bytes = 16u;
        channels = 2u;
    } else if (dds.dxgi_format == uc_dds::DXGI_FORMAT_BC7_UNORM ||
               dds.dxgi_format == uc_dds::DXGI_FORMAT_BC7_UNORM_SRGB) {
        effective_srgb = is_srgb_view;
        cudaChannelFormatKind kind = effective_srgb
            ? cudaChannelFormatKindUnsignedBlockCompressed7SRGB
            : cudaChannelFormatKindUnsignedBlockCompressed7;
        fmt = cudaCreateChannelDesc(8, 8, 8, 8, kind);
        block_bytes = 16u;
        channels = 4u;
    } else {
        out_error = "Unsupported DDS DXGI format for CUDA BCn upload: " + std::to_string(dds.dxgi_format);
        return false;
    }

    const uint32_t eff_mip_levels = static_cast<uint32_t>(dds.mips.size());
    cudaMipmappedArray_t mip_arr = nullptr;
    cudaError_t cerr = cudaMallocMipmappedArray(
        &mip_arr, &fmt, make_cudaExtent(base_w, base_h, 0), eff_mip_levels, 0
    );
    if (cerr != cudaSuccess || !mip_arr) {
        out_error = std::string("cudaMallocMipmappedArray(BCn) failed: ") + cudaGetErrorString(cerr);
        return false;
    }

    size_t total_mip_bytes = 0;
    for (uint32_t lvl = 0u; lvl < eff_mip_levels; ++lvl) {
        const auto& mip = dds.mips[lvl];
        const uint32_t bw = std::max(1u, (mip.width + 3u) / 4u);
        const uint32_t bh = std::max(1u, (mip.height + 3u) / 4u);
        const size_t pitch = static_cast<size_t>(bw) * static_cast<size_t>(block_bytes);
        const size_t req_bytes = pitch * static_cast<size_t>(bh);
        total_mip_bytes += req_bytes;
        if (mip.data.size() < req_bytes) {
            cudaFreeMipmappedArray(mip_arr);
            out_error = "DDS mip payload truncated at level " + std::to_string(lvl);
            return false;
        }
        cudaArray_t lvl_arr = nullptr;
        cerr = cudaGetMipmappedArrayLevel(&lvl_arr, mip_arr, lvl);
        if (cerr != cudaSuccess || !lvl_arr) {
            cudaFreeMipmappedArray(mip_arr);
            out_error = std::string("cudaGetMipmappedArrayLevel failed: ") + cudaGetErrorString(cerr);
            return false;
        }
        // CRITICAL: height must be in block-rows bh = max(1, (lh + 3) / 4), NEVER pixel-rows lh.
        cerr = cudaMemcpy2DToArray(
            lvl_arr, 0, 0,
            mip.data.data(), pitch,
            pitch, bh,
            cudaMemcpyHostToDevice
        );
        if (cerr != cudaSuccess) {
            cudaFreeMipmappedArray(mip_arr);
            out_error = std::string("cudaMemcpy2DToArray(BCn mip) failed: ") + cudaGetErrorString(cerr);
            return false;
        }
    }

    cudaResourceDesc res_desc = {};
    res_desc.resType = cudaResourceTypeMipmappedArray;
    res_desc.res.mipmap.mipmap = mip_arr;

    cudaTextureDesc tex_desc = {};
    tex_desc.addressMode[0] = clamp_edge ? cudaAddressModeClamp : cudaAddressModeWrap;
    tex_desc.addressMode[1] = clamp_edge ? cudaAddressModeClamp : cudaAddressModeWrap;
    tex_desc.filterMode = cudaFilterModeLinear;
    tex_desc.mipmapFilterMode = cudaFilterModeLinear;
    tex_desc.readMode = cudaReadModeNormalizedFloat;
    tex_desc.sRGB = effective_srgb ? 1 : 0;
    tex_desc.normalizedCoords = 1;
    tex_desc.maxMipmapLevelClamp = static_cast<float>(eff_mip_levels > 0u ? eff_mip_levels - 1u : 0u);

    cudaTextureObject_t tex_obj = 0;
    cerr = cudaCreateTextureObject(&tex_obj, &res_desc, &tex_desc, nullptr);
    if (cerr != cudaSuccess || !tex_obj) {
        cudaFreeMipmappedArray(mip_arr);
        out_error = std::string("cudaCreateTextureObject(BCn) failed: ") + cudaGetErrorString(cerr);
        return false;
    }

    free_native_tile_slot(slot);
    slot.mip_arr = mip_arr;
    slot.tex_obj = tex_obj;
    slot.width = base_w;
    slot.height = base_h;
    slot.channels = channels;
    slot.mip_levels = eff_mip_levels;
    slot.dxgi_fmt = dds.dxgi_format;
    slot.vram_bytes = total_mip_bytes;
    slot.clamp_edge = clamp_edge;
    slot.is_srgb = effective_srgb;
    return true;
}

bool OptixSceneManager::upload_native_tile(
    const std::string& key,
    const uint8_t* pixels,
    uint32_t width,
    uint32_t height,
    uint32_t channels,
    bool clamp_edge,
    std::string& out_error
) {
    if (!session_ || !session_->ctx_state().initialized()) {
        out_error = "OptixSceneManager not initialized";
        return false;
    }
    if (!pixels || width == 0 || height == 0 || (channels != 1u && channels != 4u)) {
        out_error = "Invalid native tile dimensions/channels";
        return false;
    }

    cudaTextureObject_t old_tex_obj = 0;
    auto existing = native_tiles_.find(key);
    if (existing != native_tiles_.end()) {
        NativeCudaTileSlot& old = existing->second;
        if (old.cu_arr && !old.mip_arr && old.width == width && old.height == height && old.channels == channels && old.clamp_edge == clamp_edge && old.tex_obj) {
            cudaError_t cerr = cudaMemcpy2DToArray(
                old.cu_arr, 0, 0, pixels, static_cast<size_t>(width) * channels,
                static_cast<size_t>(width) * channels, height, cudaMemcpyHostToDevice
            );
            if (cerr != cudaSuccess) {
                out_error = std::string("cudaMemcpy2DToArray(tile update) failed: ") + cudaGetErrorString(cerr);
                return false;
            }
            return true;
        }
        old_tex_obj = old.tex_obj;
        free_native_tile_slot(old, true);
    }

    auto sync_tile_ref = [&](cudaTextureObject_t new_tex, uint8_t bc5) {
        if (replace_tile_table_entry(
                host_tile_texs_, host_tile_is_bc5_, d_tile_texs_, d_tile_is_bc5_,
                old_tex_obj, new_tex, bc5)) {
            sync_mdl_tex_handler_tile_table();
        }
    };

    NativeCudaTileSlot slot;
    slot.width = width;
    slot.height = height;
    slot.channels = channels;
    slot.vram_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * static_cast<size_t>(channels);
    slot.clamp_edge = clamp_edge;

    cudaChannelFormatDesc fmt = (channels == 1u)
        ? cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKindUnsigned)
        : cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);
    cudaError_t cerr = cudaMallocArray(&slot.cu_arr, &fmt, width, height);
    if (cerr != cudaSuccess) {
        if (existing != native_tiles_.end()) native_tiles_.erase(key);
        sync_tile_ref(0, 0u);
        out_error = std::string("cudaMallocArray(tile) failed: ") + cudaGetErrorString(cerr);
        return false;
    }
    const size_t pitch = static_cast<size_t>(width) * channels;
    cerr = cudaMemcpy2DToArray(slot.cu_arr, 0, 0, pixels, pitch, pitch, height, cudaMemcpyHostToDevice);
    if (cerr != cudaSuccess) {
        cudaFreeArray(slot.cu_arr);
        if (existing != native_tiles_.end()) native_tiles_.erase(key);
        sync_tile_ref(0, 0u);
        out_error = std::string("cudaMemcpy2DToArray(tile) failed: ") + cudaGetErrorString(cerr);
        return false;
    }

    cudaResourceDesc res_desc = {};
    res_desc.resType = cudaResourceTypeArray;
    res_desc.res.array.array = slot.cu_arr;

    cudaTextureDesc tex_desc = {};
    tex_desc.addressMode[0] = clamp_edge ? cudaAddressModeClamp : cudaAddressModeWrap;
    tex_desc.addressMode[1] = clamp_edge ? cudaAddressModeClamp : cudaAddressModeWrap;
    tex_desc.filterMode = cudaFilterModeLinear;
    tex_desc.readMode = cudaReadModeNormalizedFloat;
    tex_desc.normalizedCoords = 1;

    cerr = cudaCreateTextureObject(&slot.tex_obj, &res_desc, &tex_desc, nullptr);
    if (cerr != cudaSuccess) {
        cudaFreeArray(slot.cu_arr);
        slot.cu_arr = nullptr;
        if (existing != native_tiles_.end()) native_tiles_.erase(key);
        sync_tile_ref(0, 0u);
        out_error = std::string("cudaCreateTextureObject(native tile) failed: ") + cudaGetErrorString(cerr);
        return false;
    }

    native_tiles_[key] = slot;
    sync_tile_ref(slot.tex_obj, 0u);
    return true;
}

bool OptixSceneManager::upload_native_tile_dds(
    const std::string& key,
    const std::string& dds_path,
    uint32_t max_dim,
    bool clamp_edge,
    bool is_srgb_view,
    std::string& out_error
) {
    if (!session_ || !session_->ctx_state().initialized()) {
        out_error = "OptixSceneManager not initialized";
        return false;
    }
    cudaTextureObject_t old_tex_obj = 0;
    auto prev_it = native_tiles_.find(key);
    if (prev_it != native_tiles_.end()) {
        old_tex_obj = prev_it->second.tex_obj;
    }
    NativeCudaTileSlot& slot = native_tiles_[key];
    if (!upload_dds_to_tile_slot(slot, dds_path, max_dim, clamp_edge, is_srgb_view, out_error)) {
        if (!slot.tex_obj && !slot.cu_arr && !slot.mip_arr) {
            native_tiles_.erase(key);
        }
        return false;
    }
    const uint8_t new_bc5 = (slot.dxgi_fmt == uc_dds::DXGI_FORMAT_BC5_UNORM) ? 1u : 0u;
    if (replace_tile_table_entry(
            host_tile_texs_, host_tile_is_bc5_, d_tile_texs_, d_tile_is_bc5_,
            old_tex_obj, slot.tex_obj, new_bc5)) {
        sync_mdl_tex_handler_tile_table();
    }
    return true;
}

void OptixSceneManager::sync_mdl_tex_handler_tile_table() {
    if (!has_mdl_tex_handler_ || !d_mdl_tex_handler_) {
        return;
    }
    host_mdl_tex_handler_.num_tile_texs = num_tile_texs_;
    host_mdl_tex_handler_.tile_texs = (num_tile_texs_ > 0 && d_tile_texs_)
        ? reinterpret_cast<const uint64_t*>(d_tile_texs_)
        : nullptr;
    if (num_tile_texs_ == 0 || !d_tile_texs_) {
        if (d_mdl_tile_dims_) {
            cudaFree(reinterpret_cast<void*>(d_mdl_tile_dims_));
            d_mdl_tile_dims_ = 0;
            mdl_tile_dims_bytes_ = 0;
        }
        host_mdl_tex_handler_.tile_dims = nullptr;
    } else if (!host_tile_texs_.empty()) {
        std::vector<int32_t> h_dims(static_cast<size_t>(num_tile_texs_) * 2u, 0);
        for (size_t i = 0; i < num_tile_texs_; ++i) {
            uint64_t obj = static_cast<uint64_t>(host_tile_texs_[i]);
            if (obj == 0ull) continue;
            for (const auto& kv : native_tiles_) {
                if (static_cast<uint64_t>(kv.second.tex_obj) == obj) {
                    h_dims[i * 2u] = static_cast<int32_t>(kv.second.width);
                    h_dims[i * 2u + 1u] = static_cast<int32_t>(kv.second.height);
                    break;
                }
            }
        }
        const size_t dim_bytes = h_dims.size() * sizeof(int32_t);
        if (d_mdl_tile_dims_) {
            cudaFree(reinterpret_cast<void*>(d_mdl_tile_dims_));
            d_mdl_tile_dims_ = 0;
            mdl_tile_dims_bytes_ = 0;
        }
        void* p_dims = nullptr;
        if (cudaMalloc(&p_dims, dim_bytes) == cudaSuccess) {
            cudaMemcpy(p_dims, h_dims.data(), dim_bytes, cudaMemcpyHostToDevice);
            d_mdl_tile_dims_ = reinterpret_cast<CUdeviceptr>(p_dims);
            mdl_tile_dims_bytes_ = static_cast<uint64_t>(dim_bytes);
        }
        host_mdl_tex_handler_.tile_dims = reinterpret_cast<const int32_t*>(d_mdl_tile_dims_);
    }
    cudaMemcpy(
        reinterpret_cast<void*>(d_mdl_tex_handler_),
        &host_mdl_tex_handler_,
        sizeof(UcMdlTexHandler),
        cudaMemcpyHostToDevice
    );
}

bool OptixSceneManager::set_native_texture_table(
    const std::vector<std::string>& tile_keys,
    const std::vector<int32_t>& udim_lut,
    std::string& out_error
) {
    if (!session_ || !session_->ctx_state().initialized()) {
        out_error = "OptixSceneManager not initialized";
        return false;
    }
    host_tile_texs_.clear();
    host_tile_texs_.reserve(tile_keys.size());
    host_tile_is_bc5_.clear();
    host_tile_is_bc5_.reserve(tile_keys.size());
    for (const auto& k : tile_keys) {
        auto it = native_tiles_.find(k);
        host_tile_texs_.push_back((it != native_tiles_.end()) ? it->second.tex_obj : 0);
        host_tile_is_bc5_.push_back((it != native_tiles_.end() && it->second.dxgi_fmt == uc_dds::DXGI_FORMAT_BC5_UNORM) ? 1u : 0u);
    }
    num_tile_texs_ = static_cast<uint32_t>(host_tile_texs_.size());
    bool synced = false;
    auto sync_once = [&]() {
        if (!synced) {
            cudaDeviceSynchronize();
            synced = true;
        }
    };
    if (num_tile_texs_ > 0) {
        sync_once();
        const size_t bytes = static_cast<size_t>(num_tile_texs_) * sizeof(cudaTextureObject_t);
        if (bytes > tile_texs_cap_) {
            if (d_tile_texs_) { cudaFree(reinterpret_cast<void*>(d_tile_texs_)); d_tile_texs_ = 0; }
            void* p = nullptr;
            if (cudaMalloc(&p, bytes) != cudaSuccess) {
                tile_texs_cap_ = 0;
                num_tile_texs_ = 0;
                sync_mdl_tex_handler_tile_table();
                out_error = "cudaMalloc(d_tile_texs_) failed";
                return false;
            }
            d_tile_texs_ = reinterpret_cast<CUdeviceptr>(p);
            tile_texs_cap_ = bytes;
        }
        cudaMemcpy(reinterpret_cast<void*>(d_tile_texs_), host_tile_texs_.data(), bytes, cudaMemcpyHostToDevice);

        const size_t bc5_bytes = static_cast<size_t>(num_tile_texs_) * sizeof(uint8_t);
        if (bc5_bytes > tile_is_bc5_cap_) {
            if (d_tile_is_bc5_) { cudaFree(reinterpret_cast<void*>(d_tile_is_bc5_)); d_tile_is_bc5_ = 0; }
            void* p_bc5 = nullptr;
            if (cudaMalloc(&p_bc5, bc5_bytes) != cudaSuccess) {
                tile_is_bc5_cap_ = 0;
                out_error = "cudaMalloc(d_tile_is_bc5_) failed";
                return false;
            }
            d_tile_is_bc5_ = reinterpret_cast<CUdeviceptr>(p_bc5);
            tile_is_bc5_cap_ = bc5_bytes;
        }
        cudaMemcpy(reinterpret_cast<void*>(d_tile_is_bc5_), host_tile_is_bc5_.data(), bc5_bytes, cudaMemcpyHostToDevice);
    }

    udim_lut_size_ = static_cast<uint32_t>(udim_lut.size());
    if (udim_lut_size_ > 0) {
        sync_once();
        const size_t bytes = static_cast<size_t>(udim_lut_size_) * sizeof(int32_t);
        if (bytes > udim_lut_cap_) {
            if (d_udim_lut_) { cudaFree(reinterpret_cast<void*>(d_udim_lut_)); d_udim_lut_ = 0; }
            void* p = nullptr;
            if (cudaMalloc(&p, bytes) != cudaSuccess) {
                udim_lut_cap_ = 0;
                udim_lut_size_ = 0;
                out_error = "cudaMalloc(d_udim_lut_) failed";
                return false;
            }
            d_udim_lut_ = reinterpret_cast<CUdeviceptr>(p);
            udim_lut_cap_ = bytes;
        }
        cudaMemcpy(reinterpret_cast<void*>(d_udim_lut_), udim_lut.data(), bytes, cudaMemcpyHostToDevice);
    }
    sync_mdl_tex_handler_tile_table();
    return true;
}

void OptixSceneManager::clear_native_textures() {
    cudaDeviceSynchronize();
    for (auto& kv : native_tiles_) {
        free_native_tile_slot(kv.second, false);
    }
    native_tiles_.clear();
    host_tile_texs_.clear();
    host_tile_is_bc5_.clear();
    if (d_tile_texs_) { cudaFree(reinterpret_cast<void*>(d_tile_texs_)); d_tile_texs_ = 0; }
    tile_texs_cap_ = 0;
    if (d_tile_is_bc5_) { cudaFree(reinterpret_cast<void*>(d_tile_is_bc5_)); d_tile_is_bc5_ = 0; }
    tile_is_bc5_cap_ = 0;
    num_tile_texs_ = 0;
    if (d_udim_lut_) { cudaFree(reinterpret_cast<void*>(d_udim_lut_)); d_udim_lut_ = 0; }
    udim_lut_cap_ = 0;
    udim_lut_size_ = 0;
    sync_mdl_tex_handler_tile_table();
}

size_t OptixSceneManager::prune_native_textures(const std::vector<std::string>& active_keys) {
    std::unordered_set<std::string> keep(active_keys.begin(), active_keys.end());
    std::vector<decltype(native_tiles_)::iterator> to_prune;
    for (auto it = native_tiles_.begin(); it != native_tiles_.end(); ++it) {
        if (keep.find(it->first) == keep.end()) {
            to_prune.push_back(it);
        }
    }
    if (to_prune.empty()) {
        return 0;
    }

    cudaDeviceSynchronize();
    std::unordered_set<cudaTextureObject_t> freed_objs;
    size_t pruned = 0;
    for (auto it : to_prune) {
        if (it->second.tex_obj) {
            freed_objs.insert(it->second.tex_obj);
        }
        free_native_tile_slot(it->second, false);
        native_tiles_.erase(it);
        ++pruned;
    }

    bool table_changed = false;
    for (size_t i = 0; i < host_tile_texs_.size(); ++i) {
        const cudaTextureObject_t obj = host_tile_texs_[i];
        if (obj != 0 && freed_objs.find(obj) != freed_objs.end()) {
            host_tile_texs_[i] = 0;
            if (i < host_tile_is_bc5_.size()) {
                host_tile_is_bc5_[i] = 0u;
            }
            table_changed = true;
        }
    }
    if (table_changed && !host_tile_texs_.empty()) {
        if (d_tile_texs_) {
            cudaMemcpy(
                reinterpret_cast<void*>(d_tile_texs_),
                host_tile_texs_.data(),
                host_tile_texs_.size() * sizeof(cudaTextureObject_t),
                cudaMemcpyHostToDevice
            );
        }
        if (d_tile_is_bc5_ && host_tile_is_bc5_.size() == host_tile_texs_.size()) {
            cudaMemcpy(
                reinterpret_cast<void*>(d_tile_is_bc5_),
                host_tile_is_bc5_.data(),
                host_tile_is_bc5_.size() * sizeof(uint8_t),
                cudaMemcpyHostToDevice
            );
        }
        sync_mdl_tex_handler_tile_table();
    }
    return pruned;
}

OptixSceneManager::VramUsageBreakdown OptixSceneManager::get_vram_usage() const {
    VramUsageBreakdown out;
    for (const auto& kv : protos_) {
        const ProtoGasSlot& s = kv.second;
        const size_t vert_bytes = static_cast<size_t>(s.num_tris) * 3u * sizeof(float4);
        const size_t uv1_bytes = static_cast<size_t>(s.num_tris) * 3u * sizeof(float2);
        const size_t mat_bytes = 20u * sizeof(float4);
        if (s.d_v4) out.protos_bytes += vert_bytes;
        if (s.d_prev_v4) out.protos_bytes += vert_bytes;
        if (s.d_n4) out.protos_bytes += vert_bytes;
        if (s.d_t4) out.protos_bytes += vert_bytes;
        if (s.d_uv1) out.protos_bytes += uv1_bytes;
        if (s.d_mats9) out.protos_bytes += mat_bytes;
        out.protos_bytes += s.gas_bytes + s.update_tmp_bytes;
    }
    if (d_proto_geoms_) out.protos_bytes += proto_geoms_capacity_;

    for (const auto& kv : native_tiles_) {
        out.tiles_bytes += kv.second.vram_bytes;
    }
    if (d_tile_texs_) out.tiles_bytes += tile_texs_cap_;
    if (d_tile_is_bc5_) out.tiles_bytes += tile_is_bc5_cap_;
    if (d_udim_lut_) out.tiles_bytes += udim_lut_cap_;

    for (const auto& s : mdl_single_textures_) {
        out.mdl_bytes += s.vram_bytes;
    }
    for (const auto& lp : mdl_light_profile_slots_) {
        out.mdl_bytes += lp.vram_bytes;
    }
    for (const auto& bm : mdl_bsdf_measurement_slots_) {
        out.mdl_bytes += bm.vram_bytes;
    }
    for (size_t i = 0; i < mdl_arg_block_sizes_.size(); ++i) {
        if (i < d_mdl_arg_blocks_.size() && d_mdl_arg_blocks_[i]) {
            out.mdl_bytes += mdl_arg_block_sizes_[i];
        }
    }
    if (d_mdl_ro_data_) out.mdl_bytes += mdl_ro_data_bytes_;
    if (d_mdl_textures_) out.mdl_bytes += host_mdl_tex_entries_.size() * sizeof(uc_optix::UcMdlTextureEntry);
    if (d_mdl_udim_lut_) out.mdl_bytes += host_mdl_udim_lut_.size() * sizeof(int32_t);
    if (d_mdl_tile_dims_) out.mdl_bytes += mdl_tile_dims_bytes_;
    if (d_mdl_light_profiles_) out.mdl_bytes += host_mdl_light_profiles_.size() * sizeof(uc_optix::UcMdlLightProfileEntry);
    if (d_mdl_bsdf_measurements_) out.mdl_bytes += host_mdl_bsdf_measurements_.size() * sizeof(uc_optix::UcMdlBsdfMeasurementEntry);
    if (d_mdl_tex_handler_ && has_mdl_tex_handler_) out.mdl_bytes += sizeof(uc_optix::UcMdlTexHandler);
    if (d_callables_sbt_) out.mdl_bytes += static_cast<uint64_t>(callables_sbt_count_) * sizeof(SbtRecord<MdlCallableSbtData>);
    if (d_mdl_materials_) out.mdl_bytes += host_mdl_records_.size() * sizeof(uc_optix::UcMdlMaterialRecord);

    if (d_instances_) out.ias_bytes += instances_capacity_;
    if (d_inst_xforms_) out.ias_bytes += inst_xforms_capacity_;
    if (d_ias_) out.ias_bytes += ias_bytes_;
    if (d_ias_tmp_) out.ias_bytes += ias_tmp_bytes_;
    if (d_lights_) out.lights_bytes += lights_capacity_;
    if (d_light_cdf_) out.lights_bytes += light_cdf_capacity_;

    if (oidn_pixels_cap_ > 0 && d_oidn_col_) {
        out.oidn_bytes = static_cast<uint64_t>(oidn_pixels_cap_) * (sizeof(float) * 3u * 4u + sizeof(ushort4));
    }
    out.aov_bytes = session_ ? static_cast<uint64_t>(session_->aov_vram_bytes()) : 0ull;
    out.total_bytes = out.protos_bytes + out.tiles_bytes + out.mdl_bytes + out.ias_bytes + out.lights_bytes + out.oidn_bytes + out.aov_bytes;
    return out;
}

void OptixSceneManager::release_scene_vram() {
    clear_mdl_materials();
    clear_native_textures();
    release_all_read_gl_texs();
    clear_prototypes();
    free_light_buffers();
    if (d_proto_geoms_) { cudaFree(reinterpret_cast<void*>(d_proto_geoms_)); d_proto_geoms_ = 0; proto_geoms_capacity_ = 0; }
    if (d_instances_) { cudaFree(reinterpret_cast<void*>(d_instances_)); d_instances_ = 0; instances_capacity_ = 0; }
    if (d_inst_xforms_) { cudaFree(reinterpret_cast<void*>(d_inst_xforms_)); d_inst_xforms_ = 0; inst_xforms_capacity_ = 0; }
    if (d_ias_) { cudaFree(reinterpret_cast<void*>(d_ias_)); d_ias_ = 0; ias_bytes_ = 0; }
    if (d_ias_tmp_) { cudaFree(reinterpret_cast<void*>(d_ias_tmp_)); d_ias_tmp_ = 0; ias_tmp_bytes_ = 0; }
    cur_inst_mats_.clear();
    prev_inst_mats_.clear();
    prev_num_instances_ = 0;
    inst_prev_dirty_ = false;
    if (d_oidn_col_) { cudaFree(reinterpret_cast<void*>(d_oidn_col_)); d_oidn_col_ = 0; }
    if (d_oidn_alb_) { cudaFree(reinterpret_cast<void*>(d_oidn_alb_)); d_oidn_alb_ = 0; }
    if (d_oidn_nrm_) { cudaFree(reinterpret_cast<void*>(d_oidn_nrm_)); d_oidn_nrm_ = 0; }
    if (d_oidn_out_) { cudaFree(reinterpret_cast<void*>(d_oidn_out_)); d_oidn_out_ = 0; }
    if (d_oidn_rgba_) { cudaFree(reinterpret_cast<void*>(d_oidn_rgba_)); d_oidn_rgba_ = 0; }
    oidn_pixels_cap_ = 0;
    if (session_) {
        session_->release_transient_buffers();
    }
}

void OptixSceneManager::destroy_mdl_pipeline_objects() {
    if (d_callables_sbt_) { cudaFree(reinterpret_cast<void*>(d_callables_sbt_)); d_callables_sbt_ = 0; }
    callables_sbt_count_ = 0;
    sbt_.callablesRecordBase = 0;
    sbt_.callablesRecordStrideInBytes = 0;
    sbt_.callablesRecordCount = 0;
    for (OptixProgramGroup pg : pg_mdl_callables_) {
        if (pg) optixProgramGroupDestroy(pg);
    }
    pg_mdl_callables_.clear();
    if (mdl_module_) {
        optixModuleDestroy(mdl_module_);
        mdl_module_ = nullptr;
    }
}

void OptixSceneManager::clear_mdl_materials() {
    cudaDeviceSynchronize();
    destroy_mdl_pipeline_objects();
    if (d_mdl_ro_data_) { cudaFree(reinterpret_cast<void*>(d_mdl_ro_data_)); d_mdl_ro_data_ = 0; }
    mdl_ro_data_bytes_ = 0;
    if (d_mdl_materials_) { cudaFree(reinterpret_cast<void*>(d_mdl_materials_)); d_mdl_materials_ = 0; }
    for (CUdeviceptr ab_ptr : d_mdl_arg_blocks_) {
        if (ab_ptr) cudaFree(reinterpret_cast<void*>(ab_ptr));
    }
    d_mdl_arg_blocks_.clear();
    mdl_arg_block_sizes_.clear();
    num_mdl_materials_ = 0;
    host_mdl_records_.clear();
    for (auto& s : mdl_single_textures_) {
        free_native_tile_slot(s, false);
    }
    mdl_single_textures_.clear();
    host_mdl_tex_entries_.clear();
    host_mdl_udim_lut_.clear();
    if (d_mdl_textures_) { cudaFree(reinterpret_cast<void*>(d_mdl_textures_)); d_mdl_textures_ = 0; }
    if (d_mdl_udim_lut_) { cudaFree(reinterpret_cast<void*>(d_mdl_udim_lut_)); d_mdl_udim_lut_ = 0; }
    if (d_mdl_tile_dims_) { cudaFree(reinterpret_cast<void*>(d_mdl_tile_dims_)); d_mdl_tile_dims_ = 0; mdl_tile_dims_bytes_ = 0; }
    for (auto& lp : mdl_light_profile_slots_) {
        if (lp.tex_obj) cudaDestroyTextureObject(lp.tex_obj);
        if (lp.cu_arr) cudaFreeArray(lp.cu_arr);
        if (lp.d_cdf) cudaFree(reinterpret_cast<void*>(lp.d_cdf));
    }
    mdl_light_profile_slots_.clear();
    host_mdl_light_profiles_.clear();
    if (d_mdl_light_profiles_) { cudaFree(reinterpret_cast<void*>(d_mdl_light_profiles_)); d_mdl_light_profiles_ = 0; }
    for (auto& bm : mdl_bsdf_measurement_slots_) {
        for (int p = 0; p < 2; ++p) {
            if (bm.eval_tex[p]) cudaDestroyTextureObject(bm.eval_tex[p]);
            if (bm.eval_arr[p]) cudaFreeArray(bm.eval_arr[p]);
            if (bm.d_sample[p]) cudaFree(reinterpret_cast<void*>(bm.d_sample[p]));
            if (bm.d_albedo[p]) cudaFree(reinterpret_cast<void*>(bm.d_albedo[p]));
        }
    }
    mdl_bsdf_measurement_slots_.clear();
    host_mdl_bsdf_measurements_.clear();
    if (d_mdl_bsdf_measurements_) { cudaFree(reinterpret_cast<void*>(d_mdl_bsdf_measurements_)); d_mdl_bsdf_measurements_ = 0; }
    if (d_mdl_tex_handler_) { cudaFree(reinterpret_cast<void*>(d_mdl_tex_handler_)); d_mdl_tex_handler_ = 0; }
    host_mdl_tex_handler_ = {};
    has_mdl_tex_handler_ = false;
}

bool OptixSceneManager::relink_pt_pipeline_with_mdl(std::string& out_error) {
    if (!session_ || !session_->ctx_state().initialized()) {
        out_error = "OptixSceneManager not initialized";
        return false;
    }
    OptixDeviceContext ctx = session_->ctx_state().optix_ctx();
    if (pt_pipeline_) {
        optixPipelineDestroy(pt_pipeline_);
        pt_pipeline_ = nullptr;
    }
    if (d_callables_sbt_) {
        cudaFree(reinterpret_cast<void*>(d_callables_sbt_));
        d_callables_sbt_ = 0;
    }
    callables_sbt_count_ = 0;
    sbt_.callablesRecordBase = 0;
    sbt_.callablesRecordStrideInBytes = 0;
    sbt_.callablesRecordCount = 0;

    std::vector<OptixProgramGroup> pgs;
    pgs.reserve(7 + pg_mdl_callables_.size());
    pgs.push_back(pg_rg_);
    pgs.push_back(pg_rg_restir_init_);
    pgs.push_back(pg_rg_restir_reuse_);
    pgs.push_back(pg_ms_rad_);
    pgs.push_back(pg_ms_sh_);
    pgs.push_back(pg_hg_rad_);
    pgs.push_back(pg_hg_sh_);
    for (OptixProgramGroup cpg : pg_mdl_callables_) {
        pgs.push_back(cpg);
    }

    OptixPipelineLinkOptions link_opts = {};
    link_opts.maxTraceDepth = 2;
    char log_buf[4096] = {};
    size_t log_sz = sizeof(log_buf);
    OptixResult ores = optixPipelineCreate(
        ctx, &pt_pipe_opts_, &link_opts, pgs.data(), static_cast<unsigned int>(pgs.size()),
        log_buf, &log_sz, &pt_pipeline_
    );
    if (ores != OPTIX_SUCCESS) {
        out_error = std::string("optixPipelineCreate(PT+MDL) failed: ") + optixGetErrorName(ores) + " | " + sanitize_log(log_buf);
        return false;
    }

    OptixStackSizes ss = {};
    for (OptixProgramGroup pg : pgs) {
        optixUtilAccumulateStackSizes(pg, &ss, pt_pipeline_);
    }
    uint32_t dc_t = 0, dc_s = 0, cont = 0;
    optixUtilComputeStackSizes(&ss, link_opts.maxTraceDepth, 0, pg_mdl_callables_.empty() ? 0u : 2u, &dc_t, &dc_s, &cont);
    optixPipelineSetStackSize(pt_pipeline_, dc_t, dc_s, cont, 2);

    if (!pg_mdl_callables_.empty()) {
        std::vector<SbtRecord<MdlCallableSbtData>> h_calls(pg_mdl_callables_.size());
        for (size_t i = 0; i < pg_mdl_callables_.size(); ++i) {
            std::memset(&h_calls[i], 0, sizeof(h_calls[i]));
            optixSbtRecordPackHeader(pg_mdl_callables_[i], &h_calls[i]);
        }
        void* p_calls = nullptr;
        const size_t cbytes = h_calls.size() * sizeof(SbtRecord<MdlCallableSbtData>);
        if (cudaMalloc(&p_calls, cbytes) != cudaSuccess) {
            out_error = "cudaMalloc failed for MDL Callables SBT";
            return false;
        }
        cudaMemcpy(p_calls, h_calls.data(), cbytes, cudaMemcpyHostToDevice);
        d_callables_sbt_ = reinterpret_cast<CUdeviceptr>(p_calls);
        callables_sbt_count_ = static_cast<uint32_t>(h_calls.size());
        sbt_.callablesRecordBase = d_callables_sbt_;
        sbt_.callablesRecordStrideInBytes = sizeof(SbtRecord<MdlCallableSbtData>);
        sbt_.callablesRecordCount = callables_sbt_count_;
    }
    return true;
}

bool OptixSceneManager::prepare_mdl_materials(
    const std::vector<std::string>& compiled_handles,
    const std::string& mdl_tex_runtime_ptx_path,
    MdlCompileOutput& out_info,
    std::string& out_error
) {
    out_info = MdlCompileOutput{};
    clear_mdl_materials();
    if (compiled_handles.empty()) {
        return relink_pt_pipeline_with_mdl(out_error);
    }
#ifndef UC_HAS_MDL
    out_error = "MDL SDK disabled in native build";
    return false;
#else
    if (!session_ || !session_->ctx_state().initialized() || !pt_module_) {
        out_error = "OptixSceneManager PT pipeline not initialized";
        return false;
    }
    std::string rt_path = mdl_tex_runtime_ptx_path.empty() ? mdl_runtime_ptx_path_ : mdl_tex_runtime_ptx_path;
    std::vector<char> rt_bytes;
    if (!read_file_bytes(rt_path, rt_bytes)) {
        out_error = "Failed to read MDL CUDA texture runtime PTX: " + rt_path;
        return false;
    }
    std::string rt_ptx(rt_bytes.begin(), rt_bytes.end());

    uc_mdl::MdlPtxCompileResult res;
    if (!uc_mdl::MdlSdkContext::instance().generate_ptx_for_materials(compiled_handles, res)) {
        out_error = res.error.empty() ? "generate_ptx_for_materials failed" : res.error;
        return false;
    }
    out_info.ptx_cache_hit = res.loaded_from_cache;

    std::string merged_ptx = merge_mdl_ptx(rt_ptx, res.ptx_code);
    OptixDeviceContext ctx = session_->ctx_state().optix_ctx();
    char log_buf[8192] = {};
    size_t log_sz = sizeof(log_buf);
    OptixResult ores = optixModuleCreate(
        ctx, &pt_mod_opts_, &pt_pipe_opts_,
        merged_ptx.data(), merged_ptx.size(),
        log_buf, &log_sz, &mdl_module_
    );
    if (ores != OPTIX_SUCCESS) {
        out_error = std::string("optixModuleCreate(MDL) failed: ") + optixGetErrorName(ores) + " | " + sanitize_log(log_buf);
        clear_mdl_materials();
        relink_pt_pipeline_with_mdl(out_error);
        return false;
    }

    OptixProgramGroupOptions pg_opts = {};
    pg_mdl_callables_.reserve(res.callable_names.size());
    for (size_t ci = 0; ci < res.callable_names.size(); ++ci) {
        OptixProgramGroupDesc cd = {};
        cd.kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
        cd.callables.moduleDC = mdl_module_;
        cd.callables.entryFunctionNameDC = res.callable_names[ci].c_str();
        OptixProgramGroup cpg = nullptr;
        std::memset(log_buf, 0, sizeof(log_buf));
        log_sz = sizeof(log_buf);
        ores = optixProgramGroupCreate(ctx, &cd, 1, &pg_opts, log_buf, &log_sz, &cpg);
        if (ores != OPTIX_SUCCESS) {
            out_error = std::string("optixProgramGroupCreate(MDL callable ") + res.callable_names[ci] + ") failed: "
                + optixGetErrorName(ores) + " | " + sanitize_log(log_buf);
            clear_mdl_materials();
            std::string dummy_err;
            relink_pt_pipeline_with_mdl(dummy_err);
            return false;
        }
        pg_mdl_callables_.push_back(cpg);
    }

    if (!res.ro_data.empty()) {
        void* p_ro = nullptr;
        if (cudaMalloc(&p_ro, res.ro_data.size()) != cudaSuccess) {
            out_error = "cudaMalloc(d_mdl_ro_data_) failed";
            clear_mdl_materials();
            std::string dummy_err;
            relink_pt_pipeline_with_mdl(dummy_err);
            return false;
        }
        cudaMemcpy(p_ro, res.ro_data.data(), res.ro_data.size(), cudaMemcpyHostToDevice);
        d_mdl_ro_data_ = reinterpret_cast<CUdeviceptr>(p_ro);
        mdl_ro_data_bytes_ = res.ro_data.size();
    }

    host_mdl_records_.resize(res.slots.size());
    d_mdl_arg_blocks_.assign(res.slots.size(), 0);
    mdl_arg_block_sizes_.assign(res.slots.size(), 0);
    for (size_t si = 0; si < res.slots.size(); ++si) {
        const auto& s = res.slots[si];
        UcMdlMaterialRecord& r = host_mdl_records_[si];
        std::memset(&r, 0, sizeof(r));
        r.bsdf_init_idx     = s.has_bsdf ? static_cast<int32_t>(s.bsdf_func_index + 0u) : -1;
        r.bsdf_sample_idx   = s.has_bsdf ? static_cast<int32_t>(s.bsdf_func_index + 1u) : -1;
        r.bsdf_evaluate_idx = s.has_bsdf ? static_cast<int32_t>(s.bsdf_func_index + 2u) : -1;
        r.bsdf_pdf_idx      = s.has_bsdf ? static_cast<int32_t>(s.bsdf_func_index + 3u) : -1;
        r.bsdf_aux_idx      = s.has_bsdf_aux ? static_cast<int32_t>(s.bsdf_aux_func_index) : -1;
        r.edf_init_idx      = s.has_emission_edf ? static_cast<int32_t>(s.edf_func_index + 0u) : -1;
        r.edf_sample_idx    = s.has_emission_edf ? static_cast<int32_t>(s.edf_func_index + 1u) : -1;
        r.edf_evaluate_idx  = s.has_emission_edf ? static_cast<int32_t>(s.edf_func_index + 2u) : -1;
        r.edf_pdf_idx       = s.has_emission_edf ? static_cast<int32_t>(s.edf_func_index + 3u) : -1;
        r.emit_int_idx      = s.has_emission_intensity_expr ? static_cast<int32_t>(s.emission_intensity_func_index) : -1;
        r.cutout_idx        = s.has_cutout_expr ? static_cast<int32_t>(s.cutout_func_index) : -1;
        r.thin_walled       = s.thin_walled ? 1 : 0;
        r.cutout_const      = s.cutout_is_const ? s.cutout_const : 1.0f;
        r.cutout_uv0_only   = s.cutout_uv0_only ? 1 : 0;
        r.cutout_tex_idx    = s.cutout_tex_idx;
        r.cutout_tex_chan   = s.cutout_tex_chan;
        r.emit_const_pad    = make_float4(
            s.emission_intensity_const[0], s.emission_intensity_const[1], s.emission_intensity_const[2],
            (s.emission_intensity_is_const && (s.emission_intensity_const[0] > 0.0f || s.emission_intensity_const[1] > 0.0f || s.emission_intensity_const[2] > 0.0f)) ? 1.0f : 0.0f
        );
        r.ro_data_ptr       = static_cast<uint64_t>(d_mdl_ro_data_);
        r.arg_block_ptr     = 0ull;
        if (!s.initial_arg_block.empty()) {
            void* p_ab = nullptr;
            if (cudaMalloc(&p_ab, s.initial_arg_block.size()) != cudaSuccess) {
                out_error = "cudaMalloc(d_mdl_arg_blocks_) failed";
                clear_mdl_materials();
                std::string dummy_err;
                relink_pt_pipeline_with_mdl(dummy_err);
                return false;
            }
            cudaMemcpy(p_ab, s.initial_arg_block.data(), s.initial_arg_block.size(), cudaMemcpyHostToDevice);
            d_mdl_arg_blocks_[si] = reinterpret_cast<CUdeviceptr>(p_ab);
            mdl_arg_block_sizes_[si] = s.initial_arg_block.size();
            r.arg_block_ptr = static_cast<uint64_t>(d_mdl_arg_blocks_[si]);
        }
    }

    if (!host_mdl_records_.empty()) {
        void* p_mats = nullptr;
        const size_t mbytes = host_mdl_records_.size() * sizeof(UcMdlMaterialRecord);
        if (cudaMalloc(&p_mats, mbytes) != cudaSuccess) {
            out_error = "cudaMalloc(d_mdl_materials_) failed";
            clear_mdl_materials();
            std::string dummy_err;
            relink_pt_pipeline_with_mdl(dummy_err);
            return false;
        }
        cudaMemcpy(p_mats, host_mdl_records_.data(), mbytes, cudaMemcpyHostToDevice);
        d_mdl_materials_ = reinterpret_cast<CUdeviceptr>(p_mats);
        num_mdl_materials_ = static_cast<uint32_t>(host_mdl_records_.size());
    }

    // Initialize texture entry table: slot 0 is reserved invalid sentinel
    const size_t ntex = res.textures.size() + 1u;
    mdl_single_textures_.assign(ntex, NativeCudaTileSlot{});
    host_mdl_tex_entries_.assign(ntex, UcMdlTextureEntry{});
    for (auto& e : host_mdl_tex_entries_) {
        e.udim_lut_offset = -1;
    }
    for (const auto& t : res.textures) {
        if (t.index > 0u && t.index < ntex) {
            host_mdl_tex_entries_[t.index].is_linear = (t.gamma > 1.5f) ? 0 : 1;
        }
    }

    auto upload_3d_float_tex = [](
        uint32_t rx, uint32_t ry, uint32_t rz, uint32_t ch,
        const float* data, cudaArray_t& out_arr, cudaTextureObject_t& out_tex, std::string& err_out
    ) -> bool {
        cudaChannelFormatDesc fmt = (ch == 1u)
            ? cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat)
            : cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindFloat);
        cudaExtent ext = make_cudaExtent(rx, ry, rz);
        cudaError_t cerr = cudaMalloc3DArray(&out_arr, &fmt, ext);
        if (cerr != cudaSuccess) {
            err_out = std::string("cudaMalloc3DArray failed: ") + cudaGetErrorString(cerr);
            return false;
        }
        cudaMemcpy3DParms cp = {};
        const size_t row_bytes = static_cast<size_t>(rx) * static_cast<size_t>(ch) * sizeof(float);
        cp.srcPtr = make_cudaPitchedPtr(const_cast<float*>(data), row_bytes, rx, ry);
        cp.dstArray = out_arr;
        cp.extent = ext;
        cp.kind = cudaMemcpyHostToDevice;
        cerr = cudaMemcpy3D(&cp);
        if (cerr != cudaSuccess) {
            cudaFreeArray(out_arr); out_arr = nullptr;
            err_out = std::string("cudaMemcpy3D failed: ") + cudaGetErrorString(cerr);
            return false;
        }
        cudaResourceDesc rdesc = {};
        rdesc.resType = cudaResourceTypeArray;
        rdesc.res.array.array = out_arr;
        cudaTextureDesc tdesc = {};
        tdesc.addressMode[0] = cudaAddressModeClamp;
        tdesc.addressMode[1] = cudaAddressModeClamp;
        tdesc.addressMode[2] = cudaAddressModeClamp;
        tdesc.filterMode = cudaFilterModeLinear;
        tdesc.readMode = cudaReadModeElementType;
        tdesc.normalizedCoords = 1;
        cerr = cudaCreateTextureObject(&out_tex, &rdesc, &tdesc, nullptr);
        if (cerr != cudaSuccess) {
            cudaFreeArray(out_arr); out_arr = nullptr;
            err_out = std::string("cudaCreateTextureObject(3D) failed: ") + cudaGetErrorString(cerr);
            return false;
        }
        return true;
    };

    auto upload_float_buf = [](const std::vector<float>& src, CUdeviceptr& out_ptr) -> bool {
        if (src.empty()) { out_ptr = 0; return true; }
        void* p = nullptr;
        const size_t bytes = src.size() * sizeof(float);
        if (cudaMalloc(&p, bytes) != cudaSuccess) return false;
        cudaMemcpy(p, src.data(), bytes, cudaMemcpyHostToDevice);
        out_ptr = reinterpret_cast<CUdeviceptr>(p);
        return true;
    };

    // Upload Texture_shape_bsdf_data (3D LUT) textures directly into 3D cudaArray + cudaTextureObject_t
    for (const auto& t : res.textures) {
        if (t.shape == 4u && t.index > 0u && t.index < ntex && !t.df_data.empty()
            && t.df_rx > 0u && t.df_ry > 0u && t.df_rz > 0u) {
            NativeCudaTileSlot& slot = mdl_single_textures_[t.index];
            slot.width = t.df_rx;
            slot.height = t.df_ry;
            slot.channels = t.df_channels;
            if (!upload_3d_float_tex(t.df_rx, t.df_ry, t.df_rz, t.df_channels, t.df_data.data(), slot.cu_arr, slot.tex_obj, out_error)) {
                clear_mdl_materials();
                std::string dummy_err;
                relink_pt_pipeline_with_mdl(dummy_err);
                return false;
            }
            UcMdlTextureEntry& e = host_mdl_tex_entries_[t.index];
            e.cuda_tex_obj = static_cast<uint64_t>(slot.tex_obj);
            e.width = static_cast<int32_t>(t.df_rx);
            e.height = static_cast<int32_t>(t.df_ry);
            e.depth = static_cast<int32_t>(t.df_rz);
            e.udim_lut_offset = -1;
            e.udim_count = 0;
            e.is_linear = 1;
        }
    }

    // Upload IES light profiles (slot 0 = invalid sentinel; 1 .. N)
    if (!res.light_profiles.empty()) {
        const size_t nlp = res.light_profiles.size() + 1u;
        mdl_light_profile_slots_.assign(nlp, MdlLightProfileGpuSlot{});
        host_mdl_light_profiles_.assign(nlp, UcMdlLightProfileEntry{});
        for (const auto& lp : res.light_profiles) {
            if (!lp.valid || lp.index == 0u || lp.index >= nlp || lp.eval_data.empty() || lp.cdf_data.empty()) continue;
            MdlLightProfileGpuSlot& slot = mdl_light_profile_slots_[lp.index];
            if (!upload_float_buf(lp.cdf_data, slot.d_cdf)) {
                out_error = "cudaMalloc(light_profile cdf) failed";
                clear_mdl_materials();
                std::string dummy_err;
                relink_pt_pipeline_with_mdl(dummy_err);
                return false;
            }
            cudaChannelFormatDesc fmt = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
            if (cudaMallocArray(&slot.cu_arr, &fmt, lp.res_theta, lp.res_phi) != cudaSuccess) {
                out_error = "cudaMallocArray(light_profile) failed";
                clear_mdl_materials();
                std::string dummy_err;
                relink_pt_pipeline_with_mdl(dummy_err);
                return false;
            }
            const size_t pitch = static_cast<size_t>(lp.res_theta) * sizeof(float);
            if (cudaMemcpy2DToArray(slot.cu_arr, 0, 0, lp.eval_data.data(), pitch, pitch, lp.res_phi, cudaMemcpyHostToDevice) != cudaSuccess) {
                out_error = "cudaMemcpy2DToArray(light_profile) failed";
                clear_mdl_materials();
                std::string dummy_err;
                relink_pt_pipeline_with_mdl(dummy_err);
                return false;
            }
            cudaResourceDesc rdesc = {};
            rdesc.resType = cudaResourceTypeArray;
            rdesc.res.array.array = slot.cu_arr;
            cudaTextureDesc tdesc = {};
            tdesc.addressMode[0] = cudaAddressModeClamp;
            tdesc.addressMode[1] = cudaAddressModeClamp;
            tdesc.addressMode[2] = cudaAddressModeClamp;
            tdesc.filterMode = cudaFilterModeLinear;
            tdesc.readMode = cudaReadModeElementType;
            tdesc.normalizedCoords = 1;
            if (cudaCreateTextureObject(&slot.tex_obj, &rdesc, &tdesc, nullptr) != cudaSuccess) {
                out_error = "cudaCreateTextureObject(light_profile) failed";
                clear_mdl_materials();
                std::string dummy_err;
                relink_pt_pipeline_with_mdl(dummy_err);
                return false;
            }
            UcMdlLightProfileEntry& e = host_mdl_light_profiles_[lp.index];
            e.eval_tex_obj = static_cast<uint64_t>(slot.tex_obj);
            e.cdf_data = static_cast<uint64_t>(slot.d_cdf);
            slot.vram_bytes = lp.cdf_data.size() * sizeof(float)
                + static_cast<size_t>(lp.res_theta) * static_cast<size_t>(lp.res_phi) * sizeof(float);
            e.res_theta = lp.res_theta;
            e.res_phi = lp.res_phi;
            e.inv_res_theta = 1.0f / static_cast<float>(lp.res_theta);
            e.inv_res_phi = 1.0f / static_cast<float>(lp.res_phi);
            e.theta_start = lp.theta_start;
            e.phi_start = lp.phi_start;
            e.theta_delta = lp.theta_delta;
            e.phi_delta = lp.phi_delta;
            e.theta_inv_delta = (lp.theta_delta != 0.0f) ? (1.0f / lp.theta_delta) : 0.0f;
            e.phi_inv_delta = (lp.phi_delta != 0.0f) ? (1.0f / lp.phi_delta) : 0.0f;
            e.candela_multiplier = lp.candela_multiplier;
            e.total_power = lp.total_power;
            e.valid = 1u;
        }
    }

    // Upload MBSDF measurements (slot 0 = invalid sentinel; 1 .. N)
    if (!res.bsdf_measurements.empty()) {
        const size_t nbm = res.bsdf_measurements.size() + 1u;
        mdl_bsdf_measurement_slots_.assign(nbm, MdlBsdfMeasurementGpuSlot{});
        host_mdl_bsdf_measurements_.assign(nbm, UcMdlBsdfMeasurementEntry{});
        for (const auto& bm : res.bsdf_measurements) {
            if (bm.index == 0u || bm.index >= nbm) continue;
            MdlBsdfMeasurementGpuSlot& slot = mdl_bsdf_measurement_slots_[bm.index];
            UcMdlBsdfMeasurementEntry& e = host_mdl_bsdf_measurements_[bm.index];
            for (int p = 0; p < 2; ++p) {
                const auto& part = bm.parts[p];
                if (!part.has_data || part.res_theta == 0u || part.res_phi == 0u || part.eval_data.empty()) continue;
                const uint32_t dst_ch = (part.num_channels == 3u) ? 4u : 1u;
                if (!upload_float_buf(part.sample_data, slot.d_sample[p])
                    || !upload_float_buf(part.albedo_data, slot.d_albedo[p])
                    || !upload_3d_float_tex(part.res_phi, part.res_theta, part.res_theta, dst_ch,
                                            part.eval_data.data(), slot.eval_arr[p], slot.eval_tex[p], out_error)) {
                    if (out_error.empty()) out_error = "MBSDF CUDA upload failed";
                    clear_mdl_materials();
                    std::string dummy_err;
                    relink_pt_pipeline_with_mdl(dummy_err);
                    return false;
                }
                e.has_data[p] = 1u;
                e.eval_tex_obj[p] = static_cast<uint64_t>(slot.eval_tex[p]);
                e.sample_data[p] = static_cast<uint64_t>(slot.d_sample[p]);
                e.albedo_data[p] = static_cast<uint64_t>(slot.d_albedo[p]);
                e.num_channels[p] = part.num_channels;
                e.res_theta[p] = part.res_theta;
                e.res_phi[p] = part.res_phi;
                e.inv_res_theta[p] = 1.0f / static_cast<float>(part.res_theta);
                e.inv_res_phi[p] = 1.0f / static_cast<float>(part.res_phi);
                e.max_albedo[p] = part.max_albedo;
                slot.vram_bytes += (part.sample_data.size() + part.albedo_data.size()) * sizeof(float)
                    + static_cast<size_t>(part.res_phi) * static_cast<size_t>(part.res_theta)
                      * static_cast<size_t>(part.res_theta) * static_cast<size_t>(dst_ch) * sizeof(float);
            }
        }
    }
    out_info.light_profile_count = static_cast<uint32_t>(res.light_profiles.size());
    out_info.bsdf_measurement_count = static_cast<uint32_t>(res.bsdf_measurements.size());

    out_info.slot_per_handle.reserve(compiled_handles.size());
    for (const auto& h : compiled_handles) {
        int32_t found = -1;
        for (size_t si = 0; si < res.slots.size(); ++si) {
            if (res.slots[si].compiled_handle == h) { found = static_cast<int32_t>(si); break; }
        }
        out_info.slot_per_handle.push_back(found);
    }
    for (const auto& t : res.textures) {
        out_info.tex_image_files.push_back(t.image_file);
        out_info.tex_gammas.push_back(t.gamma);
        out_info.tex_shapes.push_back(t.shape);
        out_info.tex_is_uvtile.push_back(t.is_uvtile);
        out_info.tex_uvtile_files.push_back(t.uvtile_files);
        out_info.tex_uvtile_u.push_back(t.uvtile_u);
        out_info.tex_uvtile_v.push_back(t.uvtile_v);
    }

    if (!relink_pt_pipeline_with_mdl(out_error)) {
        clear_mdl_materials();
        std::string dummy_err;
        relink_pt_pipeline_with_mdl(dummy_err);
        return false;
    }
    ++mdl_pipeline_build_count_;
    return true;
#endif
}

bool OptixSceneManager::update_mdl_arg_block(
    uint32_t mat_slot,
    const uint8_t* data,
    size_t size,
    std::string& out_error
) {
    out_error.clear();
    if (!session_ || !session_->ctx_state().initialized()) {
        out_error = "OptixSceneManager not initialized";
        return false;
    }
    if (mat_slot >= d_mdl_arg_blocks_.size() || !d_mdl_arg_blocks_[mat_slot]) {
        out_error = "Invalid or empty MDL argument block slot";
        return false;
    }
    if (!data || size == 0 || size != mdl_arg_block_sizes_[mat_slot]) {
        out_error = "Argument block byte size mismatch";
        return false;
    }
    cudaError_t cerr = cudaMemcpy(
        reinterpret_cast<void*>(d_mdl_arg_blocks_[mat_slot]),
        data,
        size,
        cudaMemcpyHostToDevice
    );
    if (cerr != cudaSuccess) {
        out_error = std::string("cudaMemcpy(arg_block H2D) failed: ") + cudaGetErrorString(cerr);
        return false;
    }
    return true;
}

bool OptixSceneManager::set_mdl_texture_single(
    uint32_t tex_index,
    const uint8_t* rgba8,
    uint32_t width,
    uint32_t height,
    bool is_srgb,
    std::string& out_error
) {
    if (!session_ || !session_->ctx_state().initialized()) {
        out_error = "OptixSceneManager not initialized";
        return false;
    }
    if (tex_index == 0 || tex_index >= mdl_single_textures_.size() || !rgba8 || width == 0 || height == 0) {
        out_error = "Invalid MDL single texture slot or buffer";
        return false;
    }
    NativeCudaTileSlot& slot = mdl_single_textures_[tex_index];
    free_native_tile_slot(slot);

    slot.width = width;
    slot.height = height;
    slot.channels = 4u;
    cudaChannelFormatDesc fmt = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);
    cudaError_t cerr = cudaMallocArray(&slot.cu_arr, &fmt, width, height);
    if (cerr != cudaSuccess) {
        out_error = std::string("cudaMallocArray(mdl tex) failed: ") + cudaGetErrorString(cerr);
        return false;
    }
    const size_t pitch = static_cast<size_t>(width) * 4u;
    cerr = cudaMemcpy2DToArray(slot.cu_arr, 0, 0, rgba8, pitch, pitch, height, cudaMemcpyHostToDevice);
    if (cerr != cudaSuccess) {
        cudaFreeArray(slot.cu_arr); slot.cu_arr = nullptr;
        out_error = std::string("cudaMemcpy2DToArray(mdl tex) failed: ") + cudaGetErrorString(cerr);
        return false;
    }
    cudaResourceDesc rdesc = {};
    rdesc.resType = cudaResourceTypeArray;
    rdesc.res.array.array = slot.cu_arr;

    cudaTextureDesc tdesc = {};
    tdesc.addressMode[0] = cudaAddressModeClamp;
    tdesc.addressMode[1] = cudaAddressModeClamp;
    tdesc.filterMode = cudaFilterModeLinear;
    tdesc.readMode = cudaReadModeNormalizedFloat;
    tdesc.sRGB = is_srgb ? 1 : 0;
    tdesc.normalizedCoords = 1;
    cerr = cudaCreateTextureObject(&slot.tex_obj, &rdesc, &tdesc, nullptr);
    if (cerr != cudaSuccess) {
        cudaFreeArray(slot.cu_arr); slot.cu_arr = nullptr;
        out_error = std::string("cudaCreateTextureObject(mdl tex) failed: ") + cudaGetErrorString(cerr);
        return false;
    }

    UcMdlTextureEntry& e = host_mdl_tex_entries_[tex_index];
    e.cuda_tex_obj = static_cast<uint64_t>(slot.tex_obj);
    e.width = static_cast<int32_t>(width);
    e.height = static_cast<int32_t>(height);
    e.depth = 1;
    e.udim_lut_offset = -1;
    e.udim_count = 0;
    e.is_linear = is_srgb ? 0 : 1;
    e.is_bc5 = 0;
    return true;
}

bool OptixSceneManager::set_mdl_texture_dds(
    uint32_t tex_index,
    const std::string& dds_path,
    uint32_t max_dim,
    bool is_srgb_view,
    std::string& out_error
) {
    if (!session_ || !session_->ctx_state().initialized()) {
        out_error = "OptixSceneManager not initialized";
        return false;
    }
    if (tex_index == 0 || tex_index >= mdl_single_textures_.size()) {
        out_error = "Invalid MDL single texture slot";
        return false;
    }
    NativeCudaTileSlot& slot = mdl_single_textures_[tex_index];
    if (!upload_dds_to_tile_slot(slot, dds_path, max_dim, /*clamp_edge=*/true, is_srgb_view, out_error)) {
        return false;
    }
    UcMdlTextureEntry& e = host_mdl_tex_entries_[tex_index];
    e.cuda_tex_obj = static_cast<uint64_t>(slot.tex_obj);
    e.width = static_cast<int32_t>(slot.width);
    e.height = static_cast<int32_t>(slot.height);
    e.depth = 1;
    e.udim_lut_offset = -1;
    e.udim_count = 0;
    e.is_linear = slot.is_srgb ? 0 : 1;
    e.is_bc5 = (slot.dxgi_fmt == uc_dds::DXGI_FORMAT_BC5_UNORM) ? 1 : 0;
    return true;
}

bool OptixSceneManager::set_mdl_texture_udim(
    uint32_t tex_index,
    const std::vector<int32_t>& lut_100,
    std::string& out_error
) {
    if (tex_index == 0 || tex_index >= host_mdl_tex_entries_.size() || lut_100.size() < 100u) {
        out_error = "Invalid MDL UDIM texture slot or LUT";
        return false;
    }
    UcMdlTextureEntry& e = host_mdl_tex_entries_[tex_index];
    e.cuda_tex_obj = 0ull;
    e.udim_lut_offset = static_cast<int32_t>(host_mdl_udim_lut_.size());
    e.udim_count = 100;
    e.is_bc5 = 0;
    for (int i = 0; i < 100; ++i) {
        const int32_t sidx = lut_100[i];
        if (sidx >= 0 && static_cast<size_t>(sidx) < host_tile_is_bc5_.size() && host_tile_is_bc5_[sidx] != 0) {
            e.is_bc5 = 1;
            break;
        }
    }
    host_mdl_udim_lut_.insert(host_mdl_udim_lut_.end(), lut_100.begin(), lut_100.begin() + 100);
    return true;
}

bool OptixSceneManager::finalize_mdl_tex_handler(std::string& out_error) {
    if (!session_ || !session_->ctx_state().initialized()) {
        out_error = "OptixSceneManager not initialized";
        return false;
    }
    cudaDeviceSynchronize();
    has_mdl_tex_handler_ = false;
    host_mdl_tex_handler_ = {};
    if (d_mdl_textures_) { cudaFree(reinterpret_cast<void*>(d_mdl_textures_)); d_mdl_textures_ = 0; }
    if (d_mdl_udim_lut_) { cudaFree(reinterpret_cast<void*>(d_mdl_udim_lut_)); d_mdl_udim_lut_ = 0; }
    if (d_mdl_tile_dims_) { cudaFree(reinterpret_cast<void*>(d_mdl_tile_dims_)); d_mdl_tile_dims_ = 0; mdl_tile_dims_bytes_ = 0; }
    if (d_mdl_light_profiles_) { cudaFree(reinterpret_cast<void*>(d_mdl_light_profiles_)); d_mdl_light_profiles_ = 0; }
    if (d_mdl_bsdf_measurements_) { cudaFree(reinterpret_cast<void*>(d_mdl_bsdf_measurements_)); d_mdl_bsdf_measurements_ = 0; }
    if (d_mdl_tex_handler_) { cudaFree(reinterpret_cast<void*>(d_mdl_tex_handler_)); d_mdl_tex_handler_ = 0; }

    if (!host_mdl_tex_entries_.empty()) {
        void* p_tex = nullptr;
        const size_t tbytes = host_mdl_tex_entries_.size() * sizeof(UcMdlTextureEntry);
        if (cudaMalloc(&p_tex, tbytes) != cudaSuccess) {
            out_error = "cudaMalloc(d_mdl_textures_) failed";
            return false;
        }
        cudaMemcpy(p_tex, host_mdl_tex_entries_.data(), tbytes, cudaMemcpyHostToDevice);
        d_mdl_textures_ = reinterpret_cast<CUdeviceptr>(p_tex);
    }

    if (!host_mdl_udim_lut_.empty()) {
        void* p_lut = nullptr;
        const size_t lbytes = host_mdl_udim_lut_.size() * sizeof(int32_t);
        if (cudaMalloc(&p_lut, lbytes) != cudaSuccess) {
            out_error = "cudaMalloc(d_mdl_udim_lut_) failed";
            return false;
        }
        cudaMemcpy(p_lut, host_mdl_udim_lut_.data(), lbytes, cudaMemcpyHostToDevice);
        d_mdl_udim_lut_ = reinterpret_cast<CUdeviceptr>(p_lut);
    }

    // Build tile_dims table aligned with host_tile_texs_ order
    if (num_tile_texs_ > 0 && !host_tile_texs_.empty()) {
        std::vector<int32_t> h_dims(static_cast<size_t>(num_tile_texs_) * 2u, 0);
        for (size_t i = 0; i < num_tile_texs_; ++i) {
            uint64_t obj = static_cast<uint64_t>(host_tile_texs_[i]);
            for (const auto& kv : native_tiles_) {
                if (static_cast<uint64_t>(kv.second.tex_obj) == obj) {
                    h_dims[i * 2u] = static_cast<int32_t>(kv.second.width);
                    h_dims[i * 2u + 1u] = static_cast<int32_t>(kv.second.height);
                    break;
                }
            }
        }
        void* p_dims = nullptr;
        const size_t dim_bytes = h_dims.size() * sizeof(int32_t);
        if (cudaMalloc(&p_dims, dim_bytes) == cudaSuccess) {
            cudaMemcpy(p_dims, h_dims.data(), dim_bytes, cudaMemcpyHostToDevice);
            d_mdl_tile_dims_ = reinterpret_cast<CUdeviceptr>(p_dims);
            mdl_tile_dims_bytes_ = static_cast<uint64_t>(dim_bytes);
        }
    }

    if (!host_mdl_light_profiles_.empty()) {
        void* p_lp = nullptr;
        const size_t lpbytes = host_mdl_light_profiles_.size() * sizeof(UcMdlLightProfileEntry);
        if (cudaMalloc(&p_lp, lpbytes) != cudaSuccess) {
            out_error = "cudaMalloc(d_mdl_light_profiles_) failed";
            return false;
        }
        cudaMemcpy(p_lp, host_mdl_light_profiles_.data(), lpbytes, cudaMemcpyHostToDevice);
        d_mdl_light_profiles_ = reinterpret_cast<CUdeviceptr>(p_lp);
    }

    if (!host_mdl_bsdf_measurements_.empty()) {
        void* p_bm = nullptr;
        const size_t bmbytes = host_mdl_bsdf_measurements_.size() * sizeof(UcMdlBsdfMeasurementEntry);
        if (cudaMalloc(&p_bm, bmbytes) != cudaSuccess) {
            out_error = "cudaMalloc(d_mdl_bsdf_measurements_) failed";
            return false;
        }
        cudaMemcpy(p_bm, host_mdl_bsdf_measurements_.data(), bmbytes, cudaMemcpyHostToDevice);
        d_mdl_bsdf_measurements_ = reinterpret_cast<CUdeviceptr>(p_bm);
    }

    UcMdlTexHandler h_hdl = {};
    h_hdl.vtable = nullptr;
    h_hdl.mdl_textures = reinterpret_cast<const UcMdlTextureEntry*>(d_mdl_textures_);
    h_hdl.num_mdl_textures = static_cast<uint32_t>(host_mdl_tex_entries_.size());
    h_hdl.num_tile_texs = num_tile_texs_;
    h_hdl.tile_texs = reinterpret_cast<const uint64_t*>(d_tile_texs_);
    h_hdl.udim_lut = reinterpret_cast<const int32_t*>(d_mdl_udim_lut_);
    h_hdl.tile_dims = reinterpret_cast<const int32_t*>(d_mdl_tile_dims_);
    h_hdl.udim_lut_size = static_cast<uint32_t>(host_mdl_udim_lut_.size());
    h_hdl.num_light_profiles = static_cast<uint32_t>(host_mdl_light_profiles_.size());
    h_hdl.light_profiles = reinterpret_cast<const UcMdlLightProfileEntry*>(d_mdl_light_profiles_);
    h_hdl.bsdf_measurements = reinterpret_cast<const UcMdlBsdfMeasurementEntry*>(d_mdl_bsdf_measurements_);
    h_hdl.num_bsdf_measurements = static_cast<uint32_t>(host_mdl_bsdf_measurements_.size());

    void* p_hdl = nullptr;
    if (cudaMalloc(&p_hdl, sizeof(UcMdlTexHandler)) != cudaSuccess) {
        out_error = "cudaMalloc(d_mdl_tex_handler_) failed";
        return false;
    }
    cudaMemcpy(p_hdl, &h_hdl, sizeof(UcMdlTexHandler), cudaMemcpyHostToDevice);
    d_mdl_tex_handler_ = reinterpret_cast<CUdeviceptr>(p_hdl);
    host_mdl_tex_handler_ = h_hdl;
    has_mdl_tex_handler_ = true;
    return true;
}

}  // namespace uc_optix
