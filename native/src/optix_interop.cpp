#include "optix_internal.hpp"

#include <cstring>
#include <sstream>

namespace uc_optix {

OptixInteropSession::~OptixInteropSession() {
    cleanup();
}

void OptixInteropSession::free_restir_buffers() {
    if (d_di_init_) { cudaFree(reinterpret_cast<void*>(d_di_init_)); d_di_init_ = 0; }
    for (int i = 0; i < 2; ++i) {
        if (d_di_res_[i]) { cudaFree(reinterpret_cast<void*>(d_di_res_[i])); d_di_res_[i] = 0; }
        if (d_gi_res_[i]) { cudaFree(reinterpret_cast<void*>(d_gi_res_[i])); d_gi_res_[i] = 0; }
    }
    if (d_gi_init_) { cudaFree(reinterpret_cast<void*>(d_gi_init_)); d_gi_init_ = 0; }
    if (d_restir_surf_) { cudaFree(reinterpret_cast<void*>(d_restir_surf_)); d_restir_surf_ = 0; }
    if (d_demod_out_) { cudaFree(reinterpret_cast<void*>(d_demod_out_)); d_demod_out_ = 0; }
    if (d_spec_albedo_out_) { cudaFree(reinterpret_cast<void*>(d_spec_albedo_out_)); d_spec_albedo_out_ = 0; }
    restir_w_ = 0;
    restir_h_ = 0;
}

bool OptixInteropSession::ensure_restir_buffers(uint32_t width, uint32_t height, std::string& out_error) {
    if (width == 0 || height == 0) {
        out_error = "ReSTIR buffer dimensions must be > 0";
        return false;
    }
    if (restir_w_ == width && restir_h_ == height && d_di_init_ && d_di_res_[0] && d_gi_init_ && d_gi_res_[0] && d_restir_surf_ && d_demod_out_ && d_spec_albedo_out_) {
        return true;
    }
    free_restir_buffers();

    const size_t npix = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t di_bytes = npix * sizeof(ReSTIRDIReservoir);
    const size_t gi_bytes = npix * sizeof(ReSTIRGIReservoir);
    const size_t sf_bytes = npix * sizeof(ReSTIRSurface);
    const size_t h4_bytes = npix * sizeof(ushort4);

    void* p_di_init = nullptr; void* p_di0 = nullptr; void* p_di1 = nullptr;
    void* p_gi_init = nullptr; void* p_gi0 = nullptr; void* p_gi1 = nullptr;
    void* p_sf = nullptr; void* p_demod = nullptr; void* p_spec = nullptr;

    if (cudaMalloc(&p_di_init, di_bytes) != cudaSuccess
        || cudaMalloc(&p_di0, di_bytes) != cudaSuccess
        || cudaMalloc(&p_di1, di_bytes) != cudaSuccess
        || cudaMalloc(&p_gi_init, gi_bytes) != cudaSuccess
        || cudaMalloc(&p_gi0, gi_bytes) != cudaSuccess
        || cudaMalloc(&p_gi1, gi_bytes) != cudaSuccess
        || cudaMalloc(&p_sf, sf_bytes) != cudaSuccess
        || cudaMalloc(&p_demod, h4_bytes) != cudaSuccess
        || cudaMalloc(&p_spec, h4_bytes) != cudaSuccess) {
        if (p_di_init) cudaFree(p_di_init);
        if (p_di0) cudaFree(p_di0);
        if (p_di1) cudaFree(p_di1);
        if (p_gi_init) cudaFree(p_gi_init);
        if (p_gi0) cudaFree(p_gi0);
        if (p_gi1) cudaFree(p_gi1);
        if (p_sf) cudaFree(p_sf);
        if (p_demod) cudaFree(p_demod);
        if (p_spec) cudaFree(p_spec);
        out_error = "cudaMalloc failed allocating ReSTIR DI+GI reservoir buffers";
        return false;
    }

    d_di_init_ = reinterpret_cast<CUdeviceptr>(p_di_init);
    d_di_res_[0] = reinterpret_cast<CUdeviceptr>(p_di0);
    d_di_res_[1] = reinterpret_cast<CUdeviceptr>(p_di1);
    d_gi_init_ = reinterpret_cast<CUdeviceptr>(p_gi_init);
    d_gi_res_[0] = reinterpret_cast<CUdeviceptr>(p_gi0);
    d_gi_res_[1] = reinterpret_cast<CUdeviceptr>(p_gi1);
    d_restir_surf_ = reinterpret_cast<CUdeviceptr>(p_sf);
    d_demod_out_ = reinterpret_cast<CUdeviceptr>(p_demod);
    d_spec_albedo_out_ = reinterpret_cast<CUdeviceptr>(p_spec);

    cudaStream_t st = ctx_.stream();
    cudaMemsetAsync(p_di_init, 0, di_bytes, st);
    cudaMemsetAsync(p_di0, 0, di_bytes, st);
    cudaMemsetAsync(p_di1, 0, di_bytes, st);
    cudaMemsetAsync(p_gi_init, 0, gi_bytes, st);
    cudaMemsetAsync(p_gi0, 0, gi_bytes, st);
    cudaMemsetAsync(p_gi1, 0, gi_bytes, st);
    cudaMemsetAsync(p_sf, 0, sf_bytes, st);
    cudaMemsetAsync(p_demod, 0, h4_bytes, st);
    cudaMemsetAsync(p_spec, 0, h4_bytes, st);

    restir_w_ = width;
    restir_h_ = height;
    return true;
}

void OptixInteropSession::free_svgf_buffers() {
    for (int i = 0; i < 2; ++i) {
        if (d_svgf_hist_illum_[i]) { cudaFree(reinterpret_cast<void*>(d_svgf_hist_illum_[i])); d_svgf_hist_illum_[i] = 0; }
        if (d_svgf_hist_mom_[i]) { cudaFree(reinterpret_cast<void*>(d_svgf_hist_mom_[i])); d_svgf_hist_mom_[i] = 0; }
        if (d_svgf_ping_[i]) { cudaFree(reinterpret_cast<void*>(d_svgf_ping_[i])); d_svgf_ping_[i] = 0; }
    }
    if (d_svgf_out_) { cudaFree(reinterpret_cast<void*>(d_svgf_out_)); d_svgf_out_ = 0; }
    if (d_svgf_prev_nd_) { cudaFree(reinterpret_cast<void*>(d_svgf_prev_nd_)); d_svgf_prev_nd_ = 0; }
    svgf_w_ = 0;
    svgf_h_ = 0;
}

bool OptixInteropSession::ensure_svgf_buffers(uint32_t width, uint32_t height, std::string& out_error) {
    if (width == 0 || height == 0) {
        out_error = "SVGF buffer dimensions must be > 0";
        return false;
    }
    if (svgf_w_ == width && svgf_h_ == height && d_svgf_hist_illum_[0] && d_svgf_ping_[0] && d_svgf_out_) {
        return true;
    }
    free_svgf_buffers();

    const size_t npix = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t h4_bytes = npix * sizeof(ushort4);
    const size_t f2_bytes = npix * sizeof(float2);
    const size_t nd_bytes = npix * sizeof(uint2);

    void* p_hi0 = nullptr; void* p_hi1 = nullptr;
    void* p_hm0 = nullptr; void* p_hm1 = nullptr;
    void* p_pg0 = nullptr; void* p_pg1 = nullptr;
    void* p_out = nullptr;
    void* p_pnd = nullptr;
    if (cudaMalloc(&p_hi0, h4_bytes) != cudaSuccess
        || cudaMalloc(&p_hi1, h4_bytes) != cudaSuccess
        || cudaMalloc(&p_hm0, f2_bytes) != cudaSuccess
        || cudaMalloc(&p_hm1, f2_bytes) != cudaSuccess
        || cudaMalloc(&p_pg0, h4_bytes) != cudaSuccess
        || cudaMalloc(&p_pg1, h4_bytes) != cudaSuccess
        || cudaMalloc(&p_out, h4_bytes) != cudaSuccess
        || cudaMalloc(&p_pnd, nd_bytes) != cudaSuccess) {
        if (p_hi0) cudaFree(p_hi0);
        if (p_hi1) cudaFree(p_hi1);
        if (p_hm0) cudaFree(p_hm0);
        if (p_hm1) cudaFree(p_hm1);
        if (p_pg0) cudaFree(p_pg0);
        if (p_pg1) cudaFree(p_pg1);
        if (p_out) cudaFree(p_out);
        if (p_pnd) cudaFree(p_pnd);
        out_error = "cudaMalloc failed allocating CUDA SVGF buffers";
        return false;
    }

    d_svgf_hist_illum_[0] = reinterpret_cast<CUdeviceptr>(p_hi0);
    d_svgf_hist_illum_[1] = reinterpret_cast<CUdeviceptr>(p_hi1);
    d_svgf_hist_mom_[0] = reinterpret_cast<CUdeviceptr>(p_hm0);
    d_svgf_hist_mom_[1] = reinterpret_cast<CUdeviceptr>(p_hm1);
    d_svgf_ping_[0] = reinterpret_cast<CUdeviceptr>(p_pg0);
    d_svgf_ping_[1] = reinterpret_cast<CUdeviceptr>(p_pg1);
    d_svgf_out_ = reinterpret_cast<CUdeviceptr>(p_out);
    d_svgf_prev_nd_ = reinterpret_cast<CUdeviceptr>(p_pnd);

    cudaStream_t st = ctx_.stream();
    cudaMemsetAsync(p_hi0, 0, h4_bytes, st);
    cudaMemsetAsync(p_hi1, 0, h4_bytes, st);
    cudaMemsetAsync(p_hm0, 0, f2_bytes, st);
    cudaMemsetAsync(p_hm1, 0, f2_bytes, st);
    cudaMemsetAsync(p_pg0, 0, h4_bytes, st);
    cudaMemsetAsync(p_pg1, 0, h4_bytes, st);
    cudaMemsetAsync(p_out, 0, h4_bytes, st);
    cudaMemsetAsync(p_pnd, 0, nd_bytes, st);
    svgf_w_ = width;
    svgf_h_ = height;
    return true;
}

void OptixInteropSession::free_linear_aovs() {
    free_svgf_buffers();
    free_restir_buffers();
    if (d_color_) { cudaFree(reinterpret_cast<void*>(d_color_)); d_color_ = 0; }
    if (d_albedo_) { cudaFree(reinterpret_cast<void*>(d_albedo_)); d_albedo_ = 0; }
    if (d_normal_depth_) { cudaFree(reinterpret_cast<void*>(d_normal_depth_)); d_normal_depth_ = 0; }
    if (d_motion_) { cudaFree(reinterpret_cast<void*>(d_motion_)); d_motion_ = 0; }
    if (d_prev_normal_depth_) { cudaFree(reinterpret_cast<void*>(d_prev_normal_depth_)); d_prev_normal_depth_ = 0; }
    aov_w_ = 0;
    aov_h_ = 0;
}

void OptixInteropSession::release_transient_buffers() {
    free_linear_aovs();
    std::vector<std::string> img_keys;
    img_keys.reserve(gl_images_.size());
    for (const auto& kv : gl_images_) {
        img_keys.push_back(kv.first);
    }
    for (const auto& k : img_keys) {
        unregister_gl_image(k);
    }
}

size_t OptixInteropSession::aov_vram_bytes() const {
    size_t total = 0;
    if (d_color_ && aov_w_ > 0 && aov_h_ > 0) {
        const size_t npix = static_cast<size_t>(aov_w_) * static_cast<size_t>(aov_h_);
        total += npix * (sizeof(float4) * 3u + sizeof(ushort4) + sizeof(uint2));
    }
    if (d_di_init_ && restir_w_ > 0 && restir_h_ > 0) {
        const size_t npix = static_cast<size_t>(restir_w_) * static_cast<size_t>(restir_h_);
        total += npix * (sizeof(ReSTIRDIReservoir) * 3u + sizeof(ReSTIRGIReservoir) * 3u + sizeof(ReSTIRSurface) + sizeof(ushort4) * 2u);
    }
    if (d_svgf_out_ && svgf_w_ > 0 && svgf_h_ > 0) {
        const size_t npix = static_cast<size_t>(svgf_w_) * static_cast<size_t>(svgf_h_);
        total += npix * (sizeof(ushort4) * 5u + sizeof(float2) * 2u + (d_svgf_prev_nd_ ? sizeof(uint2) : 0u));
    }
    return total;
}

void OptixInteropSession::cleanup() {
    for (auto& kv : gl_buffers_) {
        if (kv.second.is_mapped && kv.second.resource) {
            cudaGraphicsUnmapResources(1, &kv.second.resource, ctx_.stream());
            kv.second.is_mapped = false;
        }
        if (kv.second.resource) {
            cudaGraphicsUnregisterResource(kv.second.resource);
            kv.second.resource = nullptr;
        }
    }
    gl_buffers_.clear();

    for (auto& kv : gl_images_) {
        if (kv.second.resource) {
            cudaGraphicsUnregisterResource(kv.second.resource);
            kv.second.resource = nullptr;
        }
    }
    gl_images_.clear();

    free_linear_aovs();
    ctx_.destroy();
}

bool OptixInteropSession::init_with_current_gl(bool debug_validation, std::string& out_error) {
    return ctx_.init_with_current_gl(debug_validation, out_error);
}

bool OptixInteropSession::ensure_linear_aovs(uint32_t width, uint32_t height, std::string& out_error) {
    if (width == 0 || height == 0) {
        out_error = "AOV dimensions must be > 0";
        return false;
    }
    if (aov_w_ == width && aov_h_ == height && d_color_ && d_albedo_ && d_normal_depth_ && d_motion_ && d_prev_normal_depth_) {
        return true;
    }
    free_linear_aovs();

    const size_t npix = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t f4_bytes = npix * sizeof(float4);
    const size_t mot_bytes = npix * sizeof(ushort4);
    const size_t pnd_bytes = npix * sizeof(uint2);
    void* p_col = nullptr;
    void* p_alb = nullptr;
    void* p_nrm = nullptr;
    void* p_mot = nullptr;
    void* p_pnrm = nullptr;
    if (cudaMalloc(&p_col, f4_bytes) != cudaSuccess
        || cudaMalloc(&p_alb, f4_bytes) != cudaSuccess
        || cudaMalloc(&p_nrm, f4_bytes) != cudaSuccess
        || cudaMalloc(&p_mot, mot_bytes) != cudaSuccess
        || cudaMalloc(&p_pnrm, pnd_bytes) != cudaSuccess) {
        if (p_col) cudaFree(p_col);
        if (p_alb) cudaFree(p_alb);
        if (p_nrm) cudaFree(p_nrm);
        if (p_mot) cudaFree(p_mot);
        if (p_pnrm) cudaFree(p_pnrm);
        out_error = "cudaMalloc failed allocating linear AOV buffers";
        return false;
    }
    d_color_ = reinterpret_cast<CUdeviceptr>(p_col);
    d_albedo_ = reinterpret_cast<CUdeviceptr>(p_alb);
    d_normal_depth_ = reinterpret_cast<CUdeviceptr>(p_nrm);
    d_motion_ = reinterpret_cast<CUdeviceptr>(p_mot);
    d_prev_normal_depth_ = reinterpret_cast<CUdeviceptr>(p_pnrm);
    cudaMemsetAsync(p_mot, 0, mot_bytes, ctx_.stream());
    cudaMemsetAsync(p_pnrm, 0, pnd_bytes, ctx_.stream());
    aov_w_ = width;
    aov_h_ = height;
    return true;
}

bool OptixInteropSession::snapshot_prev_normal_depth(std::string& out_error) {
    if (!d_normal_depth_ || !d_prev_normal_depth_ || aov_w_ == 0 || aov_h_ == 0) {
        out_error = "Linear AOV buffers not initialized";
        return false;
    }
    cudaMemsetAsync(reinterpret_cast<void*>(d_prev_normal_depth_), 0, static_cast<size_t>(aov_w_) * static_cast<size_t>(aov_h_) * sizeof(uint2), ctx_.stream());
    return true;
}

bool OptixInteropSession::register_gl_image(
    const std::string& slot_name,
    uint32_t gl_tex_id,
    uint32_t width,
    uint32_t height,
    std::string& out_error
) {
    if (!ctx_.initialized()) {
        out_error = "OptixInteropSession not initialized";
        return false;
    }
    if (gl_tex_id == 0 || width == 0 || height == 0) {
        out_error = "Invalid GL texture ID or dimensions";
        return false;
    }

    auto it = gl_images_.find(slot_name);
    if (it != gl_images_.end()) {
        if (it->second.tex_id == gl_tex_id && it->second.width == width && it->second.height == height && it->second.resource) {
            return true;
        }
        if (it->second.resource) {
            cudaGraphicsUnregisterResource(it->second.resource);
        }
        gl_images_.erase(it);
    }

    GLTextureInteropSlot slot;
    slot.tex_id = gl_tex_id;
    slot.width = width;
    slot.height = height;
    cudaError_t cerr = cudaGraphicsGLRegisterImage(
        &slot.resource,
        static_cast<GLuint>(gl_tex_id),
        GL_TEXTURE_2D,
        cudaGraphicsRegisterFlagsWriteDiscard
    );
    if (cerr != cudaSuccess) {
        std::ostringstream oss;
        oss << "cudaGraphicsGLRegisterImage(" << slot_name << ", tex=" << gl_tex_id
            << ") failed: " << cudaGetErrorString(cerr);
        out_error = oss.str();
        return false;
    }
    gl_images_.emplace(slot_name, slot);
    return true;
}

void OptixInteropSession::unregister_gl_image(const std::string& slot_name) {
    auto it = gl_images_.find(slot_name);
    if (it != gl_images_.end()) {
        if (it->second.resource) {
            cudaGraphicsUnregisterResource(it->second.resource);
        }
        gl_images_.erase(it);
    }
}

bool OptixInteropSession::copy_linear_to_gl_image(
    const std::string& slot_name,
    uint64_t src_dev_ptr,
    uint32_t width,
    uint32_t height,
    std::string& out_error
) {
    auto it = gl_images_.find(slot_name);
    if (it == gl_images_.end() || !it->second.resource) {
        out_error = "GL image slot not registered: " + slot_name;
        return false;
    }
    if (src_dev_ptr == 0 || width != it->second.width || height != it->second.height) {
        out_error = "Invalid source pointer or dimension mismatch for GL image slot: " + slot_name;
        return false;
    }

    cudaGraphicsResource_t res = it->second.resource;
    cudaError_t cerr = cudaGraphicsMapResources(1, &res, ctx_.stream());
    if (cerr != cudaSuccess) {
        out_error = std::string("cudaGraphicsMapResources(image) failed: ") + cudaGetErrorString(cerr);
        return false;
    }

    cudaArray_t dst_arr = nullptr;
    cerr = cudaGraphicsSubResourceGetMappedArray(&dst_arr, res, 0, 0);
    if (cerr == cudaSuccess && dst_arr != nullptr) {
        cudaChannelFormatDesc arr_desc = {};
        cudaExtent arr_ext = {};
        unsigned int arr_flags = 0;
        size_t px_bytes = sizeof(float4);
        if (cudaArrayGetInfo(&arr_desc, &arr_ext, &arr_flags, dst_arr) == cudaSuccess) {
            const size_t bits = static_cast<size_t>(arr_desc.x) + static_cast<size_t>(arr_desc.y)
                              + static_cast<size_t>(arr_desc.z) + static_cast<size_t>(arr_desc.w);
            if (bits > 0u && (bits % 8u) == 0u) {
                px_bytes = bits / 8u;
            }
        }
        const size_t row_bytes = static_cast<size_t>(width) * px_bytes;
        cerr = cudaMemcpy2DToArrayAsync(
            dst_arr,
            0,
            0,
            reinterpret_cast<const void*>(src_dev_ptr),
            row_bytes,
            row_bytes,
            static_cast<size_t>(height),
            cudaMemcpyDeviceToDevice,
            ctx_.stream()
        );
    }

    cudaError_t unmap_err = cudaGraphicsUnmapResources(1, &res, ctx_.stream());
    if (cerr != cudaSuccess) {
        out_error = std::string("cudaMemcpy2DToArrayAsync failed: ") + cudaGetErrorString(cerr);
        return false;
    }
    if (unmap_err != cudaSuccess) {
        out_error = std::string("cudaGraphicsUnmapResources(image) failed: ") + cudaGetErrorString(unmap_err);
        return false;
    }
    return true;
}

bool OptixInteropSession::map_gl_buffer(uint32_t gl_buf_id, uint64_t& out_ptr, size_t& out_bytes, std::string& out_error) {
    if (!ctx_.initialized()) {
        out_error = "OptixInteropSession not initialized";
        return false;
    }
    if (gl_buf_id == 0) {
        out_error = "Invalid GL buffer ID 0";
        return false;
    }

    auto it = gl_buffers_.find(gl_buf_id);
    if (it == gl_buffers_.end()) {
        GLBufferInteropSlot slot;
        slot.buf_id = gl_buf_id;
        cudaError_t cerr = cudaGraphicsGLRegisterBuffer(
            &slot.resource,
            static_cast<GLuint>(gl_buf_id),
            cudaGraphicsRegisterFlagsReadOnly
        );
        if (cerr != cudaSuccess) {
            out_error = std::string("cudaGraphicsGLRegisterBuffer failed: ") + cudaGetErrorString(cerr);
            return false;
        }
        it = gl_buffers_.emplace(gl_buf_id, slot).first;
    }

    GLBufferInteropSlot& slot = it->second;
    if (!slot.is_mapped) {
        cudaError_t cerr = cudaGraphicsMapResources(1, &slot.resource, ctx_.stream());
        if (cerr != cudaSuccess) {
            out_error = std::string("cudaGraphicsMapResources(buffer) failed: ") + cudaGetErrorString(cerr);
            return false;
        }
        void* dev_ptr = nullptr;
        size_t sz = 0;
        cerr = cudaGraphicsResourceGetMappedPointer(&dev_ptr, &sz, slot.resource);
        if (cerr != cudaSuccess) {
            cudaGraphicsUnmapResources(1, &slot.resource, ctx_.stream());
            out_error = std::string("cudaGraphicsResourceGetMappedPointer failed: ") + cudaGetErrorString(cerr);
            return false;
        }
        slot.mapped_ptr = reinterpret_cast<uint64_t>(dev_ptr);
        slot.mapped_bytes = sz;
        slot.is_mapped = true;
    }

    out_ptr = slot.mapped_ptr;
    out_bytes = slot.mapped_bytes;
    return true;
}

bool OptixInteropSession::unmap_gl_buffer(uint32_t gl_buf_id, std::string& out_error) {
    auto it = gl_buffers_.find(gl_buf_id);
    if (it == gl_buffers_.end() || !it->second.is_mapped) {
        return true;
    }
    cudaError_t cerr = cudaGraphicsUnmapResources(1, &it->second.resource, ctx_.stream());
    it->second.is_mapped = false;
    it->second.mapped_ptr = 0;
    it->second.mapped_bytes = 0;
    if (cerr != cudaSuccess) {
        out_error = std::string("cudaGraphicsUnmapResources(buffer) failed: ") + cudaGetErrorString(cerr);
        return false;
    }
    return true;
}

void OptixInteropSession::unregister_gl_buffer(uint32_t gl_buf_id) {
    auto it = gl_buffers_.find(gl_buf_id);
    if (it == gl_buffers_.end()) return;
    if (it->second.is_mapped && it->second.resource) {
        cudaGraphicsUnmapResources(1, &it->second.resource, ctx_.stream());
    }
    if (it->second.resource) {
        cudaGraphicsUnregisterResource(it->second.resource);
    }
    gl_buffers_.erase(it);
}

bool OptixInteropSession::launch_interop_smoke(
    const std::string& module_path,
    uint32_t color_tex_id,
    uint32_t albedo_tex_id,
    uint32_t gbuf_tex_id,
    uint32_t width,
    uint32_t height,
    const float* eye_pos3,
    const float* inv_view16,
    const float* inv_proj16,
    std::string& out_error
) {
    if (!ctx_.initialized()) {
        out_error = "OptixInteropSession not initialized";
        return false;
    }
    if (!ctx_.build_smoke_pipeline(module_path, out_error)) {
        return false;
    }
    if (!ensure_linear_aovs(width, height, out_error)) {
        return false;
    }
    if (color_tex_id && !register_gl_image("color", color_tex_id, width, height, out_error)) return false;
    if (albedo_tex_id && !register_gl_image("albedo", albedo_tex_id, width, height, out_error)) return false;
    if (gbuf_tex_id && !register_gl_image("gbuf", gbuf_tex_id, width, height, out_error)) return false;

    OptixLaunchParams lp = {};
    lp.color_out = reinterpret_cast<float4*>(d_color_);
    lp.albedo_out = reinterpret_cast<float4*>(d_albedo_);
    lp.normal_depth_out = reinterpret_cast<float4*>(d_normal_depth_);
    lp.width = width;
    lp.height = height;
    lp.sample_index = 0;
    lp.max_bounces = 1;
    lp.eye_pos = make_float4(eye_pos3[0], eye_pos3[1], eye_pos3[2], 0.0f);
    for (int r = 0; r < 4; ++r) {
        lp.inv_view[r] = make_float4(inv_view16[r * 4], inv_view16[r * 4 + 1], inv_view16[r * 4 + 2], inv_view16[r * 4 + 3]);
        lp.inv_proj[r] = make_float4(inv_proj16[r * 4], inv_proj16[r * 4 + 1], inv_proj16[r * 4 + 2], inv_proj16[r * 4 + 3]);
    }
    lp.traversable = 0;
    lp.sky_color = make_float4(0.45f, 0.65f, 1.0f, 1.0f);

    if (!ctx_.launch_smoke(lp, width, height, out_error)) {
        return false;
    }

    if (color_tex_id && !copy_linear_to_gl_image("color", static_cast<uint64_t>(d_color_), width, height, out_error)) return false;
    if (albedo_tex_id && !copy_linear_to_gl_image("albedo", static_cast<uint64_t>(d_albedo_), width, height, out_error)) return false;
    if (gbuf_tex_id && !copy_linear_to_gl_image("gbuf", static_cast<uint64_t>(d_normal_depth_), width, height, out_error)) return false;

    cudaError_t cerr = cudaStreamSynchronize(ctx_.stream());
    if (cerr != cudaSuccess) {
        out_error = std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(cerr);
        return false;
    }
    return true;
}

}  // namespace uc_optix
