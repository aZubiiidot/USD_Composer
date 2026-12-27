#include "optix_internal.hpp"
#include "utf8_path.hpp"

#include <optix_function_table_definition.h>
#include <optix_stack_size.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace uc_optix {

namespace {

template <typename T>
struct SbtRecord {
    alignas(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};

void optix_log_cb(unsigned int level, const char* tag, const char* message, void* /*cbdata*/) {
    if (level <= 3) {
        fprintf(stderr, "[OptiX][%u][%s]: %s\n", level, tag ? tag : "", message ? message : "");
    }
}

bool read_binary_file(const std::string& path, std::vector<char>& out_bytes) {
    std::ifstream ifs(uc_path::utf8_to_fs_path(path), std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    std::streamsize sz = ifs.tellg();
    if (sz <= 0) return false;
    ifs.seekg(0, std::ios::beg);
    out_bytes.resize(static_cast<size_t>(sz));
    return static_cast<bool>(ifs.read(out_bytes.data(), sz));
}

bool env_truthy(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    return v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y';
}

std::string sanitize_utf8_ascii(const char* s) {
    if (!s) return {};
    std::string out;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
        unsigned char c = *p;
        if (c == '\n' || c == '\r' || c == '\t' || (c >= 0x20 && c <= 0x7E)) {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('?');
        }
    }
    return out;
}

}  // namespace

OptixContextState::~OptixContextState() {
    destroy();
}

void OptixContextState::destroy_smoke_pipeline() {
    if (d_launch_params_) { cudaFree(reinterpret_cast<void*>(d_launch_params_)); d_launch_params_ = 0; }
    if (d_rg_record_) { cudaFree(reinterpret_cast<void*>(d_rg_record_)); d_rg_record_ = 0; }
    if (d_ms_record_) { cudaFree(reinterpret_cast<void*>(d_ms_record_)); d_ms_record_ = 0; }
    if (d_hg_record_) { cudaFree(reinterpret_cast<void*>(d_hg_record_)); d_hg_record_ = 0; }
    std::memset(&smoke_sbt_, 0, sizeof(smoke_sbt_));
    if (smoke_pipeline_) { optixPipelineDestroy(smoke_pipeline_); smoke_pipeline_ = nullptr; }
    if (pg_raygen_) { optixProgramGroupDestroy(pg_raygen_); pg_raygen_ = nullptr; }
    if (pg_miss_) { optixProgramGroupDestroy(pg_miss_); pg_miss_ = nullptr; }
    if (pg_hitgroup_) { optixProgramGroupDestroy(pg_hitgroup_); pg_hitgroup_ = nullptr; }
    if (smoke_module_) { optixModuleDestroy(smoke_module_); smoke_module_ = nullptr; }
    loaded_module_path_.clear();
}

void OptixContextState::destroy() {
    destroy_smoke_pipeline();
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    if (optix_ctx_) {
        optixDeviceContextDestroy(optix_ctx_);
        optix_ctx_ = nullptr;
    }
    cuda_device_ = -1;
    cu_ctx_ = nullptr;
}

bool OptixContextState::init_with_current_gl(bool debug_validation, std::string& out_error) {
    if (optix_ctx_ != nullptr) {
        return true;
    }

    // 1. Pair CUDA device directly with the active OpenGL context
    unsigned int gl_dev_count = 0;
    int gl_devs[4] = {-1, -1, -1, -1};
    cudaError_t cerr = cudaGLGetDevices(&gl_dev_count, gl_devs, 4, cudaGLDeviceListAll);
    if (cerr != cudaSuccess || gl_dev_count == 0 || gl_devs[0] < 0) {
        std::ostringstream oss;
        oss << "cudaGLGetDevices failed (" << cudaGetErrorString(cerr)
            << ", count=" << gl_dev_count << "). Active NVIDIA OpenGL context required.";
        out_error = oss.str();
        return false;
    }

    cuda_device_ = gl_devs[0];
    cerr = cudaSetDevice(cuda_device_);
    if (cerr != cudaSuccess) {
        out_error = std::string("cudaSetDevice failed: ") + cudaGetErrorString(cerr);
        return false;
    }
    // Ensure primary CUDA context is materialized cleanly on current thread
    cerr = cudaFree(nullptr);
    if (cerr != cudaSuccess) {
        out_error = std::string("cudaFree(0) context init failed: ") + cudaGetErrorString(cerr);
        return false;
    }

    cudaDeviceProp prop = {};
    if (cudaGetDeviceProperties(&prop, cuda_device_) == cudaSuccess) {
        device_name_ = prop.name;
    }
    cudaDriverGetVersion(&cuda_driver_ver_);
    cudaRuntimeGetVersion(&cuda_runtime_ver_);

    cerr = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    if (cerr != cudaSuccess) {
        out_error = std::string("cudaStreamCreateWithFlags failed: ") + cudaGetErrorString(cerr);
        return false;
    }

    // 2. Initialize OptiX function table & device context
    OptixResult ores = optixInit();
    if (ores != OPTIX_SUCCESS) {
        std::ostringstream oss;
        oss << "optixInit failed with code " << static_cast<int>(ores) << " (check nvoptix.dll / NVIDIA driver >= R590)";
        out_error = oss.str();
        destroy();
        return false;
    }

    CUresult cures = cuCtxGetCurrent(&cu_ctx_);
    if (cures != CUDA_SUCCESS || cu_ctx_ == nullptr) {
        cu_ctx_ = nullptr; // OptiX accepts nullptr to reuse current CUDA context
    }

    validation_enabled_ = debug_validation || env_truthy("USD_COMPOSER_OPTIX_DEBUG");

    OptixDeviceContextOptions opts = {};
    opts.logCallbackFunction = &optix_log_cb;
    opts.logCallbackData = nullptr;
    opts.logCallbackLevel = validation_enabled_ ? 4 : 3;
    opts.validationMode = validation_enabled_
        ? OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL
        : OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_OFF;

    ores = optixDeviceContextCreate(cu_ctx_, &opts, &optix_ctx_);
    if (ores != OPTIX_SUCCESS) {
        std::ostringstream oss;
        oss << "optixDeviceContextCreate failed: " << optixGetErrorName(ores)
            << " (" << optixGetErrorString(ores) << ")";
        out_error = oss.str();
        destroy();
        return false;
    }

    OptixResult c_en = optixDeviceContextSetCacheEnabled(optix_ctx_, 1);
    if (c_en != OPTIX_SUCCESS) {
        fprintf(stderr, "[OptiX][cache] optixDeviceContextSetCacheEnabled(1) failed: %s\n", optixGetErrorName(c_en));
    }
    std::string cache_loc;
#ifdef _WIN32
    wchar_t wbuf[32768] = {};
    DWORD wlen = GetEnvironmentVariableW(L"OPTIX_CACHE_PATH", wbuf, 32768);
    if (wlen > 0 && wlen < 32768) {
        cache_loc = uc_path::fs_path_to_utf8(std::wstring(wbuf, wlen));
    } else if (const char* cache_env = std::getenv("OPTIX_CACHE_PATH")) {
        cache_loc = cache_env;
    }
    if (cache_loc.empty()) {
        wchar_t lbuf[32768] = {};
        DWORD llen = GetEnvironmentVariableW(L"LOCALAPPDATA", lbuf, 32768);
        if (llen > 0 && llen < 32768) {
            std::filesystem::path p = std::filesystem::path(std::wstring(lbuf, llen)) / L"USDComposer" / L"optix_cache";
            std::error_code ec;
            std::filesystem::create_directories(p, ec);
            cache_loc = uc_path::fs_path_to_utf8(p.generic_wstring());
        }
    }
#else
    if (const char* cache_env = std::getenv("OPTIX_CACHE_PATH")) {
        cache_loc = cache_env;
    }
#endif
    cache_location_ = cache_loc;
    if (!cache_loc.empty()) {
        OptixResult c_loc = optixDeviceContextSetCacheLocation(optix_ctx_, cache_loc.c_str());
        if (c_loc != OPTIX_SUCCESS) {
            fprintf(stderr, "[OptiX][cache] optixDeviceContextSetCacheLocation('%s') failed: %s\n", cache_loc.c_str(), optixGetErrorName(c_loc));
        }
    }

    unsigned int ser = 0;
    if (optixDeviceContextGetProperty(
            optix_ctx_,
            OPTIX_DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING,
            &ser,
            sizeof(ser)) == OPTIX_SUCCESS) {
        ser_flags_ = ser;
    }

    return true;
}

bool OptixContextState::build_smoke_pipeline(const std::string& module_path, std::string& out_error) {
    if (!optix_ctx_) {
        out_error = "OptixDeviceContext is not initialized";
        return false;
    }
    if (smoke_pipeline_ && loaded_module_path_ == module_path) {
        return true;
    }
    destroy_smoke_pipeline();

    std::vector<char> ir_bytes;
    if (!read_binary_file(module_path, ir_bytes)) {
        out_error = "Failed to read OptiX-IR/PTX module file: " + module_path;
        return false;
    }

    OptixModuleCompileOptions mod_opts = {};
    mod_opts.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    mod_opts.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
    mod_opts.debugLevel = validation_enabled_ ? OPTIX_COMPILE_DEBUG_LEVEL_MODERATE : OPTIX_COMPILE_DEBUG_LEVEL_NONE;

    OptixPipelineCompileOptions pipe_opts = {};
    pipe_opts.usesMotionBlur = 0;
    pipe_opts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY;
    pipe_opts.numPayloadValues = 2;
    pipe_opts.numAttributeValues = 2;
    pipe_opts.exceptionFlags = validation_enabled_ ? OPTIX_EXCEPTION_FLAG_STACK_OVERFLOW : OPTIX_EXCEPTION_FLAG_NONE;
    pipe_opts.pipelineLaunchParamsVariableName = "params";
    pipe_opts.pipelineLaunchParamsSizeInBytes = sizeof(OptixLaunchParams);
    pipe_opts.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

    char log_buf[4096] = {};
    size_t log_sz = sizeof(log_buf);
    OptixResult ores = optixModuleCreate(
        optix_ctx_,
        &mod_opts,
        &pipe_opts,
        ir_bytes.data(),
        ir_bytes.size(),
        log_buf,
        &log_sz,
        &smoke_module_
    );
    if (ores != OPTIX_SUCCESS && module_path.size() > 8 && module_path.ends_with(".optixir")) {
        std::string ptx_cand = module_path.substr(0, module_path.size() - 8) + ".ptx";
        std::vector<char> ptx_bytes;
        if (read_binary_file(ptx_cand, ptx_bytes)) {
            std::memset(log_buf, 0, sizeof(log_buf));
            log_sz = sizeof(log_buf);
            ores = optixModuleCreate(
                optix_ctx_,
                &mod_opts,
                &pipe_opts,
                ptx_bytes.data(),
                ptx_bytes.size(),
                log_buf,
                &log_sz,
                &smoke_module_
            );
        }
    }
    if (ores != OPTIX_SUCCESS) {
        std::ostringstream oss;
        oss << "optixModuleCreate failed: " << optixGetErrorName(ores) << " | " << sanitize_utf8_ascii(log_buf);
        out_error = oss.str();
        destroy_smoke_pipeline();
        return false;
    }

    OptixProgramGroupOptions pg_opts = {};
    OptixProgramGroupDesc rg_desc = {};
    rg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    rg_desc.raygen.module = smoke_module_;
    rg_desc.raygen.entryFunctionName = "__raygen__smoke_rg";
    log_sz = sizeof(log_buf);
    ores = optixProgramGroupCreate(optix_ctx_, &rg_desc, 1, &pg_opts, log_buf, &log_sz, &pg_raygen_);
    if (ores != OPTIX_SUCCESS) {
        out_error = std::string("optixProgramGroupCreate(raygen) failed: ") + optixGetErrorName(ores);
        destroy_smoke_pipeline();
        return false;
    }

    OptixProgramGroupDesc ms_desc = {};
    ms_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    ms_desc.miss.module = smoke_module_;
    ms_desc.miss.entryFunctionName = "__miss__smoke_ms";
    log_sz = sizeof(log_buf);
    ores = optixProgramGroupCreate(optix_ctx_, &ms_desc, 1, &pg_opts, log_buf, &log_sz, &pg_miss_);
    if (ores != OPTIX_SUCCESS) {
        out_error = std::string("optixProgramGroupCreate(miss) failed: ") + optixGetErrorName(ores);
        destroy_smoke_pipeline();
        return false;
    }

    OptixProgramGroupDesc hg_desc = {};
    hg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg_desc.hitgroup.moduleCH = smoke_module_;
    hg_desc.hitgroup.entryFunctionNameCH = "__closesthit__smoke_ch";
    log_sz = sizeof(log_buf);
    ores = optixProgramGroupCreate(optix_ctx_, &hg_desc, 1, &pg_opts, log_buf, &log_sz, &pg_hitgroup_);
    if (ores != OPTIX_SUCCESS) {
        out_error = std::string("optixProgramGroupCreate(hitgroup) failed: ") + optixGetErrorName(ores);
        destroy_smoke_pipeline();
        return false;
    }

    OptixProgramGroup pgs[3] = {pg_raygen_, pg_miss_, pg_hitgroup_};
    OptixPipelineLinkOptions link_opts = {};
    link_opts.maxTraceDepth = 2;
    log_sz = sizeof(log_buf);
    ores = optixPipelineCreate(
        optix_ctx_,
        &pipe_opts,
        &link_opts,
        pgs,
        3,
        log_buf,
        &log_sz,
        &smoke_pipeline_
    );
    if (ores != OPTIX_SUCCESS) {
        out_error = std::string("optixPipelineCreate failed: ") + optixGetErrorName(ores) + " | " + log_buf;
        destroy_smoke_pipeline();
        return false;
    }

    OptixStackSizes stack_sizes = {};
    for (int i = 0; i < 3; ++i) {
        optixUtilAccumulateStackSizes(pgs[i], &stack_sizes, smoke_pipeline_);
    }
    uint32_t dc_trav = 0, dc_state = 0, cont = 0;
    optixUtilComputeStackSizes(&stack_sizes, link_opts.maxTraceDepth, 0, 0, &dc_trav, &dc_state, &cont);
    optixPipelineSetStackSize(smoke_pipeline_, dc_trav, dc_state, cont, 1);

    // Build SBT
    SbtRecord<RayGenSbtData> rg_sbt = {};
    optixSbtRecordPackHeader(pg_raygen_, &rg_sbt);
    SbtRecord<MissSbtData> ms_sbt = {};
    optixSbtRecordPackHeader(pg_miss_, &ms_sbt);
    SbtRecord<HitGroupSbtData> hg_sbt = {};
    optixSbtRecordPackHeader(pg_hitgroup_, &hg_sbt);

    void* p_rg = nullptr; void* p_ms = nullptr; void* p_hg = nullptr; void* p_lp = nullptr;
    if (cudaMalloc(&p_rg, sizeof(rg_sbt)) != cudaSuccess
        || cudaMalloc(&p_ms, sizeof(ms_sbt)) != cudaSuccess
        || cudaMalloc(&p_hg, sizeof(hg_sbt)) != cudaSuccess
        || cudaMalloc(&p_lp, sizeof(OptixLaunchParams)) != cudaSuccess) {
        if (p_rg) cudaFree(p_rg);
        if (p_ms) cudaFree(p_ms);
        if (p_hg) cudaFree(p_hg);
        if (p_lp) cudaFree(p_lp);
        out_error = "cudaMalloc failed for smoke SBT / launch params";
        destroy_smoke_pipeline();
        return false;
    }
    d_rg_record_ = reinterpret_cast<CUdeviceptr>(p_rg);
    d_ms_record_ = reinterpret_cast<CUdeviceptr>(p_ms);
    d_hg_record_ = reinterpret_cast<CUdeviceptr>(p_hg);
    d_launch_params_ = reinterpret_cast<CUdeviceptr>(p_lp);

    cudaMemcpy(p_rg, &rg_sbt, sizeof(rg_sbt), cudaMemcpyHostToDevice);
    cudaMemcpy(p_ms, &ms_sbt, sizeof(ms_sbt), cudaMemcpyHostToDevice);
    cudaMemcpy(p_hg, &hg_sbt, sizeof(hg_sbt), cudaMemcpyHostToDevice);

    smoke_sbt_.raygenRecord = d_rg_record_;
    smoke_sbt_.missRecordBase = d_ms_record_;
    smoke_sbt_.missRecordStrideInBytes = sizeof(ms_sbt);
    smoke_sbt_.missRecordCount = 1;
    smoke_sbt_.hitgroupRecordBase = d_hg_record_;
    smoke_sbt_.hitgroupRecordStrideInBytes = sizeof(hg_sbt);
    smoke_sbt_.hitgroupRecordCount = 1;

    loaded_module_path_ = module_path;
    return true;
}

bool OptixContextState::launch_smoke(
    const OptixLaunchParams& host_params,
    uint32_t width,
    uint32_t height,
    std::string& out_error
) {
    if (!smoke_pipeline_ || !d_launch_params_) {
        out_error = "OptiX smoke pipeline not compiled";
        return false;
    }
    cudaError_t cerr = cudaMemcpyAsync(
        reinterpret_cast<void*>(d_launch_params_),
        &host_params,
        sizeof(OptixLaunchParams),
        cudaMemcpyHostToDevice,
        stream_
    );
    if (cerr != cudaSuccess) {
        out_error = std::string("cudaMemcpyAsync(launch_params) failed: ") + cudaGetErrorString(cerr);
        return false;
    }
    OptixResult ores = optixLaunch(
        smoke_pipeline_,
        stream_,
        d_launch_params_,
        sizeof(OptixLaunchParams),
        &smoke_sbt_,
        width,
        height,
        1
    );
    if (ores != OPTIX_SUCCESS) {
        out_error = std::string("optixLaunch failed: ") + optixGetErrorName(ores);
        return false;
    }
    return true;
}

}  // namespace uc_optix
