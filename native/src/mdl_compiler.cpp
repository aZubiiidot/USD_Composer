#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "mdl_compiler.hpp"
#include "utf8_path.hpp"

#include <mi/mdl_sdk.h>
#ifdef UC_HAS_USD_MDL
#include <usdMdl/initialize.h>
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#ifdef UC_HAS_OPTIX
#include <cuda_runtime.h>
#endif

namespace fs = std::filesystem;

namespace uc_mdl {

namespace {

std::string norm_path_str(const std::string& p) {
    if (p.empty()) return {};
    std::error_code ec;
    fs::path in_p = uc_path::utf8_to_fs_path(p);
    fs::path fp = fs::weakly_canonical(in_p, ec);
    return uc_path::fs_path_to_utf8((ec ? in_p.lexically_normal() : fp).generic_wstring());
}

inline uint64_t fnv1a_64(const std::string& s) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ull;
    }
    return h;
}

inline void fnv1a_128(const std::string& s, uint64_t& h1, uint64_t& h2) {
    h1 = 14695981039346656037ull;
    h2 = 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < s.size(); ++i) {
        const uint64_t c = static_cast<unsigned char>(s[i]);
        h1 ^= c;
        h1 *= 1099511628211ull;
        h2 ^= c + (i * 1315423911ull);
        h2 *= 1099511628211ull;
        h2 = (h2 << 13) | (h2 >> 51);
    }
}

std::string hash_to_hex128(const std::string& s) {
    uint64_t a = 0, b = 0;
    fnv1a_128(s, a, b);
    std::ostringstream os;
    os << std::hex;
    os.width(16);
    os.fill('0');
    os << a;
    os.width(16);
    os.fill('0');
    os << b;
    return os.str();
}

struct ArgFieldDesc {
    std::string name;
    uint32_t offset = 0;
    uint32_t byte_size = 0;
    int32_t value_kind = 0;
    int32_t atomic_kind = 0;
    uint32_t vec_len = 1;
};

static std::string get_env_utf8(const char* name) {
#ifdef _WIN32
    if (!name || !*name) return {};
    std::wstring wname(name, name + std::strlen(name));
    wchar_t buf[32768] = {};
    DWORD len = GetEnvironmentVariableW(wname.c_str(), buf, 32768);
    if (len > 0 && len < 32768) {
        return uc_path::fs_path_to_utf8(std::wstring(buf, len));
    }
#endif
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

static std::pair<uint64_t, uint64_t> stat_file_sig(const std::string& p) {
    if (p.empty()) return {0u, 0u};
    std::error_code ec;
    fs::path fp = uc_path::utf8_to_fs_path(p);
    if (!fs::is_regular_file(fp, ec)) return {0u, 0u};
    uint64_t fsz = static_cast<uint64_t>(fs::file_size(fp, ec));
    if (ec) fsz = 0u;
    auto ft = fs::last_write_time(fp, ec);
    uint64_t mtime = ec ? 0u : static_cast<uint64_t>(ft.time_since_epoch().count());
    return {mtime, fsz};
}

static fs::path resolve_mdl_ptx_cache_dir(const std::string& hint_dir) {
    std::string env_dir = get_env_utf8("USD_COMPOSER_MDL_PTX_CACHE_DIR");
    if (!env_dir.empty()) {
        std::string low = env_dir;
        for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (low == "off" || low == "0" || low == "none" || low == "disabled") {
            return {};
        }
        return uc_path::utf8_to_fs_path(env_dir);
    }
    auto find_repo = [](fs::path base) -> fs::path {
        for (int i = 0; i < 6 && !base.empty(); ++i) {
            std::error_code ec;
            if (fs::is_directory(base / "usd_composer" / "renderer", ec)) {
                return base / "shader_cache" / "mdl_ptx";
            }
            fs::path p = base.parent_path();
            if (p == base) break;
            base = p;
        }
        return {};
    };
    std::string self_d = uc_path::module_dir_utf8(reinterpret_cast<const void*>(&resolve_mdl_ptx_cache_dir));
    if (!self_d.empty()) {
        fs::path cand = find_repo(uc_path::utf8_to_fs_path(self_d));
        if (!cand.empty()) return cand;
    }
    if (!hint_dir.empty()) {
        fs::path cand = find_repo(uc_path::utf8_to_fs_path(hint_dir));
        if (!cand.empty()) return cand;
    }
    std::error_code ec;
    fs::path cand = find_repo(fs::current_path(ec));
    if (!cand.empty()) return cand;
    std::string local_app = get_env_utf8("LOCALAPPDATA");
    if (!local_app.empty()) {
        return uc_path::utf8_to_fs_path(local_app) / "USDComposer" / "shader_cache" / "mdl_ptx";
    }
    return {};
}

class BinWriter {
public:
    std::vector<uint8_t> buf;
    template <typename T>
    void write_pod(const T& v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }
    void write_str(const std::string& s) {
        uint32_t n = static_cast<uint32_t>(s.size());
        write_pod(n);
        if (n > 0) buf.insert(buf.end(), s.data(), s.data() + n);
    }
    void write_u8_vec(const std::vector<uint8_t>& v) {
        uint32_t n = static_cast<uint32_t>(v.size());
        write_pod(n);
        if (n > 0) buf.insert(buf.end(), v.begin(), v.end());
    }
    void write_f32_vec(const std::vector<float>& v) {
        uint32_t n = static_cast<uint32_t>(v.size());
        write_pod(n);
        if (n > 0) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
            buf.insert(buf.end(), p, p + static_cast<size_t>(n) * sizeof(float));
        }
    }
    void write_i32_vec(const std::vector<int32_t>& v) {
        uint32_t n = static_cast<uint32_t>(v.size());
        write_pod(n);
        if (n > 0) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
            buf.insert(buf.end(), p, p + static_cast<size_t>(n) * sizeof(int32_t));
        }
    }
};

class BinReader {
public:
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    bool read_bytes(void* dst, size_t n) {
        if (n > size - pos) return false;
        if (n > 0) std::memcpy(dst, data + pos, n);
        pos += n;
        return true;
    }
    template <typename T>
    bool read_pod(T& out) {
        return read_bytes(&out, sizeof(T));
    }
    bool read_str(std::string& out, uint32_t max_len = 64u * 1024u * 1024u) {
        uint32_t n = 0;
        if (!read_pod(n) || n > max_len || n > size - pos) return false;
        out.assign(reinterpret_cast<const char*>(data + pos), n);
        pos += n;
        return true;
    }
    bool read_u8_vec(std::vector<uint8_t>& out, uint32_t max_len = 64u * 1024u * 1024u) {
        uint32_t n = 0;
        if (!read_pod(n) || n > max_len || n > size - pos) return false;
        out.assign(data + pos, data + pos + n);
        pos += n;
        return true;
    }
    bool read_f32_vec(std::vector<float>& out, uint32_t max_cnt = 16u * 1024u * 1024u) {
        uint32_t n = 0;
        if (!read_pod(n) || n > max_cnt) return false;
        size_t bytes = static_cast<size_t>(n) * sizeof(float);
        if (bytes > size - pos) return false;
        out.resize(n);
        if (bytes > 0) std::memcpy(out.data(), data + pos, bytes);
        pos += bytes;
        return true;
    }
    bool read_i32_vec(std::vector<int32_t>& out, uint32_t max_cnt = 16u * 1024u * 1024u) {
        uint32_t n = 0;
        if (!read_pod(n) || n > max_cnt) return false;
        size_t bytes = static_cast<size_t>(n) * sizeof(int32_t);
        if (bytes > size - pos) return false;
        out.resize(n);
        if (bytes > 0) std::memcpy(out.data(), data + pos, bytes);
        pos += bytes;
        return true;
    }
};

static bool write_mdl_ptx_cache(
    const fs::path& cache_file,
    const std::string& full_key,
    const MdlPtxCompileResult& res,
    const std::vector<std::vector<ArgFieldDesc>>& slot_fields
) {
    if (res.ptx_code.empty()) return false;
    std::error_code ec;
    fs::create_directories(cache_file.parent_path(), ec);
    if (ec) return false;

    BinWriter w;
    const char magic[8] = {'U', 'C', 'P', 'T', 'X', '0', '0', '1'};
    w.buf.insert(w.buf.end(), magic, magic + 8);
    uint32_t ver = 1u;
    w.write_pod(ver);
    w.write_str(full_key);
    w.write_str(res.ptx_code);
    w.write_str(res.ro_segment_name);
    w.write_u8_vec(res.ro_data);

    uint32_t n_callables = static_cast<uint32_t>(res.callable_names.size());
    w.write_pod(n_callables);
    for (const auto& cn : res.callable_names) w.write_str(cn);

    uint32_t n_tex = static_cast<uint32_t>(res.textures.size());
    w.write_pod(n_tex);
    for (const auto& t : res.textures) {
        w.write_pod(t.index);
        w.write_str(t.db_name);
        w.write_str(t.image_file);
        w.write_pod(t.shape);
        w.write_pod(t.gamma);
        uint8_t uvt = t.is_uvtile ? 1u : 0u;
        w.write_pod(uvt);
        uint32_t n_uv = static_cast<uint32_t>(t.uvtile_files.size());
        w.write_pod(n_uv);
        for (const auto& uf : t.uvtile_files) w.write_str(uf);
        w.write_i32_vec(t.uvtile_u);
        w.write_i32_vec(t.uvtile_v);
        w.write_pod(t.df_rx);
        w.write_pod(t.df_ry);
        w.write_pod(t.df_rz);
        w.write_pod(t.df_channels);
        w.write_str(t.df_pixel_type);
        w.write_f32_vec(t.df_data);
    }

    uint32_t n_lp = static_cast<uint32_t>(res.light_profiles.size());
    w.write_pod(n_lp);
    for (const auto& lp : res.light_profiles) {
        w.write_pod(lp.index);
        uint8_t vld = lp.valid ? 1u : 0u;
        w.write_pod(vld);
        w.write_str(lp.db_name);
        w.write_pod(lp.res_theta);
        w.write_pod(lp.res_phi);
        w.write_pod(lp.theta_start);
        w.write_pod(lp.phi_start);
        w.write_pod(lp.theta_delta);
        w.write_pod(lp.phi_delta);
        w.write_pod(lp.candela_multiplier);
        w.write_pod(lp.total_power);
        w.write_f32_vec(lp.eval_data);
        w.write_f32_vec(lp.cdf_data);
    }

    uint32_t n_bm = static_cast<uint32_t>(res.bsdf_measurements.size());
    w.write_pod(n_bm);
    for (const auto& bm : res.bsdf_measurements) {
        w.write_pod(bm.index);
        w.write_str(bm.db_name);
        for (int p = 0; p < 2; ++p) {
            const auto& pt = bm.parts[p];
            uint8_t hd = pt.has_data ? 1u : 0u;
            w.write_pod(hd);
            w.write_pod(pt.res_theta);
            w.write_pod(pt.res_phi);
            w.write_pod(pt.num_channels);
            w.write_pod(pt.max_albedo);
            w.write_f32_vec(pt.eval_data);
            w.write_f32_vec(pt.sample_data);
            w.write_f32_vec(pt.albedo_data);
        }
    }

    uint32_t n_slots = static_cast<uint32_t>(res.slots.size());
    w.write_pod(n_slots);
    for (size_t si = 0; si < res.slots.size(); ++si) {
        const auto& s = res.slots[si];
        w.write_str(s.base_fname);
        uint8_t flags = (s.has_bsdf ? 1u : 0u)
            | (s.has_bsdf_aux ? 2u : 0u)
            | (s.has_emission_edf ? 4u : 0u)
            | (s.has_emission_intensity_expr ? 8u : 0u)
            | (s.emission_intensity_is_const ? 16u : 0u)
            | (s.has_cutout_expr ? 32u : 0u)
            | (s.cutout_is_const ? 64u : 0u)
            | (s.cutout_uv0_only ? 128u : 0u);
        w.write_pod(flags);
        uint8_t tw = s.thin_walled ? 1u : 0u;
        w.write_pod(tw);
        w.write_pod(s.emission_intensity_const[0]);
        w.write_pod(s.emission_intensity_const[1]);
        w.write_pod(s.emission_intensity_const[2]);
        w.write_pod(s.cutout_const);
        w.write_pod(s.cutout_tex_idx);
        w.write_pod(s.cutout_tex_chan);
        w.write_pod(s.bsdf_func_index);
        w.write_pod(s.bsdf_aux_func_index);
        w.write_pod(s.edf_func_index);
        w.write_pod(s.emission_intensity_func_index);
        w.write_pod(s.cutout_func_index);
        w.write_pod(s.ro_segment_offset);
        w.write_u8_vec(s.initial_arg_block);

        const auto& flds = (si < slot_fields.size()) ? slot_fields[si] : std::vector<ArgFieldDesc>{};
        uint32_t nf = static_cast<uint32_t>(flds.size());
        w.write_pod(nf);
        for (const auto& fd : flds) {
            w.write_str(fd.name);
            w.write_pod(fd.offset);
            w.write_pod(fd.byte_size);
            w.write_pod(fd.value_kind);
            w.write_pod(fd.atomic_kind);
            w.write_pod(fd.vec_len);
        }
    }

    const char tail_magic[8] = {'U', 'C', 'P', 'T', 'X', 'E', 'N', 'D'};
    w.buf.insert(w.buf.end(), tail_magic, tail_magic + 8);

#ifdef _WIN32
    const DWORD pid = GetCurrentProcessId();
#else
    const uint32_t pid = 0;
#endif
    fs::path tmp_file = cache_file;
    tmp_file += L"." + std::to_wstring(pid) + L".tmp";
    {
        std::ofstream ofs(tmp_file, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return false;
        ofs.write(reinterpret_cast<const char*>(w.buf.data()), static_cast<std::streamsize>(w.buf.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            fs::remove(tmp_file, ec);
            return false;
        }
    }
#ifdef _WIN32
    if (!MoveFileExW(tmp_file.c_str(), cache_file.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        fs::remove(tmp_file, ec);
        return false;
    }
#else
    fs::rename(tmp_file, cache_file, ec);
    if (ec) {
        fs::remove(tmp_file, ec);
        return false;
    }
#endif
    return true;
}

static bool read_mdl_ptx_cache(
    const fs::path& cache_file,
    const std::string& expected_full_key,
    MdlPtxCompileResult& out,
    std::vector<std::vector<ArgFieldDesc>>& out_slot_fields
) {
    out = MdlPtxCompileResult{};
    out_slot_fields.clear();
    std::error_code ec;
    if (!fs::is_regular_file(cache_file, ec)) return false;
    const uint64_t fsz = static_cast<uint64_t>(fs::file_size(cache_file, ec));
    if (ec || fsz < 32u || fsz > 256ull * 1024ull * 1024ull) return false;

    std::vector<uint8_t> bytes(static_cast<size_t>(fsz));
    {
        std::ifstream ifs(cache_file, std::ios::binary);
        if (!ifs.is_open()) return false;
        if (!ifs.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(fsz))) return false;
    }

    BinReader r{bytes.data(), bytes.size(), 0};
    char magic[8] = {};
    uint32_t ver = 0;
    std::string stored_key;
    if (!r.read_bytes(magic, 8) || std::memcmp(magic, "UCPTX001", 8) != 0) return false;
    if (!r.read_pod(ver) || ver != 1u) return false;
    if (!r.read_str(stored_key, 8u * 1024u * 1024u) || stored_key != expected_full_key) return false;
    if (!r.read_str(out.ptx_code) || out.ptx_code.empty()) return false;
    if (!r.read_str(out.ro_segment_name, 65536u)) return false;
    if (!r.read_u8_vec(out.ro_data)) return false;

    uint32_t n_callables = 0;
    if (!r.read_pod(n_callables) || n_callables > 262144u) return false;
    out.callable_names.resize(n_callables);
    for (uint32_t i = 0; i < n_callables; ++i) {
        if (!r.read_str(out.callable_names[i], 65536u)) return false;
    }

    uint32_t n_tex = 0;
    if (!r.read_pod(n_tex) || n_tex > 131072u) return false;
    out.textures.resize(n_tex);
    for (uint32_t i = 0; i < n_tex; ++i) {
        auto& t = out.textures[i];
        uint8_t uvt = 0;
        uint32_t n_uv = 0;
        if (!r.read_pod(t.index) || !r.read_str(t.db_name, 65536u) || !r.read_str(t.image_file, 65536u)
            || !r.read_pod(t.shape) || !r.read_pod(t.gamma) || !r.read_pod(uvt) || !r.read_pod(n_uv)
            || n_uv > 4096u) {
            return false;
        }
        t.is_uvtile = (uvt != 0u);
        t.uvtile_files.resize(n_uv);
        for (uint32_t u = 0; u < n_uv; ++u) {
            if (!r.read_str(t.uvtile_files[u], 65536u)) return false;
        }
        if (!r.read_i32_vec(t.uvtile_u, 4096u) || !r.read_i32_vec(t.uvtile_v, 4096u)) return false;
        if (!r.read_pod(t.df_rx) || !r.read_pod(t.df_ry) || !r.read_pod(t.df_rz)
            || !r.read_pod(t.df_channels) || !r.read_str(t.df_pixel_type, 256u)
            || !r.read_f32_vec(t.df_data)) {
            return false;
        }
    }

    uint32_t n_lp = 0;
    if (!r.read_pod(n_lp) || n_lp > 65536u) return false;
    out.light_profiles.resize(n_lp);
    for (uint32_t i = 0; i < n_lp; ++i) {
        auto& lp = out.light_profiles[i];
        uint8_t vld = 0;
        if (!r.read_pod(lp.index) || !r.read_pod(vld) || !r.read_str(lp.db_name, 65536u)
            || !r.read_pod(lp.res_theta) || !r.read_pod(lp.res_phi)
            || !r.read_pod(lp.theta_start) || !r.read_pod(lp.phi_start)
            || !r.read_pod(lp.theta_delta) || !r.read_pod(lp.phi_delta)
            || !r.read_pod(lp.candela_multiplier) || !r.read_pod(lp.total_power)
            || !r.read_f32_vec(lp.eval_data) || !r.read_f32_vec(lp.cdf_data)) {
            return false;
        }
        lp.valid = (vld != 0u);
    }

    uint32_t n_bm = 0;
    if (!r.read_pod(n_bm) || n_bm > 65536u) return false;
    out.bsdf_measurements.resize(n_bm);
    for (uint32_t i = 0; i < n_bm; ++i) {
        auto& bm = out.bsdf_measurements[i];
        if (!r.read_pod(bm.index) || !r.read_str(bm.db_name, 65536u)) return false;
        for (int p = 0; p < 2; ++p) {
            auto& pt = bm.parts[p];
            uint8_t hd = 0;
            if (!r.read_pod(hd) || !r.read_pod(pt.res_theta) || !r.read_pod(pt.res_phi)
                || !r.read_pod(pt.num_channels) || !r.read_pod(pt.max_albedo)
                || !r.read_f32_vec(pt.eval_data) || !r.read_f32_vec(pt.sample_data) || !r.read_f32_vec(pt.albedo_data)) {
                return false;
            }
            pt.has_data = (hd != 0u);
        }
    }

    uint32_t n_slots = 0;
    if (!r.read_pod(n_slots) || n_slots > 65536u) return false;
    out.slots.resize(n_slots);
    out_slot_fields.resize(n_slots);
    for (uint32_t si = 0; si < n_slots; ++si) {
        auto& s = out.slots[si];
        uint8_t flags = 0, tw = 0;
        if (!r.read_str(s.base_fname, 65536u) || !r.read_pod(flags) || !r.read_pod(tw)
            || !r.read_pod(s.emission_intensity_const[0]) || !r.read_pod(s.emission_intensity_const[1])
            || !r.read_pod(s.emission_intensity_const[2]) || !r.read_pod(s.cutout_const)
            || !r.read_pod(s.cutout_tex_idx) || !r.read_pod(s.cutout_tex_chan)
            || !r.read_pod(s.bsdf_func_index) || !r.read_pod(s.bsdf_aux_func_index)
            || !r.read_pod(s.edf_func_index) || !r.read_pod(s.emission_intensity_func_index)
            || !r.read_pod(s.cutout_func_index) || !r.read_pod(s.ro_segment_offset)
            || !r.read_u8_vec(s.initial_arg_block)) {
            return false;
        }
        s.has_bsdf = ((flags & 1u) != 0u);
        s.has_bsdf_aux = ((flags & 2u) != 0u);
        s.has_emission_edf = ((flags & 4u) != 0u);
        s.has_emission_intensity_expr = ((flags & 8u) != 0u);
        s.emission_intensity_is_const = ((flags & 16u) != 0u);
        s.has_cutout_expr = ((flags & 32u) != 0u);
        s.cutout_is_const = ((flags & 64u) != 0u);
        s.cutout_uv0_only = ((flags & 128u) != 0u);
        s.thin_walled = (tw != 0u);

        uint32_t nf = 0;
        if (!r.read_pod(nf) || nf > 65536u) return false;
        out_slot_fields[si].resize(nf);
        for (uint32_t fi = 0; fi < nf; ++fi) {
            auto& fd = out_slot_fields[si][fi];
            if (!r.read_str(fd.name, 65536u) || !r.read_pod(fd.offset) || !r.read_pod(fd.byte_size)
                || !r.read_pod(fd.value_kind) || !r.read_pod(fd.atomic_kind) || !r.read_pod(fd.vec_len)) {
                return false;
            }
        }
    }

    char tail_magic[8] = {};
    if (!r.read_bytes(tail_magic, 8) || std::memcmp(tail_magic, "UCPTXEND", 8) != 0 || r.pos != r.size) {
        return false;
    }
    return true;
}

std::string find_self_dir() {
    return uc_path::module_dir_utf8(reinterpret_cast<const void*>(&find_self_dir));
}

std::string find_mtlx_mdl_dir(const std::string& hint_dir) {
    auto is_valid_mtlx_mdl = [](const fs::path& p) -> bool {
        std::error_code ec;
        return !p.empty() && fs::is_directory(p, ec) && fs::is_directory(p / "materialx", ec);
    };
    auto probe_base = [&](const fs::path& base) -> std::string {
        if (base.empty()) return {};
        const fs::path cands[] = {
            base / "libraries" / "mdl",
            base / "third_party" / "OpenUSD-SDK" / "libraries" / "mdl",
            base.parent_path() / "libraries" / "mdl",
            base.parent_path() / "third_party" / "OpenUSD-SDK" / "libraries" / "mdl",
            base.parent_path().parent_path() / "third_party" / "OpenUSD-SDK" / "libraries" / "mdl",
            base.parent_path().parent_path().parent_path() / "third_party" / "OpenUSD-SDK" / "libraries" / "mdl",
        };
        for (const auto& c : cands) {
            if (is_valid_mtlx_mdl(c)) {
                return norm_path_str(uc_path::fs_path_to_utf8(c));
            }
        }
        return {};
    };
    if (!hint_dir.empty()) {
        std::string r = probe_base(uc_path::utf8_to_fs_path(hint_dir));
        if (!r.empty()) return r;
    }
    std::string self_d = find_self_dir();
    if (!self_d.empty()) {
        std::string r = probe_base(uc_path::utf8_to_fs_path(self_d));
        if (!r.empty()) return r;
    }
    std::error_code ec;
    fs::path cwd = fs::current_path(ec);
    if (!ec) {
        std::string r = probe_base(cwd);
        if (!r.empty()) return r;
    }
    return {};
}

// Rewrites default `texture_2d("path", tex::gamma_*)` in top-level string-module
// parameters to `texture_2d()` (required by load_module_from_string) and collects
// those paths + gammas so create_function_call binds them via IImage::reset_file.
std::string extract_and_strip_string_module_textures(
    const std::string& src,
    std::unordered_map<std::string, MdlParamOverride>& out_tex_defaults
) {
    static const std::regex pat(
        R"RE((uniform\s+texture_2d\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*)texture_2d\s*\(\s*"([^"]*)"\s*(?:,\s*([^)]*))?\))RE"
    );
    std::string out;
    out.reserve(src.size());
    std::sregex_iterator it(src.begin(), src.end(), pat);
    std::sregex_iterator end;
    size_t last_pos = 0;
    for (; it != end; ++it) {
        const auto& m = *it;
        out.append(src, last_pos, static_cast<size_t>(m.position()) - last_pos);
        out.append(m[1].str());
        out.append("texture_2d()");
        const std::string pname = m[2].str();
        std::string fpath = m[3].str();
        const std::string gamma_str = m.size() > 4 ? m[4].str() : "";
        if (!pname.empty() && !fpath.empty() && out_tex_defaults.find(pname) == out_tex_defaults.end()) {
            // Unescape `\\` in MDL string literals to `/`
            std::string clean_path;
            clean_path.reserve(fpath.size());
            for (size_t i = 0; i < fpath.size(); ++i) {
                if (fpath[i] == '\\' && i + 1 < fpath.size() && fpath[i + 1] == '\\') {
                    clean_path.push_back('/');
                    ++i;
                } else if (fpath[i] == '\\') {
                    clean_path.push_back('/');
                } else {
                    clean_path.push_back(fpath[i]);
                }
            }
            MdlParamOverride ov;
            ov.kind = MdlParamOverride::K_TEXTURE;
            ov.s = clean_path;
            if (gamma_str.find("gamma_srgb") != std::string::npos) {
                ov.gamma = 2.2f;
            } else if (gamma_str.find("gamma_linear") != std::string::npos) {
                ov.gamma = 1.0f;
            } else {
                ov.gamma = 0.0f;
            }
            out_tex_defaults.emplace(pname, std::move(ov));
        }
        last_pos = static_cast<size_t>(m.position() + m.length());
    }
    out.append(src, last_pos, src.size() - last_pos);
    return out;
}

class MdlSilenceLogger : public mi::base::Interface_implement<mi::base::ILogger> {
public:
    void message(
        mi::base::Message_severity /*level*/,
        const char* /*module_category*/,
        const mi::base::Message_details& /*details*/,
        const char* /*message*/) override {
        // Intentional no-op so MDL SDK internal info spam never pollutes stdout/stderr
    }
};

std::string context_errors_string(const mi::neuraylib::IMdl_execution_context* ctx) {
    if (!ctx) return {};
    std::ostringstream oss;
    for (mi::Size i = 0, n = ctx->get_messages_count(); i < n; ++i) {
        mi::base::Handle<const mi::neuraylib::IMessage> msg(ctx->get_message(i));
        if (!msg) continue;
        if (msg->get_severity() <= mi::base::MESSAGE_SEVERITY_ERROR) {
            if (oss.tellp() > 0) oss << "; ";
            oss << (msg->get_string() ? msg->get_string() : "unknown error");
        }
    }
    return oss.str();
}

mi::base::Handle<const mi::neuraylib::IExpression> deref_temp(
    const mi::neuraylib::ICompiled_material* cm,
    const mi::neuraylib::IExpression* expr
) {
    mi::base::Handle<const mi::neuraylib::IExpression> cur(mi::base::make_handle_dup(expr));
    while (cur && cm && cur->get_kind() == mi::neuraylib::IExpression::EK_TEMPORARY) {
        mi::base::Handle<const mi::neuraylib::IExpression_temporary> tre(
            cur->get_interface<mi::neuraylib::IExpression_temporary>());
        if (!tre) break;
        mi::base::Handle<const mi::neuraylib::IExpression> inner(
            cm->get_temporary(tre->get_index()));
        if (!inner) break;
        cur = inner;
    }
    return cur;
}

bool read_constant_float(const mi::neuraylib::ICompiled_material* cm, const mi::neuraylib::IExpression* expr, float& out_v) {
    mi::base::Handle<const mi::neuraylib::IExpression> e = deref_temp(cm, expr);
    if (!e || e->get_kind() != mi::neuraylib::IExpression::EK_CONSTANT) return false;
    mi::base::Handle<const mi::neuraylib::IExpression_constant> ce(
        e->get_interface<mi::neuraylib::IExpression_constant>());
    mi::base::Handle<const mi::neuraylib::IValue> val(ce ? ce->get_value() : nullptr);
    if (!val) return false;
    if (val->get_kind() == mi::neuraylib::IValue::VK_FLOAT) {
        mi::base::Handle<const mi::neuraylib::IValue_float> vf(val->get_interface<mi::neuraylib::IValue_float>());
        out_v = vf->get_value();
        return true;
    }
    if (val->get_kind() == mi::neuraylib::IValue::VK_INT) {
        mi::base::Handle<const mi::neuraylib::IValue_int> vi(val->get_interface<mi::neuraylib::IValue_int>());
        out_v = static_cast<float>(vi->get_value());
        return true;
    }
    return false;
}

bool read_constant_color(const mi::neuraylib::ICompiled_material* cm, const mi::neuraylib::IExpression* expr, float out_rgb[3]) {
    mi::base::Handle<const mi::neuraylib::IExpression> e = deref_temp(cm, expr);
    if (!e || e->get_kind() != mi::neuraylib::IExpression::EK_CONSTANT) return false;
    mi::base::Handle<const mi::neuraylib::IExpression_constant> ce(
        e->get_interface<mi::neuraylib::IExpression_constant>());
    mi::base::Handle<const mi::neuraylib::IValue> val(ce ? ce->get_value() : nullptr);
    if (!val) return false;
    if (val->get_kind() == mi::neuraylib::IValue::VK_COLOR) {
        mi::base::Handle<const mi::neuraylib::IValue_color> vc(val->get_interface<mi::neuraylib::IValue_color>());
        for (mi::Size k = 0; k < 3 && k < vc->get_size(); ++k) {
            mi::base::Handle<const mi::neuraylib::IValue_float> ch(vc->get_value(k));
            out_rgb[k] = ch ? ch->get_value() : 0.0f;
        }
        return true;
    }
    if (val->get_kind() == mi::neuraylib::IValue::VK_VECTOR) {
        mi::base::Handle<const mi::neuraylib::IValue_vector> vv(val->get_interface<mi::neuraylib::IValue_vector>());
        for (mi::Size k = 0; k < 3 && k < vv->get_size(); ++k) {
            mi::base::Handle<const mi::neuraylib::IValue_float> ch(vv->get_value<mi::neuraylib::IValue_float>(k));
            out_rgb[k] = ch ? ch->get_value() : 0.0f;
        }
        return true;
    }
    return false;
}

bool read_constant_bool(const mi::neuraylib::ICompiled_material* cm, const mi::neuraylib::IExpression* expr, bool& out_b) {
    mi::base::Handle<const mi::neuraylib::IExpression> e = deref_temp(cm, expr);
    if (!e || e->get_kind() != mi::neuraylib::IExpression::EK_CONSTANT) return false;
    mi::base::Handle<const mi::neuraylib::IExpression_constant> ce(
        e->get_interface<mi::neuraylib::IExpression_constant>());
    mi::base::Handle<const mi::neuraylib::IValue> val(ce ? ce->get_value() : nullptr);
    if (val && val->get_kind() == mi::neuraylib::IValue::VK_BOOL) {
        mi::base::Handle<const mi::neuraylib::IValue_bool> vb(val->get_interface<mi::neuraylib::IValue_bool>());
        out_b = vb->get_value();
        return true;
    }
    return false;
}

bool read_constant_int_or_enum(const mi::neuraylib::ICompiled_material* cm, const mi::neuraylib::IExpression* expr, int32_t& out_i) {
    mi::base::Handle<const mi::neuraylib::IExpression> e = deref_temp(cm, expr);
    if (!e || e->get_kind() != mi::neuraylib::IExpression::EK_CONSTANT) return false;
    mi::base::Handle<const mi::neuraylib::IExpression_constant> ce(
        e->get_interface<mi::neuraylib::IExpression_constant>());
    mi::base::Handle<const mi::neuraylib::IValue> val(ce ? ce->get_value() : nullptr);
    if (!val) return false;
    if (val->get_kind() == mi::neuraylib::IValue::VK_INT) {
        mi::base::Handle<const mi::neuraylib::IValue_int> vi(val->get_interface<mi::neuraylib::IValue_int>());
        out_i = vi->get_value();
        return true;
    }
    if (val->get_kind() == mi::neuraylib::IValue::VK_ENUM) {
        mi::base::Handle<const mi::neuraylib::IValue_enum> ve(val->get_interface<mi::neuraylib::IValue_enum>());
        out_i = ve->get_value();
        return true;
    }
    return false;
}

bool is_cutout_uv0_only(
    mi::neuraylib::ITransaction* tx,
    const mi::neuraylib::ICompiled_material* cm,
    const mi::neuraylib::IExpression* expr,
    int depth = 0
) {
    if (!expr || depth > 24) return false;
    mi::base::Handle<const mi::neuraylib::IExpression> e = deref_temp(cm, expr);
    if (!e) return true;
    const auto kind = e->get_kind();
    if (kind == mi::neuraylib::IExpression::EK_CONSTANT || kind == mi::neuraylib::IExpression::EK_PARAMETER) {
        return true;
    }
    if (kind != mi::neuraylib::IExpression::EK_DIRECT_CALL) {
        return false;
    }
    mi::base::Handle<const mi::neuraylib::IExpression_direct_call> dc(
        e->get_interface<mi::neuraylib::IExpression_direct_call>());
    if (!dc) return false;
    mi::base::Handle<const mi::neuraylib::IFunction_definition> fdef(
        tx ? tx->access<mi::neuraylib::IFunction_definition>(dc->get_definition()) : nullptr);
    if (!fdef) return false;
    const auto sem = fdef->get_semantic();
    mi::base::Handle<const mi::neuraylib::IExpression_list> args(dc->get_arguments());
    if (sem >= mi::neuraylib::IFunction_definition::DS_INTRINSIC_STATE_FIRST
        && sem <= mi::neuraylib::IFunction_definition::DS_INTRINSIC_STATE_LAST) {
        if (sem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_STATE_TEXTURE_COORDINATE) {
            mi::base::Handle<const mi::neuraylib::IExpression> idx_e(args ? args->get_expression(mi::Size(0)) : nullptr);
            int32_t tc_idx = -1;
            if (!read_constant_int_or_enum(cm, idx_e.get(), tc_idx) || tc_idx != 0) {
                return false;
            }
        } else if (sem != mi::neuraylib::IFunction_definition::DS_INTRINSIC_STATE_OBJECT_ID) {
            return false;
        }
    }
    if (args) {
        for (mi::Size i = 0, n = args->get_size(); i < n; ++i) {
            mi::base::Handle<const mi::neuraylib::IExpression> sub(args->get_expression(i));
            if (!is_cutout_uv0_only(tx, cm, sub.get(), depth + 1)) return false;
        }
    }
    return true;
}

bool is_texcoord0_call(
    mi::neuraylib::ITransaction* tx,
    const mi::neuraylib::ICompiled_material* cm,
    const mi::neuraylib::IExpression* expr
) {
    mi::base::Handle<const mi::neuraylib::IExpression> e = deref_temp(cm, expr);
    if (!e || e->get_kind() != mi::neuraylib::IExpression::EK_DIRECT_CALL) return false;
    mi::base::Handle<const mi::neuraylib::IExpression_direct_call> dc(
        e->get_interface<mi::neuraylib::IExpression_direct_call>());
    mi::base::Handle<const mi::neuraylib::IFunction_definition> fdef(
        (dc && tx) ? tx->access<mi::neuraylib::IFunction_definition>(dc->get_definition()) : nullptr);
    if (!fdef || fdef->get_semantic() != mi::neuraylib::IFunction_definition::DS_INTRINSIC_STATE_TEXTURE_COORDINATE) {
        return false;
    }
    mi::base::Handle<const mi::neuraylib::IExpression_list> args(dc->get_arguments());
    int32_t tc_idx = -1;
    mi::base::Handle<const mi::neuraylib::IExpression> idx_e(args ? args->get_expression(mi::Size(0)) : nullptr);
    return read_constant_int_or_enum(cm, idx_e.get(), tc_idx) && tc_idx == 0;
}

bool is_field_on_expr(
    mi::neuraylib::ITransaction* tx,
    const mi::neuraylib::ICompiled_material* cm,
    const mi::neuraylib::IExpression* expr,
    char expected_comp,
    mi::base::Handle<const mi::neuraylib::IExpression>& out_base
) {
    mi::base::Handle<const mi::neuraylib::IExpression> e = deref_temp(cm, expr);
    if (!e || e->get_kind() != mi::neuraylib::IExpression::EK_DIRECT_CALL) return false;
    mi::base::Handle<const mi::neuraylib::IExpression_direct_call> dc(
        e->get_interface<mi::neuraylib::IExpression_direct_call>());
    mi::base::Handle<const mi::neuraylib::IFunction_definition> fdef(
        (dc && tx) ? tx->access<mi::neuraylib::IFunction_definition>(dc->get_definition()) : nullptr);
    if (!fdef || fdef->get_semantic() != mi::neuraylib::IFunction_definition::DS_INTRINSIC_DAG_FIELD_ACCESS) {
        return false;
    }
    const char* mname = fdef->get_mdl_name();
    if (!mname || !mname[0]) return false;
    const size_t len = std::strlen(mname);
    const char last_ch = mname[len - 1];
    if (last_ch != expected_comp) return false;
    if (len >= 2 && mname[len - 2] != '.') return false;
    mi::base::Handle<const mi::neuraylib::IExpression_list> args(dc->get_arguments());
    if (!args || args->get_size() < 1) return false;
    out_base = mi::base::make_handle_dup(args->get_expression(mi::Size(0)));
    return static_cast<bool>(out_base);
}

bool is_uv0_float2_expr(
    mi::neuraylib::ITransaction* tx,
    const mi::neuraylib::ICompiled_material* cm,
    const mi::neuraylib::IExpression* expr
) {
    mi::base::Handle<const mi::neuraylib::IExpression> e = deref_temp(cm, expr);
    if (!e || e->get_kind() != mi::neuraylib::IExpression::EK_DIRECT_CALL) return false;
    mi::base::Handle<const mi::neuraylib::IExpression_direct_call> dc(
        e->get_interface<mi::neuraylib::IExpression_direct_call>());
    mi::base::Handle<const mi::neuraylib::IFunction_definition> fdef(
        (dc && tx) ? tx->access<mi::neuraylib::IFunction_definition>(dc->get_definition()) : nullptr);
    if (!fdef) return false;
    const char* mname = fdef->get_mdl_name();
    mi::base::Handle<const mi::neuraylib::IExpression_list> args(dc->get_arguments());
    if (!mname || !args) return false;
    if (std::strcmp(mname, "float2(float3)") == 0 && args->get_size() == 1) {
        mi::base::Handle<const mi::neuraylib::IExpression> a0(args->get_expression(mi::Size(0)));
        return is_texcoord0_call(tx, cm, a0.get());
    }
    if (std::strcmp(mname, "float2(float,float)") == 0 && args->get_size() == 2) {
        mi::base::Handle<const mi::neuraylib::IExpression> bx, by;
        mi::base::Handle<const mi::neuraylib::IExpression> a0(args->get_expression(mi::Size(0)));
        mi::base::Handle<const mi::neuraylib::IExpression> a1(args->get_expression(mi::Size(1)));
        if (is_field_on_expr(tx, cm, a0.get(), 'x', bx) && is_field_on_expr(tx, cm, a1.get(), 'y', by)) {
            return is_texcoord0_call(tx, cm, bx.get()) && is_texcoord0_call(tx, cm, by.get());
        }
    }
    return false;
}

bool is_const_unit_crop_vec2(const mi::neuraylib::ICompiled_material* cm, const mi::neuraylib::IExpression* expr) {
    mi::base::Handle<const mi::neuraylib::IExpression> e = deref_temp(cm, expr);
    if (!e || e->get_kind() != mi::neuraylib::IExpression::EK_CONSTANT) return false;
    mi::base::Handle<const mi::neuraylib::IExpression_constant> ce(
        e->get_interface<mi::neuraylib::IExpression_constant>());
    mi::base::Handle<const mi::neuraylib::IValue> val(ce ? ce->get_value() : nullptr);
    if (!val || val->get_kind() != mi::neuraylib::IValue::VK_VECTOR) return false;
    mi::base::Handle<const mi::neuraylib::IValue_vector> vv(val->get_interface<mi::neuraylib::IValue_vector>());
    if (!vv || vv->get_size() != 2) return false;
    mi::base::Handle<const mi::neuraylib::IValue_float> f0(vv->get_value<mi::neuraylib::IValue_float>(0));
    mi::base::Handle<const mi::neuraylib::IValue_float> f1(vv->get_value<mi::neuraylib::IValue_float>(1));
    if (!f0 || !f1) return false;
    return std::fabs(f0->get_value() - 0.0f) < 1e-5f && std::fabs(f1->get_value() - 1.0f) < 1e-5f;
}

bool try_extract_pure_2d_cutout_tex(
    mi::neuraylib::ITransaction* tx,
    const mi::neuraylib::ICompiled_material* cm,
    const mi::neuraylib::IExpression* expr,
    mi::base::Handle<const mi::neuraylib::IValue_resource>& out_tex_res,
    int32_t& out_chan
) {
    if (!tx || !cm || !expr) return false;
    mi::base::Handle<const mi::neuraylib::IExpression> cur = deref_temp(cm, expr);
    int32_t chan = 0;

    // Unwrap optional vector/color scalar component selector (e.g. .x / .w / .r / .a)
    if (cur && cur->get_kind() == mi::neuraylib::IExpression::EK_DIRECT_CALL) {
        mi::base::Handle<const mi::neuraylib::IExpression_direct_call> dc(
            cur->get_interface<mi::neuraylib::IExpression_direct_call>());
        mi::base::Handle<const mi::neuraylib::IFunction_definition> fdef(
            dc ? tx->access<mi::neuraylib::IFunction_definition>(dc->get_definition()) : nullptr);
        if (fdef && fdef->get_semantic() == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DAG_FIELD_ACCESS) {
            const char* mname = fdef->get_mdl_name();
            mi::base::Handle<const mi::neuraylib::IExpression_list> args(dc->get_arguments());
            if (mname && mname[0] && args && args->get_size() == 1) {
                const char last_ch = mname[std::strlen(mname) - 1];
                if (last_ch == 'x' || last_ch == 'r') chan = 0;
                else if (last_ch == 'y' || last_ch == 'g') chan = 1;
                else if (last_ch == 'z' || last_ch == 'b') chan = 2;
                else if (last_ch == 'w' || last_ch == 'a') chan = 3;
                else return false;
                cur = deref_temp(cm, args->get_expression(mi::Size(0)));
            }
        }
    }

    if (!cur || cur->get_kind() != mi::neuraylib::IExpression::EK_DIRECT_CALL) return false;
    mi::base::Handle<const mi::neuraylib::IExpression_direct_call> dc(
        cur->get_interface<mi::neuraylib::IExpression_direct_call>());
    mi::base::Handle<const mi::neuraylib::IFunction_definition> fdef(
        dc ? tx->access<mi::neuraylib::IFunction_definition>(dc->get_definition()) : nullptr);
    if (!fdef) return false;
    const auto sem = fdef->get_semantic();
    if (sem != mi::neuraylib::IFunction_definition::DS_INTRINSIC_TEX_LOOKUP_FLOAT
        && sem != mi::neuraylib::IFunction_definition::DS_INTRINSIC_TEX_LOOKUP_FLOAT4
        && sem != mi::neuraylib::IFunction_definition::DS_INTRINSIC_TEX_LOOKUP_COLOR) {
        return false;
    }
    mi::base::Handle<const mi::neuraylib::IExpression_list> args(dc->get_arguments());
    if (!args || args->get_size() < 2) return false;

    // Resolve texture resource (constant or immutable texture parameter)
    mi::base::Handle<const mi::neuraylib::IExpression> tex_e = deref_temp(cm, args->get_expression(mi::Size(0)));
    mi::base::Handle<const mi::neuraylib::IValue> tex_val;
    if (tex_e && tex_e->get_kind() == mi::neuraylib::IExpression::EK_CONSTANT) {
        mi::base::Handle<const mi::neuraylib::IExpression_constant> ce(
            tex_e->get_interface<mi::neuraylib::IExpression_constant>());
        if (ce) tex_val = mi::base::make_handle_dup(ce->get_value());
    } else if (tex_e && tex_e->get_kind() == mi::neuraylib::IExpression::EK_PARAMETER) {
        mi::base::Handle<const mi::neuraylib::IExpression_parameter> pe(
            tex_e->get_interface<mi::neuraylib::IExpression_parameter>());
        if (pe) tex_val = mi::base::make_handle_dup(cm->get_argument(pe->get_index()));
    }
    if (!tex_val || tex_val->get_kind() != mi::neuraylib::IValue::VK_TEXTURE) return false;
    mi::base::Handle<const mi::neuraylib::IValue_resource> vr(
        tex_val->get_interface<mi::neuraylib::IValue_resource>());
    if (!vr) return false;
    const char* tdb = vr->get_value();
    if (!tdb || !tdb[0]) return false;
    mi::base::Handle<const mi::neuraylib::ITexture> t(tx->access<mi::neuraylib::ITexture>(tdb));
    const char* iname = t ? t->get_image() : nullptr;
    mi::base::Handle<const mi::neuraylib::IImage> im((iname && iname[0]) ? tx->access<mi::neuraylib::IImage>(iname) : nullptr);
    if (!im || im->is_uvtile()) return false;

    // Require direct UV0 coordinate, default repeat wrap modes, and [0, 1] crops
    mi::base::Handle<const mi::neuraylib::IExpression> coord_e(args->get_expression(mi::Size(1)));
    if (!is_uv0_float2_expr(tx, cm, coord_e.get())) return false;
    if (args->get_size() >= 3) {
        int32_t wu = -1;
        if (!read_constant_int_or_enum(cm, args->get_expression(mi::Size(2)), wu) || wu != 0) return false;
    }
    if (args->get_size() >= 4) {
        int32_t wv = -1;
        if (!read_constant_int_or_enum(cm, args->get_expression(mi::Size(3)), wv) || wv != 0) return false;
    }
    if (args->get_size() >= 5 && !is_const_unit_crop_vec2(cm, args->get_expression(mi::Size(4)))) return false;
    if (args->get_size() >= 6 && !is_const_unit_crop_vec2(cm, args->get_expression(mi::Size(5)))) return false;

    out_tex_res = vr;
    out_chan = chan;
    return true;
}

class UcTargetResourceCallback : public mi::base::Interface_implement<mi::neuraylib::ITarget_resource_callback> {
public:
    UcTargetResourceCallback(
        mi::neuraylib::ITransaction* tx,
        const mi::neuraylib::ITarget_code* tc
    ) : tx_(tx), tc_(tc) {}

    mi::Uint32 get_resource_index(mi::neuraylib::IValue_resource const* resource) override {
        if (!tc_ || !tx_ || !resource) return 0u;
        return tc_->get_known_resource_index(tx_, resource);
    }

    mi::Uint32 get_string_index(mi::neuraylib::IValue_string const* /*s*/) override {
        return 0u;
    }

private:
    mi::neuraylib::ITransaction* tx_ = nullptr;
    const mi::neuraylib::ITarget_code* tc_ = nullptr;
};

bool is_live_updatable_value_kind(mi::neuraylib::IValue::Kind k) {
    return k == mi::neuraylib::IValue::VK_FLOAT
        || k == mi::neuraylib::IValue::VK_DOUBLE
        || k == mi::neuraylib::IValue::VK_INT
        || k == mi::neuraylib::IValue::VK_BOOL
        || k == mi::neuraylib::IValue::VK_COLOR
        || k == mi::neuraylib::IValue::VK_VECTOR;
}

mi::base::Handle<mi::neuraylib::IValue> create_scalar_or_vec_value(
    mi::neuraylib::IValue_factory* vf,
    const mi::neuraylib::IType* pt,
    const MdlParamOverride& ov
) {
    if (!vf || !pt) return {};
    mi::base::Handle<const mi::neuraylib::IType> base_pt(pt->skip_all_type_aliases());
    if (!base_pt) return {};
    if (ov.kind == MdlParamOverride::K_STRING || ov.kind == MdlParamOverride::K_TEXTURE) return {};
    const auto pk = base_pt->get_kind();
    if (pk == mi::neuraylib::IType::TK_FLOAT) {
        return mi::base::make_handle<mi::neuraylib::IValue>(vf->create_float(ov.f[0]));
    }
    if (pk == mi::neuraylib::IType::TK_DOUBLE) {
        return mi::base::make_handle<mi::neuraylib::IValue>(vf->create_double(static_cast<mi::Float64>(ov.f[0])));
    }
    if (pk == mi::neuraylib::IType::TK_BOOL) {
        bool bv = (ov.kind == MdlParamOverride::K_BOOL) ? ov.b : (ov.kind == MdlParamOverride::K_INT ? (ov.i != 0) : (ov.f[0] != 0.0f));
        return mi::base::make_handle<mi::neuraylib::IValue>(vf->create_bool(bv));
    }
    if (pk == mi::neuraylib::IType::TK_INT) {
        mi::Sint32 iv = (ov.kind == MdlParamOverride::K_INT) ? ov.i : (ov.kind == MdlParamOverride::K_BOOL ? (ov.b ? 1 : 0) : static_cast<mi::Sint32>(std::lround(ov.f[0])));
        return mi::base::make_handle<mi::neuraylib::IValue>(vf->create_int(iv));
    }
    if (pk == mi::neuraylib::IType::TK_COLOR) {
        return mi::base::make_handle<mi::neuraylib::IValue>(vf->create_color(ov.f[0], ov.f[1], ov.f[2]));
    }
    if (pk == mi::neuraylib::IType::TK_VECTOR) {
        mi::base::Handle<const mi::neuraylib::IType_vector> vt(base_pt->get_interface<mi::neuraylib::IType_vector>());
        mi::base::Handle<mi::neuraylib::IValue_vector> vv(vt ? vf->create_vector(vt.get()) : nullptr);
        if (!vv) return {};
        mi::base::Handle<const mi::neuraylib::IType_atomic> et(vt->get_element_type());
        const auto ek = et ? et->get_kind() : mi::neuraylib::IType::TK_FLOAT;
        const mi::Size n = vv->get_size();
        for (mi::Size k = 0; k < n; ++k) {
            float fv = (k < 4u) ? ov.f[k] : 0.0f;
            mi::base::Handle<mi::neuraylib::IValue> efv;
            if (ek == mi::neuraylib::IType::TK_INT) {
                efv = vf->create_int(static_cast<mi::Sint32>(std::lround(fv)));
            } else if (ek == mi::neuraylib::IType::TK_BOOL) {
                efv = vf->create_bool(fv != 0.0f);
            } else if (ek == mi::neuraylib::IType::TK_DOUBLE) {
                efv = vf->create_double(static_cast<mi::Float64>(fv));
            } else {
                efv = vf->create_float(fv);
            }
            if (!efv) return {};
            vv->set_value(k, efv.get());
        }
        return mi::base::make_handle<mi::neuraylib::IValue>(vv->get_interface<mi::neuraylib::IValue>());
    }
    return {};
}

// Walks an expression subtree to check if it strictly wraps a single file texture lookup, returning its resolved filename.
void collect_direct_texture_files(
    mi::neuraylib::ITransaction* tx,
    const mi::neuraylib::ICompiled_material* cm,
    const mi::neuraylib::IExpression* expr,
    std::vector<std::string>& out_files
) {
    mi::base::Handle<const mi::neuraylib::IExpression> e = deref_temp(cm, expr);
    if (!e) return;
    if (e->get_kind() == mi::neuraylib::IExpression::EK_CONSTANT) {
        mi::base::Handle<const mi::neuraylib::IExpression_constant> ce(
            e->get_interface<mi::neuraylib::IExpression_constant>());
        mi::base::Handle<const mi::neuraylib::IValue> val(ce ? ce->get_value() : nullptr);
        if (val && val->get_kind() == mi::neuraylib::IValue::VK_TEXTURE) {
            mi::base::Handle<const mi::neuraylib::IValue_texture> vt(
                val->get_interface<mi::neuraylib::IValue_texture>());
            const char* db_tex = vt ? vt->get_value() : nullptr;
            if (db_tex && db_tex[0]) {
                mi::base::Handle<const mi::neuraylib::ITexture> tex(
                    tx->access<mi::neuraylib::ITexture>(db_tex));
                const char* img_name = tex ? tex->get_image() : nullptr;
                if (img_name && img_name[0]) {
                    mi::base::Handle<const mi::neuraylib::IImage> img(
                        tx->access<mi::neuraylib::IImage>(img_name));
                    const char* fn = img ? img->get_filename(0, 0) : nullptr;
                    if (fn && fn[0]) {
                        out_files.push_back(norm_path_str(fn));
                    }
                }
            }
        }
        return;
    }
            if (e->get_kind() == mi::neuraylib::IExpression::EK_DIRECT_CALL) {
        mi::base::Handle<const mi::neuraylib::IExpression_direct_call> dc(
            e->get_interface<mi::neuraylib::IExpression_direct_call>());
        mi::base::Handle<const mi::neuraylib::IExpression_list> args(dc ? dc->get_arguments() : nullptr);
        if (!args) return;
        for (mi::Size i = 0, n = args->get_size(); i < n; ++i) {
            mi::base::Handle<const mi::neuraylib::IExpression> sub(args->get_expression(i));
            collect_direct_texture_files(tx, cm, sub.get(), out_files);
        }
    }
}

void append_mdl_texture_value_file(
    mi::neuraylib::ITransaction* tx,
    const mi::neuraylib::IValue* val,
    std::vector<std::string>& out_files
) {
    if (!tx || !val || val->get_kind() != mi::neuraylib::IValue::VK_TEXTURE) return;
    mi::base::Handle<const mi::neuraylib::IValue_resource> vr(
        val->get_interface<mi::neuraylib::IValue_resource>());
    const char* tname = vr ? vr->get_value() : nullptr;
    if (!tname || !tname[0]) return;
    mi::base::Handle<const mi::neuraylib::ITexture> t(tx->access<mi::neuraylib::ITexture>(tname));
    const char* iname = t ? t->get_image() : nullptr;
    if (!iname || !iname[0]) return;
    mi::base::Handle<const mi::neuraylib::IImage> im(tx->access<mi::neuraylib::IImage>(iname));
    if (!im) return;
    if (im->is_uvtile()) {
        for (mi::Size fi = 0, fn_cnt = im->get_frame_length(0); fi < fn_cnt; ++fi) {
            const char* fn = im->get_filename(0, fi);
            if (fn && fn[0]) {
                std::string nfs = norm_path_str(fn);
                if (std::find(out_files.begin(), out_files.end(), nfs) == out_files.end()) {
                    out_files.push_back(std::move(nfs));
                }
            }
        }
        return;
    }
    const char* fn = im->get_filename(0, 0);
    if (fn && fn[0]) {
        std::string nfs = norm_path_str(fn);
        if (std::find(out_files.begin(), out_files.end(), nfs) == out_files.end()) {
            out_files.push_back(std::move(nfs));
        }
    }
}

void collect_compiled_material_resource_files(
    mi::neuraylib::ITransaction* tx,
    const mi::neuraylib::ICompiled_material* cm_ptr,
    std::vector<std::string>& out_files
) {
    if (!tx || !cm_ptr) return;
    for (mi::Size ri = 0, rn = cm_ptr->get_resources_count(); ri < rn; ++ri) {
        mi::base::Handle<const mi::neuraylib::IValue_resource> vr(cm_ptr->get_resource(ri));
        append_mdl_texture_value_file(tx, vr.get(), out_files);
    }
    // CLASS_COMPILATION keeps overridden texture arguments in parameter slots rather than resources_count
    for (mi::Size pi = 0, pn = cm_ptr->get_parameter_count(); pi < pn; ++pi) {
        mi::base::Handle<const mi::neuraylib::IValue> arg_val(cm_ptr->get_argument(pi));
        append_mdl_texture_value_file(tx, arg_val.get(), out_files);
    }
}

uint8_t float_to_u8(float x) {
    float c = std::min(1.0f, std::max(0.0f, x));
    return static_cast<uint8_t>(std::lround(c * 255.0f));
}

uint8_t lin_to_srgb_u8(float x) {
    float c = std::min(1.0f, std::max(0.0f, x));
    float s = (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    return float_to_u8(s);
}

bool bake_subpath(
    mi::neuraylib::ITransaction* tx,
    mi::neuraylib::IFactory* data_factory,
    mi::neuraylib::IMdl_distiller_api* distiller,
    mi::neuraylib::IImage_api* image_api,
    const mi::neuraylib::ICompiled_material* distilled,
    const std::string& path,
    uint32_t res,
    bool srgb_encode,
    bool is_normal_vec,
    float out_const_vec[3],
    float& out_const_scalar,
    std::string& out_single_tex_file,
    BakedMap2D& out_bake
) {
    if (path.empty() || !data_factory || !distilled || !distiller || !image_api) return false;
    mi::base::Handle<const mi::neuraylib::IExpression> sub(distilled->lookup_sub_expression(path.c_str()));
    if (!sub) return false;

    std::vector<std::string> texs;
    collect_direct_texture_files(tx, distilled, sub.get(), texs);

    mi::base::Handle<const mi::neuraylib::IBaker> baker(
        distiller->create_baker(distilled, path.c_str(), mi::neuraylib::BAKE_ON_CPU));
    if (!baker) return false;

    const char* ptype = baker->get_pixel_type();
    const char* tname = baker->get_type_name();
    if (!ptype || !tname) return false;

    mi::base::Handle<mi::IData> cdata(data_factory->create<mi::IData>(tname));
    if (!cdata) return false;

    const bool is_float_scalar = (std::strcmp(tname, "Float32") == 0);
    const bool is_color = (std::strcmp(tname, "Color") == 0);
    const bool is_float3 = (std::strcmp(tname, "Float32<3>") == 0);
    const bool is_bool = (std::strcmp(tname, "Boolean") == 0);

    // Always try constant detection via small dummy or full canvas
    uint32_t bw = std::max<uint32_t>(res, 32u);
    uint32_t bh = bw;
    // Fast constant-only probe when uniform
    if (baker->is_uniform()) {
        if (baker->bake_constant(cdata.get(), 1) == 0) {
            if (is_float_scalar) {
                mi::base::Handle<mi::IFloat32> f(cdata->get_interface<mi::IFloat32>());
                out_const_scalar = f ? f->get_value<mi::Float32>() : out_const_scalar;
            } else if (is_color) {
                mi::base::Handle<mi::IColor> c(cdata->get_interface<mi::IColor>());
                if (c) {
                    mi::Color_struct cs;
                    c->get_value(cs);
                    out_const_vec[0] = cs.r; out_const_vec[1] = cs.g; out_const_vec[2] = cs.b;
                    out_const_scalar = (cs.r + cs.g + cs.b) / 3.0f;
                }
            } else if (is_float3) {
                mi::base::Handle<mi::IFloat32_3> v(cdata->get_interface<mi::IFloat32_3>());
                if (v) {
                    mi::Float32_3_struct vs;
                    v->get_value(vs);
                    out_const_vec[0] = vs.x; out_const_vec[1] = vs.y; out_const_vec[2] = vs.z;
                }
            } else if (is_bool) {
                mi::base::Handle<mi::IBoolean> b(cdata->get_interface<mi::IBoolean>());
                out_const_scalar = (b && b->get_value<bool>()) ? 1.0f : 0.0f;
            }
            return true;
        }
    }

    // If varying: check if this sub-expression references a single direct texture file and isn't normal-blended
    // We still also bake procedural/complex graphs to pixels so shaders don't miss anything!
    const char* canvas_ptype = is_float_scalar ? "Float32" : "Rgb_fp";
    if (std::strcmp(ptype, "Float32<3>") == 0) canvas_ptype = "Float32<3>";
    mi::base::Handle<mi::neuraylib::ICanvas> canvas(
        image_api->create_canvas(canvas_ptype, bw, bh, 1, false, 1.0f));
    if (!canvas) return false;

    bool is_const = false;
    if (baker->bake_texture_with_constant_detection(canvas.get(), cdata.get(), is_const, 1) != 0) {
        return false;
    }

    if (is_const) {
        if (is_float_scalar) {
            mi::base::Handle<mi::IFloat32> f(cdata->get_interface<mi::IFloat32>());
            if (f) out_const_scalar = f->get_value<mi::Float32>();
        } else if (is_color) {
            mi::base::Handle<mi::IColor> c(cdata->get_interface<mi::IColor>());
            if (c) {
                mi::Color_struct cs;
                c->get_value(cs);
                out_const_vec[0] = cs.r; out_const_vec[1] = cs.g; out_const_vec[2] = cs.b;
            }
        } else if (is_float3) {
            mi::base::Handle<mi::IFloat32_3> v(cdata->get_interface<mi::IFloat32_3>());
            if (v) {
                mi::Float32_3_struct vs;
                v->get_value(vs);
                out_const_vec[0] = vs.x; out_const_vec[1] = vs.y; out_const_vec[2] = vs.z;
            }
        }
        return true;
    }

    if (texs.size() == 1 && !texs[0].empty()) {
        out_single_tex_file = texs[0];
    }

    mi::base::Handle<const mi::neuraylib::ITile> tile(canvas->get_tile(0));
    if (!tile) return false;
    const float* raw = static_cast<const float*>(tile->get_data());
    if (!raw) return false;

    // MDL canvas row 0 is lower-left (v = 0), matching OpenGL / CUDA convention!
    out_bake.width = bw;
    out_bake.height = bh;
    if (std::strcmp(canvas_ptype, "Float32") == 0) {
        out_bake.channels = 1u;
        out_bake.pixels.resize(static_cast<size_t>(bw) * bh);
        double sum = 0.0;
        for (size_t idx = 0; idx < static_cast<size_t>(bw) * bh; ++idx) {
            float v = raw[idx];
            sum += v;
            out_bake.pixels[idx] = float_to_u8(v);
        }
        out_const_scalar = static_cast<float>(sum / static_cast<double>(static_cast<size_t>(bw) * bh));
    } else {
        out_bake.channels = 4u;
        out_bake.pixels.resize(static_cast<size_t>(bw) * bh * 4u);
        double sr = 0.0, sg = 0.0, sb = 0.0;
        for (size_t idx = 0; idx < static_cast<size_t>(bw) * bh; ++idx) {
            float r = raw[idx * 3u + 0u];
            float g = raw[idx * 3u + 1u];
            float b = raw[idx * 3u + 2u];
            if (is_normal_vec) {
                // Distilled geometry.normal is world/tangent space vector; map [-1,1] -> [0,1] if unit
                r = r * 0.5f + 0.5f;
                g = g * 0.5f + 0.5f;
                b = b * 0.5f + 0.5f;
            }
            sr += r; sg += g; sb += b;
            out_bake.pixels[idx * 4u + 0u] = srgb_encode ? lin_to_srgb_u8(r) : float_to_u8(r);
            out_bake.pixels[idx * 4u + 1u] = srgb_encode ? lin_to_srgb_u8(g) : float_to_u8(g);
            out_bake.pixels[idx * 4u + 2u] = srgb_encode ? lin_to_srgb_u8(b) : float_to_u8(b);
            out_bake.pixels[idx * 4u + 3u] = 255u;
        }
        double inv_n = 1.0 / static_cast<double>(static_cast<size_t>(bw) * bh);
        out_const_vec[0] = static_cast<float>(sr * inv_n);
        out_const_vec[1] = static_cast<float>(sg * inv_n);
        out_const_vec[2] = static_cast<float>(sb * inv_n);
    }
    return true;
}

struct DistilledBsdfPaths {
    std::string albedo_path;
    std::string roughness_path;
    std::string metalness_path;
    std::string specular_tint_path;
    std::string transmission_weight_path;
    std::string transmission_tint_path;
    std::string coat_weight_path;
    std::string coat_roughness_path;
    bool has_diffuse = false;
    bool has_metal = false;
    bool has_transmission = false;
    bool has_coat = false;
    bool is_smooth_specular = false;
};

void inspect_distilled_bsdf(
    const mi::neuraylib::ICompiled_material* cm,
    mi::neuraylib::ITransaction* tx,
    const mi::neuraylib::IExpression* expr,
    const std::string& path,
    int depth,
    bool in_coat,
    DistilledBsdfPaths& out
) {
    if (!expr || depth > 12) return;
    mi::base::Handle<const mi::neuraylib::IExpression> e = deref_temp(cm, expr);
    if (!e || e->get_kind() != mi::neuraylib::IExpression::EK_DIRECT_CALL) return;

    mi::base::Handle<const mi::neuraylib::IExpression_direct_call> dc(
        e->get_interface<mi::neuraylib::IExpression_direct_call>());
    if (!dc) return;
    mi::base::Handle<const mi::neuraylib::IFunction_definition> fdef(
        tx->access<mi::neuraylib::IFunction_definition>(dc->get_definition()));
    if (!fdef) return;
    mi::base::Handle<const mi::neuraylib::IExpression_list> args(dc->get_arguments());
    const auto sem = fdef->get_semantic();

    if (sem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_CUSTOM_CURVE_LAYER
        || sem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_FRESNEL_LAYER) {
        mi::base::Handle<const mi::neuraylib::IExpression> lay(args ? args->get_expression("layer") : nullptr);
        mi::base::Handle<const mi::neuraylib::IExpression> bas(args ? args->get_expression("base") : nullptr);
        // Outer layer with a base containing weighted_layer / normalized_mix is typically clearcoat in transmissive_pbr/ue4
        bool base_is_complex = false;
        if (mi::base::Handle<const mi::neuraylib::IExpression> bd = deref_temp(cm, bas.get())) {
            if (bd->get_kind() == mi::neuraylib::IExpression::EK_DIRECT_CALL) {
                mi::base::Handle<const mi::neuraylib::IExpression_direct_call> bdc(
                    bd->get_interface<mi::neuraylib::IExpression_direct_call>());
                mi::base::Handle<const mi::neuraylib::IFunction_definition> bf(
                    bdc ? tx->access<mi::neuraylib::IFunction_definition>(bdc->get_definition()) : nullptr);
                if (bf) {
                    auto bsem = bf->get_semantic();
                    base_is_complex = (
                        bsem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_WEIGHTED_LAYER
                        || bsem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_NORMALIZED_MIX
                        || bsem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_CUSTOM_CURVE_LAYER
                    );
                }
            }
        }
        if (base_is_complex && !in_coat) {
            out.has_coat = true;
            if (out.coat_weight_path.empty()) out.coat_weight_path = path + ".weight";
            inspect_distilled_bsdf(cm, tx, lay.get(), path + ".layer", depth + 1, true, out);
            inspect_distilled_bsdf(cm, tx, bas.get(), path + ".base", depth + 1, false, out);
        } else {
            inspect_distilled_bsdf(cm, tx, lay.get(), path + ".layer", depth + 1, in_coat, out);
            inspect_distilled_bsdf(cm, tx, bas.get(), path + ".base", depth + 1, in_coat, out);
        }
    } else if (sem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_WEIGHTED_LAYER) {
        mi::base::Handle<const mi::neuraylib::IExpression> lay(args ? args->get_expression("layer") : nullptr);
        mi::base::Handle<const mi::neuraylib::IExpression> bas(args ? args->get_expression("base") : nullptr);
        inspect_distilled_bsdf(cm, tx, lay.get(), path + ".layer", depth + 1, in_coat, out);
        inspect_distilled_bsdf(cm, tx, bas.get(), path + ".base", depth + 1, in_coat, out);
    } else if (sem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_NORMALIZED_MIX
               || sem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_CLAMPED_MIX) {
        mi::base::Handle<const mi::neuraylib::IExpression> comp(args ? args->get_expression("components") : nullptr);
        mi::base::Handle<const mi::neuraylib::IExpression> cd = deref_temp(cm, comp.get());
        if (cd && cd->get_kind() == mi::neuraylib::IExpression::EK_DIRECT_CALL) {
            mi::base::Handle<const mi::neuraylib::IExpression_direct_call> cdc(
                cd->get_interface<mi::neuraylib::IExpression_direct_call>());
            mi::base::Handle<const mi::neuraylib::IExpression_list> cargs(cdc ? cdc->get_arguments() : nullptr);
            if (cargs) {
                for (mi::Size ci = 0, cn = cargs->get_size(); ci < cn; ++ci) {
                    const char* elem_name = cargs->get_name(ci);
                    std::string elem_path = path + ".components." + (elem_name ? elem_name : ("value" + std::to_string(ci)));
                    mi::base::Handle<const mi::neuraylib::IExpression> el_e(cargs->get_expression(ci));
                    mi::base::Handle<const mi::neuraylib::IExpression> ed = deref_temp(cm, el_e.get());
                    if (ed && ed->get_kind() == mi::neuraylib::IExpression::EK_DIRECT_CALL) {
                        mi::base::Handle<const mi::neuraylib::IExpression_direct_call> edc(
                            ed->get_interface<mi::neuraylib::IExpression_direct_call>());
                        mi::base::Handle<const mi::neuraylib::IExpression_list> eargs(edc ? edc->get_arguments() : nullptr);
                        if (eargs) {
                            mi::base::Handle<const mi::neuraylib::IExpression> cw(eargs->get_expression("weight"));
                            mi::base::Handle<const mi::neuraylib::IExpression> cc(eargs->get_expression("component"));
                            // Check if component is a reflection glossy without base (metallic) or transmit glossy
                            mi::base::Handle<const mi::neuraylib::IExpression> ccd = deref_temp(cm, cc.get());
                            if (ccd && ccd->get_kind() == mi::neuraylib::IExpression::EK_DIRECT_CALL) {
                                mi::base::Handle<const mi::neuraylib::IExpression_direct_call> ccdc(
                                    ccd->get_interface<mi::neuraylib::IExpression_direct_call>());
                                mi::base::Handle<const mi::neuraylib::IFunction_definition> ccf(
                                    ccdc ? tx->access<mi::neuraylib::IFunction_definition>(ccdc->get_definition()) : nullptr);
                                if (ccf) {
                                    auto csem = ccf->get_semantic();
                                    if (csem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_MICROFACET_GGX_VCAVITIES_BSDF
                                        || csem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_SIMPLE_GLOSSY_BSDF
                                        || csem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_SPECULAR_BSDF) {
                                        if (csem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_SPECULAR_BSDF) {
                                            out.is_smooth_specular = true;
                                        }
                                        mi::base::Handle<const mi::neuraylib::IExpression_list> gargs(ccdc->get_arguments());
                                        mi::base::Handle<const mi::neuraylib::IExpression> mode_e(gargs ? gargs->get_expression("mode") : nullptr);
                                        mi::base::Handle<const mi::neuraylib::IExpression> md = deref_temp(cm, mode_e.get());
                                        bool is_transmit = false;
                                        if (md && md->get_kind() == mi::neuraylib::IExpression::EK_CONSTANT) {
                                            mi::base::Handle<const mi::neuraylib::IExpression_constant> mc(
                                                md->get_interface<mi::neuraylib::IExpression_constant>());
                                            mi::base::Handle<const mi::neuraylib::IValue_enum> ev(
                                                mc ? mc->get_value<mi::neuraylib::IValue_enum>() : nullptr);
                                            if (ev && (ev->get_value() == 1 || ev->get_value() == 2)) {
                                                is_transmit = true;
                                            }
                                        }
                                        if (is_transmit) {
                                            out.has_transmission = true;
                                            if (out.transmission_weight_path.empty()) out.transmission_weight_path = elem_path + ".weight";
                                        } else {
                                            out.has_metal = true;
                                            if (out.metalness_path.empty()) out.metalness_path = elem_path + ".weight";
                                        }
                                    }
                                }
                            }
                            inspect_distilled_bsdf(cm, tx, cc.get(), elem_path + ".component", depth + 1, in_coat, out);
                        }
                    }
                }
            }
        }
    } else if (sem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_TINT) {
        mi::base::Handle<const mi::neuraylib::IExpression> bas(args ? args->get_expression("base") : nullptr);
        if (out.albedo_path.empty() && !in_coat) out.albedo_path = path + ".tint";
        inspect_distilled_bsdf(cm, tx, bas.get(), path + ".base", depth + 1, in_coat, out);
    } else if (sem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_DIFFUSE_REFLECTION_BSDF) {
        out.has_diffuse = true;
        if (out.albedo_path.empty()) out.albedo_path = path + ".tint";
        if (out.roughness_path.empty()) out.roughness_path = path + ".roughness";
    } else if (sem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_MICROFACET_GGX_VCAVITIES_BSDF
               || sem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_SIMPLE_GLOSSY_BSDF
               || sem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_SPECULAR_BSDF) {
        const bool is_spec_bsdf = (sem == mi::neuraylib::IFunction_definition::DS_INTRINSIC_DF_SPECULAR_BSDF);
        if (is_spec_bsdf) out.is_smooth_specular = true;
        if (in_coat) {
            if (!is_spec_bsdf && out.coat_roughness_path.empty()) out.coat_roughness_path = path + ".roughness_u";
        } else {
            mi::base::Handle<const mi::neuraylib::IExpression> mode_e(args ? args->get_expression("mode") : nullptr);
            mi::base::Handle<const mi::neuraylib::IExpression> md = deref_temp(cm, mode_e.get());
            bool is_transmit = false;
            if (md && md->get_kind() == mi::neuraylib::IExpression::EK_CONSTANT) {
                mi::base::Handle<const mi::neuraylib::IExpression_constant> mc(
                    md->get_interface<mi::neuraylib::IExpression_constant>());
                mi::base::Handle<const mi::neuraylib::IValue_enum> ev(
                    mc ? mc->get_value<mi::neuraylib::IValue_enum>() : nullptr);
                if (ev && (ev->get_value() == 1 || ev->get_value() == 2)) is_transmit = true;
            }
            if (is_transmit) {
                out.has_transmission = true;
                if (out.transmission_tint_path.empty()) out.transmission_tint_path = path + ".tint";
                if (!is_spec_bsdf && out.roughness_path.empty()) out.roughness_path = path + ".roughness_u";
            } else {
                if (!is_spec_bsdf && out.roughness_path.empty()) out.roughness_path = path + ".roughness_u";
                if (out.specular_tint_path.empty()) out.specular_tint_path = path + ".tint";
            }
        }
    }
}

}  // namespace

MdlSdkContext& MdlSdkContext::instance() {
    static MdlSdkContext inst;
    return inst;
}

MdlSdkContext::~MdlSdkContext() {
    // Do not FreeLibrary inside static destructor (Windows loader lock safety); OS cleans up on exit
    if (initialized_) {
        compiled_db_names_.clear();
        initialized_ = false;
    }
}

bool MdlSdkContext::init(
    const std::string& sdk_bin_dir,
    const std::vector<std::string>& search_paths,
    std::string& out_error,
    bool include_os_env_paths
) {
    std::lock_guard<std::recursive_mutex> lk(ctx_mutex_);
    if (initialized_) {
        for (const auto& sp : search_paths) add_search_path(sp);
        const std::string mtlx_dir = find_mtlx_mdl_dir(sdk_bin_dir_);
        if (!mtlx_dir.empty()) add_search_path(mtlx_dir);
#ifdef UC_HAS_USD_MDL
        if (!attached_usd_mdl_ && owns_neuray_ && neuray_) {
            mi::base::Handle<mi::neuraylib::INeuray> cur(pxr::UsdMdlGetNeuray());
            if (!cur) {
                if (pxr::UsdMdlInitialize(static_cast<mi::neuraylib::INeuray*>(neuray_))) {
                    attached_usd_mdl_ = true;
                }
            }
        }
#endif
        return true;
    }

    mi::neuraylib::INeuray* nr = nullptr;
    bool adopted_external = false;

#ifdef UC_HAS_USD_MDL
    // Check if usdMdl already created & started the process-wide INeuray singleton
    // (e.g. if Sdr.Registry() ran before MdlSdkContext::init()).
    // libmdl_sdk allows only ONE INeuray per process; attach to it instead of creating a second.
    if (mi::neuraylib::INeuray* existing_nr = pxr::UsdMdlGetNeuray()) {
        nr = existing_nr;
        adopted_external = true;
        owns_neuray_ = false;
        attached_usd_mdl_ = false;
        sdk_bin_dir_ = !sdk_bin_dir.empty() ? norm_path_str(sdk_bin_dir) : find_self_dir();
    }
#endif

    if (!adopted_external) {
        std::vector<std::string> candidate_dirs;
        if (!sdk_bin_dir.empty()) candidate_dirs.push_back(sdk_bin_dir);
        std::string self_dir = find_self_dir();
        if (!self_dir.empty()) candidate_dirs.push_back(self_dir);

        std::string chosen_dir;
        std::string dll_path;
        for (const auto& d : candidate_dirs) {
            std::error_code ec;
            fs::path dp = uc_path::utf8_to_fs_path(d);
            fs::path cand = dp / L"libmdl_sdk.dll";
            if (fs::exists(cand, ec)) {
                fs::path cdir = fs::weakly_canonical(dp, ec);
                fs::path cfp = fs::weakly_canonical(cand, ec);
                chosen_dir = uc_path::fs_path_to_utf8((ec ? dp.lexically_normal() : cdir).generic_wstring());
                dll_path = uc_path::fs_path_to_utf8((ec ? cand.lexically_normal() : cfp).wstring());
                break;
            }
        }
        if (dll_path.empty()) {
            out_error = "libmdl_sdk.dll not found";
            last_error_ = out_error;
            return false;
        }
        sdk_bin_dir_ = chosen_dir;

#ifdef _WIN32
        std::wstring dll_path_w = uc_path::utf8_to_fs_path(dll_path).wstring();
        HMODULE mod = LoadLibraryExW(dll_path_w.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!mod) {
            out_error = "LoadLibraryExW(libmdl_sdk.dll) failed";
            last_error_ = out_error;
            return false;
        }
        void* sym = reinterpret_cast<void*>(GetProcAddress(mod, "mi_factory"));
        if (!sym) {
            FreeLibrary(mod);
            out_error = "mi_factory symbol missing in libmdl_sdk.dll";
            last_error_ = out_error;
            return false;
        }
        // Pin libmdl_sdk.dll so Windows never calls its DllMain(DLL_PROCESS_DETACH)
        // during ExitProcess (which crashes 0xC0000409 on Windows even after clean INeuray::shutdown()).
        HMODULE pinned = nullptr;
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
            reinterpret_cast<LPCWSTR>(sym),
            &pinned
        );
        dll_handle_ = reinterpret_cast<void*>(mod);
#else
        out_error = "Non-Windows MDL SDK loader unsupported here";
        return false;
#endif

        nr = mi::neuraylib::mi_factory<mi::neuraylib::INeuray>(sym);
        if (!nr) {
            out_error = "mi_factory<INeuray> failed (SDK header/DLL mismatch)";
            last_error_ = out_error;
            return false;
        }
        owns_neuray_ = true;
        attached_usd_mdl_ = false;

        {
            mi::base::Handle<mi::neuraylib::ILogging_configuration> log_cfg(
                nr->get_api_component<mi::neuraylib::ILogging_configuration>());
            if (log_cfg) {
                mi::base::Handle<MdlSilenceLogger> logger(new MdlSilenceLogger());
                log_cfg->set_receiving_logger(logger.get());
            }
        }

        {
            mi::base::Handle<mi::neuraylib::IMdl_configuration> mdl_cfg(
                nr->get_api_component<mi::neuraylib::IMdl_configuration>());
            if (mdl_cfg) {
                for (const auto& sp : search_paths) {
                    std::string ns = norm_path_str(sp);
                    std::error_code ec;
                    if (!ns.empty() && fs::exists(uc_path::utf8_to_fs_path(ns), ec)) {
                        if (mdl_cfg->add_mdl_path(ns.c_str()) == 0) {
                            registered_paths_.push_back(ns);
                        }
                    }
                }
                const std::string mtlx_dir = find_mtlx_mdl_dir(chosen_dir);
                if (!mtlx_dir.empty() && std::find(registered_paths_.begin(), registered_paths_.end(), mtlx_dir) == registered_paths_.end()) {
                    if (mdl_cfg->add_mdl_path(mtlx_dir.c_str()) == 0) {
                        registered_paths_.push_back(mtlx_dir);
                    }
                }
                if (include_os_env_paths) {
                    mdl_cfg->add_mdl_system_paths();
                    mdl_cfg->add_mdl_user_paths();
                }
            }
        }

        {
            mi::base::Handle<mi::neuraylib::IPlugin_configuration> plug_cfg(
                nr->get_api_component<mi::neuraylib::IPlugin_configuration>());
            if (plug_cfg) {
                for (const char* plg : {"mdl_distiller.dll", "nv_openimageio.dll", "dds.dll"}) {
                    std::error_code ec;
                    fs::path pp = uc_path::utf8_to_fs_path(chosen_dir) / uc_path::utf8_to_fs_path(plg);
                    if (fs::exists(pp, ec)) {
                        plug_cfg->load_plugin_library(uc_path::fs_path_to_utf8(pp).c_str());
                    }
                }
            }
        }

        if (nr->start(true) != 0) {
            out_error = "INeuray::start(true) failed";
            last_error_ = out_error;
            neuray_ = nr;
            shutdown();
            return false;
        }
    }

    neuray_ = nr;
    if (adopted_external) {
        for (const auto& sp : search_paths) add_search_path(sp);
        const std::string mtlx_dir = find_mtlx_mdl_dir(sdk_bin_dir_);
        if (!mtlx_dir.empty()) add_search_path(mtlx_dir);
    }

    mdl_factory_ = nr->get_api_component<mi::neuraylib::IMdl_factory>();
    data_factory_ = nr->get_api_component<mi::neuraylib::IFactory>();
    impexp_api_ = nr->get_api_component<mi::neuraylib::IMdl_impexp_api>();
    distiller_api_ = nr->get_api_component<mi::neuraylib::IMdl_distiller_api>();
    image_api_ = nr->get_api_component<mi::neuraylib::IImage_api>();
    database_ = nr->get_api_component<mi::neuraylib::IDatabase>();

    if (!mdl_factory_ || !data_factory_ || !impexp_api_ || !distiller_api_ || !image_api_ || !database_) {
        out_error = "Missing required MDL SDK API components (distiller/impexp/image/factory)";
        last_error_ = out_error;
        shutdown();
        return false;
    }

    auto* db = static_cast<mi::neuraylib::IDatabase*>(database_);
    mi::base::Handle<mi::neuraylib::IScope> gscope(db->get_global_scope());
    transaction_ = gscope ? gscope->create_transaction() : nullptr;
    if (!transaction_) {
        out_error = "Failed to create MDL global DB transaction";
        last_error_ = out_error;
        shutdown();
        return false;
    }

#ifdef UC_HAS_USD_MDL
    // Attach usdMdl to our host-owned INeuray so subsequent Sdr.Registry() calls reuse it.
    if (owns_neuray_) {
        if (pxr::UsdMdlInitialize(nr)) {
            attached_usd_mdl_ = true;
        }
    }
#endif

    initialized_ = true;
    last_error_.clear();
    return true;
}

void MdlSdkContext::clear_live_arg_blocks() {
    std::lock_guard<std::recursive_mutex> lk(ctx_mutex_);
    for (auto& kv : live_arg_blocks_) {
        delete kv.second;
    }
    live_arg_blocks_.clear();
}

void MdlSdkContext::shutdown() {
    std::lock_guard<std::recursive_mutex> lk(ctx_mutex_);
    clear_live_arg_blocks();
    compiled_db_names_.clear();
    compiled_aux_db_names_.clear();
    loaded_str_mod_hashes_.clear();

#ifdef UC_HAS_USD_MDL
    // Detach usdMdl BEFORE shutting down our host-owned INeuray (usdMdl releases its
    // Ar entity resolver, scope, handles, and reference to nr without calling nr->shutdown()).
    if (attached_usd_mdl_) {
        pxr::UsdMdlShutdown();
        attached_usd_mdl_ = false;
    }
#endif

    auto release_comp = [](void*& ptr) {
        if (ptr) {
            static_cast<mi::base::IInterface*>(ptr)->release();
            ptr = nullptr;
        }
    };
    // Release API components before closing the transaction (e.g. distiller/impexp caches)
    release_comp(distiller_api_);
    release_comp(image_api_);
    release_comp(impexp_api_);
    release_comp(data_factory_);
    release_comp(mdl_factory_);

    if (transaction_) {
        auto* tx = static_cast<mi::neuraylib::ITransaction*>(transaction_);
        tx->commit();
        tx->release();
        transaction_ = nullptr;
    }
    release_comp(database_);

    if (neuray_) {
        auto* nr = static_cast<mi::neuraylib::INeuray*>(neuray_);
        if (owns_neuray_ && nr->get_status() == mi::neuraylib::INeuray::STARTED) {
            nr->shutdown(true);
        }
        nr->release();
        neuray_ = nullptr;
    }
#ifdef _WIN32
    // Do not unload libmdl_sdk.dll (pinned to avoid 0xC0000409 on ExitProcess).
    dll_handle_ = nullptr;
#endif
    registered_paths_.clear();
    owns_neuray_ = false;
    initialized_ = false;
}

void MdlSdkContext::shutdown_usd_mdl() {
#ifdef UC_HAS_USD_MDL
    pxr::UsdMdlShutdown();
#endif
}

void* MdlSdkContext::get_usd_mdl_neuray_raw() {
#ifdef UC_HAS_USD_MDL
    mi::base::Handle<mi::neuraylib::INeuray> nr(pxr::UsdMdlGetNeuray());
    return nr.get();
#else
    return nullptr;
#endif
}

bool MdlSdkContext::add_search_path(const std::string& path) {
    std::lock_guard<std::recursive_mutex> lk(ctx_mutex_);
    if (!neuray_ || path.empty()) return false;
    std::string ns = norm_path_str(path);
    std::error_code ec;
    if (ns.empty() || !fs::exists(uc_path::utf8_to_fs_path(ns), ec)) return false;
    for (const auto& existing : registered_paths_) {
        if (existing == ns) return true;
    }
    auto* nr = static_cast<mi::neuraylib::INeuray*>(neuray_);
    mi::base::Handle<mi::neuraylib::IMdl_configuration> cfg(
        nr->get_api_component<mi::neuraylib::IMdl_configuration>());
    if (!cfg) return false;
    if (cfg->add_mdl_path(ns.c_str()) == 0) {
        registered_paths_.push_back(ns);
        return true;
    }
    return false;
}

void* MdlSdkContext::get_cached_compiled_material(const std::string& handle) const {
    std::lock_guard<std::recursive_mutex> lk(ctx_mutex_);
    auto it = compiled_db_names_.find(handle);
    if (it == compiled_db_names_.end() || !transaction_) return nullptr;
    auto* tx = static_cast<mi::neuraylib::ITransaction*>(transaction_);
    return const_cast<mi::neuraylib::ICompiled_material*>(
        tx->access<mi::neuraylib::ICompiled_material>(it->second.c_str()));
}

bool MdlSdkContext::distill_material(
    const std::string& mdl_source_or_module,
    const std::string& sub_identifier,
    const std::unordered_map<std::string, MdlParamOverride>& overrides,
    float meters_per_unit,
    uint32_t bake_resolution,
    const std::string& target_model,
    MdlDistillResult& out
) {
    std::lock_guard<std::recursive_mutex> lk(ctx_mutex_);
    out = MdlDistillResult{};
    last_error_.clear();
    if (!initialized_) {
        out.error = "MdlSdkContext not initialized";
        return false;
    }
    auto* nr = static_cast<mi::neuraylib::INeuray*>(neuray_);
    auto* fac = static_cast<mi::neuraylib::IMdl_factory*>(mdl_factory_);
    auto* dfac = static_cast<mi::neuraylib::IFactory*>(data_factory_);
    auto* impexp = static_cast<mi::neuraylib::IMdl_impexp_api*>(impexp_api_);
    auto* distiller = static_cast<mi::neuraylib::IMdl_distiller_api*>(distiller_api_);
    auto* image_api = static_cast<mi::neuraylib::IImage_api*>(image_api_);
    auto* tx = static_cast<mi::neuraylib::ITransaction*>(transaction_);

    // Derive MDL module name "::..." from module string or filesystem .mdl path
    std::string mdl_mod_name = mdl_source_or_module;
    std::string temp_unregistered_parent;
    if (mdl_mod_name.rfind("::", 0) != 0) {
        std::string nf = norm_path_str(mdl_source_or_module);
        fs::path fp = uc_path::utf8_to_fs_path(nf);
        if (fp.extension() == L".mdl") {
            std::string parent = uc_path::fs_path_to_utf8(fp.parent_path().generic_wstring());
            // Prefer longest already-registered search path prefix so "::pkg::sub" resolves package imports cleanly
            std::string best_prefix;
            for (const auto& sp : registered_paths_) {
                if (nf.size() > sp.size() && nf.compare(0, sp.size(), sp) == 0 && (nf[sp.size()] == '/')) {
                    if (sp.size() > best_prefix.size()) best_prefix = sp;
                }
            }
            if (best_prefix.empty()) {
#ifdef UC_HAS_USD_MDL
                mi::base::Handle<mi::neuraylib::IMdl_entity_resolver> ar_er(pxr::UsdMdlGetEntityResolver());
                if (ar_er) {
                    // Do not permanently add an off-snapshot directory to IMdl_configuration,
                    // because get_mdl_module_name() would then return "::mod" while usdMdl's
                    // ArEntityResolver snapshot still lacks that directory.
                    temp_unregistered_parent = parent;
                } else {
                    add_search_path(parent);
                }
#else
                add_search_path(parent);
#endif
                best_prefix = parent;
            }
            std::error_code ec;
            fs::path rel = fs::relative(fp, uc_path::utf8_to_fs_path(best_prefix), ec);
            rel.replace_extension();
            std::string rstr = uc_path::fs_path_to_utf8(rel.generic_wstring());
            std::string mod = "::";
            for (char c : rstr) {
                if (c == '/') mod += "::";
                else mod += c;
            }
            mdl_mod_name = mod;
        } else {
            mdl_mod_name = "::" + mdl_mod_name;
        }
    }

    std::vector<std::string> created_aux_db;
    auto cleanup_aux_on_fail = [&]() {
        for (const auto& aux : created_aux_db) {
            tx->remove(aux.c_str(), true);
        }
    };

    {
        mi::base::Handle<mi::neuraylib::IMdl_execution_context> ctx(fac->create_execution_context());
    ctx->set_option("internal_space", "coordinate_world");

    mi::Sint32 load_rc = -1;
#ifdef UC_HAS_USD_MDL
    if (!temp_unregistered_parent.empty()) {
        mi::base::Handle<mi::neuraylib::IMdl_entity_resolver> ar_er(pxr::UsdMdlGetEntityResolver());
        mi::base::Handle<mi::neuraylib::IMdl_configuration> mdl_cfg(
            nr->get_api_component<mi::neuraylib::IMdl_configuration>());
        if (ar_er && mdl_cfg) {
            mdl_cfg->set_entity_resolver(nullptr);
            mdl_cfg->add_mdl_path(temp_unregistered_parent.c_str());
            load_rc = impexp->load_module(tx, mdl_mod_name.c_str(), ctx.get());
            mdl_cfg->remove_mdl_path(temp_unregistered_parent.c_str());
            mdl_cfg->set_entity_resolver(ar_er.get());
        } else {
            add_search_path(temp_unregistered_parent);
            load_rc = impexp->load_module(tx, mdl_mod_name.c_str(), ctx.get());
        }
    } else {
        load_rc = impexp->load_module(tx, mdl_mod_name.c_str(), ctx.get());
        if (load_rc < 0) {
            mi::base::Handle<mi::neuraylib::IMdl_entity_resolver> ar_er(pxr::UsdMdlGetEntityResolver());
            if (ar_er) {
                mi::base::Handle<mi::neuraylib::IMdl_configuration> mdl_cfg(
                    nr->get_api_component<mi::neuraylib::IMdl_configuration>());
                if (mdl_cfg) {
                    mdl_cfg->set_entity_resolver(nullptr);
                    ctx = fac->create_execution_context();
                    ctx->set_option("internal_space", "coordinate_world");
                    load_rc = impexp->load_module(tx, mdl_mod_name.c_str(), ctx.get());
                    mdl_cfg->set_entity_resolver(ar_er.get());
                }
            }
        }
    }
#else
    load_rc = impexp->load_module(tx, mdl_mod_name.c_str(), ctx.get());
#endif
    if (load_rc < 0) {
        std::string nf = norm_path_str(mdl_source_or_module);
        fs::path fp = uc_path::utf8_to_fs_path(nf);
        if (mdl_source_or_module.rfind("::", 0) != 0 && fp.extension() == L".mdl") {
            auto is_valid_mdl_seg = [](const std::string& seg) -> bool {
                if (seg.empty()) return false;
                if (!((seg[0] >= 'A' && seg[0] <= 'Z') || (seg[0] >= 'a' && seg[0] <= 'z') || seg[0] == '_')) {
                    return false;
                }
                for (char c : seg) {
                    if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) {
                        return false;
                    }
                }
                return true;
            };
            fs::path cand_root = fp.parent_path();
            for (int up = 1; up <= 3; ++up) {
                fs::path next_root = cand_root.parent_path();
                if (next_root.empty() || next_root == cand_root) break;
                cand_root = next_root;
                // Stop before filesystem drive root / top folder
                if (!cand_root.has_relative_path() || cand_root.parent_path() == cand_root.root_path()) break;
                std::error_code rel_ec;
                fs::path rel = fs::relative(fp, cand_root, rel_ec);
                if (rel_ec) break;
                rel.replace_extension();
                std::string mod = "::";
                bool valid_segs = true;
                for (const auto& part : rel) {
                    const std::string ps = uc_path::fs_path_to_utf8(part.generic_wstring());
                    if (!is_valid_mdl_seg(ps)) { valid_segs = false; break; }
                    if (mod.size() > 2) mod += "::";
                    mod += ps;
                }
                if (!valid_segs) break;
                const std::string root_u8 = norm_path_str(uc_path::fs_path_to_utf8(cand_root.generic_wstring()));
                mi::base::Handle<mi::neuraylib::IMdl_configuration> mdl_cfg(
                    nr->get_api_component<mi::neuraylib::IMdl_configuration>());
                if (mdl_cfg) {
#ifdef UC_HAS_USD_MDL
                    mi::base::Handle<mi::neuraylib::IMdl_entity_resolver> ar_er(pxr::UsdMdlGetEntityResolver());
                    mdl_cfg->set_entity_resolver(nullptr);
#endif
                    mdl_cfg->add_mdl_path(root_u8.c_str());
                    mi::base::Handle<mi::neuraylib::IMdl_execution_context> rctx(fac->create_execution_context());
                    rctx->set_option("internal_space", "coordinate_world");
                    mi::Sint32 retry_rc = impexp->load_module(tx, mod.c_str(), rctx.get());
                    if (retry_rc >= 0) {
                        load_rc = retry_rc;
                        mdl_mod_name = mod;
                        ctx = rctx;
                        if (std::find(registered_paths_.begin(), registered_paths_.end(), root_u8) == registered_paths_.end()) {
                            registered_paths_.push_back(root_u8);
                        }
#ifdef UC_HAS_USD_MDL
                        if (ar_er) mdl_cfg->set_entity_resolver(ar_er.get());
#endif
                        break;
                    }
                    mdl_cfg->remove_mdl_path(root_u8.c_str());
#ifdef UC_HAS_USD_MDL
                    if (ar_er) mdl_cfg->set_entity_resolver(ar_er.get());
#endif
                }
            }
        }
    }

    if (load_rc < 0) {
        out.error = "load_module(" + mdl_mod_name + ") failed (" + std::to_string(load_rc) + "): " + context_errors_string(ctx.get());
        return false;
    }

    mi::base::Handle<const mi::IString> db_mod_str(fac->get_db_module_name(mdl_mod_name.c_str()));
    const char* db_mod = db_mod_str ? db_mod_str->get_c_str() : nullptr;
    mi::base::Handle<const mi::neuraylib::IModule> mod(db_mod ? tx->access<mi::neuraylib::IModule>(db_mod) : nullptr);
    if (!mod) {
        out.error = "Module DB element missing for " + mdl_mod_name;
        return false;
    }
    out.module_db_name = db_mod;

    // Locate requested material / shader definition in module
    std::string chosen_def_db;
    const auto find_matching = [&](const char* db_def_name) {
        if (!db_def_name) return false;
        mi::base::Handle<const mi::neuraylib::IFunction_definition> fd(
            tx->access<mi::neuraylib::IFunction_definition>(db_def_name));
        if (!fd || !fd->is_material()) return false;
        if (sub_identifier.empty()) {
            chosen_def_db = db_def_name;
            return true;
        }
        const char* sname = fd->get_mdl_simple_name();
        const char* mname = fd->get_mdl_name();
        if ((sname && sub_identifier == sname) || (mname && sub_identifier == mname)) {
            chosen_def_db = db_def_name;
            return true;
        }
        return false;
    };

    for (mi::Size i = 0, n = mod->get_material_count(); i < n; ++i) {
        if (find_matching(mod->get_material(i))) break;
    }
    if (chosen_def_db.empty()) {
        for (mi::Size i = 0, n = mod->get_function_count(); i < n; ++i) {
            if (find_matching(mod->get_function(i))) break;
        }
    }
    if (chosen_def_db.empty()) {
        out.error = "Material definition '" + sub_identifier + "' not found in " + mdl_mod_name;
        return false;
    }
    out.material_def_name = chosen_def_db;

    mi::base::Handle<const mi::neuraylib::IFunction_definition> mat_def(
        tx->access<mi::neuraylib::IFunction_definition>(chosen_def_db.c_str()));
    mi::base::Handle<mi::neuraylib::IValue_factory> vf(fac->create_value_factory(tx));
    mi::base::Handle<mi::neuraylib::IExpression_factory> ef(fac->create_expression_factory(tx));

    mi::base::Handle<mi::neuraylib::IExpression_list> args_list(ef->create_expression_list());
    mi::base::Handle<const mi::neuraylib::IType_list> ptypes(mat_def->get_parameter_types());
    for (mi::Size pi = 0, pn = mat_def->get_parameter_count(); pi < pn; ++pi) {
        const char* pname = mat_def->get_parameter_name(pi);
        if (!pname) continue;
        auto oit = overrides.find(pname);
        if (oit == overrides.end()) continue;
        const MdlParamOverride& ov = oit->second;
        mi::base::Handle<const mi::neuraylib::IType> raw_pt(ptypes ? ptypes->get_type(pname) : nullptr);
        mi::base::Handle<const mi::neuraylib::IType> pt(raw_pt ? raw_pt->skip_all_type_aliases() : nullptr);
        if (!pt) continue;
        mi::base::Handle<mi::neuraylib::IValue> new_val;
        const auto pk = pt->get_kind();
        if (pk == mi::neuraylib::IType::TK_STRING) {
            new_val = vf->create_string(ov.s.c_str());
        } else if (pk == mi::neuraylib::IType::TK_LIGHT_PROFILE && !ov.s.empty()) {
            std::string lp_db = "uc_mdl_lp_" + std::to_string(next_id_++);
            mi::base::Handle<mi::neuraylib::ILightprofile> lp(
                tx->create<mi::neuraylib::ILightprofile>("Lightprofile"));
            mi::Sint32 lp_rc = lp ? lp->reset_file(ov.s.c_str()) : -99;
            if (lp_rc == 0) {
                tx->store(lp.get(), lp_db.c_str());
                created_aux_db.push_back(lp_db);
                new_val = vf->create_light_profile(lp_db.c_str());
            } else {
                last_error_ = "lightprofile reset_file failed rc=" + std::to_string(lp_rc) + " path=" + ov.s;
            }
        } else if (pk == mi::neuraylib::IType::TK_BSDF_MEASUREMENT && !ov.s.empty()) {
            std::string bm_db = "uc_mdl_bm_" + std::to_string(next_id_++);
            mi::base::Handle<mi::neuraylib::IBsdf_measurement> bm(
                tx->create<mi::neuraylib::IBsdf_measurement>("Bsdf_measurement"));
            mi::Sint32 bm_rc = bm ? bm->reset_file(ov.s.c_str()) : -99;
            if (bm_rc == 0) {
                tx->store(bm.get(), bm_db.c_str());
                created_aux_db.push_back(bm_db);
                new_val = vf->create_bsdf_measurement(bm_db.c_str());
            } else {
                last_error_ = "bsdf_measurement reset_file failed rc=" + std::to_string(bm_rc) + " path=" + ov.s;
            }
        } else if (pk == mi::neuraylib::IType::TK_TEXTURE && !ov.s.empty()) {
            std::string img_db = "uc_mdl_img_" + std::to_string(next_id_);
            std::string tex_db = "uc_mdl_tex_" + std::to_string(next_id_++);
            mi::base::Handle<mi::neuraylib::IImage> img(tx->create<mi::neuraylib::IImage>("Image"));
            mi::Sint32 rf_rc = img ? img->reset_file(ov.s.c_str()) : -99;
            if (rf_rc == 0) {
                tx->store(img.get(), img_db.c_str());
                created_aux_db.push_back(img_db);
                mi::base::Handle<mi::neuraylib::ITexture> tex(tx->create<mi::neuraylib::ITexture>("Texture"));
                mi::Sint32 si_rc = tex ? tex->set_image(img_db.c_str()) : -99;
                if (si_rc == 0) {
                    if (ov.gamma > 0.0f) tex->set_gamma(ov.gamma);
                    tx->store(tex.get(), tex_db.c_str());
                    created_aux_db.push_back(tex_db);
                    mi::base::Handle<const mi::neuraylib::IType_texture> tt(pt->get_interface<mi::neuraylib::IType_texture>());
                    new_val = vf->create_texture(tt.get(), tex_db.c_str());
                    if (!new_val) {
                        last_error_ = "vf->create_texture failed tex_db=" + tex_db;
                    }
                } else {
                    last_error_ = "set_image failed rc=" + std::to_string(si_rc) + " path=" + ov.s;
                }
            } else {
                last_error_ = "reset_file failed rc=" + std::to_string(rf_rc) + " path=" + ov.s;
            }
        } else {
            new_val = create_scalar_or_vec_value(vf.get(), pt.get(), ov);
        }
        if (new_val) {
            mi::base::Handle<mi::neuraylib::IExpression> cexpr(ef->create_constant(new_val.get()));
            if (cexpr) args_list->add_expression(pname, cexpr.get());
        }
    }

    mi::Sint32 fc_err = 0;
    mi::base::Handle<mi::neuraylib::IFunction_call> mat_call(
        mat_def->create_function_call(args_list.get(), &fc_err));
    if (!mat_call) {
        cleanup_aux_on_fail();
        out.error = "create_function_call failed (" + std::to_string(fc_err) + ")";
        return false;
    }

    std::string cm_db = "uc_mdl_cm_" + std::to_string(next_id_++);
    mi::base::Handle<const mi::neuraylib::IMaterial_instance> minstance(
        mat_call->get_interface<mi::neuraylib::IMaterial_instance>());
    if (!minstance) {
        cleanup_aux_on_fail();
        out.error = "Material instance interface missing on function call";
        return false;
    }

    mi::base::Handle<mi::neuraylib::IMdl_execution_context> comp_ctx(fac->create_execution_context());
    comp_ctx->set_option("meters_per_scene_unit", meters_per_unit > 0.0f ? meters_per_unit : 1.0f);
    mi::base::Handle<mi::neuraylib::ICompiled_material> compiled(
        const_cast<mi::neuraylib::ICompiled_material*>(
            minstance->create_compiled_material(mi::neuraylib::IMaterial_instance::CLASS_COMPILATION, comp_ctx.get())));
    if (!compiled) {
        cleanup_aux_on_fail();
        out.error = "create_compiled_material failed: " + context_errors_string(comp_ctx.get());
        return false;
    }
    mi::Sint32 st_rc = tx->store(compiled.get(), cm_db.c_str());
    const mi::neuraylib::ICompiled_material* cm_ptr = compiled.get();
    mi::base::Handle<const mi::neuraylib::ICompiled_material> stored_cm;
    if (st_rc == 0) {
        stored_cm = tx->access<mi::neuraylib::ICompiled_material>(cm_db.c_str());
        if (stored_cm) cm_ptr = stored_cm.get();
    }

    std::string handle_id = cm_db;
    compiled_db_names_[handle_id] = cm_db;
    compiled_source_meta_[cm_db] = mdl_source_or_module + "|" + sub_identifier;
    if (!created_aux_db.empty()) {
        compiled_aux_db_names_[handle_id] = std::move(created_aux_db);
    }
    out.compiled_handle = handle_id;

    mi::base::Uuid ch = cm_ptr->get_hash();
    std::ostringstream hs;
    hs << std::hex << ch.m_id1 << "_" << ch.m_id2 << "_" << ch.m_id3 << "_" << ch.m_id4;
    out.compiled_hash = hs.str();

    // Record referenced external image resources (body + class-compiled argument overrides)
    collect_compiled_material_resource_files(tx, cm_ptr, out.resource_files);

    // Compile-only mode (bake_resolution == 0): used when OpenGL scalars/bakes are restored from disk cache
    if (bake_resolution > 0u) {
    // Load required modules for the requested distilling target ("transmissive_pbr" fallback "ue4")
    const std::string desired_target = target_model.empty() ? std::string("transmissive_pbr") : target_model;
    auto try_distill = [&](const std::string& tgt) -> mi::neuraylib::ICompiled_material* {
        for (mi::Size mi = 0, mn = distiller->get_required_module_count(tgt.c_str()); mi < mn; ++mi) {
            const char* rname = distiller->get_required_module_name(tgt.c_str(), mi);
            const char* rcode = distiller->get_required_module_code(tgt.c_str(), mi);
            if (rname && rcode) {
                mi::base::Handle<mi::neuraylib::IMdl_execution_context> rc(fac->create_execution_context());
                impexp->load_module_from_string(tx, rname, rcode, rc.get());
            }
        }
        mi::Sint32 derr = 0;
        mi::neuraylib::ICompiled_material* d = distiller->distill_material(cm_ptr, tgt.c_str(), nullptr, &derr);
        if (d) out.distilled_target = tgt;
        return d;
    };

    mi::base::Handle<mi::neuraylib::ICompiled_material> distilled(try_distill(desired_target));
    if (!distilled && desired_target != "ue4") {
        distilled = try_distill("ue4");
    }
    if (!distilled) {
        out.error = "distill_material failed for target '" + desired_target + "'";
        return false;
    }

    // Read thin_walled & ior directly from distilled body
    mi::base::Handle<const mi::neuraylib::IExpression> tw_e(distilled->lookup_sub_expression("thin_walled"));
    read_constant_bool(distilled.get(), tw_e.get(), out.thin_walled);
    float dummy_vec[3] = {1.0f, 1.0f, 1.0f};
    std::string dummy_tex;
    BakedMap2D dummy_bake;
    bake_subpath(tx, dfac, distiller, image_api, distilled.get(), "ior", 32, false, false, dummy_vec, out.ior, dummy_tex, dummy_bake);

    // Inspect distilled BSDF DAG paths
    mi::base::Handle<const mi::neuraylib::IExpression> scat_e(distilled->lookup_sub_expression("surface.scattering"));
    DistilledBsdfPaths paths;
    inspect_distilled_bsdf(distilled.get(), tx, scat_e.get(), "surface.scattering", 0, false, paths);

    const uint32_t bres = std::max<uint32_t>(32u, std::min<uint32_t>(bake_resolution > 0 ? bake_resolution : 256u, 1024u));
    float scalar_tmp = 0.0f;
    if (!paths.albedo_path.empty()) {
        bake_subpath(tx, dfac, distiller, image_api, distilled.get(), paths.albedo_path, bres, true, false,
                     out.base_color, scalar_tmp, out.base_color_tex, out.base_color_bake);
    } else if (!paths.specular_tint_path.empty()) {
        bake_subpath(tx, dfac, distiller, image_api, distilled.get(), paths.specular_tint_path, bres, true, false,
                     out.base_color, scalar_tmp, out.base_color_tex, out.base_color_bake);
    } else {
        // Fallback: distill a simplified 'diffuse' copy purely to extract flattened albedo
        mi::base::Handle<mi::neuraylib::ICompiled_material> diff_mat(try_distill("diffuse"));
        if (diff_mat) {
            bake_subpath(tx, dfac, distiller, image_api, diff_mat.get(), "surface.scattering.tint", bres, true, false,
                         out.base_color, scalar_tmp, out.base_color_tex, out.base_color_bake);
        }
    }

    if (!paths.roughness_path.empty()) {
        bake_subpath(tx, dfac, distiller, image_api, distilled.get(), paths.roughness_path, bres, false, false,
                     dummy_vec, out.roughness, out.roughness_tex, out.roughness_bake);
    } else if (paths.is_smooth_specular) {
        out.roughness = 0.04f;
    }
    if (!paths.metalness_path.empty()) {
        bake_subpath(tx, dfac, distiller, image_api, distilled.get(), paths.metalness_path, bres, false, false,
                     dummy_vec, out.metallic, out.metallic_tex, out.metallic_bake);
    }
    if (!paths.transmission_weight_path.empty()) {
        bake_subpath(tx, dfac, distiller, image_api, distilled.get(), paths.transmission_weight_path, 32, false, false,
                     dummy_vec, out.transmission, dummy_tex, dummy_bake);
    } else if (paths.has_transmission) {
        out.transmission = paths.has_diffuse ? 0.5f : 1.0f;
    }
    if (!paths.transmission_tint_path.empty()) {
        bake_subpath(tx, dfac, distiller, image_api, distilled.get(), paths.transmission_tint_path, 32, true, false,
                     out.transmission_color, scalar_tmp, dummy_tex, dummy_bake);
    }
    if (paths.has_coat) {
        if (!paths.coat_weight_path.empty()) {
            bake_subpath(tx, dfac, distiller, image_api, distilled.get(), paths.coat_weight_path, 32, false, false,
                         dummy_vec, out.coat_weight, dummy_tex, dummy_bake);
        }
        if (!paths.coat_roughness_path.empty()) {
            bake_subpath(tx, dfac, distiller, image_api, distilled.get(), paths.coat_roughness_path, 32, false, false,
                         dummy_vec, out.coat_roughness, dummy_tex, dummy_bake);
        }
    }

    bake_subpath(tx, dfac, distiller, image_api, distilled.get(), "geometry.cutout_opacity", bres, false, false,
                 dummy_vec, out.opacity, out.opacity_tex, out.opacity_bake);
    bake_subpath(tx, dfac, distiller, image_api, distilled.get(), "geometry.normal", bres, false, true,
                 dummy_vec, scalar_tmp, out.normal_tex, out.normal_bake);
    if (!out.normal_bake.valid()) {
        bake_subpath(tx, dfac, distiller, image_api, distilled.get(), "surface.scattering.base.normal", bres, false, true,
                     dummy_vec, scalar_tmp, out.normal_tex, out.normal_bake);
    }
    if (!out.normal_bake.valid()) {
        bake_subpath(tx, dfac, distiller, image_api, distilled.get(), "surface.scattering.normal", bres, false, true,
                     dummy_vec, scalar_tmp, out.normal_tex, out.normal_bake);
    }

    float em_int[3] = {0.0f, 0.0f, 0.0f};
    std::string em_tex_a, em_tex_b;
    BakedMap2D em_bake_b;
    if (bake_subpath(tx, dfac, distiller, image_api, distilled.get(), "surface.emission.intensity", bres, false, false,
                     em_int, scalar_tmp, em_tex_a, out.emission_bake)) {
        float em_tint[3] = {1.0f, 1.0f, 1.0f};
        bake_subpath(tx, dfac, distiller, image_api, distilled.get(), "surface.emission.emission.tint", 32, false, false,
                     em_tint, scalar_tmp, em_tex_b, em_bake_b);
        float max_e = std::max({em_int[0] * em_tint[0], em_int[1] * em_tint[1], em_int[2] * em_tint[2], 0.0f});
        if (max_e > 1e-4f) {
            out.emission_weight = max_e;
            out.emission_color[0] = (em_int[0] * em_tint[0]) / max_e;
            out.emission_color[1] = (em_int[1] * em_tint[1]) / max_e;
            out.emission_color[2] = (em_int[2] * em_tint[2]) / max_e;
        }
        out.emission_tex = !em_tex_a.empty() ? em_tex_a : em_tex_b;
    }
    }  // End if (bake_resolution > 0u)
    }  // Destroy ALL local Neuray DB/expression/compiled-material handles before committing tx

    if (tx->commit() == 0) {
        tx->release();
        auto* db = static_cast<mi::neuraylib::IDatabase*>(database_);
        mi::base::Handle<mi::neuraylib::IScope> gscope(db ? db->get_global_scope() : nullptr);
        transaction_ = gscope ? gscope->create_transaction() : nullptr;
    }

    out.ok = true;
    return true;
}

bool MdlSdkContext::compile_mdl_source(
    const std::string& module_name,
    const std::string& mdl_source,
    const std::string& material_name,
    float meters_per_unit,
    MdlCompileSourceResult& out,
    const std::unordered_map<std::string, MdlParamOverride>& overrides
) {
    std::lock_guard<std::recursive_mutex> lk(ctx_mutex_);
    out = MdlCompileSourceResult{};
    last_error_.clear();
    if (!initialized_ || !neuray_ || !mdl_factory_ || !impexp_api_ || !transaction_) {
        out.error = "MdlSdkContext not initialized";
        last_error_ = out.error;
        return false;
    }
    if (module_name.empty() || mdl_source.empty()) {
        out.error = "Empty module_name or mdl_source";
        last_error_ = out.error;
        return false;
    }

    const std::string mtlx_dir = find_mtlx_mdl_dir(sdk_bin_dir_);
    if (!mtlx_dir.empty()) {
        add_search_path(mtlx_dir);
    }

    std::string mdl_mod_name = (module_name.rfind("::", 0) == 0) ? module_name : ("::" + module_name);
    std::unordered_map<std::string, MdlParamOverride> eff_overrides = overrides;
    const std::string patched_source = extract_and_strip_string_module_textures(mdl_source, eff_overrides);
    const uint64_t src_hash = fnv1a_64(patched_source);

    auto* nr = static_cast<mi::neuraylib::INeuray*>(neuray_);
    auto* fac = static_cast<mi::neuraylib::IMdl_factory*>(mdl_factory_);
    auto* impexp = static_cast<mi::neuraylib::IMdl_impexp_api*>(impexp_api_);
    auto* tx = static_cast<mi::neuraylib::ITransaction*>(transaction_);

    std::vector<std::string> created_aux_db;
    auto cleanup_aux_on_fail = [&]() {
        for (const auto& aux : created_aux_db) {
            tx->remove(aux.c_str(), true);
        }
    };

    {
        mi::base::Handle<const mi::IString> existing_db_str(fac->get_db_module_name(mdl_mod_name.c_str()));
        const char* existing_db = existing_db_str ? existing_db_str->get_c_str() : nullptr;
        mi::base::Handle<const mi::neuraylib::IModule> mod(
            existing_db ? tx->access<mi::neuraylib::IModule>(existing_db) : nullptr);
        if (mod) {
            auto h_it = loaded_str_mod_hashes_.find(mdl_mod_name);
            if (h_it == loaded_str_mod_hashes_.end() || h_it->second != src_hash) {
                mod.reset();
                mdl_mod_name += "_" + std::to_string(next_id_++);
            }
        }

        if (!mod) {
            mi::base::Handle<mi::neuraylib::IMdl_execution_context> ctx(fac->create_execution_context());
            ctx->set_option("internal_space", "coordinate_world");
            mi::Sint32 load_rc = impexp->load_module_from_string(
                tx, mdl_mod_name.c_str(), patched_source.c_str(), ctx.get());
#ifdef UC_HAS_USD_MDL
            if (load_rc < 0) {
                mi::base::Handle<mi::neuraylib::IMdl_entity_resolver> ar_er(pxr::UsdMdlGetEntityResolver());
                if (ar_er) {
                    mi::base::Handle<mi::neuraylib::IMdl_configuration> mdl_cfg(
                        nr->get_api_component<mi::neuraylib::IMdl_configuration>());
                    if (mdl_cfg) {
                        mdl_cfg->set_entity_resolver(nullptr);
                        if (!mtlx_dir.empty()) {
                            mdl_cfg->add_mdl_path(mtlx_dir.c_str());
                        }
                        ctx = fac->create_execution_context();
                        ctx->set_option("internal_space", "coordinate_world");
                        load_rc = impexp->load_module_from_string(
                            tx, mdl_mod_name.c_str(), patched_source.c_str(), ctx.get());
                        mdl_cfg->set_entity_resolver(ar_er.get());
                    }
                }
            }
#endif
            if (load_rc < 0) {
                out.error = "load_module_from_string(" + mdl_mod_name + ") failed ("
                    + std::to_string(load_rc) + "): " + context_errors_string(ctx.get());
                last_error_ = out.error;
                return false;
            }
            mi::base::Handle<const mi::IString> db_mod_str(fac->get_db_module_name(mdl_mod_name.c_str()));
            const char* db_mod = db_mod_str ? db_mod_str->get_c_str() : nullptr;
            if (db_mod) {
                mod = tx->access<mi::neuraylib::IModule>(db_mod);
                out.module_db_name = db_mod;
                loaded_str_mod_hashes_[mdl_mod_name] = src_hash;
            }
        } else if (existing_db) {
            out.module_db_name = existing_db;
        }

        if (!mod) {
            out.error = "Module DB element missing for " + mdl_mod_name;
            last_error_ = out.error;
            return false;
        }

        std::string chosen_def_db;
        const auto find_matching = [&](const char* db_def_name) {
            if (!db_def_name) return false;
            mi::base::Handle<const mi::neuraylib::IFunction_definition> fd(
                tx->access<mi::neuraylib::IFunction_definition>(db_def_name));
            if (!fd || !fd->is_material()) return false;
            if (material_name.empty()) {
                chosen_def_db = db_def_name;
                return true;
            }
            const char* sname = fd->get_mdl_simple_name();
            const char* mname = fd->get_mdl_name();
            if ((sname && material_name == sname) || (mname && material_name == mname)) {
                chosen_def_db = db_def_name;
                return true;
            }
            return false;
        };
        for (mi::Size i = 0, n = mod->get_material_count(); i < n; ++i) {
            if (find_matching(mod->get_material(i))) break;
        }
        if (chosen_def_db.empty()) {
            for (mi::Size i = 0, n = mod->get_function_count(); i < n; ++i) {
                if (find_matching(mod->get_function(i))) break;
            }
        }
        if (chosen_def_db.empty()) {
            out.error = "Material definition '" + material_name + "' not found in " + mdl_mod_name;
            last_error_ = out.error;
            return false;
        }
        out.material_def_name = chosen_def_db;

        mi::base::Handle<const mi::neuraylib::IFunction_definition> mat_def(
            tx->access<mi::neuraylib::IFunction_definition>(chosen_def_db.c_str()));
        mi::base::Handle<mi::neuraylib::IValue_factory> vf(fac->create_value_factory(tx));
        mi::base::Handle<mi::neuraylib::IExpression_factory> ef(fac->create_expression_factory(tx));
        mi::base::Handle<mi::neuraylib::IExpression_list> args_list(ef->create_expression_list());
        mi::base::Handle<const mi::neuraylib::IType_list> ptypes(mat_def->get_parameter_types());

        for (mi::Size pi = 0, pn = mat_def->get_parameter_count(); pi < pn; ++pi) {
            const char* pname = mat_def->get_parameter_name(pi);
            if (!pname) continue;
            auto oit = eff_overrides.find(pname);
            if (oit == eff_overrides.end()) continue;
            const MdlParamOverride& ov = oit->second;
            mi::base::Handle<const mi::neuraylib::IType> raw_pt(ptypes ? ptypes->get_type(pname) : nullptr);
            mi::base::Handle<const mi::neuraylib::IType> pt(raw_pt ? raw_pt->skip_all_type_aliases() : nullptr);
            if (!pt) continue;
            mi::base::Handle<mi::neuraylib::IValue> new_val;
            const auto pk = pt->get_kind();
            if (pk == mi::neuraylib::IType::TK_STRING) {
                new_val = vf->create_string(ov.s.c_str());
            } else if (pk == mi::neuraylib::IType::TK_TEXTURE && !ov.s.empty()) {
                std::string img_db = "uc_mtlx_img_" + std::to_string(next_id_);
                std::string tex_db = "uc_mtlx_tex_" + std::to_string(next_id_++);
                mi::base::Handle<mi::neuraylib::IImage> img(tx->create<mi::neuraylib::IImage>("Image"));
                mi::Sint32 rf_rc = img ? img->reset_file(ov.s.c_str()) : -99;
                if (rf_rc == 0) {
                    tx->store(img.get(), img_db.c_str());
                    created_aux_db.push_back(img_db);
                    mi::base::Handle<mi::neuraylib::ITexture> tex(tx->create<mi::neuraylib::ITexture>("Texture"));
                    mi::Sint32 si_rc = tex ? tex->set_image(img_db.c_str()) : -99;
                    if (si_rc == 0) {
                        if (ov.gamma > 0.0f) tex->set_gamma(ov.gamma);
                        tx->store(tex.get(), tex_db.c_str());
                        created_aux_db.push_back(tex_db);
                        mi::base::Handle<const mi::neuraylib::IType_texture> tt(
                            pt->get_interface<mi::neuraylib::IType_texture>());
                        new_val = vf->create_texture(tt.get(), tex_db.c_str());
                    }
                } else {
                    last_error_ = "mtlx texture reset_file failed rc=" + std::to_string(rf_rc) + " path=" + ov.s;
                }
            } else {
                new_val = create_scalar_or_vec_value(vf.get(), pt.get(), ov);
            }
            if (new_val) {
                mi::base::Handle<mi::neuraylib::IExpression> cexpr(ef->create_constant(new_val.get()));
                if (cexpr) args_list->add_expression(pname, cexpr.get());
            }
        }

        mi::Sint32 fc_err = 0;
        mi::base::Handle<mi::neuraylib::IFunction_call> mat_call(
            mat_def->create_function_call(args_list.get(), &fc_err));
        if (!mat_call) {
            cleanup_aux_on_fail();
            out.error = "create_function_call failed (" + std::to_string(fc_err) + ")";
            last_error_ = out.error;
            return false;
        }

        mi::base::Handle<const mi::neuraylib::IMaterial_instance> minstance(
            mat_call->get_interface<mi::neuraylib::IMaterial_instance>());
        if (!minstance) {
            cleanup_aux_on_fail();
            out.error = "Material instance interface missing on function call";
            last_error_ = out.error;
            return false;
        }

        mi::base::Handle<mi::neuraylib::IMdl_execution_context> comp_ctx(fac->create_execution_context());
        comp_ctx->set_option("meters_per_scene_unit", meters_per_unit > 0.0f ? meters_per_unit : 1.0f);
        mi::base::Handle<mi::neuraylib::ICompiled_material> compiled(
            const_cast<mi::neuraylib::ICompiled_material*>(
                minstance->create_compiled_material(mi::neuraylib::IMaterial_instance::CLASS_COMPILATION, comp_ctx.get())));
        if (!compiled) {
            cleanup_aux_on_fail();
            out.error = "create_compiled_material failed: " + context_errors_string(comp_ctx.get());
            last_error_ = out.error;
            return false;
        }

        const std::string cm_db = "uc_mtlx_cm_" + std::to_string(next_id_++);
        mi::Sint32 st_rc = tx->store(compiled.get(), cm_db.c_str());
        const mi::neuraylib::ICompiled_material* cm_ptr = compiled.get();
        mi::base::Handle<const mi::neuraylib::ICompiled_material> stored_cm;
        if (st_rc == 0) {
            stored_cm = tx->access<mi::neuraylib::ICompiled_material>(cm_db.c_str());
            if (stored_cm) cm_ptr = stored_cm.get();
        }
        compiled_db_names_[cm_db] = cm_db;
        compiled_source_meta_[cm_db] = "str:" + mdl_mod_name + "|" + material_name;
        if (!created_aux_db.empty()) {
            compiled_aux_db_names_[cm_db] = std::move(created_aux_db);
        }
        out.compiled_handle = cm_db;

        mi::base::Uuid ch = cm_ptr->get_hash();
        std::ostringstream hs;
        hs << std::hex << ch.m_id1 << "_" << ch.m_id2 << "_" << ch.m_id3 << "_" << ch.m_id4;
        out.compiled_hash = hs.str();

        mi::base::Handle<const mi::neuraylib::IExpression> tw_e(cm_ptr->lookup_sub_expression("thin_walled"));
        read_constant_bool(cm_ptr, tw_e.get(), out.thin_walled);

        for (mi::Size pi = 0, pn = cm_ptr->get_parameter_count(); pi < pn; ++pi) {
            const char* pname = cm_ptr->get_parameter_name(pi);
            if (pname && pname[0]) out.param_names.emplace_back(pname);
        }

        collect_compiled_material_resource_files(tx, cm_ptr, out.resource_files);
    }  // Release all Neuray DB handles before committing tx

    if (tx->commit() == 0) {
        tx->release();
        auto* db = static_cast<mi::neuraylib::IDatabase*>(database_);
        mi::base::Handle<mi::neuraylib::IScope> gscope(db ? db->get_global_scope() : nullptr);
        transaction_ = gscope ? gscope->create_transaction() : nullptr;
    }

    out.ok = true;
    return true;
}

struct MdlSdkContext::LiveArgBlock {
    std::string compiled_db_name;
    mi::base::Handle<const mi::neuraylib::ITarget_code> target_code;
    mi::base::Handle<mi::neuraylib::ITarget_argument_block> arg_block;
    mi::base::Handle<const mi::neuraylib::ITarget_value_layout> layout;
    std::unordered_map<std::string, mi::Size> param_to_index;
    std::unordered_map<std::string, ArgFieldDesc> cached_fields;
    std::vector<uint8_t> cached_bytes;
    uint32_t slot_index = 0;
};

bool MdlSdkContext::has_compiled_handle(const std::string& compiled_handle) const {
    std::lock_guard<std::recursive_mutex> lk(ctx_mutex_);
    return initialized_ && compiled_db_names_.find(compiled_handle) != compiled_db_names_.end();
}

bool MdlSdkContext::clone_compiled_handle(
    const std::string& base_handle,
    const std::unordered_map<std::string, MdlParamOverride>& overrides,
    std::string& out_new_handle
) {
    std::lock_guard<std::recursive_mutex> lk(ctx_mutex_);
    out_new_handle.clear();
    if (!initialized_ || !transaction_ || base_handle.empty()) return false;
    auto db_it = compiled_db_names_.find(base_handle);
    if (db_it == compiled_db_names_.end()) return false;

    auto* tx = static_cast<mi::neuraylib::ITransaction*>(transaction_);
    mi::base::Handle<const mi::neuraylib::ICompiled_material> cm(
        tx->access<mi::neuraylib::ICompiled_material>(db_it->second.c_str()));
    if (!cm) return false;

    std::unordered_map<std::string, mi::Size> param_idx;
    const mi::Size pn = cm->get_parameter_count();
    for (mi::Size pi = 0; pi < pn; ++pi) {
        const char* pname = cm->get_parameter_name(pi);
        if (pname && pname[0]) param_idx[pname] = pi;
    }
    for (const auto& kv : overrides) {
        if (kv.second.kind == MdlParamOverride::K_TEXTURE || kv.second.kind == MdlParamOverride::K_STRING) {
            return false;
        }
        auto pit = param_idx.find(kv.first);
        if (pit != param_idx.end()) {
            mi::base::Handle<const mi::neuraylib::IValue> cur_val(cm->get_argument(pit->second));
            mi::base::Handle<const mi::neuraylib::IType> pt(cur_val ? cur_val->get_type() : nullptr);
            mi::base::Handle<const mi::neuraylib::IType> apt(pt ? pt->skip_all_type_aliases() : nullptr);
            if (!apt) return false;
            const auto pk = apt->get_kind();
            if (pk == mi::neuraylib::IType::TK_TEXTURE || pk == mi::neuraylib::IType::TK_LIGHT_PROFILE
                || pk == mi::neuraylib::IType::TK_BSDF_MEASUREMENT || pk == mi::neuraylib::IType::TK_STRING) {
                return false;
            }
        }
    }

    out_new_handle = "uc_mdl_cm_" + std::to_string(next_id_++);
    compiled_db_names_[out_new_handle] = db_it->second;
    if (!overrides.empty()) {
        cloned_handle_overrides_[out_new_handle] = overrides;
    }
    return true;
}

bool MdlSdkContext::remove_compiled_handle(const std::string& compiled_handle) {
    std::lock_guard<std::recursive_mutex> lk(ctx_mutex_);
    cloned_handle_overrides_.erase(compiled_handle);
    auto ab_it = live_arg_blocks_.find(compiled_handle);
    if (ab_it != live_arg_blocks_.end()) {
        delete ab_it->second;
        live_arg_blocks_.erase(ab_it);
    }
    auto db_it = compiled_db_names_.find(compiled_handle);
    if (db_it == compiled_db_names_.end()) {
        return false;
    }
    const std::string db_name = db_it->second;
    compiled_db_names_.erase(db_it);
    bool still_referenced = false;
    for (const auto& kv : compiled_db_names_) {
        if (kv.second == db_name) {
            still_referenced = true;
            break;
        }
    }
    if (transaction_) {
        auto* tx = static_cast<mi::neuraylib::ITransaction*>(transaction_);
        if (!still_referenced) {
            tx->remove(db_name.c_str(), true);
            compiled_source_meta_.erase(db_name);
        }
        auto aux_it = compiled_aux_db_names_.find(compiled_handle);
        if (aux_it != compiled_aux_db_names_.end()) {
            for (const auto& aux : aux_it->second) {
                tx->remove(aux.c_str(), true);
            }
            compiled_aux_db_names_.erase(aux_it);
        }
    }
    return true;
}

void MdlSdkContext::clear_compiled_materials() {
    std::lock_guard<std::recursive_mutex> lk(ctx_mutex_);
    clear_live_arg_blocks();
    cloned_handle_overrides_.clear();
    compiled_source_meta_.clear();
    if (transaction_) {
        auto* tx = static_cast<mi::neuraylib::ITransaction*>(transaction_);
        for (const auto& kv : compiled_db_names_) {
            tx->remove(kv.second.c_str(), true);
        }
        for (const auto& kv : compiled_aux_db_names_) {
            for (const auto& aux : kv.second) {
                tx->remove(aux.c_str(), true);
            }
        }
    }
    compiled_aux_db_names_.clear();
    compiled_db_names_.clear();
}

bool MdlSdkContext::supports_live_arg_block_params(
    const std::string& compiled_handle,
    const std::vector<std::string>& param_names
) const {
    std::lock_guard<std::recursive_mutex> lk(ctx_mutex_);
    if (!initialized_ || !transaction_ || param_names.empty()) return false;
    auto it = live_arg_blocks_.find(compiled_handle);
    if (it == live_arg_blocks_.end() || !it->second) return false;
    const LiveArgBlock* ab = it->second;
    if (!ab->arg_block || !ab->layout) {
        if (ab->cached_fields.empty() || ab->cached_bytes.empty()) return false;
        const size_t bsz = ab->cached_bytes.size();
        for (const auto& pname : param_names) {
            auto fit = ab->cached_fields.find(pname);
            if (fit == ab->cached_fields.end()) return false;
            const auto& fd = fit->second;
            if (fd.byte_size == 0u || static_cast<size_t>(fd.offset) + fd.byte_size > bsz) return false;
        }
        return true;
    }

    auto* tx = static_cast<mi::neuraylib::ITransaction*>(transaction_);
    mi::base::Handle<const mi::neuraylib::ICompiled_material> cm(
        tx->access<mi::neuraylib::ICompiled_material>(ab->compiled_db_name.c_str()));
    if (!cm) return false;

    const mi::Size ab_size = ab->arg_block->get_size();
    for (const auto& pname : param_names) {
        auto pit = ab->param_to_index.find(pname);
        if (pit == ab->param_to_index.end()) return false;
        const mi::Size arg_idx = pit->second;
        mi::neuraylib::Target_value_layout_state lstate = ab->layout->get_nested_state(arg_idx);
        mi::neuraylib::IValue::Kind ek = mi::neuraylib::IValue::VK_FLOAT;
        mi::Size arg_size = 0;
        const mi::Size off = ab->layout->get_layout(ek, arg_size, lstate);
        if (off == ~mi::Size(0) || arg_size == 0 || off + arg_size > ab_size) return false;
        if (!is_live_updatable_value_kind(ek)) return false;
        mi::base::Handle<const mi::neuraylib::IValue> cur_val(cm->get_argument(arg_idx));
        mi::base::Handle<const mi::neuraylib::IType> pt(cur_val ? cur_val->get_type() : nullptr);
        if (!pt) return false;
    }
    return true;
}

std::vector<std::string> MdlSdkContext::get_live_arg_block_param_names(
    const std::string& compiled_handle
) const {
    std::lock_guard<std::recursive_mutex> lk(ctx_mutex_);
    std::vector<std::string> names;
    auto it = live_arg_blocks_.find(compiled_handle);
    if (it == live_arg_blocks_.end() || !it->second) {
        return names;
    }
    const LiveArgBlock* ab = it->second;
    if (!ab->layout || !ab->arg_block) {
        for (const auto& kv : ab->cached_fields) {
            names.push_back(kv.first);
        }
        std::sort(names.begin(), names.end());
        return names;
    }
    const mi::Size ab_size = ab->arg_block->get_size();
    for (const auto& kv : ab->param_to_index) {
        mi::neuraylib::Target_value_layout_state lstate = ab->layout->get_nested_state(kv.second);
        mi::neuraylib::IValue::Kind ek = mi::neuraylib::IValue::VK_FLOAT;
        mi::Size arg_size = 0;
        const mi::Size off = ab->layout->get_layout(ek, arg_size, lstate);
        if (off != ~mi::Size(0) && arg_size > 0 && off + arg_size <= ab_size && is_live_updatable_value_kind(ek)) {
            names.push_back(kv.first);
        }
    }
    std::sort(names.begin(), names.end());
    return names;
}

bool MdlSdkContext::update_material_arguments(
    const std::string& compiled_handle,
    const std::unordered_map<std::string, MdlParamOverride>& updates,
    std::vector<uint8_t>& out_arg_block_bytes,
    std::string& out_error
) {
    std::lock_guard<std::recursive_mutex> lk(ctx_mutex_);
    out_arg_block_bytes.clear();
    out_error.clear();
    last_error_.clear();
    if (!initialized_ || !mdl_factory_ || !transaction_) {
        out_error = "MdlSdkContext not initialized";
        return false;
    }
    if (updates.empty()) {
        out_error = "No updates supplied";
        return false;
    }
    auto it = live_arg_blocks_.find(compiled_handle);
    if (it == live_arg_blocks_.end() || !it->second) {
        out_error = "No live argument block for handle: " + compiled_handle;
        return false;
    }
    LiveArgBlock* ab = it->second;
    if (!ab->arg_block || !ab->layout || ab->arg_block->get_size() == 0) {
        if (ab->cached_fields.empty() || ab->cached_bytes.empty()) {
            out_error = "Empty argument block or missing layout for handle: " + compiled_handle;
            return false;
        }
        std::vector<uint8_t> backup = ab->cached_bytes;
        auto rollback_c = [&]() { ab->cached_bytes = backup; };
        const size_t bsz = ab->cached_bytes.size();
        for (const auto& kv : updates) {
            auto fit = ab->cached_fields.find(kv.first);
            if (fit == ab->cached_fields.end()) {
                rollback_c();
                out_error = "Parameter '" + kv.first + "' not in cached argument block";
                return false;
            }
            const auto& fd = fit->second;
            const auto& ov = kv.second;
            if (ov.kind == MdlParamOverride::K_TEXTURE || ov.kind == MdlParamOverride::K_STRING
                || static_cast<size_t>(fd.offset) + fd.byte_size > bsz) {
                rollback_c();
                out_error = "Invalid cached override for '" + kv.first + "'";
                return false;
            }
            uint8_t* dst = ab->cached_bytes.data() + fd.offset;
            const auto vk = static_cast<mi::neuraylib::IValue::Kind>(fd.value_kind);
            if (vk == mi::neuraylib::IValue::VK_FLOAT && fd.byte_size >= sizeof(float)) {
                float fv = ov.f[0];
                std::memcpy(dst, &fv, sizeof(float));
            } else if (vk == mi::neuraylib::IValue::VK_DOUBLE && fd.byte_size >= sizeof(double)) {
                double dv = static_cast<double>(ov.f[0]);
                std::memcpy(dst, &dv, sizeof(double));
            } else if (vk == mi::neuraylib::IValue::VK_BOOL && fd.byte_size >= 1u) {
                bool bv = (ov.kind == MdlParamOverride::K_BOOL) ? ov.b : (ov.kind == MdlParamOverride::K_INT ? (ov.i != 0) : (ov.f[0] != 0.0f));
                std::memset(dst, 0, fd.byte_size);
                dst[0] = bv ? 1u : 0u;
            } else if (vk == mi::neuraylib::IValue::VK_INT && fd.byte_size >= sizeof(int32_t)) {
                int32_t iv = (ov.kind == MdlParamOverride::K_INT) ? ov.i : (ov.kind == MdlParamOverride::K_BOOL ? (ov.b ? 1 : 0) : static_cast<int32_t>(std::lround(ov.f[0])));
                std::memcpy(dst, &iv, sizeof(int32_t));
            } else if (vk == mi::neuraylib::IValue::VK_COLOR && fd.byte_size >= 3u * sizeof(float)) {
                std::memcpy(dst, ov.f, 3u * sizeof(float));
            } else if (vk == mi::neuraylib::IValue::VK_VECTOR && fd.vec_len > 0u) {
                const uint32_t n = std::min<uint32_t>(fd.vec_len, 4u);
                const auto ak = static_cast<mi::neuraylib::IType::Kind>(fd.atomic_kind);
                if (ak == mi::neuraylib::IType::TK_INT && fd.byte_size >= static_cast<size_t>(n) * sizeof(int32_t)) {
                    for (uint32_t k = 0; k < n; ++k) {
                        int32_t iv = static_cast<int32_t>(std::lround(ov.f[k]));
                        std::memcpy(dst + static_cast<size_t>(k) * sizeof(int32_t), &iv, sizeof(int32_t));
                    }
                } else if (ak == mi::neuraylib::IType::TK_DOUBLE && fd.byte_size >= static_cast<size_t>(n) * sizeof(double)) {
                    for (uint32_t k = 0; k < n; ++k) {
                        double dv = static_cast<double>(ov.f[k]);
                        std::memcpy(dst + static_cast<size_t>(k) * sizeof(double), &dv, sizeof(double));
                    }
                } else if (fd.byte_size >= static_cast<size_t>(n) * sizeof(float)) {
                    std::memcpy(dst, ov.f, static_cast<size_t>(n) * sizeof(float));
                } else {
                    rollback_c();
                    out_error = "Cached vector stride mismatch for '" + kv.first + "'";
                    return false;
                }
            } else {
                rollback_c();
                out_error = "Unsupported cached parameter kind for '" + kv.first + "'";
                return false;
            }
        }
        out_arg_block_bytes = ab->cached_bytes;
        return true;
    }

    auto* fac = static_cast<mi::neuraylib::IMdl_factory*>(mdl_factory_);
    auto* tx = static_cast<mi::neuraylib::ITransaction*>(transaction_);
    mi::base::Handle<mi::neuraylib::IValue_factory> vf(fac->create_value_factory(tx));
    mi::base::Handle<const mi::neuraylib::ICompiled_material> cm(
        tx->access<mi::neuraylib::ICompiled_material>(ab->compiled_db_name.c_str()));
    if (!vf || !cm) {
        out_error = "Failed to access value factory or compiled material";
        return false;
    }

    char* ab_data = ab->arg_block->get_data();
    const mi::Size ab_size = ab->arg_block->get_size();
    std::vector<uint8_t> backup(reinterpret_cast<const uint8_t*>(ab_data),
                                reinterpret_cast<const uint8_t*>(ab_data) + ab_size);
    auto rollback = [&]() {
        std::memcpy(ab_data, backup.data(), ab_size);
    };

    for (const auto& kv : updates) {
        const std::string& pname = kv.first;
        const MdlParamOverride& ov = kv.second;
        auto pit = ab->param_to_index.find(pname);
        if (pit == ab->param_to_index.end()) {
            rollback();
            out_error = "Parameter '" + pname + "' not in class-compiled argument block";
            return false;
        }
        const mi::Size arg_idx = pit->second;
        mi::neuraylib::Target_value_layout_state lstate = ab->layout->get_nested_state(arg_idx);
        mi::neuraylib::IValue::Kind ek = mi::neuraylib::IValue::VK_FLOAT;
        mi::Size arg_size = 0;
        const mi::Size off = ab->layout->get_layout(ek, arg_size, lstate);
        if (off == ~mi::Size(0) || arg_size == 0 || off + arg_size > ab_size || !is_live_updatable_value_kind(ek)) {
            rollback();
            out_error = "Parameter '" + pname + "' is structural or not in layout";
            return false;
        }
        mi::base::Handle<const mi::neuraylib::IValue> cur_val(cm->get_argument(arg_idx));
        mi::base::Handle<const mi::neuraylib::IType> pt(cur_val ? cur_val->get_type() : nullptr);
        mi::base::Handle<mi::neuraylib::IValue> new_val(create_scalar_or_vec_value(vf.get(), pt.get(), ov));
        if (!new_val) {
            rollback();
            out_error = "Failed to construct MDL IValue for parameter '" + pname + "'";
            return false;
        }
        mi::base::Handle<UcTargetResourceCallback> res_cb(new UcTargetResourceCallback(tx, ab->target_code.get()));
        const mi::Sint32 rc = ab->layout->set_value(ab_data, new_val.get(), res_cb.get(), lstate);
        if (rc != 0) {
            rollback();
            out_error = "ITarget_value_layout::set_value failed (" + std::to_string(rc) + ") for '" + pname + "'";
            last_error_ = out_error;
            return false;
        }
    }

    out_arg_block_bytes.assign(reinterpret_cast<const uint8_t*>(ab_data),
                               reinterpret_cast<const uint8_t*>(ab_data) + ab_size);
    return true;
}

bool MdlSdkContext::generate_ptx_for_materials(
    const std::vector<std::string>& compiled_handles,
    MdlPtxCompileResult& out
) {
    std::lock_guard<std::recursive_mutex> lk(ctx_mutex_);
    out = MdlPtxCompileResult{};
    clear_live_arg_blocks();
    if (!initialized_ || !neuray_ || !mdl_factory_ || !transaction_) {
        out.error = "MdlSdkContext not initialized";
        return false;
    }
    if (compiled_handles.empty()) {
        out.error = "No compiled material handles supplied";
        return false;
    }

    std::vector<std::string> unique_handles;
    unique_handles.reserve(compiled_handles.size());
    for (const auto& h : compiled_handles) {
        if (!h.empty() && std::find(unique_handles.begin(), unique_handles.end(), h) == unique_handles.end()) {
            unique_handles.push_back(h);
        }
    }
    if (unique_handles.empty()) {
        out.error = "All compiled material handles were empty";
        return false;
    }

    auto* nr = static_cast<mi::neuraylib::INeuray*>(neuray_);
    auto* fac = static_cast<mi::neuraylib::IMdl_factory*>(mdl_factory_);
    auto* tx = static_cast<mi::neuraylib::ITransaction*>(transaction_);

    // Build deterministic persistent PTX disk cache key before inviting LLVM/PTX backend compile
    std::ostringstream key_ss;
    key_ss << "UCPTX001|v1|sdk=" << (nr->get_version() ? nr->get_version() : "unknown")
           << "|api=" << MI_NEURAYLIB_API_VERSION;
    const char* be_opts_sig = "sm_75;direct_call;ts=2;tr=16;ro=on;df=none;pdf=on;aux=on";
    key_ss << "|be=" << be_opts_sig;
#ifdef UC_HAS_OPTIX
    int cu_dev = -1;
    if (cudaGetDevice(&cu_dev) == cudaSuccess && cu_dev >= 0) {
        int maj = 0, min = 0, drv = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, cu_dev);
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, cu_dev);
        cudaDriverGetVersion(&drv);
        key_ss << "|gpu=" << maj << "." << min << "|drv=" << drv;
    }
#endif
    std::unordered_map<std::string, size_t> early_db_primary;
    for (size_t idx = 0; idx < unique_handles.size(); ++idx) {
        const std::string& handle = unique_handles[idx];
        auto it = compiled_db_names_.find(handle);
        if (it == compiled_db_names_.end()) {
            out.error = "Unknown compiled material handle: " + handle;
            return false;
        }
        mi::base::Handle<const mi::neuraylib::ICompiled_material> cm(
            tx->access<mi::neuraylib::ICompiled_material>(it->second.c_str()));
        if (!cm) {
            out.error = "Failed to access compiled material DB object for handle: " + handle;
            return false;
        }
        auto ep_it = early_db_primary.find(it->second);
        if (ep_it != early_db_primary.end()) {
            key_ss << "|slot=" << idx << "->p" << ep_it->second;
        } else {
            early_db_primary[it->second] = idx;
            const mi::base::Uuid ch = cm->get_hash();
            key_ss << "|slot=" << idx << ":" << std::hex << ch.m_id1 << "_" << ch.m_id2 << "_" << ch.m_id3 << "_" << ch.m_id4 << std::dec;
            auto sm_it = compiled_source_meta_.find(it->second);
            if (sm_it != compiled_source_meta_.end()) {
                key_ss << ";src=" << sm_it->second;
                const auto sep = sm_it->second.find('|');
                const std::string mfile = (sep == std::string::npos) ? sm_it->second : sm_it->second.substr(0, sep);
                const auto msig = stat_file_sig(mfile);
                if (msig.second > 0u) key_ss << "@" << msig.first << ":" << msig.second;
            }
            std::vector<std::string> rfiles;
            collect_compiled_material_resource_files(tx, cm.get(), rfiles);
            for (const auto& rf : rfiles) {
                const auto rsig = stat_file_sig(rf);
                key_ss << ";res=" << rf << "@" << rsig.first << ":" << rsig.second;
            }
        }
        auto cl_it = cloned_handle_overrides_.find(handle);
        if (cl_it != cloned_handle_overrides_.end()) {
            std::vector<std::string> okeys;
            okeys.reserve(cl_it->second.size());
            for (const auto& okv : cl_it->second) okeys.push_back(okv.first);
            std::sort(okeys.begin(), okeys.end());
            for (const auto& ok : okeys) {
                const auto& ov = cl_it->second.at(ok);
                key_ss << ";ov=" << ok << ":" << static_cast<int>(ov.kind)
                       << ":" << ov.f[0] << "," << ov.f[1] << "," << ov.f[2] << "," << ov.f[3]
                       << "," << ov.i << "," << (ov.b ? 1 : 0);
            }
        }
    }

    const std::string full_ptx_key = key_ss.str();
    const std::string ptx_hash_hex = hash_to_hex128(full_ptx_key);
    const fs::path ptx_cache_dir = resolve_mdl_ptx_cache_dir(sdk_bin_dir_);
    const fs::path ptx_cache_file = ptx_cache_dir.empty() ? fs::path{} : (ptx_cache_dir / (ptx_hash_hex + ".bin"));

    if (!ptx_cache_file.empty()) {
        std::vector<std::vector<ArgFieldDesc>> cached_slot_fields;
        if (read_mdl_ptx_cache(ptx_cache_file, full_ptx_key, out, cached_slot_fields)
            && out.slots.size() == unique_handles.size()) {
            for (size_t si = 0; si < unique_handles.size(); ++si) {
                const std::string& h = unique_handles[si];
                out.slots[si].compiled_handle = h;
                auto db_it = compiled_db_names_.find(h);
                if (db_it != compiled_db_names_.end()
                    && !out.slots[si].initial_arg_block.empty()
                    && si < cached_slot_fields.size()
                    && !cached_slot_fields[si].empty()) {
                    auto* lab = new LiveArgBlock();
                    lab->compiled_db_name = db_it->second;
                    lab->slot_index = static_cast<uint32_t>(si);
                    lab->cached_bytes = out.slots[si].initial_arg_block;
                    for (const auto& fd : cached_slot_fields[si]) {
                        lab->cached_fields[fd.name] = fd;
                    }
                    live_arg_blocks_[h] = lab;
                }
            }
            out.loaded_from_cache = true;
            out.ptx_cache_key = ptx_hash_hex;
            out.ok = true;
            return true;
        }
        out = MdlPtxCompileResult{};
    }

    mi::base::Handle<mi::neuraylib::IMdl_backend_api> be_api(
        nr->get_api_component<mi::neuraylib::IMdl_backend_api>());
    if (!be_api) {
        out.error = "IMdl_backend_api unavailable";
        return false;
    }
    mi::base::Handle<mi::neuraylib::IMdl_backend> backend(
        be_api->get_backend(mi::neuraylib::IMdl_backend_api::MB_CUDA_PTX));
    if (!backend) {
        out.error = "MB_CUDA_PTX backend unavailable";
        return false;
    }

    backend->set_option("sm_version", "75");
    backend->set_option("tex_lookup_call_mode", "direct_call");
    backend->set_option("num_texture_spaces", "2");
    backend->set_option("num_texture_results", "16");
    backend->set_option("enable_ro_segment", "on");
    backend->set_option("df_handle_slot_mode", "none");
    backend->set_option("enable_pdf", "on");
    backend->set_option("enable_auxiliary", "on");

    mi::base::Handle<mi::neuraylib::IMdl_execution_context> ctx(fac->create_execution_context());
    mi::base::Handle<mi::neuraylib::ILink_unit> lu(backend->create_link_unit(tx, ctx.get()));
    if (!lu) {
        out.error = "create_link_unit failed: " + context_errors_string(ctx.get());
        return false;
    }

    struct PendingSlot {
        std::string handle;
        std::string cm_db_name;
        int64_t shared_primary_idx = -1;
        std::string base_fname;
        std::vector<mi::neuraylib::Target_function_description> descs;
        bool thin_walled = false;
        bool cutout_const_ok = false;
        float cutout_const = 1.0f;
        bool cutout_uv0_only = false;
        mi::base::Handle<const mi::neuraylib::IValue_resource> cutout_tex_res;
        int32_t cutout_tex_chan = 0;
        bool emit_int_const_ok = false;
        float emit_int_const[3] = {0.0f, 0.0f, 0.0f};
    };
    std::vector<PendingSlot> pending;
    pending.reserve(unique_handles.size());
    std::unordered_map<std::string, size_t> db_to_primary_idx;

    // Persistent backing strings so Target_function_description pointers remain valid during translate_link_unit
    std::vector<std::string> str_pool;
    str_pool.reserve(unique_handles.size() * 4u);

    size_t primary_link_idx = 0;
    for (size_t idx = 0; idx < unique_handles.size(); ++idx) {
        const std::string& handle = unique_handles[idx];
        auto it = compiled_db_names_.find(handle);
        if (it == compiled_db_names_.end()) {
            out.error = "Unknown compiled material handle: " + handle;
            return false;
        }
        mi::base::Handle<const mi::neuraylib::ICompiled_material> cm(
            tx->access<mi::neuraylib::ICompiled_material>(it->second.c_str()));
        if (!cm) {
            out.error = "Failed to access compiled material DB object for handle: " + handle;
            return false;
        }

        PendingSlot ps;
        ps.handle = handle;
        ps.cm_db_name = it->second;

        auto prim_it = db_to_primary_idx.find(it->second);
        if (prim_it != db_to_primary_idx.end()) {
            ps.shared_primary_idx = static_cast<int64_t>(prim_it->second);
            pending.push_back(std::move(ps));
            continue;
        }

        db_to_primary_idx[it->second] = idx;
        ps.base_fname = "__direct_callable__uc_mdl_" + std::to_string(primary_link_idx++);

        mi::base::Handle<const mi::neuraylib::IExpression> tw_e(cm->lookup_sub_expression("thin_walled"));
        read_constant_bool(cm.get(), tw_e.get(), ps.thin_walled);

        mi::base::Handle<const mi::neuraylib::IExpression> cut_e(cm->lookup_sub_expression("geometry.cutout_opacity"));
        ps.cutout_const_ok = read_constant_float(cm.get(), cut_e.get(), ps.cutout_const);
        if (!ps.cutout_const_ok && cut_e) {
            ps.cutout_uv0_only = is_cutout_uv0_only(tx, cm.get(), cut_e.get());
            if (ps.cutout_uv0_only) {
                if (!try_extract_pure_2d_cutout_tex(tx, cm.get(), cut_e.get(), ps.cutout_tex_res, ps.cutout_tex_chan)) {
                    ps.cutout_tex_res.reset();
                    ps.cutout_tex_chan = 0;
                }
            }
        }

        mi::base::Handle<const mi::neuraylib::IExpression> em_e(cm->lookup_sub_expression("surface.emission.intensity"));
        ps.emit_int_const_ok = read_constant_color(cm.get(), em_e.get(), ps.emit_int_const);

        str_pool.push_back(ps.base_fname + "_bsdf");
        const char* fn_bsdf = str_pool.back().c_str();
        str_pool.push_back(ps.base_fname + "_edf");
        const char* fn_edf = str_pool.back().c_str();
        str_pool.push_back(ps.base_fname + "_emit_int");
        const char* fn_emit = str_pool.back().c_str();
        str_pool.push_back(ps.base_fname + "_cutout");
        const char* fn_cut = str_pool.back().c_str();

        ps.descs.emplace_back("surface.scattering", fn_bsdf);
        ps.descs.emplace_back("surface.emission.emission", fn_edf);
        ps.descs.emplace_back("surface.emission.intensity", fn_emit);
        ps.descs.emplace_back("geometry.cutout_opacity", fn_cut);

        mi::Sint32 add_rc = lu->add_material(cm.get(), ps.descs.data(), ps.descs.size(), ctx.get());
        if (add_rc != 0) {
            out.error = "ILink_unit::add_material failed (" + std::to_string(add_rc) + ") for " + handle + ": " + context_errors_string(ctx.get());
            return false;
        }
        pending.push_back(std::move(ps));
    }

    mi::base::Handle<const mi::neuraylib::ITarget_code> tc(backend->translate_link_unit(lu.get(), ctx.get()));
    if (!tc) {
        out.error = "translate_link_unit failed: " + context_errors_string(ctx.get());
        return false;
    }

    const char* ptx_ptr = tc->get_code();
    const mi::Size ptx_sz = tc->get_code_size();
    if (!ptx_ptr || ptx_sz == 0) {
        out.error = "translate_link_unit returned empty PTX code";
        return false;
    }
    out.ptx_code.assign(ptx_ptr, ptx_sz);

    if (tc->get_ro_data_segment_count() > 0) {
        const char* rname = tc->get_ro_data_segment_name(0);
        if (rname) out.ro_segment_name = rname;
        const mi::Size rsz = tc->get_ro_data_segment_size(0);
        const char* rdata = tc->get_ro_data_segment_data(0);
        if (rdata && rsz > 0) {
            out.ro_data.resize(rsz);
            std::memcpy(out.ro_data.data(), rdata, rsz);
        }
    }

    for (mi::Size ci = 0, cn = tc->get_callable_function_count(); ci < cn; ++ci) {
        const char* cname = tc->get_callable_function(ci);
        out.callable_names.emplace_back(cname ? cname : "");
    }

    // Index 0 in ITarget_code is always the invalid texture slot; populate 1..N-1
    for (mi::Size ti = 1, tn = tc->get_texture_count(); ti < tn; ++ti) {
        MdlPtxTextureDesc td;
        td.index = static_cast<uint32_t>(ti);
        const char* tname = tc->get_texture(ti);
        td.db_name = tname ? tname : "";
        switch (tc->get_texture_shape(ti)) {
            case mi::neuraylib::ITarget_code::Texture_shape_3d: td.shape = 1u; break;
            case mi::neuraylib::ITarget_code::Texture_shape_cube: td.shape = 2u; break;
            case mi::neuraylib::ITarget_code::Texture_shape_ptex: td.shape = 3u; break;
            case mi::neuraylib::ITarget_code::Texture_shape_bsdf_data: td.shape = 4u; break;
            default: td.shape = 0u; break;
        }
        if (td.shape == 4u) {
            mi::Size rx = 0, ry = 0, rz = 0;
            const char* ptype = nullptr;
            const mi::Float32* df_ptr = tc->get_texture_df_data(ti, rx, ry, rz, ptype);
            if (df_ptr && rx > 0 && ry > 0 && rz > 0) {
                td.df_rx = static_cast<uint32_t>(rx);
                td.df_ry = static_cast<uint32_t>(ry);
                td.df_rz = static_cast<uint32_t>(rz);
                td.df_pixel_type = ptype ? ptype : "";
                const size_t nvox = static_cast<size_t>(rx) * static_cast<size_t>(ry) * static_cast<size_t>(rz);
                if (td.df_pixel_type == "Float32<3>") {
                    // CUDA 3D arrays do not support 3-channel (96-bit) float textures; pad to RGBA32F (float4).
                    td.df_channels = 4u;
                    td.df_data.resize(nvox * 4u);
                    for (size_t vi = 0; vi < nvox; ++vi) {
                        td.df_data[vi * 4u + 0u] = df_ptr[vi * 3u + 0u];
                        td.df_data[vi * 4u + 1u] = df_ptr[vi * 3u + 1u];
                        td.df_data[vi * 4u + 2u] = df_ptr[vi * 3u + 2u];
                        td.df_data[vi * 4u + 3u] = 1.0f;
                    }
                } else {
                    td.df_channels = 1u;
                    td.df_data.assign(df_ptr, df_ptr + nvox);
                }
            }
        } else if (tname && tname[0]) {
            mi::base::Handle<const mi::neuraylib::ITexture> t(tx->access<mi::neuraylib::ITexture>(tname));
            if (t) {
                td.gamma = t->get_effective_gamma(0, 0);
                const char* iname = t->get_image();
                if (iname && iname[0]) {
                    mi::base::Handle<const mi::neuraylib::IImage> im(tx->access<mi::neuraylib::IImage>(iname));
                    if (im) {
                        td.is_uvtile = im->is_uvtile();
                        const mi::Size n_tiles = im->get_frame_length(0);
                        if (td.is_uvtile && n_tiles > 0) {
                            for (mi::Size ui = 0; ui < n_tiles; ++ui) {
                                mi::Sint32 u = 0, v = 0;
                                im->get_uvtile_uv(0, ui, u, v);
                                const char* ufn = im->get_filename(0, ui);
                                td.uvtile_files.push_back(ufn ? norm_path_str(ufn) : "");
                                td.uvtile_u.push_back(u);
                                td.uvtile_v.push_back(v);
                            }
                            if (!td.uvtile_files.empty()) {
                                td.image_file = td.uvtile_files[0];
                            }
                        } else {
                            const char* fn = im->get_filename(0, 0);
                            if (fn && fn[0]) td.image_file = norm_path_str(fn);
                        }
                    }
                }
            }
        }
        out.textures.push_back(std::move(td));
    }

    // Light profiles: index 0 is invalid sentinel; populate 1 .. get_light_profile_count() - 1
    for (mi::Size li = 1, ln = tc->get_light_profile_count(); li < ln; ++li) {
        MdlPtxLightProfileDesc lpd;
        lpd.index = static_cast<uint32_t>(li);
        const char* lp_name = tc->get_light_profile(li);
        lpd.db_name = lp_name ? lp_name : "";
        mi::base::Handle<const mi::neuraylib::ILightprofile> lprof(
            (lp_name && lp_name[0]) ? tx->access<mi::neuraylib::ILightprofile>(lp_name) : nullptr);
        if (lprof) {
            const uint32_t rt = static_cast<uint32_t>(lprof->get_resolution_theta());
            const uint32_t rp = static_cast<uint32_t>(lprof->get_resolution_phi());
            const float* raw_data = lprof->get_data();
            if (rt >= 2u && rp >= 2u && raw_data) {
                lpd.res_theta = rt;
                lpd.res_phi = rp;
                lpd.theta_start = static_cast<float>(lprof->get_theta(0));
                lpd.phi_start = static_cast<float>(lprof->get_phi(0));
                lpd.theta_delta = static_cast<float>(lprof->get_theta(1)) - lpd.theta_start;
                lpd.phi_delta = static_cast<float>(lprof->get_phi(1)) - lpd.phi_start;
                const double mult = lprof->get_candela_multiplier();
                lpd.candela_multiplier = static_cast<float>(mult);

                const size_t grid_n = static_cast<size_t>(rt) * static_cast<size_t>(rp);
                lpd.eval_data.assign(raw_data, raw_data + grid_n);

                const size_t cdf_n = static_cast<size_t>(rt - 1u) + static_cast<size_t>(rt - 1u) * static_cast<size_t>(rp - 1u);
                lpd.cdf_data.assign(cdf_n, 0.0f);
                float sum_theta = 0.0f;
                float cos_theta0 = std::cos(lpd.theta_start);
                for (uint32_t t = 0; t < rt - 1u; ++t) {
                    const float cos_theta1 = std::cos(lpd.theta_start + static_cast<float>(t + 1u) * lpd.theta_delta);
                    const float mu = std::max(0.0f, cos_theta0 - cos_theta1);
                    cos_theta0 = cos_theta1;

                    float* cdf_phi = lpd.cdf_data.data() + (rt - 1u) + static_cast<size_t>(t) * (rp - 1u);
                    float sum_phi = 0.0f;
                    for (uint32_t p = 0; p < rp - 1u; ++p) {
                        const float v = std::max(0.0f, raw_data[static_cast<size_t>(p) * rt + t])
                            + std::max(0.0f, raw_data[static_cast<size_t>(p) * rt + t + 1u])
                            + std::max(0.0f, raw_data[static_cast<size_t>(p + 1u) * rt + t])
                            + std::max(0.0f, raw_data[static_cast<size_t>(p + 1u) * rt + t + 1u]);
                        sum_phi += v * mu;
                        cdf_phi[p] = sum_phi;
                    }
                    if (sum_phi > 0.0f) {
                        for (uint32_t p = 0; p < rp - 2u; ++p) cdf_phi[p] /= sum_phi;
                    } else {
                        for (uint32_t p = 0; p < rp - 2u; ++p) cdf_phi[p] = static_cast<float>(p + 1u) / static_cast<float>(rp - 1u);
                    }
                    cdf_phi[rp - 2u] = 1.0f;

                    sum_theta += sum_phi;
                    lpd.cdf_data[t] = sum_theta;
                }
                const float total_power_norm = sum_theta * 0.25f * std::fabs(lpd.phi_delta);
                if (sum_theta > 0.0f) {
                    for (uint32_t t = 0; t < rt - 2u; ++t) lpd.cdf_data[t] /= sum_theta;
                } else {
                    for (uint32_t t = 0; t < rt - 2u; ++t) lpd.cdf_data[t] = static_cast<float>(t + 1u) / static_cast<float>(rt - 1u);
                }
                lpd.cdf_data[rt - 2u] = 1.0f;
                lpd.total_power = static_cast<float>(static_cast<double>(total_power_norm) * mult);
                lpd.valid = true;
            }
        }
        out.light_profiles.push_back(std::move(lpd));
    }

    // BSDF measurements: index 0 is invalid sentinel; populate 1 .. get_bsdf_measurement_count() - 1
    auto prepare_bsdf_part = [](
        const mi::neuraylib::IBsdf_isotropic_data* dataset,
        MdlPtxBsdfPartDesc& part_out
    ) {
        if (!dataset) return;
        const uint32_t rt = static_cast<uint32_t>(dataset->get_resolution_theta());
        const uint32_t rp = static_cast<uint32_t>(dataset->get_resolution_phi());
        const uint32_t nch = (dataset->get_type() == mi::neuraylib::BSDF_SCALAR) ? 1u : 3u;
        mi::base::Handle<const mi::neuraylib::IBsdf_buffer> buf(dataset->get_bsdf_buffer());
        const mi::Float32* src = buf ? buf->get_data() : nullptr;
        if (rt == 0u || rp == 0u || !src) return;

        part_out.has_data = true;
        part_out.res_theta = rt;
        part_out.res_phi = rp;
        part_out.num_channels = nch;

        const size_t cdf_theta_sz = static_cast<size_t>(rt) * static_cast<size_t>(rt);
        const size_t cdf_phi_sz = cdf_theta_sz * static_cast<size_t>(rp);
        part_out.sample_data.assign(cdf_theta_sz + cdf_phi_sz, 0.0f);
        part_out.albedo_data.assign(rt, 0.0f);

        float* s_theta_cdf = part_out.sample_data.data();
        float* s_phi_cdf = part_out.sample_data.data() + cdf_theta_sz;

        constexpr double kHalfPi = 1.57079632679489661923;
        constexpr double kPi = 3.14159265358979323846;
        const float step_theta = static_cast<float>(kHalfPi / static_cast<double>(rt));
        const float step_phi = static_cast<float>(kPi / static_cast<double>(rp));

        float max_albedo = 0.0f;
        for (uint32_t t_in = 0; t_in < rt; ++t_in) {
            float sum_theta = 0.0f;
            float sin_theta0_sq = 0.0f;
            for (uint32_t t_out = 0; t_out < rt; ++t_out) {
                const float sin_theta1 = std::sin(static_cast<float>(t_out + 1u) * step_theta);
                const float sin_theta1_sq = sin_theta1 * sin_theta1;
                const float mu = std::max(0.0f, (sin_theta1_sq - sin_theta0_sq) * step_phi * 0.5f);
                sin_theta0_sq = sin_theta1_sq;

                const size_t off_p = (static_cast<size_t>(t_in) * rt + t_out) * rp;
                const size_t off_p2 = (static_cast<size_t>(t_out) * rt + t_in) * rp;
                float sum_phi = 0.0f;
                for (uint32_t p_out = 0; p_out < rp; ++p_out) {
                    const size_t i1 = off_p + p_out;
                    const size_t i2 = off_p2 + p_out;
                    float val = 0.0f;
                    if (nch == 3u) {
                        const float m1 = std::max({src[3u * i1 + 0u], src[3u * i1 + 1u], src[3u * i1 + 2u], 0.0f});
                        const float m2 = std::max({src[3u * i2 + 0u], src[3u * i2 + 1u], src[3u * i2 + 2u], 0.0f});
                        val = m1 + m2;
                    } else {
                        val = std::max(src[i1], 0.0f) + std::max(src[i2], 0.0f);
                    }
                    sum_phi += val * mu;
                    s_phi_cdf[i1] = sum_phi;
                }
                if (sum_phi > 0.0f) {
                    for (uint32_t p_out = 0; p_out < rp; ++p_out) {
                        s_phi_cdf[off_p + p_out] /= sum_phi;
                    }
                    s_phi_cdf[off_p + (rp - 1u)] = 1.0f;
                } else {
                    for (uint32_t p_out = 0; p_out < rp; ++p_out) {
                        s_phi_cdf[off_p + p_out] = static_cast<float>(p_out + 1u) / static_cast<float>(rp);
                    }
                }
                sum_theta += sum_phi;
                s_theta_cdf[static_cast<size_t>(t_in) * rt + t_out] = sum_theta;
            }
            if (sum_theta > max_albedo) max_albedo = sum_theta;
            part_out.albedo_data[t_in] = sum_theta;
            const size_t row_off = static_cast<size_t>(t_in) * rt;
            if (sum_theta > 0.0f) {
                for (uint32_t t_out = 0; t_out < rt; ++t_out) {
                    s_theta_cdf[row_off + t_out] /= sum_theta;
                }
                s_theta_cdf[row_off + (rt - 1u)] = 1.0f;
            } else {
                for (uint32_t t_out = 0; t_out < rt; ++t_out) {
                    s_theta_cdf[row_off + t_out] = static_cast<float>(t_out + 1u) / static_cast<float>(rt);
                }
            }
        }
        part_out.max_albedo = max_albedo;

        // CUDA 3D array: float4 (RGBA32F) for 3-channel RGB (96-bit float3 unsupported by CUDA), else R32F
        const uint32_t dst_ch = (nch == 3u) ? 4u : 1u;
        part_out.eval_data.resize(static_cast<size_t>(dst_ch) * rt * rt * rp);
        for (uint32_t t_in = 0; t_in < rt; ++t_in) {
            for (uint32_t t_out = 0; t_out < rt; ++t_out) {
                const size_t off_p = (static_cast<size_t>(t_in) * rt + t_out) * rp;
                const size_t off_p2 = (static_cast<size_t>(t_out) * rt + t_in) * rp;
                for (uint32_t p_out = 0; p_out < rp; ++p_out) {
                    const size_t i1 = off_p + p_out;
                    const size_t i2 = off_p2 + p_out;
                    if (nch == 3u) {
                        part_out.eval_data[4u * i1 + 0u] = 0.5f * (src[3u * i1 + 0u] + src[3u * i2 + 0u]);
                        part_out.eval_data[4u * i1 + 1u] = 0.5f * (src[3u * i1 + 1u] + src[3u * i2 + 1u]);
                        part_out.eval_data[4u * i1 + 2u] = 0.5f * (src[3u * i1 + 2u] + src[3u * i2 + 2u]);
                        part_out.eval_data[4u * i1 + 3u] = 1.0f;
                    } else {
                        part_out.eval_data[i1] = 0.5f * (src[i1] + src[i2]);
                    }
                }
            }
        }
    };

    for (mi::Size bi = 1, bn = tc->get_bsdf_measurement_count(); bi < bn; ++bi) {
        MdlPtxBsdfMeasurementDesc bmd;
        bmd.index = static_cast<uint32_t>(bi);
        const char* bm_name = tc->get_bsdf_measurement(bi);
        bmd.db_name = bm_name ? bm_name : "";
        mi::base::Handle<const mi::neuraylib::IBsdf_measurement> bm(
            (bm_name && bm_name[0]) ? tx->access<mi::neuraylib::IBsdf_measurement>(bm_name) : nullptr);
        if (bm) {
            mi::base::Handle<const mi::neuraylib::IBsdf_isotropic_data> refl(
                bm->get_reflection<mi::neuraylib::IBsdf_isotropic_data>());
            mi::base::Handle<const mi::neuraylib::IBsdf_isotropic_data> trans(
                bm->get_transmission<mi::neuraylib::IBsdf_isotropic_data>());
            prepare_bsdf_part(refl.get(), bmd.parts[0]);
            prepare_bsdf_part(trans.get(), bmd.parts[1]);
        }
        out.bsdf_measurements.push_back(std::move(bmd));
    }

    out.slots.reserve(pending.size());
    std::vector<std::vector<ArgFieldDesc>> slot_fields(pending.size());
    std::vector<mi::Size> ab_idx_per_slot(pending.size(), ~mi::Size(0));
    auto* fac_arg = static_cast<mi::neuraylib::IMdl_factory*>(mdl_factory_);
    mi::base::Handle<mi::neuraylib::IValue_factory> vf_arg(fac_arg->create_value_factory(tx));

    for (size_t si = 0; si < pending.size(); ++si) {
        const auto& ps = pending[si];
        MdlPtxMaterialSlot ms;
        mi::Size ab_idx = ~mi::Size(0);
        if (ps.shared_primary_idx >= 0 && static_cast<size_t>(ps.shared_primary_idx) < out.slots.size()) {
            const size_t pidx = static_cast<size_t>(ps.shared_primary_idx);
            ms = out.slots[pidx];
            ms.compiled_handle = ps.handle;
            ms.initial_arg_block.clear();
            ab_idx = ab_idx_per_slot[pidx];
        } else {
            ms.compiled_handle = ps.handle;
            ms.base_fname = ps.base_fname;
            ms.thin_walled = ps.thin_walled;
            ms.cutout_is_const = ps.cutout_const_ok;
            ms.cutout_const = ps.cutout_const;
            ms.emission_intensity_is_const = ps.emit_int_const_ok;
            ms.emission_intensity_const[0] = ps.emit_int_const[0];
            ms.emission_intensity_const[1] = ps.emit_int_const[1];
            ms.emission_intensity_const[2] = ps.emit_int_const[2];

            const auto& d_bsdf = ps.descs[0];
            if (d_bsdf.return_code == 0 && d_bsdf.function_index != ~mi::Size(0)
                && d_bsdf.distribution_kind == mi::neuraylib::ITarget_code::DK_BSDF) {
                ms.has_bsdf = true;
                ms.bsdf_func_index = static_cast<uint32_t>(d_bsdf.function_index);
                const mi::Size aux_idx = d_bsdf.function_index + 4u;
                if (aux_idx < out.callable_names.size()) {
                    const std::string& aux_name = out.callable_names[aux_idx];
                    const std::string suffix = "_auxiliary";
                    if (aux_name.size() >= suffix.size()
                        && aux_name.compare(aux_name.size() - suffix.size(), suffix.size(), suffix) == 0) {
                        ms.has_bsdf_aux = true;
                        ms.bsdf_aux_func_index = static_cast<uint32_t>(aux_idx);
                    }
                }
            }
            const auto& d_edf = ps.descs[1];
            if (d_edf.return_code == 0 && d_edf.function_index != ~mi::Size(0)
                && d_edf.distribution_kind == mi::neuraylib::ITarget_code::DK_EDF) {
                ms.has_emission_edf = true;
                ms.edf_func_index = static_cast<uint32_t>(d_edf.function_index);
            }
            const auto& d_emit = ps.descs[2];
            if (d_emit.return_code == 0 && d_emit.function_index != ~mi::Size(0)
                && d_emit.distribution_kind == mi::neuraylib::ITarget_code::DK_NONE) {
                ms.has_emission_intensity_expr = true;
                ms.emission_intensity_func_index = static_cast<uint32_t>(d_emit.function_index);
            }
            const auto& d_cut = ps.descs[3];
            if (d_cut.return_code == 0 && d_cut.function_index != ~mi::Size(0)
                && d_cut.distribution_kind == mi::neuraylib::ITarget_code::DK_NONE) {
                ms.has_cutout_expr = true;
                ms.cutout_func_index = static_cast<uint32_t>(d_cut.function_index);
                ms.cutout_uv0_only = ps.cutout_uv0_only;
                if (ps.cutout_tex_res) {
                    const mi::Uint32 tidx = tc->get_known_resource_index(tx, ps.cutout_tex_res.get());
                    if (tidx > 0u && tidx < tc->get_texture_count()
                        && tc->get_texture_shape(tidx) == mi::neuraylib::ITarget_code::Texture_shape_2d) {
                        ms.cutout_tex_idx = static_cast<int32_t>(tidx);
                        ms.cutout_tex_chan = ps.cutout_tex_chan;
                    }
                }
            }

            for (const auto& d : ps.descs) {
                if (d.return_code == 0 && d.function_index != ~mi::Size(0)) {
                    const mi::Size cand = tc->get_callable_function_argument_block_index(d.function_index);
                    if (cand != ~mi::Size(0)) {
                        ab_idx = cand;
                        break;
                    }
                }
            }
        }
        ab_idx_per_slot[si] = ab_idx;

        if (ab_idx != ~mi::Size(0) && ab_idx < tc->get_argument_block_count()) {
            mi::base::Handle<const mi::neuraylib::ITarget_argument_block> orig_ab(tc->get_argument_block(ab_idx));
            mi::base::Handle<const mi::neuraylib::ITarget_value_layout> layout(tc->get_argument_block_layout(ab_idx));
            if (orig_ab && layout && orig_ab->get_size() > 0) {
                mi::base::Handle<mi::neuraylib::ITarget_argument_block> cloned_ab(orig_ab->clone());
                if (cloned_ab) {
                    auto db_it = compiled_db_names_.find(ps.handle);
                    if (db_it != compiled_db_names_.end()) {
                        mi::base::Handle<const mi::neuraylib::ICompiled_material> cm(
                            tx->access<mi::neuraylib::ICompiled_material>(db_it->second.c_str()));
                        if (cm) {
                            auto* lab = new LiveArgBlock();
                            lab->compiled_db_name = db_it->second;
                            lab->target_code = tc;
                            lab->arg_block = cloned_ab;
                            lab->layout = layout;
                            lab->slot_index = static_cast<uint32_t>(si);
                            const mi::Size n_elem = layout->get_num_elements();
                            const mi::Size n_par = std::min(cm->get_parameter_count(), n_elem);
                            const mi::Size ab_sz_chk = cloned_ab->get_size();
                            for (mi::Size pi = 0; pi < n_par; ++pi) {
                                const char* pname = cm->get_parameter_name(pi);
                                if (pname && pname[0]) {
                                    lab->param_to_index[pname] = pi;
                                    mi::neuraylib::Target_value_layout_state ls = layout->get_nested_state(pi);
                                    mi::neuraylib::IValue::Kind ek = mi::neuraylib::IValue::VK_FLOAT;
                                    mi::Size asz = 0;
                                    const mi::Size off = layout->get_layout(ek, asz, ls);
                                    if (off != ~mi::Size(0) && asz > 0 && off + asz <= ab_sz_chk && is_live_updatable_value_kind(ek)) {
                                        ArgFieldDesc afd;
                                        afd.name = pname;
                                        afd.offset = static_cast<uint32_t>(off);
                                        afd.byte_size = static_cast<uint32_t>(asz);
                                        afd.value_kind = static_cast<int32_t>(ek);
                                        mi::base::Handle<const mi::neuraylib::IValue> cv(cm->get_argument(pi));
                                        mi::base::Handle<const mi::neuraylib::IType> ct(cv ? cv->get_type() : nullptr);
                                        mi::base::Handle<const mi::neuraylib::IType> bct(ct ? ct->skip_all_type_aliases() : nullptr);
                                        if (bct && bct->get_kind() == mi::neuraylib::IType::TK_VECTOR) {
                                            mi::base::Handle<const mi::neuraylib::IType_vector> vt(bct->get_interface<mi::neuraylib::IType_vector>());
                                            if (vt) {
                                                afd.vec_len = static_cast<uint32_t>(vt->get_size());
                                                mi::base::Handle<const mi::neuraylib::IType_atomic> at(vt->get_element_type());
                                                if (at) afd.atomic_kind = static_cast<int32_t>(at->get_kind());
                                            }
                                        }
                                        lab->cached_fields[pname] = afd;
                                        slot_fields[si].push_back(std::move(afd));
                                    }
                                }
                            }
                            // Apply per-handle scalar overrides onto cloned argument block before copying bytes
                            auto cl_it = cloned_handle_overrides_.find(ps.handle);
                            if (cl_it != cloned_handle_overrides_.end() && vf_arg) {
                                char* ab_data = cloned_ab->get_data();
                                const mi::Size ab_size = cloned_ab->get_size();
                                mi::base::Handle<UcTargetResourceCallback> res_cb(
                                    new UcTargetResourceCallback(tx, tc.get()));
                                for (const auto& okv : cl_it->second) {
                                    auto pit = lab->param_to_index.find(okv.first);
                                    if (pit == lab->param_to_index.end()) continue;
                                    mi::neuraylib::Target_value_layout_state lstate = layout->get_nested_state(pit->second);
                                    mi::neuraylib::IValue::Kind ek = mi::neuraylib::IValue::VK_FLOAT;
                                    mi::Size arg_size = 0;
                                    const mi::Size off = layout->get_layout(ek, arg_size, lstate);
                                    if (off == ~mi::Size(0) || arg_size == 0 || off + arg_size > ab_size || !is_live_updatable_value_kind(ek)) {
                                        continue;
                                    }
                                    mi::base::Handle<const mi::neuraylib::IValue> cur_val(cm->get_argument(pit->second));
                                    mi::base::Handle<const mi::neuraylib::IType> pt(cur_val ? cur_val->get_type() : nullptr);
                                    mi::base::Handle<mi::neuraylib::IValue> new_val(create_scalar_or_vec_value(vf_arg.get(), pt.get(), okv.second));
                                    if (new_val) {
                                        layout->set_value(ab_data, new_val.get(), res_cb.get(), lstate);
                                    }
                                }
                            }
                            live_arg_blocks_[ps.handle] = lab;
                        }
                    }
                    const uint8_t* raw_ptr = reinterpret_cast<const uint8_t*>(cloned_ab->get_data());
                    const mi::Size raw_sz = cloned_ab->get_size();
                    ms.initial_arg_block.assign(raw_ptr, raw_ptr + raw_sz);
                }
            }
        }

        out.slots.push_back(std::move(ms));
    }

    out.loaded_from_cache = false;
    out.ptx_cache_key = ptx_hash_hex;
    if (!ptx_cache_file.empty()) {
        write_mdl_ptx_cache(ptx_cache_file, full_ptx_key, out, slot_fields);
    }

    out.ok = true;
    return true;
}

}  // namespace uc_mdl
