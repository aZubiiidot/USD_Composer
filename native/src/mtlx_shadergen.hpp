#pragma once

#include <string>
#include <vector>

namespace uc_mtlx {

struct MtlxParamDesc {
    std::string name;      // Generated shader variable name, e.g. "UNoiseC_freq" or "SR_Mat_emission_luminance"
    std::string path;      // Original MaterialX element path, e.g. "NG_Mat/UNoiseC__freq" or "SR_Mat/emission_luminance"
    std::string mx_type;   // "float" | "color3" | "color4" | "vector2" | "vector3" | "vector4" | "integer" | "boolean" | "filename"
    std::string glsl_type; // "float" | "vec3" | "vec4" | "vec2" | "int" | "bool" | "sampler2D"
    std::string value;     // MaterialX formatted default/initial value string
};

struct MtlxValidateResult {
    bool ok = false;
    std::string message;
};

struct MtlxMdlGenResult {
    bool ok = false;
    std::string error;
    std::string mdl_code;
    std::string module_name;
    std::string material_name;
    std::vector<MtlxParamDesc> params;
    std::vector<std::string> texture_paths;
};

struct MtlxGlslGenResult {
    bool ok = false;
    std::string error;
    std::string fragment_source;
    std::vector<MtlxParamDesc> uniforms;
    std::vector<std::string> texture_paths;
};

class MtlxShaderGenContext {
public:
    static MtlxShaderGenContext& instance();

    bool ensure_initialized(const std::string& libraries_dir_utf8 = "");
    bool is_available() const;
    const std::string& libraries_dir() const { return libraries_dir_; }
    const std::string& last_error() const { return last_error_; }

    MtlxValidateResult validate(const std::string& mtlx_xml);
    MtlxMdlGenResult generate_mdl(const std::string& mtlx_xml, const std::string& material_name = "");
    MtlxGlslGenResult generate_gbuffer_glsl(const std::string& mtlx_xml, const std::string& material_name = "");

private:
    MtlxShaderGenContext() = default;
    ~MtlxShaderGenContext() = default;

    MtlxShaderGenContext(const MtlxShaderGenContext&) = delete;
    MtlxShaderGenContext& operator=(const MtlxShaderGenContext&) = delete;

    struct Impl;
    Impl* impl_ = nullptr;
    bool init_attempted_ = false;
    bool initialized_ = false;
    std::string libraries_dir_;
    std::string last_error_;
};

}  // namespace uc_mtlx
