#include "mtlx_shadergen.hpp"
#include "utf8_path.hpp"

#include <MaterialXCore/Document.h>
#include <MaterialXCore/Util.h>
#include <MaterialXFormat/File.h>
#include <MaterialXFormat/Util.h>
#include <MaterialXFormat/XmlIo.h>
#include <MaterialXGenGlsl/GlslShaderGenerator.h>
#include <MaterialXGenHw/HwConstants.h>
#include <MaterialXGenMdl/MdlShaderGenerator.h>
#include <MaterialXGenShader/DefaultColorManagementSystem.h>
#include <MaterialXGenShader/GenContext.h>
#include <MaterialXGenShader/Shader.h>
#include <MaterialXGenShader/ShaderStage.h>
#include <MaterialXGenShader/TypeDesc.h>
#include <MaterialXGenShader/UnitSystem.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <memory>
#include <mutex>
#include <regex>
#include <sstream>
#include <unordered_set>

namespace fs = std::filesystem;
namespace mx = MaterialX;

namespace uc_mtlx {

namespace {

std::string find_libraries_dir(const std::string& hint_utf8) {
    auto is_valid_libs = [](const fs::path& p) -> bool {
        std::error_code ec;
        return !p.empty()
            && fs::is_directory(p, ec)
            && fs::is_directory(p / "stdlib", ec)
            && fs::is_directory(p / "bxdf", ec);
    };

    if (!hint_utf8.empty()) {
        fs::path hp = uc_path::utf8_to_fs_path(hint_utf8);
        if (is_valid_libs(hp)) return uc_path::fs_path_to_utf8(hp.lexically_normal());
        if (is_valid_libs(hp / "libraries")) return uc_path::fs_path_to_utf8((hp / "libraries").lexically_normal());
    }

    std::string mod_dir_s = uc_path::module_dir_utf8(reinterpret_cast<const void*>(&find_libraries_dir));
    if (!mod_dir_s.empty()) {
        fs::path mod_dir = uc_path::utf8_to_fs_path(mod_dir_s);
        const fs::path candidates[] = {
            mod_dir / "libraries",
            mod_dir / "OpenUSD-SDK" / "libraries",
            mod_dir.parent_path() / "third_party" / "OpenUSD-SDK" / "libraries",
            mod_dir.parent_path().parent_path() / "third_party" / "OpenUSD-SDK" / "libraries",
            mod_dir.parent_path().parent_path().parent_path() / "third_party" / "OpenUSD-SDK" / "libraries",
        };
        for (const auto& c : candidates) {
            if (is_valid_libs(c)) {
                return uc_path::fs_path_to_utf8(c.lexically_normal());
            }
        }
    }

    std::error_code ec;
    fs::path cwd = fs::current_path(ec);
    if (!ec) {
        const fs::path cands[] = {
            cwd / "libraries",
            cwd / "third_party" / "OpenUSD-SDK" / "libraries",
        };
        for (const auto& c : cands) {
            if (is_valid_libs(c)) {
                return uc_path::fs_path_to_utf8(c.lexically_normal());
            }
        }
    }
    return {};
}

std::string mx_type_to_glsl(const mx::TypeDesc& td) {
    const std::string& nm = td.getName();
    if (nm == "float") return "float";
    if (nm == "integer") return "int";
    if (nm == "boolean") return "bool";
    if (nm == "vector2") return "vec2";
    if (nm == "color3" || nm == "vector3") return "vec3";
    if (nm == "color4" || nm == "vector4") return "vec4";
    if (nm == "matrix33") return "mat3";
    if (nm == "matrix44") return "mat4";
    if (nm == "filename") return "sampler2D";
    return nm;
}

mx::NodePtr find_target_material_or_shader(
    const mx::DocumentPtr& doc,
    const std::string& material_name,
    mx::NodePtr& out_surface_shader
) {
    out_surface_shader = nullptr;
    mx::NodePtr target_mat;
    if (!material_name.empty()) {
        for (const auto& m : doc->getMaterialNodes()) {
            if (m && m->getName() == material_name) {
                target_mat = m;
                break;
            }
        }
        if (!target_mat) {
            target_mat = doc->getNode(material_name);
        }
    }
    if (!target_mat) {
        auto mats = doc->getMaterialNodes();
        if (!mats.empty()) {
            target_mat = mats[0];
        }
    }
    if (target_mat) {
        auto shaders = mx::getShaderNodes(target_mat, mx::SURFACE_SHADER_TYPE_STRING);
        if (!shaders.empty()) {
            out_surface_shader = shaders[0];
        } else {
            mx::InputPtr ss_in = target_mat->getInput("surfaceshader");
            if (ss_in && !ss_in->getNodeName().empty()) {
                out_surface_shader = doc->getNode(ss_in->getNodeName());
            }
        }
        return target_mat;
    }

    // Fallback: locate top-level surfaceshader node directly
    for (const auto& n : doc->getNodes()) {
        if (n->getType() == mx::SURFACE_SHADER_TYPE_STRING) {
            out_surface_shader = n;
            return n;
        }
    }
    return nullptr;
}

std::vector<std::string> collect_texture_paths(const mx::DocumentPtr& doc) {
    std::vector<std::string> out;
    std::unordered_set<std::string> seen;
    for (const auto& elem : doc->traverseTree()) {
        mx::ValueElementPtr ve = elem->asA<mx::ValueElement>();
        if (!ve) continue;
        if (ve->getType() == "filename" && ve->hasValueString()) {
            const std::string& v = ve->getValueString();
            if (!v.empty() && seen.insert(v).second) {
                out.push_back(v);
            }
        }
    }
    return out;
}

std::vector<MtlxParamDesc> extract_stage_uniforms(const mx::ShaderStage& stage) {
    std::vector<MtlxParamDesc> out;
    std::unordered_set<std::string> seen;
    auto collect_blocks = [&](const mx::VariableBlockMap& bmap) {
        for (const auto& kv : bmap) {
            if (kv.first == mx::HW::PRIVATE_UNIFORMS || kv.first == mx::HW::LIGHT_DATA || kv.first == mx::HW::VERTEX_DATA) {
                continue;
            }
            const auto& block = kv.second;
            if (!block) continue;
            for (size_t i = 0; i < block->size(); ++i) {
                const mx::ShaderPort* port = (*block)[i];
                if (!port) continue;
                const std::string& var_name = port->getVariable();
                if (var_name.empty() || !seen.insert(var_name).second) continue;
                MtlxParamDesc pd;
                pd.name = var_name;
                pd.path = port->getPath();
                pd.mx_type = port->getType().getName();
                pd.glsl_type = mx_type_to_glsl(port->getType());
                pd.value = port->getValue() ? port->getValue()->getValueString() : "";
                out.push_back(std::move(pd));
            }
        }
    };
    collect_blocks(stage.getUniformBlocks());
    collect_blocks(stage.getInputBlocks());
    return out;
}

class UcGbufPackNodeImpl : public mx::ShaderNodeImpl {
public:
    static mx::ShaderNodeImplPtr create() {
        return std::make_shared<UcGbufPackNodeImpl>();
    }

    void emitFunctionCall(const mx::ShaderNode& node, mx::GenContext& context, mx::ShaderStage& stage) const override {
        DEFINE_SHADER_STAGE(stage, mx::Stage::PIXEL) {
            const mx::ShaderGenerator& sg = context.getShaderGenerator();
            sg.emitDependentFunctionCalls(node, context, stage);
            const char* pairs[][2] = {
                {"in_base_color", "_uc_res_base_color"},
                {"in_base_weight", "_uc_res_base_weight"},
                {"in_metallic", "_uc_res_metallic"},
                {"in_roughness", "_uc_res_roughness"},
                {"in_specular_weight", "_uc_res_specular_weight"},
                {"in_coat_weight", "_uc_res_coat_weight"},
                {"in_coat_roughness", "_uc_res_coat_roughness"},
                {"in_subsurface", "_uc_res_subsurface"},
                {"in_transmission", "_uc_res_transmission"},
                {"in_emission_color", "_uc_res_emission_color"},
                {"in_emission_weight", "_uc_res_emission_weight"},
                {"in_opacity", "_uc_res_opacity"},
                {"in_normal", "_uc_res_normal"},
            };
            for (const auto& pr : pairs) {
                const mx::ShaderInput* inp = node.getInput(pr[0]);
                if (inp) {
                    sg.emitLine(std::string(pr[1]) + " = " + sg.getUpstreamResult(inp, context), stage);
                }
            }
            emitOutputVariables(node, context, stage);
            const mx::ShaderOutput* outp = node.getOutput();
            if (outp) {
                sg.emitLine(outp->getVariable() + " = vec4(_uc_res_base_color, 1.0)", stage);
            }
        }
    }
};

std::string sanitize_ident(const std::string& s, const std::string& fb) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '_') out.push_back(static_cast<char>(c));
        else out.push_back('_');
    }
    if (out.empty() || std::isdigit(static_cast<unsigned char>(out[0]))) {
        out = fb + "_" + out;
    }
    return out;
}

}  // namespace

struct MtlxShaderGenContext::Impl {
    std::mutex mutex;
    mx::DocumentPtr stdlib;
    mx::StringSet stdlib_names;
    mx::ShaderGeneratorPtr mdl_gen;
    mx::ShaderGeneratorPtr glsl_gen;
    mx::FilePath libs_fp;
    mx::FilePath parent_fp;
};

MtlxShaderGenContext& MtlxShaderGenContext::instance() {
    static MtlxShaderGenContext inst;
    return inst;
}

bool MtlxShaderGenContext::ensure_initialized(const std::string& libraries_dir_utf8) {
    static std::mutex s_impl_init_mutex;
    {
        std::lock_guard<std::mutex> init_lk(s_impl_init_mutex);
        if (!impl_) {
            impl_ = new Impl();
        }
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (initialized_) return true;
    if (init_attempted_ && libraries_dir_utf8.empty()) return false;
    init_attempted_ = true;

    std::string found_dir = find_libraries_dir(libraries_dir_utf8);
    if (found_dir.empty()) {
        last_error_ = "Could not locate MaterialX libraries directory (stdlib/bxdf)";
        return false;
    }
    libraries_dir_ = found_dir;

    try {
        impl_->libs_fp = mx::FilePath(found_dir);
        impl_->parent_fp = impl_->libs_fp.getParentPath();
        impl_->stdlib = mx::createDocument();

        mx::FilePathVec lib_folders;
        const char* cand_folders[] = { "stdlib", "pbrlib", "bxdf", "lights", "targets", "cmlib", "nprlib" };
        fs::path root_p = uc_path::utf8_to_fs_path(found_dir);
        std::error_code ec;
        for (const char* f : cand_folders) {
            if (fs::is_directory(root_p / f, ec)) {
                lib_folders.emplace_back(f);
            }
        }
        mx::loadLibraries(lib_folders, mx::FileSearchPath(impl_->libs_fp), impl_->stdlib);
        for (const auto& ch : impl_->stdlib->getChildren()) {
            impl_->stdlib_names.insert(ch->getName());
        }

        // 1. MDL Generator
        impl_->mdl_gen = mx::MdlShaderGenerator::create();
        impl_->mdl_gen->registerTypeDefs(impl_->stdlib);
        {
            auto cms = mx::DefaultColorManagementSystem::create(impl_->mdl_gen->getTarget());
            cms->loadLibrary(impl_->stdlib);
            impl_->mdl_gen->setColorManagementSystem(cms);

            auto us = mx::UnitSystem::create(impl_->mdl_gen->getTarget());
            us->loadLibrary(impl_->stdlib);
            impl_->mdl_gen->setUnitSystem(us);
        }

        // 2. GLSL Generator + custom zero-overhead GBuffer channel sink implementation
        impl_->glsl_gen = mx::GlslShaderGenerator::create();
        impl_->glsl_gen->registerTypeDefs(impl_->stdlib);
        impl_->glsl_gen->registerImplementation("IM_uc_gbuf_pack_genglsl", UcGbufPackNodeImpl::create);
        {
            mx::NodeDefPtr nd = impl_->stdlib->addNodeDef("ND_uc_gbuf_pack", "color4", "uc_gbuf_pack");
            nd->addInput("in_base_color", "color3")->setValueString("0.8, 0.8, 0.8");
            nd->addInput("in_base_weight", "float")->setValueString("1.0");
            nd->addInput("in_metallic", "float")->setValueString("0.0");
            nd->addInput("in_roughness", "float")->setValueString("0.3");
            nd->addInput("in_specular_weight", "float")->setValueString("1.0");
            nd->addInput("in_coat_weight", "float")->setValueString("0.0");
            nd->addInput("in_coat_roughness", "float")->setValueString("0.0");
            nd->addInput("in_subsurface", "float")->setValueString("0.0");
            nd->addInput("in_transmission", "float")->setValueString("0.0");
            nd->addInput("in_emission_color", "color3")->setValueString("1.0, 1.0, 1.0");
            nd->addInput("in_emission_weight", "float")->setValueString("0.0");
            nd->addInput("in_opacity", "float")->setValueString("1.0");
            nd->addInput("in_normal", "vector3")->setValueString("0.0, 0.0, 1.0");
            mx::ImplementationPtr imp = impl_->stdlib->addImplementation("IM_uc_gbuf_pack_genglsl");
            imp->setNodeDef(nd);
            imp->setTarget("genglsl");
        }
        {
            auto cms = mx::DefaultColorManagementSystem::create(impl_->glsl_gen->getTarget());
            cms->loadLibrary(impl_->stdlib);
            impl_->glsl_gen->setColorManagementSystem(cms);

            auto us = mx::UnitSystem::create(impl_->glsl_gen->getTarget());
            us->loadLibrary(impl_->stdlib);
            impl_->glsl_gen->setUnitSystem(us);
        }

        initialized_ = true;
        last_error_.clear();
        return true;
    } catch (const std::exception& e) {
        last_error_ = std::string("MaterialX init exception: ") + e.what();
        initialized_ = false;
        return false;
    }
}

bool MtlxShaderGenContext::is_available() const {
    return const_cast<MtlxShaderGenContext*>(this)->ensure_initialized();
}

MtlxValidateResult MtlxShaderGenContext::validate(const std::string& mtlx_xml) {
    MtlxValidateResult res;
    if (!ensure_initialized()) {
        res.ok = false;
        res.message = last_error_;
        return res;
    }
    if (mtlx_xml.empty()) {
        res.ok = false;
        res.message = "Empty MaterialX XML input";
        return res;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    try {
        mx::DocumentPtr doc = mx::createDocument();
        mx::readFromXmlBuffer(doc, mtlx_xml.c_str());
        if (doc->getColorSpace().empty()) {
            doc->setColorSpace("lin_rec709");
        }
        doc->importLibrary(impl_->stdlib);
        std::string msg;
        bool ok = doc->validate(&msg);
        res.ok = ok;
        res.message = msg.empty() ? (ok ? "OK" : "Validation failed") : msg;
    } catch (const std::exception& e) {
        res.ok = false;
        res.message = e.what();
    }
    return res;
}

MtlxMdlGenResult MtlxShaderGenContext::generate_mdl(const std::string& mtlx_xml, const std::string& material_name) {
    MtlxMdlGenResult res;
    if (!ensure_initialized()) {
        res.error = last_error_;
        return res;
    }
    if (mtlx_xml.empty()) {
        res.error = "Empty MaterialX XML input";
        return res;
    }

    std::lock_guard<std::mutex> lock(impl_->mutex);
    try {
        mx::DocumentPtr doc = mx::createDocument();
        mx::readFromXmlBuffer(doc, mtlx_xml.c_str());
        if (doc->getColorSpace().empty()) {
            doc->setColorSpace("lin_rec709");
        }
        doc->importLibrary(impl_->stdlib);

        std::string val_msg;
        if (!doc->validate(&val_msg)) {
            res.error = "MaterialX validation failed: " + val_msg;
            return res;
        }

        mx::NodePtr surf_shader;
        mx::NodePtr mat_or_elem = find_target_material_or_shader(doc, material_name, surf_shader);
        if (!mat_or_elem) {
            res.error = "No surfacematerial or surface shader node found in MaterialX document";
            return res;
        }

        mx::GenContext ctx(impl_->mdl_gen);
        ctx.registerSourceCodeSearchPath(impl_->parent_fp);
        ctx.registerSourceCodeSearchPath(impl_->libs_fp);
        ctx.getOptions().shaderInterfaceType = mx::SHADER_INTERFACE_COMPLETE;
        ctx.getOptions().elideConstantNodes = false;

        auto mdl_opts = std::make_shared<mx::GenMdlOptions>();
        mdl_opts->targetVersion = mx::GenMdlOptions::MdlVersion::MDL_1_10;
        ctx.pushUserData(mx::GenMdlOptions::GEN_CONTEXT_USER_DATA_KEY, mdl_opts);

        std::string shader_name = sanitize_ident(mat_or_elem->getName(), "mtlx_mat");
        mx::ShaderPtr shader = impl_->mdl_gen->generate(shader_name, mat_or_elem, ctx);
        if (!shader) {
            res.error = "MdlShaderGenerator::generate returned null";
            return res;
        }

        const mx::ShaderStage& px = shader->getStage(mx::Stage::PIXEL);
        res.mdl_code = px.getSourceCode();
        res.module_name = shader_name;
        res.material_name = px.getFunctionName().empty() ? shader_name : px.getFunctionName();
        res.params = extract_stage_uniforms(px);
        res.texture_paths = collect_texture_paths(doc);
        res.ok = !res.mdl_code.empty();
        if (!res.ok) {
            res.error = "MdlShaderGenerator produced empty MDL source";
        }
    } catch (const std::exception& e) {
        res.ok = false;
        res.error = e.what();
    }
    return res;
}

MtlxGlslGenResult MtlxShaderGenContext::generate_gbuffer_glsl(const std::string& mtlx_xml, const std::string& material_name) {
    MtlxGlslGenResult res;
    if (!ensure_initialized()) {
        res.error = last_error_;
        return res;
    }
    if (mtlx_xml.empty()) {
        res.error = "Empty MaterialX XML input";
        return res;
    }

    std::lock_guard<std::mutex> lock(impl_->mutex);
    try {
        mx::DocumentPtr doc = mx::createDocument();
        mx::readFromXmlBuffer(doc, mtlx_xml.c_str());
        if (doc->getColorSpace().empty()) {
            doc->setColorSpace("lin_rec709");
        }
        doc->importLibrary(impl_->stdlib);

        std::string val_msg;
        if (!doc->validate(&val_msg)) {
            res.error = "MaterialX validation failed: " + val_msg;
            return res;
        }

        mx::NodePtr surf_shader;
        mx::NodePtr mat_or_elem = find_target_material_or_shader(doc, material_name, surf_shader);
        if (!surf_shader) {
            res.error = "No surface shader node found in MaterialX document";
            return res;
        }

        const std::string surf_cat = surf_shader->getCategory();
        const bool is_std_surf = (surf_cat.find("standard_surface") != std::string::npos);

        // Locate existing user <nodegraph> wired to surf_shader, or create a clean evaluation <nodegraph>
        mx::NodeGraphPtr eval_ng;
        for (const auto& s_in : surf_shader->getInputs()) {
            const std::string& ng_ref = s_in ? s_in->getNodeGraphString() : std::string();
            if (!ng_ref.empty()) {
                mx::NodeGraphPtr cand = doc->getNodeGraph(ng_ref);
                if (cand && cand->getSourceUri().empty()) {
                    eval_ng = cand;
                    break;
                }
            }
        }
        if (!eval_ng) {
            const std::string pref_ng = "NG_" + sanitize_ident(mat_or_elem->getName(), "");
            for (const auto& ng : doc->getNodeGraphs()) {
                if (ng->getSourceUri().empty() && ng->getName() == pref_ng) {
                    eval_ng = ng;
                    break;
                }
            }
        }
        if (!eval_ng) {
            for (const auto& ng : doc->getNodeGraphs()) {
                if (ng->getSourceUri().empty()) {
                    eval_ng = ng;
                    break;
                }
            }
        }
        if (!eval_ng) {
            eval_ng = doc->addNodeGraph("__uc_gbuf_eval");
        }
        const std::string ng_name = eval_ng->getName();

        struct ChanSpec {
            const char* pack_in;
            const char* primary_in;
            const char* alt_in;
            const char* mx_type;
            const char* def_val;
            bool optional_conn;
        };
        const ChanSpec channels[] = {
            { "in_base_color",      "base_color",         nullptr,        "color3",  "0.8, 0.8, 0.8", false },
            { "in_base_weight",     "base_weight",        "base",         "float",   "1.0",           false },
            { "in_metallic",        "base_metalness",     "metalness",    "float",   "0.0",           false },
            { "in_roughness",       "specular_roughness", nullptr,        "float",   is_std_surf ? "0.2" : "0.3", false },
            { "in_specular_weight", "specular_weight",    "specular",     "float",   "1.0",           false },
            { "in_coat_weight",     "coat_weight",        "coat",         "float",   "0.0",           false },
            { "in_coat_roughness",  "coat_roughness",     nullptr,        "float",   is_std_surf ? "0.1" : "0.0", false },
            { "in_subsurface",      "subsurface_weight",  "subsurface",   "float",   "0.0",           false },
            { "in_transmission",    "transmission_weight","transmission", "float",   "0.0",           false },
            { "in_emission_color",  "emission_color",     nullptr,        "color3",  "1.0, 1.0, 1.0", false },
            { "in_emission_weight", "emission_luminance", "emission",     "float",   "0.0",           false },
            { "in_opacity",         "geometry_opacity",   "opacity",      "float",   "1.0",           false },
            { "in_normal",          "geometry_normal",    "normal",       "vector3", "0.0, 0.0, 1.0", true  },
        };

        mx::NodePtr pack_node = eval_ng->addNode("uc_gbuf_pack", "__uc_gbuf_pack_node", "color4");
        pack_node->setNodeDefString("ND_uc_gbuf_pack");

        bool has_custom_normal = false;
        int const_idx = 0;

        auto bind_channel = [&](const ChanSpec& ch) {
            mx::InputPtr s_in = surf_shader->getInput(ch.primary_in);
            if (!s_in && ch.alt_in) {
                s_in = surf_shader->getInput(ch.alt_in);
            }
            if (ch.optional_conn) {
                if (!s_in || (s_in->getNodeName().empty() && s_in->getNodeGraphString().empty())) {
                    return;
                }
                has_custom_normal = true;
            }

            mx::InputPtr p_in = pack_node->addInput(ch.pack_in, ch.mx_type);

            // If wired to eval_ng output, connect directly to the same upstream node inside eval_ng
            if (s_in && !s_in->getOutputString().empty()) {
                const std::string ng_ref = s_in->getNodeGraphString();
                if (ng_ref.empty() || ng_ref == ng_name) {
                    mx::OutputPtr existing_out = eval_ng->getOutput(s_in->getOutputString());
                    if (existing_out && !existing_out->getNodeName().empty()) {
                        if (existing_out->getType() == "color3" && std::string(ch.mx_type) == "float") {
                            mx::NodePtr lum = eval_ng->addNode("luminance", std::string(ch.pack_in) + "_lum", "color3");
                            mx::InputPtr lin = lum->addInput("in", "color3");
                            lin->setNodeName(existing_out->getNodeName());
                            if (!existing_out->getOutputString().empty()) lin->setOutputString(existing_out->getOutputString());
                            mx::NodePtr ext = eval_ng->addNode("extract", std::string(ch.pack_in) + "_ext", "float");
                            ext->addInput("in", "color3")->setNodeName(lum->getName());
                            ext->addInput("index", "integer")->setValueString("0");
                            p_in->setNodeName(ext->getName());
                        } else {
                            p_in->setNodeName(existing_out->getNodeName());
                            if (!existing_out->getOutputString().empty()) {
                                p_in->setOutputString(existing_out->getOutputString());
                            }
                        }
                        return;
                    }
                }
            }

            // Unwired scalar/color parameter on surface shader -> expose via NG interface input + constant
            std::string val_str = ch.def_val;
            if (s_in && s_in->hasValueString()) {
                if (s_in->getType() == "color3" && std::string(ch.mx_type) == "float") {
                    mx::Color3 c = mx::fromValueString<mx::Color3>(s_in->getValueString());
                    val_str = mx::toValueString<float>((c[0] + c[1] + c[2]) / 3.0f);
                } else {
                    val_str = s_in->getValueString();
                }
            }
            const std::string iface_nm = std::string(surf_shader->getName()) + "__" + (s_in ? s_in->getName() : std::string(ch.primary_in));
            mx::InputPtr ng_in = eval_ng->getInput(iface_nm);
            if (!ng_in) {
                ng_in = eval_ng->addInput(iface_nm, ch.mx_type);
                ng_in->setValueString(val_str);
            }
            ++const_idx;
            mx::NodePtr cnode = eval_ng->addNode("constant", "__uc_const_" + std::to_string(const_idx), ch.mx_type);
            cnode->addInput("value", ch.mx_type)->setInterfaceName(iface_nm);
            p_in->setNodeName(cnode->getName());
        };

        for (const auto& ch : channels) {
            bind_channel(ch);
        }

        // Remove original `out_*` outputs so only `__uc_gbuf_out` is compiled cleanly
        std::vector<mx::OutputPtr> to_remove;
        for (const auto& op : eval_ng->getOutputs()) {
            to_remove.push_back(op);
        }
        for (const auto& op : to_remove) {
            eval_ng->removeOutput(op->getName());
        }
        mx::OutputPtr gbuf_out = eval_ng->addOutput("__uc_gbuf_out", "color4");
        gbuf_out->setNodeName(pack_node->getName());

        mx::GenContext ctx(impl_->glsl_gen);
        ctx.registerSourceCodeSearchPath(impl_->parent_fp);
        ctx.registerSourceCodeSearchPath(impl_->libs_fp);
        ctx.getOptions().shaderInterfaceType = mx::SHADER_INTERFACE_COMPLETE;
        ctx.getOptions().elideConstantNodes = false;

        mx::ShaderPtr shader = impl_->glsl_gen->generate("uc_gbuf", gbuf_out, ctx);
        if (!shader) {
            res.error = "GlslShaderGenerator::generate returned null";
            return res;
        }

        const mx::ShaderStage& ps = shader->getStage(mx::Stage::PIXEL);
        std::string raw_glsl = ps.getSourceCode();
        if (raw_glsl.empty()) {
            res.error = "GlslShaderGenerator returned empty fragment shader source";
            return res;
        }

        // Inspect VertexData fields and Pixel Outputs emitted by MaterialXGenGlsl
        std::vector<std::pair<std::string, std::string>> vd_fields;
        {
            const auto& in_blocks = ps.getInputBlocks();
            auto it_vd = in_blocks.find(mx::HW::VERTEX_DATA);
            if (it_vd != in_blocks.end() && it_vd->second) {
                for (size_t i = 0; i < it_vd->second->size(); ++i) {
                    const mx::ShaderPort* vp = (*it_vd->second)[i];
                    if (vp) vd_fields.emplace_back(mx_type_to_glsl(vp->getType()), vp->getVariable());
                }
            }
        }

        std::vector<std::pair<std::string, std::string>> px_outputs;
        {
            const auto& out_blocks = ps.getOutputBlocks();
            auto it_po = out_blocks.find(mx::HW::PIXEL_OUTPUTS);
            if (it_po != out_blocks.end() && it_po->second) {
                for (size_t i = 0; i < it_po->second->size(); ++i) {
                    const mx::ShaderPort* op = (*it_po->second)[i];
                    if (op) px_outputs.emplace_back(mx_type_to_glsl(op->getType()), op->getVariable());
                }
            }
        }

        // Transform generated MaterialX GLSL 400+ pixel shader into DeferredGBufferShader-compatible GLSL 450 Core
        res.uniforms = extract_stage_uniforms(ps);
        res.texture_paths = collect_texture_paths(doc);

        std::vector<std::string> sampler_names;
        for (const auto& u : res.uniforms) {
            if (u.glsl_type == "sampler2D" && !u.name.empty()) {
                sampler_names.push_back(u.name);
            }
        }

        std::string code = raw_glsl;

        // 1. Strip MaterialX #version line
        code = std::regex_replace(code, std::regex("^\\s*#version\\s+[^\\r\\n]*\\r?\\n"), "");

        // 2. Replace `in VertexData { ... } vd;` with `struct VertexData { ... };\nVertexData vd;`
        code = std::regex_replace(code, std::regex("\\bin\\s+VertexData\\b"), "struct VertexData");
        code = std::regex_replace(code, std::regex("\\}\\s*vd\\s*;"), "};\nVertexData vd;");

        // 3. Replace MaterialX `out <type> <var>;` with plain global variables `<type> <var>;`
        for (const auto& po : px_outputs) {
            std::regex out_re("(?:layout\\s*\\([^)]*\\)\\s*)?\\bout\\s+" + po.first + "\\s+" + po.second + "\\s*;");
            code = std::regex_replace(code, out_re, po.first + " " + po.second + ";");
        }

        // 4. Rename `void main()` to `void _uc_mx_eval_channels()` and declare `_uc_res_*` globals + BC5 helper BEFORE it
        std::ostringstream res_decls;
        res_decls << "vec3 _uc_bc5_reconstruct_01(vec3 raw, int is_bc5) {\n"
                  << "    if (is_bc5 == 0) return raw;\n"
                  << "    vec2 xy = raw.rg * 2.0 - 1.0;\n"
                  << "    float z = sqrt(max(1.0 - dot(xy, xy), 0.0));\n"
                  << "    return vec3(raw.rg, z * 0.5 + 0.5);\n"
                  << "}\n\n"
                  << "vec3 _uc_res_base_color = vec3(0.8);\n"
                  << "float _uc_res_base_weight = 1.0;\n"
                  << "float _uc_res_metallic = 0.0;\n"
                  << "float _uc_res_roughness = 0.3;\n"
                  << "float _uc_res_specular_weight = 1.0;\n"
                  << "float _uc_res_coat_weight = 0.0;\n"
                  << "float _uc_res_coat_roughness = 0.0;\n"
                  << "float _uc_res_subsurface = 0.0;\n"
                  << "float _uc_res_transmission = 0.0;\n"
                  << "vec3 _uc_res_emission_color = vec3(1.0);\n"
                  << "float _uc_res_emission_weight = 0.0;\n"
                  << "float _uc_res_opacity = 1.0;\n"
                  << "vec3 _uc_res_normal = vec3(0.0, 0.0, 1.0);\n\n";
        code = std::regex_replace(code, std::regex("\\bvoid\\s+main\\s*\\(\\s*\\)"), res_decls.str() + "void _uc_mx_eval_channels()");

        // 4b. Wrap mx_image_vector3 / mx_image_color3 sampler calls so BC5_UNORM RGTC2 normals reconstruct Z cleanly
        for (const auto& s_name : sampler_names) {
            std::regex img_re(
                "\\b(mx_image_(?:vector3|color3))\\s*\\(\\s*" + s_name + "\\b([^;\\r\\n]*),\\s*([A-Za-z_][A-Za-z0-9_]*)\\s*\\)\\s*;"
            );
            code = std::regex_replace(
                code,
                img_re,
                "$1(" + s_name + "$2, $3); $3 = _uc_bc5_reconstruct_01($3, u_uc_bc5_" + s_name + ");"
            );
        }

        // 4c. Inject GLSL helper stub for chiang_hair_roughness missing mx_environment_radiance
        if (code.find("mx_environment_radiance(") != std::string::npos
            && code.find("vec3 mx_environment_radiance(") == std::string::npos) {
            const std::string stub =
                "vec3 mx_environment_radiance(vec3 N, vec3 V, vec3 X, vec2 alpha, int distribution, FresnelData fd) {\n"
                "    return vec3(0.0);\n"
                "}\n";
            const std::string anchor = "void mx_chiang_hair_bsdf(";
            size_t pos = code.find(anchor);
            if (pos != std::string::npos) {
                code.insert(pos, stub);
            }
        }

        // 5. Build clean #version 450 core header matching DeferredGBufferShader.VS_CODE varyings & MRT RT0..RT5
        bool uses_obj_pos = false;
        for (const auto& vf : vd_fields) {
            if (vf.second == "positionObject") {
                uses_obj_pos = true;
                break;
            }
        }
        std::ostringstream hdr;
        hdr << "#version 450 core\n"
            << "centroid in vec3 v_world_pos;\n";
        if (uses_obj_pos) {
            hdr << "centroid in vec3 v_obj_pos;\n";
        }
        hdr << "centroid in vec3 v_world_normal;\n"
            << "centroid in vec2 v_uv;\n"
            << "in vec3 v_color;\n"
            << "centroid in mat3 v_tbn;\n"
            << "in vec4 v_cur_clip_unj;\n"
            << "in vec4 v_prev_clip_unj;\n"
            << "flat in uint v_mat_id;\n\n"
            << "layout(location = 0) out vec4 out_rt0;\n"
            << "layout(location = 1) out vec4 out_rt1;\n"
            << "layout(location = 2) out vec4 out_rt2;\n"
            << "layout(location = 3) out uvec2 out_rt3_id;\n"
            << "layout(location = 4) out vec2 out_rt4_vel;\n"
            << "layout(location = 5) out vec4 out_rt5_spec_em;\n\n";
        for (const auto& s_name : sampler_names) {
            hdr << "uniform int u_uc_bc5_" << s_name << " = 0;\n";
        }

        if (code.find("uniform mat4 u_view;") == std::string::npos) {
            hdr << "uniform mat4 u_view;\n";
        }
        if (code.find("uniform vec3 u_eye_pos;") == std::string::npos) {
            hdr << "uniform vec3 u_eye_pos;\n";
        }
        if (code.find("uniform int u_lighting_mode;") == std::string::npos) {
            hdr << "uniform int u_lighting_mode;\n";
        }
        if (code.find("uniform uint u_pick_id;") == std::string::npos) {
            hdr << "uniform uint u_pick_id;\n";
        }
        if (code.find("uniform int u_double_sided") == std::string::npos) {
            hdr << "uniform int u_double_sided = 0;\n";
        }
        if (code.find("uniform float u_alpha_cutoff") == std::string::npos) {
            hdr << "uniform float u_alpha_cutoff = 0.01;\n";
        }
        if (code.find("uniform int u_use_instancing") == std::string::npos) {
            hdr << "uniform int u_use_instancing = 0;\n";
        }
        if (code.find("uniform mat4 u_inv_model") == std::string::npos) {
            hdr << "uniform mat4 u_inv_model = mat4(1.0);\n";
        }

        std::ostringstream footer;
        footer << "\nvec3 _uc_safe_norm(vec3 v, vec3 fb) {\n"
               << "    float l2 = dot(v, v);\n"
               << "    return (l2 > 1e-10) ? (v * inversesqrt(l2)) : fb;\n"
               << "}\n"
               << "vec2 _uc_oct_encode(vec3 n) {\n"
               << "    float d = abs(n.x) + abs(n.y) + abs(n.z);\n"
               << "    vec2 xy = (d > 1e-6) ? (n.xy / d) : vec2(0.0);\n"
               << "    if (n.z < 0.0) {\n"
               << "        vec2 sgn = vec2(xy.x >= 0.0 ? 1.0 : -1.0, xy.y >= 0.0 ? 1.0 : -1.0);\n"
               << "        xy = (1.0 - abs(xy.yx)) * sgn;\n"
               << "    }\n"
               << "    return xy * 0.5 + 0.5;\n"
               << "}\n"
               << "void main() {\n"
               << "    vec3 _V = _uc_safe_norm(u_eye_pos - v_world_pos, vec3(0.0, 0.0, 1.0));\n"
               << "    vec3 _N_geom_raw = _uc_safe_norm(v_world_normal, vec3(0.0, 1.0, 0.0));\n"
               << "    float _face_sign = (u_double_sided == 1)\n"
               << "        ? ((dot(_N_geom_raw, _V) < 0.0) ? -1.0 : 1.0)\n"
               << "        : ((dot(_N_geom_raw, _V) < -0.45) ? -1.0 : 1.0);\n"
               << "    vec3 _N_geom = _N_geom_raw * _face_sign;\n"
               << (uses_obj_pos
                      ? "    vec3 _pos_obj = v_obj_pos;\n"
                      : "    vec3 _pos_obj = (u_use_instancing == 1) ? v_world_pos : (u_inv_model * vec4(v_world_pos, 1.0)).xyz;\n");

        // Populate exact VertexData struct fields that MaterialX emitted
        for (const auto& vf : vd_fields) {
            const std::string& vtype = vf.first;
            const std::string& vname = vf.second;
            if (vname == "positionWorld") {
                footer << "    vd." << vname << " = v_world_pos;\n";
            } else if (vname == "positionObject") {
                footer << "    vd." << vname << " = _pos_obj;\n";
            } else if (vname == "normalWorld" || vname == "normalObject") {
                footer << "    vd." << vname << " = _N_geom;\n";
            } else if (vname == "tangentWorld" || vname == "tangentObject") {
                footer << "    vd." << vname << " = v_tbn[0] * _face_sign;\n";
            } else if (vname == "bitangentWorld" || vname == "bitangentObject") {
                footer << "    vd." << vname << " = v_tbn[1] * _face_sign;\n";
            } else if (vname.rfind("texcoord", 0) == 0) {
                if (vtype == "vec3") footer << "    vd." << vname << " = vec3(v_uv, 0.0);\n";
                else footer << "    vd." << vname << " = v_uv;\n";
            } else if (vname.rfind("color", 0) == 0) {
                if (vtype == "vec4") footer << "    vd." << vname << " = vec4(v_color, 1.0);\n";
                else footer << "    vd." << vname << " = v_color;\n";
            } else {
                footer << "    vd." << vname << " = " << vtype << "(0.0);\n";
            }
        }

        const std::string v_nrm = has_custom_normal ? "_uc_res_normal" : "_N_geom";
        footer << "    _uc_mx_eval_channels();\n"
               << "    float _op = clamp(_uc_res_opacity, 0.0, 1.0);\n"
               << "    if (_op < u_alpha_cutoff) discard;\n"
               << "    vec3 _albedo = clamp(max(_uc_res_base_color, vec3(0.0)) * max(_uc_res_base_weight, 0.0) * v_color, vec3(0.0), vec3(1.0));\n"
               << "    float _metallic = clamp(_uc_res_metallic, 0.0, 1.0);\n"
               << "    float _roughness = clamp(_uc_res_roughness, 0.04, 1.0);\n"
               << "    vec3 _N = _uc_safe_norm(" << v_nrm << ", _N_geom);\n"
               << "    float _ndotg = dot(_N, _N_geom);\n"
               << "    if (_ndotg < 0.08) _N = _uc_safe_norm(_N + _N_geom * (0.08 - _ndotg), _N_geom);\n"
               << "    float _ndotv = dot(_N, _V);\n"
               << "    if (_ndotv < 0.08) _N = _uc_safe_norm(_N + _V * (0.08 - _ndotv), _N_geom);\n"
               << "    vec3 _view_N = _uc_safe_norm(mat3(u_view) * _N, vec3(0.0, 0.0, 1.0));\n"
               << "    vec2 _cur_uv = (v_cur_clip_unj.xy / max(abs(v_cur_clip_unj.w), 1e-5)) * 0.5 + 0.5;\n"
               << "    vec2 _prev_uv = (v_prev_clip_unj.xy / max(abs(v_prev_clip_unj.w), 1e-5)) * 0.5 + 0.5;\n"
               << "    vec3 _emissive = max(_uc_res_emission_color, vec3(0.0)) * max(_uc_res_emission_weight, 0.0);\n"
               << "    if (u_lighting_mode == 2) { _emissive = _albedo * 1.8; _albedo = vec3(0.0); }\n"
               << "    out_rt0 = vec4(_albedo, _metallic);\n"
               << "    out_rt1 = vec4(_uc_oct_encode(_view_N), _roughness, 1.0);\n"
               << "    out_rt2 = vec4(clamp(_uc_res_coat_weight, 0.0, 1.0), clamp(_uc_res_coat_roughness, 0.04, 1.0), clamp(_uc_res_subsurface, 0.0, 1.0), max(_uc_res_specular_weight, 0.0));\n"
               << "    out_rt3_id = uvec2(v_mat_id, u_pick_id);\n"
               << "    out_rt4_vel = _cur_uv - _prev_uv;\n"
               << "    out_rt5_spec_em = vec4(clamp(_emissive, vec3(0.0), vec3(65000.0)), 1.0);\n"
               << "}\n";

        res.fragment_source = hdr.str() + code + footer.str();
        res.ok = true;
    } catch (const std::exception& e) {
        res.ok = false;
        res.error = e.what();
    }
    return res;
}

}  // namespace uc_mtlx
