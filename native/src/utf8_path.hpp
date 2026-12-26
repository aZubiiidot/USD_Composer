#pragma once

#include <filesystem>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace uc_path {

inline std::filesystem::path utf8_to_fs_path(const std::string& utf8) {
    if (utf8.empty()) return {};
#ifdef _WIN32
    int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (wlen <= 0) {
        wlen = MultiByteToWideChar(CP_ACP, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
        if (wlen <= 0) return std::filesystem::path(utf8);
        std::wstring ws(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(CP_ACP, 0, utf8.data(), static_cast<int>(utf8.size()), ws.data(), wlen);
        return std::filesystem::path(ws);
    }
    std::wstring ws(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), ws.data(), wlen);
    return std::filesystem::path(ws);
#else
    return std::filesystem::path(utf8);
#endif
}

inline std::string fs_path_to_utf8(const std::filesystem::path& p) {
    if (p.empty()) return {};
#ifdef _WIN32
    const std::wstring& ws = p.native();
    if (ws.empty()) return {};
    int ulen = WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), nullptr, 0, nullptr, nullptr);
    if (ulen <= 0) return {};
    std::string out(static_cast<size_t>(ulen), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), out.data(), ulen, nullptr, nullptr);
    return out;
#else
    return p.string();
#endif
}

inline std::string module_dir_utf8(const void* addr) {
#ifdef _WIN32
    HMODULE hm = nullptr;
    if (GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(addr),
            &hm) && hm) {
        std::wstring buf(4096, L'\0');
        DWORD n = GetModuleFileNameW(hm, buf.data(), static_cast<DWORD>(buf.size() - 1));
        if (n > 0) {
            buf.resize(n);
            return fs_path_to_utf8(std::filesystem::path(buf).parent_path().generic_wstring());
        }
    }
#endif
    return {};
}

}  // namespace uc_path
