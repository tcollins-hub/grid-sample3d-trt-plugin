#include <dlfcn.h>

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include <NvInferPlugin.h>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc > 0, "argv unavailable");
        auto plugin_path = std::filesystem::read_symlink("/proc/self/exe").parent_path().parent_path().parent_path().parent_path() / "libgrid_sample_3d_plugin.so";
        void* handle = dlopen(plugin_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
        const char* error_message = dlerror();
        require(handle != nullptr, std::string("dlopen failed: ") + (error_message ? error_message : "unknown error"));

        nvinfer1::ILogger* logger = nullptr;
        require(initLibNvInferPlugins(logger, ""), "initLibNvInferPlugins failed");
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }

    std::cout << "test_load_plugin passed" << std::endl;
    return 0;
}