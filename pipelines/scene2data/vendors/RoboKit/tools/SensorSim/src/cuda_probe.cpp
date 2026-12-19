// Minimal CUDA probe used by the host launchers inside the runtime image.
// Exit codes: 0 = usable device, 10 = CUDA unavailable, other = probe error.

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>

#include "cuda_backend.hpp"
#include "render_backend.hpp"

int main(int argc, char **argv) {
    int device = 0;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (flag == "--device" && index + 1 < argc) {
            try {
                device = std::stoi(argv[++index]);
            } catch (const std::exception &) {
                std::cerr << "sensor_cuda_probe: --device 需要整数\n";
                return 2;
            }
        } else {
            std::cerr << "用法: sensor_cuda_probe [--device ID]\n";
            return 2;
        }
    }
    try {
        sensorsim::probe_cuda_device(device);
        return 0;
    } catch (const sensorsim::BackendError &error) {
        std::cerr << "sensor_cuda_probe: " << error.what() << "\n";
        if (error.failure() == sensorsim::BackendFailure::Unavailable ||
            error.failure() == sensorsim::BackendFailure::ResourceExhausted) {
            return 10;
        }
        return 11;
    } catch (const std::exception &error) {
        std::cerr << "sensor_cuda_probe: " << error.what() << "\n";
        return 11;
    }
}
