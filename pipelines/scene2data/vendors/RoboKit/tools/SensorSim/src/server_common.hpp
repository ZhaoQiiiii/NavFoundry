#pragma once

// Socket and frame-slot helpers shared by the two TCP servers.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace sensorsim {
namespace server {

inline double monotonic_seconds() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline int create_listener(const std::string &host, uint16_t port,
                           std::string &error) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        error = std::string("socket failed: ") + std::strerror(errno);
        return -1;
    }
    int enabled = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &enabled, sizeof(enabled));

    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    if (inet_pton(AF_INET, host.c_str(), &address.sin_addr) != 1) {
        error = "invalid host: " + host;
        close(fd);
        return -1;
    }
    if (bind(fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)) != 0) {
        error = std::string("bind failed: ") + std::strerror(errno);
        close(fd);
        return -1;
    }
    if (listen(fd, 1) != 0) {
        error = std::string("listen failed: ") + std::strerror(errno);
        close(fd);
        return -1;
    }
    const int flags = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    return fd;
}

inline int accept_client(int listener, const std::atomic<bool> &stop) {
    while (!stop.load()) {
        pollfd descriptor{};
        descriptor.fd = listener;
        descriptor.events = POLLIN;
        const int result = poll(&descriptor, 1, 500);
        if (result <= 0) {
            continue;
        }
        const int client = accept(listener, nullptr, nullptr);
        if (client < 0) {
            continue;
        }
        const int flags = fcntl(client, F_GETFL, 0);
        fcntl(client, F_SETFL, flags & ~O_NONBLOCK);
        timeval timeout{2, 0};
        setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
        return client;
    }
    return -1;
}

inline bool send_all(int fd, const std::vector<uint8_t> &data,
                     std::string &error) {
    size_t offset = 0;
    while (offset < data.size()) {
        const ssize_t sent =
            send(fd, data.data() + offset, data.size() - offset, MSG_NOSIGNAL);
        if (sent > 0) {
            offset += static_cast<size_t>(sent);
            continue;
        }
        if (sent < 0 && errno == EINTR) {
            continue;
        }
        error = std::string("send failed: ") + std::strerror(errno);
        return false;
    }
    return true;
}

template <typename Frame>
class FrameSlot {
public:
    void put(Frame frame) {
        std::lock_guard<std::mutex> lock(mutex_);
        pending_ = std::move(frame);
        condition_.notify_one();
    }

    std::optional<Frame> take(const std::atomic<bool> &stop) {
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait(lock, [this, &stop] {
            return pending_.has_value() || stop.load();
        });
        if (!pending_.has_value()) {
            return std::nullopt;
        }
        Frame frame = std::move(*pending_);
        pending_.reset();
        return frame;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        pending_.reset();
    }

    void wake() { condition_.notify_all(); }

private:
    std::mutex mutex_;
    std::condition_variable condition_;
    std::optional<Frame> pending_;
};

}  // namespace server
}  // namespace sensorsim
