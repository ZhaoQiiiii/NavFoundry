#pragma once

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include <pcl/io/pcd_io.h>
#include <pcl/io/ply_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace sensorsim {

// Shared PCD/PLY loader for the LiDAR and depth renderers. Point-cloud PLY
// files (ascii or binary) are read directly; Gaussian Splatting PLY files are
// rejected because their x/y/z values are Gaussian centers, not surfaces.
class CloudLoader {
public:
    static void load(const std::string &path,
                     pcl::PointCloud<pcl::PointXYZI> &cloud) {
        cloud.clear();
        const Format format = detect_format(path);
        if (format == Format::Ply) {
            reject_gaussian_ply(path);
            const int status =
                pcl::io::loadPLYFile<pcl::PointXYZI>(path, cloud);
            if (status != 0) {
                throw std::runtime_error("无法读取 PLY 场景: " + path);
            }
        } else if (format == Format::Pcd) {
            const int status =
                pcl::io::loadPCDFile<pcl::PointXYZI>(path, cloud);
            if (status != 0) {
                throw std::runtime_error("无法读取 PCD 场景: " + path);
            }
        } else {
            throw std::runtime_error(
                "不支持的场景格式（需要 .pcd 或 .ply）: " + path);
        }
        if (cloud.empty()) {
            throw std::runtime_error("PCD/PLY 场景没有有效点: " + path);
        }
    }

private:
    enum class Format { Pcd, Ply, Unknown };

    static std::string lowercase_extension(const std::string &path) {
        const size_t slash = path.find_last_of("/\\");
        const size_t dot = path.find_last_of('.');
        if (dot == std::string::npos ||
            (slash != std::string::npos && dot < slash)) {
            return "";
        }
        std::string extension = path.substr(dot);
        std::transform(extension.begin(), extension.end(), extension.begin(),
                       [](unsigned char value) {
                           return static_cast<char>(std::tolower(value));
                       });
        return extension;
    }

    static Format detect_format(const std::string &path) {
        std::ifstream input(path, std::ios::binary);
        if (!input) {
            throw std::runtime_error("无法读取 PCD/PLY 场景文件: " + path);
        }
        char buffer[5] = {};
        input.read(buffer, sizeof(buffer));
        const std::streamsize count = input.gcount();
        if (count >= 3 && buffer[0] == 'p' && buffer[1] == 'l' &&
            buffer[2] == 'y') {
            return Format::Ply;
        }
        if (count >= 5 && buffer[0] == '#' && buffer[1] == ' ' &&
            buffer[2] == '.' && buffer[3] == 'P' && buffer[4] == 'C') {
            return Format::Pcd;
        }
        if (count >= 5 && std::string(buffer, 5) == "VERSI") {
            return Format::Pcd;
        }

        const std::string extension = lowercase_extension(path);
        if (extension == ".ply") {
            return Format::Ply;
        }
        if (extension == ".pcd") {
            return Format::Pcd;
        }
        return Format::Unknown;
    }

    static void reject_gaussian_ply(const std::string &path) {
        std::ifstream input(path);
        if (!input) {
            throw std::runtime_error("无法读取 PLY 场景: " + path);
        }
        std::string line;
        if (!std::getline(input, line) || trim(line) != "ply") {
            return;
        }
        bool in_vertex = false;
        while (std::getline(input, line)) {
            const std::string text = trim(line);
            if (text == "end_header") {
                break;
            }
            if (text.rfind("element ", 0) == 0) {
                std::istringstream stream(text);
                std::string keyword;
                std::string name;
                stream >> keyword >> name;
                in_vertex = name == "vertex";
                continue;
            }
            if (!in_vertex || text.rfind("property ", 0) != 0) {
                continue;
            }
            std::istringstream stream(text);
            std::string keyword;
            std::string type;
            std::string name;
            stream >> keyword >> type;
            if (type == "list") {
                std::string count_type;
                stream >> count_type >> type >> name;
            } else {
                stream >> name;
            }
            if (name.rfind("f_dc_", 0) == 0 ||
                name.rfind("f_rest_", 0) == 0 ||
                name.rfind("scale_", 0) == 0 ||
                name.rfind("rot_", 0) == 0 || name == "opacity") {
                throw std::runtime_error(
                    "PLY 场景包含 Gaussian Splatting 属性，请提供点云 PLY: " +
                    path);
            }
        }
    }

    static std::string trim(const std::string &value) {
        const size_t first = value.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) {
            return "";
        }
        const size_t last = value.find_last_not_of(" \t\r\n");
        return value.substr(first, last - first + 1);
    }
};

}  // namespace sensorsim
