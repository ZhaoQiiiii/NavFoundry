#include "sensor_protocol.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>

#include <json/json.h>

#include "protocol.hpp"

namespace sensorsim {
namespace {

bool parse_json(const std::string &text, Json::Value &root, std::string &error) {
    Json::CharReaderBuilder builder;
    std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    std::string parse_error;
    if (!reader->parse(text.data(), text.data() + text.size(), &root, &parse_error)) {
        error = "invalid JSON: " + parse_error;
        return false;
    }
    if (!root.isObject()) {
        error = "JSON header must be an object";
        return false;
    }
    return true;
}

bool require_uint64(const Json::Value &root, const char *key, uint64_t &value,
                    std::string &error) {
    const Json::Value &item = root[key];
    if (item.isUInt64()) {
        value = item.asUInt64();
        return true;
    }
    if (item.isInt64() && item.asInt64() >= 0) {
        value = static_cast<uint64_t>(item.asInt64());
        return true;
    }
    error = std::string(key) + " must be a non-negative integer";
    return false;
}

bool require_int64(const Json::Value &root, const char *key, int64_t &value,
                   std::string &error) {
    const Json::Value &item = root[key];
    if (item.isInt64()) {
        value = item.asInt64();
        return true;
    }
    if (item.isUInt64() &&
        item.asUInt64() <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        value = static_cast<int64_t>(item.asUInt64());
        return true;
    }
    error = std::string(key) + " must be an integer";
    return false;
}

bool require_finite_number(const Json::Value &value, const char *key,
                           double &number, std::string &error) {
    if (!value.isNumeric()) {
        error = std::string(key) + " must be numeric";
        return false;
    }
    number = value.asDouble();
    if (!std::isfinite(number)) {
        error = std::string(key) + " must be finite";
        return false;
    }
    return true;
}

bool require_string(const Json::Value &root, const char *key, std::string &value,
                    std::string &error) {
    const Json::Value &item = root[key];
    if (!item.isString() || item.asString().empty()) {
        error = std::string(key) + " must be a non-empty string";
        return false;
    }
    value = item.asString();
    return true;
}

bool require_vector(const Json::Value &root, const char *key, size_t length,
                    std::vector<double> &values, std::string &error) {
    const Json::Value &array = root[key];
    if (!array.isArray() || array.size() != length) {
        error = std::string(key) + " must be an array of length " +
                std::to_string(length);
        return false;
    }
    values.resize(length);
    for (Json::ArrayIndex index = 0; index < array.size(); ++index) {
        if (!require_finite_number(array[index], key, values[index], error)) {
            return false;
        }
    }
    return true;
}

bool validate_stamp(int64_t stamp_sec, int64_t stamp_nsec, std::string &error) {
    if (stamp_sec < 0 || stamp_nsec < 0 || stamp_nsec >= 1000000000LL) {
        error = "invalid stamp";
        return false;
    }
    return true;
}

bool validate_depth_geometry(int64_t width, int64_t height, double fx, double fy,
                             double cx, double cy, double near_m, double far_m,
                             uint64_t &steps, uint64_t &payload_bytes,
                             std::string &error) {
    if (width <= 0 || height <= 0) {
        error = "width/height must be positive";
        return false;
    }
    const uint64_t max_payload = lidarsim::kMaxPayloadBytes;
    if (static_cast<uint64_t>(width) > max_payload / 4 ||
        static_cast<uint64_t>(height) > max_payload / 4) {
        error = "image dimensions exceed the payload limit";
        return false;
    }
    steps = static_cast<uint64_t>(width) * 4ULL;
    payload_bytes = steps * static_cast<uint64_t>(height);
    if (payload_bytes > max_payload) {
        error = "depth payload exceeds the payload limit";
        return false;
    }
    if (!(fx > 0.0) || !(fy > 0.0)) {
        error = "fx/fy must be positive";
        return false;
    }
    if (!std::isfinite(cx) || !std::isfinite(cy)) {
        error = "cx/cy must be finite";
        return false;
    }
    if (!(near_m > 0.0) || !(far_m > near_m)) {
        error = "near_m/far_m are invalid";
        return false;
    }
    return true;
}

}  // namespace

bool parse_sensor_pose(const std::string &header_json,
                       const std::string &expected_world_frame,
                       const std::string &expected_body_frame,
                       SensorPose &pose, std::string &error) {
    try {
        Json::Value root;
        if (!parse_json(header_json, root, error)) {
            return false;
        }
        int64_t version = 0;
        if (!require_int64(root, "version", version, error) ||
            version != static_cast<int64_t>(kSensorProtocolVersion)) {
            error = "unsupported protocol version";
            return false;
        }
        std::string type;
        if (!require_string(root, "type", type, error) || type != "pose") {
            error = "expected pose message";
            return false;
        }
        if (!require_uint64(root, "seq", pose.seq, error) ||
            !require_int64(root, "stamp_sec", pose.stamp_sec, error) ||
            !require_int64(root, "stamp_nsec", pose.stamp_nsec, error) ||
            !validate_stamp(pose.stamp_sec, pose.stamp_nsec, error)) {
            return false;
        }
        std::vector<double> position;
        std::vector<double> orientation;
        if (!require_vector(root, "position", 3, position, error) ||
            !require_vector(root, "orientation", 4, orientation, error)) {
            return false;
        }
        if (!require_string(root, "world_frame", pose.world_frame, error) ||
            !require_string(root, "body_frame", pose.body_frame, error)) {
            return false;
        }
        if (!expected_world_frame.empty() &&
            pose.world_frame != expected_world_frame) {
            error = "world_frame mismatch: " + pose.world_frame + " != " +
                    expected_world_frame;
            return false;
        }
        if (!expected_body_frame.empty() && pose.body_frame != expected_body_frame) {
            error = "body_frame mismatch: " + pose.body_frame + " != " +
                    expected_body_frame;
            return false;
        }
        pose.position = Eigen::Vector3d(position[0], position[1], position[2]);
        pose.orientation = Eigen::Quaterniond(orientation[3], orientation[0],
                                              orientation[1], orientation[2]);
        if (pose.orientation.norm() < 1e-9) {
            error = "orientation must be non-zero";
            return false;
        }
        pose.orientation.normalize();
        return true;
    } catch (const Json::Exception &exception) {
        error = std::string("JSON error: ") + exception.what();
        return false;
    }
}

std::string encode_sensor_pose_header(const SensorPose &pose, std::string &error) {
    if (pose.world_frame.empty() || pose.body_frame.empty()) {
        error = "pose frames must be non-empty";
        return {};
    }
    if (!pose.position.allFinite() || pose.orientation.norm() < 1e-9) {
        error = "pose values must be finite and orientation non-zero";
        return {};
    }
    if (!validate_stamp(pose.stamp_sec, pose.stamp_nsec, error)) {
        return {};
    }
    const Eigen::Quaterniond orientation = pose.orientation.normalized();

    Json::Value root;
    root["version"] = static_cast<Json::UInt>(kSensorProtocolVersion);
    root["type"] = "pose";
    root["seq"] = static_cast<Json::UInt64>(pose.seq);
    root["stamp_sec"] = static_cast<Json::Int64>(pose.stamp_sec);
    root["stamp_nsec"] = static_cast<Json::Int64>(pose.stamp_nsec);
    root["position"] = Json::Value(Json::arrayValue);
    for (int index = 0; index < 3; ++index) {
        root["position"].append(Json::Value(pose.position[index]));
    }
    root["orientation"] = Json::Value(Json::arrayValue);
    root["orientation"].append(Json::Value(orientation.x()));
    root["orientation"].append(Json::Value(orientation.y()));
    root["orientation"].append(Json::Value(orientation.z()));
    root["orientation"].append(Json::Value(orientation.w()));
    root["world_frame"] = pose.world_frame;
    root["body_frame"] = pose.body_frame;

    Json::StreamWriterBuilder builder;
    builder["indentation"] = "";
    return Json::writeString(builder, root);
}

std::string encode_depth_header(const DepthFrame &frame, std::string &error) {
    if (frame.sensor_id != kDepthSensorId) {
        error = "unexpected depth sensor_id: " + frame.sensor_id;
        return {};
    }
    if (frame.frame_id.empty()) {
        error = "frame_id must be non-empty";
        return {};
    }
    if (!validate_stamp(frame.stamp_sec, frame.stamp_nsec, error)) {
        return {};
    }
    uint64_t steps = 0;
    uint64_t payload_bytes = 0;
    if (!validate_depth_geometry(frame.width, frame.height, frame.fx, frame.fy,
                                 frame.cx, frame.cy, frame.near_m, frame.far_m,
                                 steps, payload_bytes, error)) {
        return {};
    }
    const uint64_t pixels = static_cast<uint64_t>(frame.width) *
                            static_cast<uint64_t>(frame.height);
    if (!frame.depth_m.empty() && frame.depth_m.size() != pixels) {
        error = "depth_m size does not match width*height";
        return {};
    }

    Json::Value root;
    root["version"] = static_cast<Json::UInt>(kSensorProtocolVersion);
    root["type"] = "depth";
    root["sensor_id"] = frame.sensor_id;
    root["frame_seq"] = static_cast<Json::UInt64>(frame.frame_seq);
    root["pose_seq"] = static_cast<Json::UInt64>(frame.pose_seq);
    root["stamp_sec"] = static_cast<Json::Int64>(frame.stamp_sec);
    root["stamp_nsec"] = static_cast<Json::Int64>(frame.stamp_nsec);
    root["frame_id"] = frame.frame_id;
    root["width"] = frame.width;
    root["height"] = frame.height;
    root["encoding"] = "32FC1";
    root["depth_kind"] = "z";
    root["unit"] = "m";
    root["fx"] = frame.fx;
    root["fy"] = frame.fy;
    root["cx"] = frame.cx;
    root["cy"] = frame.cy;
    root["near_m"] = frame.near_m;
    root["far_m"] = frame.far_m;
    root["step"] = static_cast<Json::UInt64>(steps);
    root["payload_bytes"] = static_cast<Json::UInt64>(payload_bytes);

    Json::StreamWriterBuilder builder;
    builder["indentation"] = "";
    return Json::writeString(builder, root);
}

bool parse_depth_header(const std::string &header_json, size_t payload_length,
                        DepthFrame &frame, std::string &error) {
    try {
        Json::Value root;
        if (!parse_json(header_json, root, error)) {
            return false;
        }
        int64_t version = 0;
        if (!require_int64(root, "version", version, error) ||
            version != static_cast<int64_t>(kSensorProtocolVersion)) {
            error = "unsupported protocol version";
            return false;
        }
        std::string type;
        if (!require_string(root, "type", type, error) || type != "depth") {
            error = "expected depth message";
            return false;
        }
        if (!require_string(root, "sensor_id", frame.sensor_id, error) ||
            frame.sensor_id != kDepthSensorId) {
            error = "unexpected depth sensor_id";
            return false;
        }
        if (!require_uint64(root, "frame_seq", frame.frame_seq, error) ||
            !require_uint64(root, "pose_seq", frame.pose_seq, error) ||
            !require_int64(root, "stamp_sec", frame.stamp_sec, error) ||
            !require_int64(root, "stamp_nsec", frame.stamp_nsec, error) ||
            !validate_stamp(frame.stamp_sec, frame.stamp_nsec, error)) {
            return false;
        }
        if (!require_string(root, "frame_id", frame.frame_id, error)) {
            return false;
        }
        int64_t width = 0;
        int64_t height = 0;
        if (!require_int64(root, "width", width, error) ||
            !require_int64(root, "height", height, error)) {
            return false;
        }
        if (width <= 0 || height <= 0 || width > 2147483647LL ||
            height > 2147483647LL) {
            error = "invalid image dimensions";
            return false;
        }

        std::string encoding;
        std::string depth_kind;
        std::string unit;
        if (!require_string(root, "encoding", encoding, error) ||
            encoding != "32FC1") {
            error = "encoding must be 32FC1";
            return false;
        }
        if (!require_string(root, "depth_kind", depth_kind, error) ||
            depth_kind != "z") {
            error = "depth_kind must be z";
            return false;
        }
        if (!require_string(root, "unit", unit, error) || unit != "m") {
            error = "unit must be m";
            return false;
        }

        double fx = 0.0;
        double fy = 0.0;
        double cx = 0.0;
        double cy = 0.0;
        double near_m = 0.0;
        double far_m = 0.0;
        if (!require_finite_number(root["fx"], "fx", fx, error) ||
            !require_finite_number(root["fy"], "fy", fy, error) ||
            !require_finite_number(root["cx"], "cx", cx, error) ||
            !require_finite_number(root["cy"], "cy", cy, error) ||
            !require_finite_number(root["near_m"], "near_m", near_m, error) ||
            !require_finite_number(root["far_m"], "far_m", far_m, error)) {
            return false;
        }

        uint64_t declared_step = 0;
        uint64_t declared_bytes = 0;
        uint64_t steps = 0;
        uint64_t expected_bytes = 0;
        if (!require_uint64(root, "step", declared_step, error) ||
            !require_uint64(root, "payload_bytes", declared_bytes, error)) {
            return false;
        }
        if (!validate_depth_geometry(width, height, fx, fy, cx, cy, near_m, far_m,
                                     steps, expected_bytes, error)) {
            return false;
        }
        if (declared_step != steps) {
            error = "step does not match width*4";
            return false;
        }
        if (declared_bytes != expected_bytes) {
            error = "payload_bytes does not match step*height";
            return false;
        }
        if (declared_bytes != static_cast<uint64_t>(payload_length)) {
            error = "payload_bytes does not match payload length";
            return false;
        }

        frame.version = static_cast<uint32_t>(version);
        frame.width = static_cast<int>(width);
        frame.height = static_cast<int>(height);
        frame.fx = fx;
        frame.fy = fy;
        frame.cx = cx;
        frame.cy = cy;
        frame.near_m = near_m;
        frame.far_m = far_m;
        frame.depth_m.clear();
        return true;
    } catch (const Json::Exception &exception) {
        error = std::string("JSON error: ") + exception.what();
        return false;
    }
}

bool decode_depth_payload(const std::vector<uint8_t> &payload, DepthFrame &frame,
                          std::string &error) {
    if (frame.width <= 0 || frame.height <= 0) {
        error = "image dimensions are not set";
        return false;
    }
    const uint64_t pixels = static_cast<uint64_t>(frame.width) *
                            static_cast<uint64_t>(frame.height);
    if (pixels > lidarsim::kMaxPayloadBytes / 4) {
        error = "depth payload exceeds the payload limit";
        return false;
    }
    const uint64_t expected = pixels * sizeof(float);
    if (payload.size() != expected) {
        error = "payload length does not match width*height*4";
        return false;
    }
    frame.depth_m.resize(static_cast<size_t>(pixels));
    if (!payload.empty()) {
        std::memcpy(frame.depth_m.data(), payload.data(), payload.size());
    }
    return true;
}

std::string encode_sensor_cloud_header(const SensorCloudFrame &frame,
                                       std::string &error) {
    if (frame.sensor_id != kLidarSensorId) {
        error = "unexpected cloud sensor_id: " + frame.sensor_id;
        return {};
    }
    if (frame.frame_id.empty()) {
        error = "frame_id must be non-empty";
        return {};
    }
    if (!validate_stamp(frame.stamp_sec, frame.stamp_nsec, error)) {
        return {};
    }
    if (frame.xyz_i.size() % 4 != 0) {
        error = "xyz_i must contain 4 floats per point";
        return {};
    }
    const uint64_t point_count = frame.xyz_i.size() / 4;
    if (point_count > lidarsim::kMaxPayloadBytes / lidarsim::kPointBytes) {
        error = "cloud payload too large";
        return {};
    }
    const uint64_t point_bytes = point_count * lidarsim::kPointBytes;

    Json::Value root;
    root["version"] = static_cast<Json::UInt>(kSensorProtocolVersion);
    root["type"] = "cloud";
    root["sensor_id"] = frame.sensor_id;
    root["frame_seq"] = static_cast<Json::UInt64>(frame.frame_seq);
    root["pose_seq"] = static_cast<Json::UInt64>(frame.pose_seq);
    root["stamp_sec"] = static_cast<Json::Int64>(frame.stamp_sec);
    root["stamp_nsec"] = static_cast<Json::Int64>(frame.stamp_nsec);
    root["frame_id"] = frame.frame_id;
    root["point_count"] = static_cast<Json::UInt64>(point_count);
    root["point_bytes"] = static_cast<Json::UInt64>(point_bytes);

    Json::StreamWriterBuilder builder;
    builder["indentation"] = "";
    return Json::writeString(builder, root);
}

bool parse_sensor_cloud_header(const std::string &header_json,
                               size_t payload_length, SensorCloudFrame &frame,
                               std::string &error) {
    try {
        Json::Value root;
        if (!parse_json(header_json, root, error)) {
            return false;
        }
        int64_t version = 0;
        if (!require_int64(root, "version", version, error) ||
            version != static_cast<int64_t>(kSensorProtocolVersion)) {
            error = "unsupported protocol version";
            return false;
        }
        std::string type;
        if (!require_string(root, "type", type, error) || type != "cloud") {
            error = "expected cloud message";
            return false;
        }
        if (!require_string(root, "sensor_id", frame.sensor_id, error) ||
            frame.sensor_id != kLidarSensorId) {
            error = "unexpected cloud sensor_id";
            return false;
        }
        if (!require_uint64(root, "frame_seq", frame.frame_seq, error) ||
            !require_uint64(root, "pose_seq", frame.pose_seq, error) ||
            !require_int64(root, "stamp_sec", frame.stamp_sec, error) ||
            !require_int64(root, "stamp_nsec", frame.stamp_nsec, error) ||
            !validate_stamp(frame.stamp_sec, frame.stamp_nsec, error)) {
            return false;
        }
        if (!require_string(root, "frame_id", frame.frame_id, error)) {
            return false;
        }
        uint64_t point_count = 0;
        uint64_t point_bytes = 0;
        if (!require_uint64(root, "point_count", point_count, error) ||
            !require_uint64(root, "point_bytes", point_bytes, error)) {
            return false;
        }
        if (point_count > lidarsim::kMaxPayloadBytes / lidarsim::kPointBytes) {
            error = "cloud payload too large";
            return false;
        }
        if (point_bytes != point_count * lidarsim::kPointBytes) {
            error = "point_bytes does not match point_count";
            return false;
        }
        if (point_bytes != static_cast<uint64_t>(payload_length)) {
            error = "payload length does not match point_bytes";
            return false;
        }
        frame.point_count = point_count;
        return true;
    } catch (const Json::Exception &exception) {
        error = std::string("JSON error: ") + exception.what();
        return false;
    }
}

}  // namespace sensorsim
