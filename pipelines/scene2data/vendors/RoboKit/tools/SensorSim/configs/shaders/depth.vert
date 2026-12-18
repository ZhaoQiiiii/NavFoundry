#version 330 core

layout(location = 0) in vec3 world_position;

uniform mat4 view;        // world -> GL camera (optical +Z maps to -Z)
uniform mat4 projection;
uniform float point_radius_m;
uniform float fy;

out float v_depth_m;

void main() {
    vec4 eye = view * vec4(world_position, 1.0);
    float depth_m = -eye.z;  // optical-axis Z, positive in front
    v_depth_m = depth_m;
    gl_Position = projection * eye;
    gl_PointSize = depth_m > 0.0
        ? max(1.0, 2.0 * fy * point_radius_m / depth_m)
        : 1.0;
}
