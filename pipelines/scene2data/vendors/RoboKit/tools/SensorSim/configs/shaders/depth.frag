#version 330 core

in float v_depth_m;
out float out_depth;

void main() {
    // Circular splat; a 1-pixel point passes through gl_PointCoord 0.5.
    if (length(gl_PointCoord - vec2(0.5)) > 0.5) {
        discard;
    }
    out_depth = v_depth_m;
}
