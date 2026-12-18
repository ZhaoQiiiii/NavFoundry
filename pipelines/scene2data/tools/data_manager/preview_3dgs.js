(function () {
  "use strict";
  const MAX_3DGS_POINTS = 200000;
  const FOV = 50 * Math.PI / 180;
  const BACKGROUND = [15 / 255, 23 / 255, 42 / 255];

  const VERTEX_SOURCE = `
    attribute vec3 aPosition;
    attribute vec3 aColor;
    uniform mat4 uViewProjection;
    uniform float uPointSize;
    uniform float uScale;
    varying vec3 vColor;
    void main() {
      vec4 clip = uViewProjection * vec4(aPosition, 1.0);
      gl_Position = clip;
      gl_PointSize = clamp(uPointSize * uScale / max(abs(clip.w), 0.0001), 1.0, 10.0);
      vColor = aColor;
    }
  `;
  const FRAGMENT_SOURCE = `
    precision mediump float;
    varying vec3 vColor;
    void main() {
      vec2 offset = gl_PointCoord - vec2(0.5);
      if (dot(offset, offset) > 0.25) discard;
      gl_FragColor = vec4(vColor, 1.0);
    }
  `;

  function parsePly(buffer, maxPoints) {
    const bytes = new Uint8Array(buffer);
    const head = new TextDecoder("ascii").decode(
      bytes.subarray(0, Math.min(bytes.length, 65536)));
    const marker = head.indexOf("end_header");
    if (marker < 0) throw new Error("PLY 头缺少 end_header");
    let dataOffset = marker + "end_header".length;
    while (dataOffset < bytes.length && bytes[dataOffset] !== 10) dataOffset += 1;
    dataOffset += 1;
    const header = head.slice(0, marker);
    if (header.indexOf("element chunk") >= 0
        || header.indexOf("packed_position") >= 0) {
      throw new Error("3DGS 压缩 PLY 不支持，请使用解压后的 3dgs.ply");
    }
    if (header.indexOf("binary_little_endian") < 0) {
      throw new Error("只支持 binary_little_endian PLY");
    }
    const vertexMatch = /element vertex ([0-9]+)/.exec(header);
    if (!vertexMatch) throw new Error("PLY 缺少 element vertex");
    const count = Number(vertexMatch[1]);
    const sizes = {
      char: 1, uchar: 1, int8: 1, uint8: 1,
      short: 2, ushort: 2, int16: 2, uint16: 2,
      int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4,
      double: 8, float64: 8
    };
    const properties = [];
    let stride = 0;
    for (const line of header.split(/\r?\n/)) {
      const match = /^property\s+(\S+)\s+(\S+)/.exec(line.trim());
      if (!match) continue;
      if (match[1] === "list") throw new Error("不支持 list 属性");
      const size = sizes[match[1]];
      if (!size) throw new Error("未知 PLY 属性类型: " + match[1]);
      properties.push({ name: match[2], offset: stride, size: size });
      stride += size;
    }
    const offsets = {};
    for (const property of properties) offsets[property.name] = property.offset;
    for (const required of ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]) {
      if (!(required in offsets)) throw new Error("PLY 缺少属性: " + required);
    }
    if (dataOffset + count * stride > bytes.length) {
      throw new Error("PLY 顶点数据长度不足");
    }
    const step = Math.max(1, Math.floor(count / maxPoints));
    const outputCount = Math.ceil(count / step);
    const positions = new Float32Array(outputCount * 3);
    const colors = new Float32Array(outputCount * 3);
    const view = new DataView(buffer, dataOffset);
    const scale = 0.28209479177387814;
    for (let index = 0, output = 0; index < count; index += step, output += 1) {
      const base = index * stride;
      positions[output * 3] = view.getFloat32(base + offsets.x, true);
      positions[output * 3 + 1] = view.getFloat32(base + offsets.y, true);
      positions[output * 3 + 2] = view.getFloat32(base + offsets.z, true);
      for (let channel = 0; channel < 3; channel += 1) {
        const dc = view.getFloat32(base + offsets["f_dc_" + channel], true);
        colors[output * 3 + channel] =
          Math.max(0, Math.min(1, 0.5 + scale * dc));
      }
    }
    return { positions, colors, count: outputCount };
  }

  function buildWorkerSource() {
    return [
      "const parsePly = " + parsePly.toString() + ";",
      "self.onmessage = async (event) => {",
      "  try {",
      "    const response = await fetch(event.data.url);",
      "    if (!response.ok) throw new Error(\"HTTP \" + response.status);",
      "    const buffer = await response.arrayBuffer();",
      "    const result = parsePly(buffer, event.data.maxPoints);",
      "    self.postMessage({ ok: true, ...result },",
      "      [result.positions.buffer, result.colors.buffer]);",
      "  } catch (error) {",
      "    self.postMessage({ ok: false, error: String(error && error.message || error) });",
      "  }",
      "};"
    ].join("\n");
  }

  const canvas = document.getElementById("original-3dgs-canvas");
  const resetButton = document.getElementById("original-3dgs-reset");

  const state = {
    gl: null,
    glReady: false,
    glFailed: false,
    program: null,
    locations: null,
    positionBuffer: null,
    colorBuffer: null,
    count: 0,
    bounds: null,
    target: [0, 0, 0],
    radius: 1,
    yaw: 0.75,
    pitch: 0.45,
    distance: 3,
    near: 0.01,
    far: 100,
    pointSize: 0.01,
    trajectoryView: null,
    token: 0,
    drag: null,
    renderQueued: false,
  };

  let activeWorker = null;
  let activeBlobUrl = null;
  let activeCancel = null;

  function subtract(a, b) {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  }

  function dot(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  function cross(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
  }

  function normalize(vector) {
    const length = Math.hypot(vector[0], vector[1], vector[2]) || 1;
    return [vector[0] / length, vector[1] / length, vector[2] / length];
  }

  function lookAt(eye, target, up) {
    const zAxis = normalize(subtract(eye, target));
    const xAxis = normalize(cross(up, zAxis));
    const yAxis = cross(zAxis, xAxis);
    return new Float32Array([
      xAxis[0], yAxis[0], zAxis[0], 0,
      xAxis[1], yAxis[1], zAxis[1], 0,
      xAxis[2], yAxis[2], zAxis[2], 0,
      -dot(xAxis, eye), -dot(yAxis, eye), -dot(zAxis, eye), 1,
    ]);
  }

  function perspective(fov, aspect, near, far) {
    const f = 1 / Math.tan(fov / 2);
    const rangeInv = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * rangeInv, -1,
      0, 0, 2 * far * near * rangeInv, 0,
    ]);
  }

  function multiply(a, b) {
    const out = new Float32Array(16);
    for (let column = 0; column < 4; column += 1) {
      for (let row = 0; row < 4; row += 1) {
        let sum = 0;
        for (let index = 0; index < 4; index += 1) {
          sum += a[index * 4 + row] * b[column * 4 + index];
        }
        out[column * 4 + row] = sum;
      }
    }
    return out;
  }

  function compileShader(gl, type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader) || "shader compile failed";
      gl.deleteShader(shader);
      throw new Error(log);
    }
    return shader;
  }

  function createGL() {
    try {
      return canvas.getContext("webgl", { antialias: true, alpha: false })
        || canvas.getContext("experimental-webgl",
          { antialias: true, alpha: false });
    } catch (error) {
      return null;
    }
  }

  function ensureGL() {
    if (state.glReady) return state.gl;
    if (state.glFailed) throw new Error("WebGL 不可用");
    const gl = createGL();
    if (!gl) {
      state.glFailed = true;
      throw new Error("WebGL 不可用");
    }
    try {
      const vertexShader = compileShader(gl, gl.VERTEX_SHADER, VERTEX_SOURCE);
      const fragmentShader = compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SOURCE);
      const program = gl.createProgram();
      gl.attachShader(program, vertexShader);
      gl.attachShader(program, fragmentShader);
      gl.linkProgram(program);
      gl.deleteShader(vertexShader);
      gl.deleteShader(fragmentShader);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        const log = gl.getProgramInfoLog(program) || "program link failed";
        gl.deleteProgram(program);
        throw new Error(log);
      }
      state.gl = gl;
      state.program = program;
      state.locations = {
        position: gl.getAttribLocation(program, "aPosition"),
        color: gl.getAttribLocation(program, "aColor"),
        viewProjection: gl.getUniformLocation(program, "uViewProjection"),
        pointSize: gl.getUniformLocation(program, "uPointSize"),
        scale: gl.getUniformLocation(program, "uScale"),
      };
      state.positionBuffer = gl.createBuffer();
      state.colorBuffer = gl.createBuffer();
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.disable(gl.BLEND);
      state.glReady = true;
      return gl;
    } catch (error) {
      state.glFailed = true;
      throw error;
    }
  }

  function updateClipping() {
    state.near = Math.max(state.distance / 1000, 0.001);
    state.far = Math.max(state.distance + state.radius * 20, state.near + 10);
  }

  function cameraEye() {
    const cosPitch = Math.cos(state.pitch);
    return [
      state.target[0] + state.distance * cosPitch * Math.cos(state.yaw),
      state.target[1] + state.distance * cosPitch * Math.sin(state.yaw),
      state.target[2] + state.distance * Math.sin(state.pitch),
    ];
  }

  function validTrajectoryView(view) {
    return Boolean(view)
      && Array.isArray(view.target) && view.target.length === 3
      && view.target.every((value) =>
        typeof value === "number" && Number.isFinite(value))
      && typeof view.yaw === "number" && Number.isFinite(view.yaw)
      && typeof view.pitch === "number" && Number.isFinite(view.pitch)
      && typeof view.span === "number" && Number.isFinite(view.span)
      && view.span > 0;
  }

  function setView(view) {
    state.trajectoryView = validTrajectoryView(view) ? {
      target: view.target.slice(),
      yaw: view.yaw,
      pitch: view.pitch,
      span: view.span,
    } : null;
    if (state.bounds) resetView();
  }

  function resetView() {
    if (!state.bounds) return;
    const trajectory = state.trajectoryView;
    if (trajectory) {
      state.target = trajectory.target.slice();
      state.radius = Math.max(
        state.bounds.span / 2, trajectory.span / 2, 0.001);
      state.yaw = trajectory.yaw;
      state.pitch = trajectory.pitch;
    } else {
      state.target = state.bounds.center.slice();
      state.radius = Math.max(state.bounds.span / 2, 0.001);
      state.yaw = 0.75;
      state.pitch = 0.45;
    }
    state.distance = state.radius / Math.sin(FOV / 2) * 1.15;
    updateClipping();
    requestRender();
  }

  function computeBounds(positions) {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let valid = 0;
    for (let index = 0; index + 2 < positions.length; index += 3) {
      const x = positions[index];
      const y = positions[index + 1];
      const z = positions[index + 2];
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
        continue;
      }
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      minZ = Math.min(minZ, z);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
      maxZ = Math.max(maxZ, z);
      valid += 1;
    }
    if (!valid) return null;
    const span = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ);
    return {
      center: [(minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2],
      span: Math.max(span, 1e-4),
    };
  }

  function render() {
    state.renderQueued = false;
    if (!state.glReady) return;
    const gl = state.gl;
    const width = canvas.width;
    const height = canvas.height;
    gl.viewport(0, 0, width, height);
    gl.clearColor(BACKGROUND[0], BACKGROUND[1], BACKGROUND[2], 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!state.count || !state.bounds) return;
    const eye = cameraEye();
    const view = lookAt(eye, state.target, [0, 0, 1]);
    const projection = perspective(
      FOV, width / Math.max(1, height), state.near, state.far);
    const viewProjection = multiply(projection, view);
    gl.useProgram(state.program);
    gl.uniformMatrix4fv(state.locations.viewProjection, false, viewProjection);
    gl.uniform1f(state.locations.pointSize, state.pointSize);
    gl.uniform1f(state.locations.scale,
      height / (2 * Math.tan(FOV / 2)));
    gl.bindBuffer(gl.ARRAY_BUFFER, state.positionBuffer);
    gl.enableVertexAttribArray(state.locations.position);
    gl.vertexAttribPointer(
      state.locations.position, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, state.colorBuffer);
    gl.enableVertexAttribArray(state.locations.color);
    gl.vertexAttribPointer(state.locations.color, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.POINTS, 0, state.count);
  }

  function requestRender() {
    if (state.renderQueued) return;
    state.renderQueued = true;
    requestAnimationFrame(render);
  }

  function resizeCanvas() {
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.round((rect.width || 0) * ratio));
    const height = Math.max(1, Math.round((rect.height || 0) * ratio));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    requestRender();
  }

  function clearScene() {
    state.count = 0;
    state.bounds = null;
    if (resetButton) resetButton.hidden = true;
    requestRender();
  }

  function cancelLoad() {
    if (activeCancel) {
      const cancel = activeCancel;
      activeCancel = null;
      cancel(new Error("3DGS 加载已取消"));
    }
    if (activeWorker) {
      activeWorker.terminate();
      activeWorker = null;
    }
    if (activeBlobUrl) {
      URL.revokeObjectURL(activeBlobUrl);
      activeBlobUrl = null;
    }
  }

  function loadPlyInWorker(url) {
    return new Promise((resolve, reject) => {
      const blobUrl = URL.createObjectURL(
        new Blob([buildWorkerSource()], { type: "text/javascript" }));
      const worker = new Worker(blobUrl);
      let settled = false;
      const cleanup = () => {
        worker.terminate();
        URL.revokeObjectURL(blobUrl);
        if (activeWorker === worker) activeWorker = null;
        if (activeBlobUrl === blobUrl) activeBlobUrl = null;
        if (activeCancel === cancel) activeCancel = null;
      };
      const finish = (callback, value) => {
        if (settled) return;
        settled = true;
        cleanup();
        callback(value);
      };
      const cancel = (error) => finish(reject, error);
      activeWorker = worker;
      activeBlobUrl = blobUrl;
      activeCancel = cancel;
      worker.onmessage = (event) => {
        if (event.data.ok) finish(resolve, event.data);
        else finish(reject, new Error(event.data.error));
      };
      worker.onerror = (event) => {
        finish(reject, new Error(event.message || "3DGS worker 失败"));
      };
      worker.postMessage({ url, maxPoints: MAX_3DGS_POINTS });
    });
  }

  function installPoints(result) {
    const bounds = computeBounds(result.positions);
    if (!bounds) throw new Error("3DGS 场景没有有效点");
    const gl = ensureGL();
    gl.bindBuffer(gl.ARRAY_BUFFER, state.positionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, result.positions, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, state.colorBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, result.colors, gl.STATIC_DRAW);
    state.count = result.count;
    state.bounds = bounds;
    state.pointSize = Math.max(bounds.span * 0.008, 0.001);
    if (resetButton) resetButton.hidden = false;
    resizeCanvas();
    resetView();
  }

  async function show(url) {
    const token = ++state.token;
    cancelLoad();
    clearScene();
    ensureGL();
    const result = await loadPlyInWorker(url);
    if (token !== state.token) return null;
    installPoints(result);
    return result;
  }

  function clear() {
    state.token += 1;
    cancelLoad();
    state.drag = null;
    state.trajectoryView = null;
    clearScene();
  }

  function wirePointerEvents() {
    if (!canvas) return;
    canvas.addEventListener("pointerdown", (event) => {
      if (!state.bounds || (event.button !== undefined && event.button !== 0)) {
        return;
      }
      event.preventDefault();
      state.drag = {
        pointerId: event.pointerId,
        x: event.clientX,
        y: event.clientY,
      };
      if (canvas.setPointerCapture) {
        try { canvas.setPointerCapture(event.pointerId); } catch (error) {}
      }
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!state.drag || state.drag.pointerId !== event.pointerId) return;
      const dx = event.clientX - state.drag.x;
      const dy = event.clientY - state.drag.y;
      state.drag.x = event.clientX;
      state.drag.y = event.clientY;
      state.yaw -= dx * 0.007;
      state.pitch = Math.max(-1.45, Math.min(1.45, state.pitch + dy * 0.007));
      requestRender();
    });
    const endDrag = (event) => {
      if (!state.drag || state.drag.pointerId !== event.pointerId) return;
      state.drag = null;
      if (canvas.releasePointerCapture) {
        try { canvas.releasePointerCapture(event.pointerId); } catch (error) {}
      }
    };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);
    canvas.addEventListener("wheel", (event) => {
      if (!state.bounds) return;
      event.preventDefault();
      const factor = Math.exp(event.deltaY * 0.0012);
      state.distance = Math.max(
        state.radius * 0.08,
        Math.min(state.radius * 50, state.distance * factor));
      updateClipping();
      requestRender();
    }, { passive: false });
    canvas.addEventListener("dblclick", resetView);
  }

  if (resetButton) {
    resetButton.addEventListener("click", resetView);
  }
  if (canvas) {
    wirePointerEvents();
    if (typeof ResizeObserver === "function") {
      new ResizeObserver(resizeCanvas).observe(canvas);
    } else {
      window.addEventListener("resize", resizeCanvas);
    }
  }

  window.scene3dgsViewer = {
    show, clear, reset: resetView, setView, parsePly,
  };
})();
