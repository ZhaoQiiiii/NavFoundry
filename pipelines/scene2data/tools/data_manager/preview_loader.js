(function () {
  "use strict";
  const DEPTH_MAX_M = 8.0;
  const DEPTH_DTYPE = "<f4";
  const DEPTH_LUT = buildDepthLut();

  function buildDepthLut() {
    const stops = [
      [0, [0, 0, 0]], [48, [20, 40, 120]], [110, [0, 180, 220]],
      [170, [80, 210, 80]], [215, [240, 210, 40]], [255, [230, 50, 30]]
    ];
    const lut = [];
    for (let index = 0; index < 256; index += 1) {
      let left = stops[0];
      let right = stops[stops.length - 1];
      for (let stop = 1; stop < stops.length; stop += 1) {
        if (index <= stops[stop][0]) {
          left = stops[stop - 1];
          right = stops[stop];
          break;
        }
      }
      const span = right[0] - left[0] || 1;
      const ratio = (index - left[0]) / span;
      lut.push([
        Math.round(left[1][0] + (right[1][0] - left[1][0]) * ratio),
        Math.round(left[1][1] + (right[1][1] - left[1][1]) * ratio),
        Math.round(left[1][2] + (right[1][2] - left[1][2]) * ratio)
      ]);
    }
    return lut;
  }

  function parseNpy(buffer) {
    const bytes = new Uint8Array(buffer);
    const magic = [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59];
    for (let index = 0; index < magic.length; index += 1) {
      if (bytes[index] !== magic[index]) throw new Error("不是 NPY 文件");
    }
    const view = new DataView(buffer);
    const major = view.getUint8(6);
    const headerLength = major === 1
      ? view.getUint16(8, true)
      : view.getUint32(8, true);
    const headerStart = major === 1 ? 10 : 12;
    const headerEnd = headerStart + headerLength;
    const header = new TextDecoder("ascii").decode(
      bytes.subarray(headerStart, headerEnd));
    const descrMatch = /'descr':\s*'([^']+)'/.exec(header);
    const shapeMatch = /'shape':\s*\(([^)]*)\)/.exec(header);
    const fortranMatch = /'fortran_order':\s*(True|False)/.exec(header);
    if (!descrMatch || !shapeMatch) throw new Error("NPY 头缺少 descr/shape");
    if (fortranMatch && fortranMatch[1] === "True") {
      throw new Error("不支持 Fortran 顺序的 NPY");
    }
    const descr = descrMatch[1];
    const shape = shapeMatch[1].split(",")
      .map((value) => value.trim())
      .filter((value) => value.length > 0)
      .map(Number);
    const dtypes = {
      "|u1": [Uint8Array, 1], "<u2": [Uint16Array, 2],
      "<f4": [Float32Array, 4], "<f8": [Float64Array, 8],
      "|i1": [Int8Array, 1], "<i2": [Int16Array, 2],
      "<i4": [Int32Array, 4], "<u4": [Uint32Array, 4]
    };
    if (!dtypes[descr]) throw new Error(`不支持的 NPY dtype: ${descr}`);
    const [ArrayType, itemSize] = dtypes[descr];
    const count = shape.reduce((total, value) => total * value, 1) || 1;
    const byteLength = count * itemSize;
    if (headerEnd + byteLength > buffer.byteLength) {
      throw new Error("NPY 数据长度不足");
    }
    let dataBuffer = buffer;
    let dataOffset = headerEnd;
    if (dataOffset % itemSize !== 0) {
      dataBuffer = buffer.slice(dataOffset, dataOffset + byteLength);
      dataOffset = 0;
    }
    return {
      dtype: descr, shape,
      data: new ArrayType(dataBuffer, dataOffset, count)
    };
  }

  function encodePathSegments(path) {
    return String(path || "").split("/")
      .filter((part) => part.length > 0)
      .map((part) => encodeURIComponent(part))
      .join("/");
  }

  async function fetchBuffer(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
    return response.arrayBuffer();
  }

  async function fetchJson(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
    return response.json();
  }

  function measuredFps(timestamps, frames) {
    if (frames < 2 || !timestamps || timestamps.shape.length !== 1) return 10;
    const data = timestamps.data;
    let sum = 0;
    let count = 0;
    for (let index = 1; index < frames; index += 1) {
      const delta = Number(data[index]) - Number(data[index - 1]);
      if (!Number.isFinite(delta) || delta <= 0) return 10;
      sum += delta;
      count += 1;
    }
    if (!count || sum <= 0) return 10;
    return count / sum;
  }

  async function load(base, sequence) {
    const root = encodePathSegments(base);
    const record = await fetchJson(`${root}/record.json`);
    if (!record || record.status !== "ok") {
      throw new Error(`样本状态 ${record && record.status ? record.status : "未知"}`);
    }
    const [depthBuffer, timestampsBuffer] = await Promise.all([
      fetchBuffer(`${root}/depth.npy`),
      fetchBuffer(`${root}/timestamps.npy`)
    ]);
    const depth = parseNpy(depthBuffer);
    if (depth.shape.length !== 3 || depth.dtype !== DEPTH_DTYPE) {
      throw new Error("depth.npy 必须是 [N,H,W] float32");
    }
    if (!depth.shape[0]) throw new Error("depth.npy 没有帧");
    const timestamps = parseNpy(timestampsBuffer);
    if (timestamps.shape.length !== 1 || depth.shape[0] !== timestamps.shape[0]) {
      throw new Error("timestamps 与 depth 帧数不一致");
    }
    const frames = depth.shape[0];
    const height = depth.shape[1];
    const width = depth.shape[2];
    let rgb = null;
    let rgbError = null;
    if (sequence.has_rgb) {
      try {
        const rgbBuffer = await fetchBuffer(`${root}/rgb.npy`);
        const parsed = parseNpy(rgbBuffer);
        if (parsed.dtype !== "|u1" || parsed.shape.length !== 4
            || parsed.shape[3] !== 3) {
          throw new Error("rgb.npy 必须是 [N,H,W,3] uint8");
        }
        if (parsed.shape[0] !== frames || parsed.shape[1] !== height
            || parsed.shape[2] !== width) {
          throw new Error("rgb.npy 与 depth.npy 尺寸不一致");
        }
        rgb = parsed;
      } catch (error) {
        rgbError = error && error.message ? error.message : String(error);
        rgb = null;
      }
    }
    return {
      frames, width, height,
      fps: measuredFps(timestamps, frames),
      timestamps, depth, rgb, rgbError,
      depth_min: 0,
      depth_max: DEPTH_MAX_M
    };
  }

  function drawDepth(state, frame) {
    const height = state.depth.shape[1];
    const width = state.depth.shape[2];
    const canvas = document.getElementById("depth-canvas");
    if (!canvas) return;
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    const context = canvas.getContext("2d");
    const image = context.createImageData(width, height);
    const offset = frame * height * width;
    const data = state.depth.data;
    for (let index = 0; index < width * height; index += 1) {
      const value = data[offset + index];
      const color = Number.isFinite(value) && value > 0
        ? DEPTH_LUT[Math.min(255, Math.floor(value / DEPTH_MAX_M * 255))]
        : [0, 0, 0];
      const target = index * 4;
      image.data[target] = color[0];
      image.data[target + 1] = color[1];
      image.data[target + 2] = color[2];
      image.data[target + 3] = 255;
    }
    context.putImageData(image, 0, 0);
  }

  function drawRgb(state, frame) {
    if (!state.rgb) return;
    const height = state.rgb.shape[1];
    const width = state.rgb.shape[2];
    const canvas = document.getElementById("rgb-canvas");
    if (!canvas) return;
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    const context = canvas.getContext("2d");
    const image = context.createImageData(width, height);
    const offset = frame * height * width * 3;
    const data = state.rgb.data;
    for (let index = 0; index < width * height; index += 1) {
      const source = offset + index * 3;
      const target = index * 4;
      image.data[target] = data[source];
      image.data[target + 1] = data[source + 1];
      image.data[target + 2] = data[source + 2];
      image.data[target + 3] = 255;
    }
    context.putImageData(image, 0, 0);
  }

  function drawFrame(state, frame) {
    if (!state || !state.depth) return;
    const clamped = Math.max(0, Math.min(state.frames - 1, Math.floor(frame)));
    drawDepth(state, clamped);
    drawRgb(state, clamped);
  }

  window.sceneMediaLoader = {load, drawFrame, parseNpy};
})();
