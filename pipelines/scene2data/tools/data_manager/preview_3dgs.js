(function () {
  "use strict";
  const FOV_DEGREES = 50;
  const FOV = FOV_DEGREES * Math.PI / 180;
  const BACKGROUND = [15 / 255, 23 / 255, 42 / 255];
  const SPHERICAL_HARMONICS_DEGREE = 3;

  const canvas = document.getElementById("original-3dgs-canvas");
  const resetButton = document.getElementById("original-3dgs-reset");

  const state = {
    bounds: null,
    target: [0, 0, 0],
    radius: 1,
    yaw: 0.75,
    pitch: 0.45,
    distance: 3,
    near: 0.01,
    far: 100,
    trajectoryView: null,
    token: 0,
    drag: null,
    renderQueued: false,
  };

  let renderer = null;
  let camera = null;
  let viewer = null;
  let rafId = 0;
  let running = false;
  let sceneLoaded = false;
  let pendingLoad = null;
  let activeLoad = null;
  let cleanupRequested = false;

  function cameraEye() {
    const cosPitch = Math.cos(state.pitch);
    return [
      state.target[0] + state.distance * cosPitch * Math.cos(state.yaw),
      state.target[1] + state.distance * cosPitch * Math.sin(state.yaw),
      state.target[2] + state.distance * Math.sin(state.pitch),
    ];
  }

  function updateClipping() {
    state.near = Math.max(state.distance / 1000, 0.001);
    state.far = Math.max(state.distance + state.radius * 20, state.near + 10);
  }

  function updateCamera() {
    if (!camera) return;
    updateClipping();
    camera.near = state.near;
    camera.far = state.far;
    camera.up.set(0, 0, 1);
    const eye = cameraEye();
    camera.position.set(eye[0], eye[1], eye[2]);
    camera.lookAt(state.target[0], state.target[1], state.target[2]);
    camera.updateProjectionMatrix();
  }

  function requestRender() {
    state.renderQueued = true;
    if (viewer && typeof viewer.forceRenderNextFrame === "function") {
      viewer.forceRenderNextFrame();
    }
  }

  function resetView() {
    if (!state.bounds) return;
    const trajectory = state.trajectoryView;
    if (trajectory) {
      state.target = trajectory.target.slice();
      state.radius = Math.max(trajectory.span / 2, 0.001);
      state.yaw = trajectory.yaw;
      state.pitch = trajectory.pitch;
    } else {
      state.target = state.bounds.center.slice();
      state.radius = Math.max(state.bounds.span / 2, 0.001);
      state.yaw = 0.75;
      state.pitch = 0.45;
    }
    state.distance = state.radius / Math.sin(FOV / 2) * 1.15;
    updateCamera();
    requestRender();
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

  function computeSceneBounds() {
    if (!viewer || !viewer.getSplatMesh) return null;
    try {
      const box = viewer.getSplatMesh().computeBoundingBox();
      if (!box || box.isEmpty()) return null;
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      return {
        center: [center.x, center.y, center.z],
        span: Math.max(size.length(), 1e-4),
      };
    } catch (error) {
      return null;
    }
  }

  function resizeCanvas() {
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(1, Math.round(rect.width || 0));
    const height = Math.max(1, Math.round(rect.height || 0));
    if (renderer) {
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      renderer.setPixelRatio(ratio);
      renderer.setSize(width, height, false);
    }
    if (camera) {
      camera.aspect = width / Math.max(1, height);
      camera.updateProjectionMatrix();
    }
    requestRender();
  }

  function ensureViewer() {
    if (viewer) return;
    if (!window.THREE || !window.GaussianSplats3D) {
      throw new Error("3DGS 渲染器不可用");
    }
    renderer = new THREE.WebGLRenderer({
      canvas: canvas,
      antialias: false,
      alpha: false,
      precision: "highp",
      powerPreference: "high-performance",
    });
    renderer.setClearColor(
      new THREE.Color(BACKGROUND[0], BACKGROUND[1], BACKGROUND[2]), 1.0);
    camera = new THREE.PerspectiveCamera(FOV_DEGREES, 1, 0.01, 10000);
    camera.up.set(0, 0, 1);
    updateCamera();
    viewer = new GaussianSplats3D.Viewer({
      selfDrivenMode: false,
      useBuiltInControls: false,
      renderer: renderer,
      camera: camera,
      sharedMemoryForWorkers: false,
      gpuAcceleratedSort: false,
      integerBasedSort: false,
      sphericalHarmonicsDegree: SPHERICAL_HARMONICS_DEGREE,
      sceneRevealMode: GaussianSplats3D.SceneRevealMode.Instant,
      sceneFadeInRateMultiplier: 100,
      renderMode: GaussianSplats3D.RenderMode.OnChange,
      enableSIMDInSort: true,
      logLevel: GaussianSplats3D.LogLevel.None,
    });
    resizeCanvas();
  }

  function clearCanvas() {
    if (!renderer) return;
    try {
      renderer.clear(true, true, true);
    } catch (error) {
      // Ignore renderer teardown races while a source is switching.
    }
  }

  function startRenderLoop() {
    if (rafId) return;
    const tick = () => {
      rafId = requestAnimationFrame(tick);
      if (!viewer || !sceneLoaded) return;
      viewer.update();
      const shouldRender = typeof viewer.shouldRender === "function"
        ? viewer.shouldRender()
        : true;
      viewer.renderNextFrame = false;
      state.renderQueued = false;
      if (shouldRender) viewer.render();
    };
    rafId = requestAnimationFrame(tick);
  }

  function stopRenderLoop() {
    if (rafId) cancelAnimationFrame(rafId);
    rafId = 0;
  }

  async function removeAllScenes() {
    if (!viewer) return;
    const count = viewer.getSceneCount();
    if (!count) return;
    const indexes = Array.from({ length: count }, (_, index) => index);
    await viewer.removeSplatScenes(indexes, false);
  }

  function waitForLoad(abortable) {
    if (abortable && abortable.promise
        && typeof abortable.promise.then === "function") {
      return new Promise((resolve, reject) => {
        abortable.promise.then(resolve, reject);
      });
    }
    return Promise.resolve(abortable);
  }

  function rejectPendingLoad(message) {
    if (!pendingLoad) return;
    const pending = pendingLoad;
    pendingLoad = null;
    pending.reject(new Error(message));
  }

  function missing3dgsError() {
    const error = new Error("未找到 3DGS 文件");
    error.code = "missing_3dgs";
    return error;
  }

  async function probeSplatFile(url) {
    try {
      const response = await fetch(url, { method: "HEAD", cache: "no-store" });
      if (response.status === 404 || response.status === 410) {
        throw missing3dgsError();
      }
    } catch (error) {
      if (error && error.code === "missing_3dgs") throw error;
      // If HEAD is unsupported or fails transiently, let the loader report it.
    }
  }

  function show(url) {
    const token = ++state.token;
    state.bounds = null;
    sceneLoaded = false;
    stopRenderLoop();
    clearCanvas();
    if (resetButton) resetButton.hidden = true;
    rejectPendingLoad("3DGS 加载已取消");
    if (activeLoad && typeof activeLoad.abort === "function") {
      try {
        activeLoad.abort("superseded");
      } catch (error) {}
    }
    return new Promise((resolve, reject) => {
      pendingLoad = { url, token, resolve, reject };
      if (!running) startNextLoad();
    });
  }

  function startNextLoad() {
    if (running || !pendingLoad) return;
    const job = pendingLoad;
    pendingLoad = null;
    running = true;
    const token = job.token;
    (async () => {
      try {
        ensureViewer();
        await removeAllScenes();
        cleanupRequested = false;
        if (token !== state.token) {
          job.resolve(null);
          return;
        }
        await probeSplatFile(job.url);
        if (token !== state.token) {
          job.resolve(null);
          return;
        }
        updateCamera();
        activeLoad = viewer.addSplatScene(job.url, {
          showLoadingUI: false,
          splatAlphaRemovalThreshold: 1,
          format: GaussianSplats3D.SceneFormat.Ply,
        });
        await waitForLoad(activeLoad);
        activeLoad = null;
        if (token !== state.token) {
          cleanupRequested = true;
          job.resolve(null);
          return;
        }
        state.bounds = computeSceneBounds();
        sceneLoaded = true;
        if (resetButton) resetButton.hidden = false;
        resizeCanvas();
        updateCamera();
        resetView();
        startRenderLoop();
        viewer.update();
        const shouldRender = typeof viewer.shouldRender === "function"
          ? viewer.shouldRender()
          : true;
        viewer.renderNextFrame = false;
        if (shouldRender) viewer.render();
        job.resolve(true);
      } catch (error) {
        activeLoad = null;
        if (token === state.token) {
          sceneLoaded = false;
          stopRenderLoop();
          if (resetButton) resetButton.hidden = true;
          job.reject(error);
        } else {
          job.resolve(null);
        }
      } finally {
        running = false;
        if (pendingLoad) {
          startNextLoad();
        } else if (cleanupRequested) {
          runCleanup();
        }
      }
    })();
  }

  function runCleanup() {
    if (running || !cleanupRequested) return;
    cleanupRequested = false;
    running = true;
    (async () => {
      try {
        await removeAllScenes();
      } catch (error) {
        // Cleanup is best-effort; a subsequent show will rebuild the scene.
      } finally {
        running = false;
        clearCanvas();
        if (pendingLoad) startNextLoad();
      }
    })();
  }

  function clear() {
    state.token += 1;
    state.trajectoryView = null;
    state.bounds = null;
    sceneLoaded = false;
    rejectPendingLoad("3DGS 加载已取消");
    if (activeLoad && typeof activeLoad.abort === "function") {
      try {
        activeLoad.abort("cleared");
      } catch (error) {}
    }
    cleanupRequested = true;
    stopRenderLoop();
    if (resetButton) resetButton.hidden = true;
    clearCanvas();
    if (!running) runCleanup();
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
      updateCamera();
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
      updateCamera();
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

  window.scene3dgsViewer = { show, clear, reset: resetView, setView };
})();
