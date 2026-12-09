import {
  FilesetResolver,
  HandLandmarker,
  DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.17/vision_bundle.mjs";

const COLORS = ["#f4efe6", "#7ee0c3", "#f0c27a", "#ff8b7b", "#9bb7ff", "#d9a7ff"];
const PAPER = "#0c1016";
const WRIST = 0;
const THUMB_TIP = 4;
const INDEX_TIP = 8;
const INDEX_PIP = 6;
const INDEX_MCP = 5;
const MIDDLE_TIP = 12;
const MIDDLE_PIP = 10;
const MIDDLE_MCP = 9;
const RING_TIP = 16;
const RING_PIP = 14;
const RING_MCP = 13;
const PINKY_TIP = 20;
const PINKY_PIP = 18;
const PINKY_MCP = 17;

const drawCanvas = document.getElementById("draw");
const overlayCanvas = document.getElementById("overlay");
const handsCanvas = document.getElementById("hands");
const video = document.getElementById("webcam");
const cursor = document.getElementById("cursor");
const startBtn = document.getElementById("startBtn");
const undoBtn = document.getElementById("undoBtn");
const clearBtn = document.getElementById("clearBtn");
const saveBtn = document.getElementById("saveBtn");
const sizeInput = document.getElementById("size");
const sizeValue = document.getElementById("sizeValue");
const swatchesEl = document.getElementById("swatches");
const statusDot = document.getElementById("statusDot");
const statusLabel = document.getElementById("statusLabel");
const statusHint = document.getElementById("statusHint");
const stageHint = document.getElementById("stageHint");

const drawCtx = drawCanvas.getContext("2d");
const overlayCtx = overlayCanvas.getContext("2d");
const handsCtx = handsCanvas.getContext("2d");

let handLandmarker;
let drawingUtils;
let running = false;
let lastVideoTime = -1;
let lastTimestamp = 0;
let color = COLORS[1];
let brushSize = 8;
let fingerPoint = null;
let pointerPoint = null;
let history = [];
let pointerDrawing = false;
let stableMode = "pause";
let pendingMode = "pause";
let pendingCount = 0;

function resizeCanvases() {
  const stage = document.querySelector(".stage");
  const w = Math.max(1, stage.clientWidth);
  const h = Math.max(1, stage.clientHeight);
  const prev = document.createElement("canvas");
  prev.width = drawCanvas.width;
  prev.height = drawCanvas.height;
  if (prev.width && prev.height) prev.getContext("2d").drawImage(drawCanvas, 0, 0);
  drawCanvas.width = w;
  drawCanvas.height = h;
  overlayCanvas.width = w;
  overlayCanvas.height = h;
  fillPaper();
  if (prev.width && prev.height) drawCtx.drawImage(prev, 0, 0, w, h);
}

function fillPaper() {
  drawCtx.fillStyle = PAPER;
  drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
}

function snapshot() {
  if (!drawCanvas.width || !drawCanvas.height) return;
  history.push(drawCtx.getImageData(0, 0, drawCanvas.width, drawCanvas.height));
  if (history.length > 30) history.shift();
}

function restoreLatest() {
  const snap = history[history.length - 1];
  if (!snap) {
    fillPaper();
    return;
  }
  drawCtx.putImageData(snap, 0, 0);
}

function setStatus(mode, label, hint) {
  statusDot.className = `dot ${mode}`;
  statusLabel.textContent = label;
  statusHint.textContent = hint;
}

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function fingerExtended(landmarks, tip, pip, mcp) {
  const tipFromWrist = dist(landmarks[tip], landmarks[WRIST]);
  const pipFromWrist = dist(landmarks[pip], landmarks[WRIST]);
  const tipFromKnuckle = dist(landmarks[tip], landmarks[mcp]);
  const pipFromKnuckle = dist(landmarks[pip], landmarks[mcp]);
  return tipFromWrist > pipFromWrist * 1.08 && tipFromKnuckle > pipFromKnuckle * 1.15;
}

function gestureFrom(landmarks) {
  const palm = Math.max(dist(landmarks[WRIST], landmarks[MIDDLE_MCP]), 0.001);
  const pinch = dist(landmarks[THUMB_TIP], landmarks[INDEX_TIP]) / palm < 0.38;
  if (pinch) return "pause";

  const indexUp = fingerExtended(landmarks, INDEX_TIP, INDEX_PIP, INDEX_MCP);
  const middleUp = fingerExtended(landmarks, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP);
  const ringUp = fingerExtended(landmarks, RING_TIP, RING_PIP, RING_MCP);
  const pinkyUp = fingerExtended(landmarks, PINKY_TIP, PINKY_PIP, PINKY_MCP);

  if (indexUp && middleUp && !ringUp && !pinkyUp) return "erase";
  if (indexUp && !middleUp) return "draw";
  return "pause";
}

function stabilize(mode) {
  if (mode === pendingMode) pendingCount += 1;
  else {
    pendingMode = mode;
    pendingCount = 1;
  }
  if (pendingCount >= 3 || mode === stableMode) stableMode = mode;
  return stableMode;
}

function toCanvasPoint(landmark) {
  return {
    x: (1 - landmark.x) * drawCanvas.width,
    y: landmark.y * drawCanvas.height,
  };
}

function smoothPoint(previous, next) {
  if (!previous) return next;
  return {
    x: previous.x * 0.35 + next.x * 0.65,
    y: previous.y * 0.35 + next.y * 0.65,
  };
}

function stroke(from, to, mode) {
  const jump = Math.hypot(to.x - from.x, to.y - from.y);
  if (jump > 140) return false;
  drawCtx.lineCap = "round";
  drawCtx.lineJoin = "round";
  drawCtx.globalCompositeOperation = "source-over";
  drawCtx.strokeStyle = mode === "erase" ? PAPER : color;
  drawCtx.lineWidth = brushSize * (mode === "erase" ? 2.4 : 1);
  drawCtx.beginPath();
  drawCtx.moveTo(from.x, from.y);
  drawCtx.lineTo(to.x, to.y);
  drawCtx.stroke();
  return true;
}

function paintSwatches() {
  swatchesEl.innerHTML = "";
  COLORS.forEach((hex) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `swatch${hex === color ? " active" : ""}`;
    btn.style.background = hex;
    btn.setAttribute("aria-label", hex);
    btn.addEventListener("click", () => {
      color = hex;
      paintSwatches();
    });
    swatchesEl.appendChild(btn);
  });
}

async function createLandmarker() {
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.17/wasm"
  );
  const model =
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
  const options = {
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  };
  try {
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      ...options,
      baseOptions: { modelAssetPath: model, delegate: "GPU" },
    });
  } catch (error) {
    console.warn("GPU hand tracking failed, using CPU.", error);
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      ...options,
      baseOptions: { modelAssetPath: model, delegate: "CPU" },
    });
  }
}

async function startCamera() {
  if (running) return;
  setStatus("", "Starting camera…", "Grant permission if the browser asks.");
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
    audio: false,
  });
  video.srcObject = stream;
  await video.play();
  handsCanvas.width = video.videoWidth || 640;
  handsCanvas.height = video.videoHeight || 480;
  drawingUtils = new DrawingUtils(handsCtx);
  running = true;
  startBtn.textContent = "Camera on";
  stageHint.textContent = "Index finger draws. Pinch to lift the pen.";
  requestAnimationFrame(loop);
}

function loop() {
  if (!running) return;
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime && handLandmarker) {
    lastVideoTime = video.currentTime;
    lastTimestamp = Math.max(lastTimestamp + 1, performance.now());
    try {
      const result = handLandmarker.detectForVideo(video, lastTimestamp);
      renderHands(result);
      applyGesture(result);
    } catch (error) {
      console.error(error);
    }
  }
  requestAnimationFrame(loop);
}

function renderHands(result) {
  handsCtx.clearRect(0, 0, handsCanvas.width, handsCanvas.height);
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  if (!result.landmarks?.length) return;
  const landmarks = result.landmarks[0];
  drawingUtils.drawConnectors(landmarks, HandLandmarker.HAND_CONNECTIONS, {
    color: "#7ee0c3",
    lineWidth: 3,
  });
  drawingUtils.drawLandmarks(landmarks, { color: "#f0c27a", lineWidth: 1, radius: 3 });
}

function applyGesture(result) {
  if (pointerDrawing) return;
  if (!result.landmarks?.length) {
    fingerPoint = null;
    pendingMode = "pause";
    pendingCount = 0;
    stableMode = "pause";
    cursor.hidden = true;
    setStatus("live", "Hand not found", "Hold one hand in front of the camera, palm facing you.");
    return;
  }

  const landmarks = result.landmarks[0];
  const mode = stabilize(gestureFrom(landmarks));
  const point = smoothPoint(fingerPoint, toCanvasPoint(landmarks[INDEX_TIP]));

  cursor.hidden = false;
  cursor.style.left = `${point.x}px`;
  cursor.style.top = `${point.y}px`;
  cursor.style.borderColor = mode === "erase" ? "#9bb7ff" : color;

  if (mode === "draw" || mode === "erase") {
    if (!fingerPoint) snapshot();
    else stroke(fingerPoint, point, mode);
    fingerPoint = point;
    setStatus(
      mode,
      mode === "erase" ? "Erasing" : "Drawing",
      mode === "erase"
        ? "Two fingers erase. Pinch to stop."
        : "Move your index finger. Pinch to lift the pen."
    );
  } else {
    fingerPoint = null;
    setStatus("live", "Pen up", "Raise only your index finger to draw. Pinch stops the pen.");
  }
}

function canvasPointFromEvent(event) {
  const rect = drawCanvas.getBoundingClientRect();
  const scaleX = drawCanvas.width / rect.width;
  const scaleY = drawCanvas.height / rect.height;
  return {
    x: (event.clientX - rect.left) * scaleX,
    y: (event.clientY - rect.top) * scaleY,
  };
}

drawCanvas.addEventListener("pointerdown", (event) => {
  snapshot();
  pointerDrawing = true;
  pointerPoint = canvasPointFromEvent(event);
  drawCanvas.setPointerCapture(event.pointerId);
});

drawCanvas.addEventListener("pointermove", (event) => {
  if (!pointerDrawing || !pointerPoint) return;
  const point = canvasPointFromEvent(event);
  stroke(pointerPoint, point, "draw");
  pointerPoint = point;
});

function endPointer() {
  pointerDrawing = false;
  pointerPoint = null;
}

drawCanvas.addEventListener("pointerup", endPointer);
drawCanvas.addEventListener("pointercancel", endPointer);

startBtn.addEventListener("click", async () => {
  if (location.protocol === "file:") {
    setStatus(
      "",
      "Open the local page",
      "Double-click start.bat in this folder, then use http://localhost:5173."
    );
    return;
  }
  try {
    if (!handLandmarker) await createLandmarker();
    await startCamera();
  } catch (error) {
    console.error(error);
    const blocked = error && (error.name === "NotAllowedError" || error.name === "SecurityError");
    setStatus(
      "",
      blocked ? "Camera blocked" : "Camera failed",
      blocked
        ? "Allow camera access in the browser, then click Start camera again."
        : "Use http://localhost:5173 from start.bat or npm start."
    );
  }
});

undoBtn.addEventListener("click", () => {
  history.pop();
  restoreLatest();
});

clearBtn.addEventListener("click", () => {
  snapshot();
  fillPaper();
});

saveBtn.addEventListener("click", () => {
  const link = document.createElement("a");
  link.download = "air-canvas.png";
  link.href = drawCanvas.toDataURL("image/png");
  link.click();
});

sizeInput.addEventListener("input", () => {
  brushSize = Number(sizeInput.value);
  sizeValue.textContent = String(brushSize);
});

window.addEventListener("resize", resizeCanvases);
paintSwatches();
resizeCanvases();

if (location.protocol === "file:") {
  setStatus(
    "",
    "Page opened as a file",
    "Double-click start.bat, or run npm start, then open http://localhost:5173."
  );
  stageHint.textContent = "Camera drawing only works from http://localhost:5173.";
} else {
  setStatus("", "Camera off", "Click Start camera, then raise your index finger.");
}
