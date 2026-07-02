/**
 * Sign language practice game.
 */

import {
  stopWebcam,
  captureFrame,
  predictFrame,
  initCamera,
  getCameraErrorMessage,
} from "./webcam.js";

const targetSignEl = document.getElementById("targetSign");
const scoreEl = document.getElementById("scoreValue");
const attemptsEl = document.getElementById("attemptsValue");
const accuracyEl = document.getElementById("accuracyValue");
const feedbackEl = document.getElementById("gameFeedback");
const lastPredEl = document.getElementById("lastPrediction");
const video = document.getElementById("webcam");
const canvas = document.getElementById("captureCanvas");
const placeholder = document.getElementById("webcamPlaceholder");
const frame = document.getElementById("webcamFrame");
const hint = document.getElementById("cameraHint");

let stream = null;
let target = "";
let score = 0;
let attempts = 0;
let correct = 0;

function normalizeLabel(s) {
  return (s || "").toUpperCase().trim();
}

function updateScoreboard() {
  scoreEl.textContent = score;
  attemptsEl.textContent = attempts;
  accuracyEl.textContent = `${attempts ? Math.round((correct / attempts) * 100) : 0}%`;
}

async function fetchTarget() {
  const res = await fetch("/api/game/target");
  const data = await res.json();
  if (data.success) {
    target = data.target;
    targetSignEl.textContent = target;
    feedbackEl.textContent = "";
    feedbackEl.className = "";
  }
}

async function connectCamera() {
  if (stream) {
    stopWebcam(stream);
    stream = null;
  }
  frame?.classList.remove("is-live");

  try {
    stream = await initCamera(video, placeholder, frame, hint);
    feedbackEl.textContent = "";
    feedbackEl.className = "";
  } catch (err) {
    feedbackEl.textContent = getCameraErrorMessage(err);
    feedbackEl.className = "incorrect";
  }
}

if (hint) {
  hint.addEventListener("click", (e) => {
    if (e.target.id === "retryCamLink") {
      e.preventDefault();
      connectCamera();
    }
  });
}

document.getElementById("btnNewRound").addEventListener("click", fetchTarget);
document.getElementById("btnRetryCam").addEventListener("click", connectCamera);

document.getElementById("btnCheck").addEventListener("click", async () => {
  if (!target) await fetchTarget();

  if (!video.videoWidth) {
    feedbackEl.textContent = "Allow camera access first.";
    feedbackEl.className = "incorrect";
    return;
  }

  const result = await predictFrame(captureFrame(video, canvas));
  attempts += 1;

  if (!result.success) {
    lastPredEl.textContent = "—";
    feedbackEl.textContent = result.error || "No hand detected.";
    feedbackEl.className = "incorrect";
    updateScoreboard();
    return;
  }

  const predicted = normalizeLabel(result.label);
  lastPredEl.textContent = `${predicted} (${result.confidence}%)`;

  if (predicted === normalizeLabel(target)) {
    score += 10;
    correct += 1;
    feedbackEl.textContent = "Correct!";
    feedbackEl.className = "correct";
    setTimeout(fetchTarget, 1200);
  } else {
    feedbackEl.textContent = `Try again. Target: ${target}`;
    feedbackEl.className = "incorrect";
  }
  updateScoreboard();
});

document.addEventListener("DOMContentLoaded", () => {
  fetchTarget();
  connectCamera();
});
