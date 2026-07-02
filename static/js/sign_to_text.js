import {
  initCamera,
  stopWebcam,
  captureFrame,
  predictFrame,
  getCameraErrorMessage,
} from "./webcam.js";

const video = document.getElementById("webcamVideo");
const canvas = document.getElementById("webcamCanvas");
const placeholder = document.getElementById("webcamPlaceholder");

const btnStart = document.getElementById("btnStart");
const btnStop = document.getElementById("btnStop");

const predictionLabel = document.getElementById("predLabel");
const predictionConf = document.getElementById("predConf");
const confidenceFill = document.getElementById("confFill");

const liveBadge = document.getElementById("liveBadge");
const historyList = document.getElementById("historyList");
const btnClear = document.getElementById("btnClear");

let stream = null;
let timer = null;
let history = [];

function updateConfidence(value) {
    confidenceFill.style.width = value + "%";
}

function addHistory(label) {

    if (history.length > 0 && history[0] === label)
        return;

    history.unshift(label);

    if (history.length > 8)
        history.pop();

    historyList.innerHTML = "";

    history.forEach(item => {
        const div = document.createElement("div");
        div.className = "sb-history-item";
        div.innerHTML = `
            <i class="bi bi-check-circle-fill text-success"></i>
            ${item}
        `;
        historyList.appendChild(div);
    });
}

async function predict() {

    if (!video.videoWidth)
        return;

    try {

        const image = captureFrame(video, canvas);

        const result = await predictFrame(image);

        if (result.success) {

            predictionLabel.textContent = result.label;

            predictionConf.textContent =
                `Confidence: ${result.confidence}%`;

            updateConfidence(result.confidence);

            addHistory(result.label);

        } else {

            predictionLabel.textContent = "No Sign";

            predictionConf.textContent = result.error || "Prediction Failed";

            updateConfidence(0);

        }

    } catch (e) {

        predictionConf.textContent = e.message;

    }
}

async function startCamera() {

    try {

        if (stream)
            stopCamera();

        stream = await initCamera(
            video,
            placeholder,
            null,
            null
        );

        video.style.display = "block";

        placeholder.style.display = "none";

        btnStart.style.display = "none";

        btnStop.style.display = "inline-flex";

        liveBadge.style.display = "inline-flex";

        timer = setInterval(predict, 500);

    }
    catch (err) {

        alert(getCameraErrorMessage(err));

    }

}

function stopCamera() {

    if (timer) {

        clearInterval(timer);
        timer = null;

    }

    if (stream) {

        stopWebcam(stream);
        stream = null;

    }

    video.style.display = "none";

    placeholder.style.display = "flex";

    btnStart.style.display = "inline-flex";

    btnStop.style.display = "none";

    liveBadge.style.display = "none";

    predictionLabel.textContent = "—";

    predictionConf.textContent = "Confidence: —";

    updateConfidence(0);

}

btnStart.addEventListener("click", startCamera);

btnStop.addEventListener("click", stopCamera);

btnClear.addEventListener("click", () => {

    history = [];

    historyList.innerHTML =
        '<p class="sb-empty">Signs will appear here as you sign.</p>';

});