const btnListen = document.getElementById("btnListen");
const speechStatus = document.getElementById("speechStatus");
const recognizedText = document.getElementById("recognizedText");
const videoContainer = document.getElementById("videoContainer");
let recognition = null;
let listening = false;

function initSpeech() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    speechStatus.textContent = "Web Speech API not supported. Use Chrome or Edge.";
    btnListen.disabled = true;
    return;
  }
  recognition = new SpeechRecognition();
  recognition.lang = "en-IN";
  recognition.interimResults = false;
  recognition.continuous = false;

  recognition.onstart = () => {
    listening = true;
    speechStatus.textContent = "Listening... speak now";
    btnListen.innerHTML = '<i class="bi bi-stop-fill"></i>';
    btnListen.classList.add("listening");
  };

  recognition.onend = () => {
    listening = false;
    speechStatus.textContent = "Tap the microphone to speak again";
    btnListen.innerHTML = '<i class="bi bi-mic-fill"></i>';
    btnListen.classList.remove("listening");
  };

  recognition.onerror = (e) => {
    speechStatus.textContent = `Speech error: ${e.error}`;
  };

  recognition.onresult = async (event) => {
    const text = event.results[0][0].transcript.trim();
    recognizedText.textContent = text;
    await lookupSign(text);
  };
}

async function lookupSign(text) {
  videoContainer.innerHTML = '<div class="d-flex justify-content-center py-4"><div class="spinner-border text-primary" role="status"></div></div>';
  try {
    const res = await fetch("/api/speech-to-sign", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();
    if (!data.success) {
      videoContainer.innerHTML = `<div class="alert alert-warning mb-0">${data.error || "No match found."}</div>`;
      return;
    }
    renderVideos(data.videos);
  } catch (err) {
    videoContainer.innerHTML = `<div class="alert alert-danger mb-0">${err.message}</div>`;
  }
}

function renderVideos(videos) {
  if (!videos || !videos.length) {
    videoContainer.innerHTML = '<p class="text-muted mb-0">No videos mapped.</p>';
    return;
  }
  videoContainer.innerHTML = "";
  videos.forEach((v, i) => {
    const col = document.createElement("div");
    col.className = "sign-video-card";

    if (v.url) {
      const video = document.createElement("video");
      video.controls = true;
      video.className = "mb-2";
      video.src = v.url;
      if (i === 0) video.autoplay = true;
      col.appendChild(video);
    } else {
      const alert = document.createElement("div");
      alert.className = "alert alert-secondary py-2 small mb-0";
      alert.textContent = v.message || `Missing: ${v.filename || "unknown"}`;
      col.appendChild(alert);
    }
    videoContainer.appendChild(col);
  });
}

btnListen.addEventListener("click", () => {
  if (!recognition) return;
  if (listening) {
    recognition.stop();
  } else {
    recognition.start();
  }
});

initSpeech();