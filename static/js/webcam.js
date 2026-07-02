/**
 * Webcam Utility
 * Handles camera access, frame capture and API prediction.
 */

// ---------------------------
// Error Messages
// ---------------------------

export function getCameraErrorMessage(error) {

    switch (error?.name) {

        case "NotAllowedError":
        case "PermissionDeniedError":
            return "Camera permission denied.";

        case "NotFoundError":
            return "No webcam found.";

        case "NotReadableError":
            return "Camera is already being used.";

        default:
            return "Unable to access the camera.";

    }

}


// ---------------------------
// Start Webcam
// ---------------------------

export async function initCamera(video, placeholder = null) {

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("Camera not supported.");
    }

    const stream = await navigator.mediaDevices.getUserMedia({

        video: {
            width: 640,
            height: 480,
            facingMode: "user"
        },

        audio: false

    });

    video.srcObject = stream;

    await video.play();

    if (placeholder)
        placeholder.style.display = "none";

    video.style.display = "block";

    return stream;

}


// ---------------------------
// Stop Webcam
// ---------------------------

export function stopWebcam(stream) {

    if (!stream)
        return;

    stream.getTracks().forEach(track => track.stop());

}


// ---------------------------
// Capture Frame
// ---------------------------

export function captureFrame(video, canvas) {

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const ctx = canvas.getContext("2d");

    ctx.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
    );

    return canvas.toDataURL("image/jpeg");

}


// ---------------------------
// Send Frame to Flask
// ---------------------------

export async function predictFrame(image) {

    const response = await fetch("/api/predict", {

        method: "POST",

        headers: {
            "Content-Type": "application/json"
        },

        body: JSON.stringify({
            image: image
        })

    });

    if (!response.ok)
        throw new Error("Prediction failed");

    return await response.json();

}