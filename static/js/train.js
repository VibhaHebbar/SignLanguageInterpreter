/**
 * Train page: Random Forest + VAE/LSTM experiment via API.
 */

const btnTrain = document.getElementById("btnTrain");
const trainOutput = document.getElementById("trainOutput");
const btnVaeLstm = document.getElementById("btnVaeLstm");
const btnVaeLstmLabel = document.getElementById("btnVaeLstmLabel");
const vaeLstmOutput = document.getElementById("vaeLstmOutput");
const vaeLstmSummary = document.getElementById("vaeLstmSummary");

let vaePollTimer = null;

function formatVaeSummary(summary) {
  if (!summary || summary.final_total_samples == null) {
    return "<span>No completed VAE + LSTM run yet.</span>";
  }
  const det = summary.detection_rate_percent != null
    ? `${summary.detection_rate_percent}%`
    : "—";
  const base = summary.baseline_accuracy != null
    ? (summary.baseline_accuracy * 100).toFixed(1) + "%"
    : "—";
  const aug = summary.augmented_accuracy != null
    ? (summary.augmented_accuracy * 100).toFixed(1) + "%"
    : "—";
  return `
    <div class="p-2 rounded mb-0" style="background: rgba(79,70,229,0.08);">
      Scanned ${summary.total_images_scanned ?? "—"} images ·
      hand detected ${summary.images_hand_detected ?? "—"} ·
      detection ${det} ·
      final samples ${summary.final_total_samples} ·
      train/test ${summary.train_samples ?? "—"}/${summary.test_samples ?? "—"} ·
      accuracy ${base} → ${aug}
    </div>`;
}

function stopVaePolling() {
  if (vaePollTimer) {
    clearInterval(vaePollTimer);
    vaePollTimer = null;
  }
}

async function pollVaeLstmStatus() {
  try {
    const res = await fetch("/api/vae-lstm/status");
    const data = await res.json();

    if (data.log_tail) {
      vaeLstmOutput.textContent = data.log_tail;
      vaeLstmOutput.scrollTop = vaeLstmOutput.scrollHeight;
    }

    if (data.summary) {
      vaeLstmSummary.innerHTML = formatVaeSummary(data.summary);
    }

    if (data.running) {
      btnVaeLstm.disabled = true;
      btnVaeLstmLabel.textContent = "Experiment running…";
      return;
    }

    stopVaePolling();
    btnVaeLstm.disabled = false;
    btnVaeLstmLabel.textContent = "Run VAE + LSTM experiment";

    if (data.success) {
      vaeLstmOutput.textContent += "\n\nExperiment completed successfully.";
    } else if (data.failed) {
      vaeLstmOutput.textContent += `\n\nExperiment failed (exit ${data.returncode}).`;
      if (data.error) {
        vaeLstmOutput.textContent += `\n${data.error}`;
      }
    }
  } catch (e) {
    vaeLstmOutput.textContent += `\n\nStatus poll error: ${e.message}`;
    stopVaePolling();
    btnVaeLstm.disabled = false;
    btnVaeLstmLabel.textContent = "Run VAE + LSTM experiment";
  }
}

function startVaePolling() {
  stopVaePolling();
  pollVaeLstmStatus();
  vaePollTimer = setInterval(pollVaeLstmStatus, 2000);
}

btnTrain.addEventListener("click", async () => {
  btnTrain.disabled = true;
  trainOutput.textContent = "Training in progress...\n";

  try {
    const res = await fetch("/api/train/run", { method: "POST" });
    const data = await res.json();
    const lines = [
      data.success ? "Training completed." : "Training failed.",
      data.stdout || "",
      data.stderr || "",
      data.error || "",
    ];
    trainOutput.textContent = lines.filter(Boolean).join("\n");

    const statsRes = await fetch("/api/dataset/stats");
    const stats = await statsRes.json();
    document.getElementById("totalSamples").textContent = stats.total_samples;

    if (data.model_exists) {
      location.reload();
    }
  } catch (e) {
    trainOutput.textContent = e.message;
  } finally {
    btnTrain.disabled = false;
  }
});

if (btnVaeLstm) {
  btnVaeLstm.addEventListener("click", async () => {
    btnVaeLstm.disabled = true;
    btnVaeLstmLabel.textContent = "Starting…";
    vaeLstmOutput.textContent = "Starting VAE + LSTM experiment...\n";

    try {
      const res = await fetch("/api/vae-lstm/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ auto_extract: true }),
      });
      const data = await res.json();

      if (!data.success) {
        vaeLstmOutput.textContent = data.error || "Could not start experiment.";
        btnVaeLstm.disabled = false;
        btnVaeLstmLabel.textContent = "Run VAE + LSTM experiment";
        return;
      }

      vaeLstmOutput.textContent = `Started.\nCommand: ${(data.command || []).join(" ")}\n\n`;
      startVaePolling();
    } catch (e) {
      vaeLstmOutput.textContent = e.message;
      btnVaeLstm.disabled = false;
      btnVaeLstmLabel.textContent = "Run VAE + LSTM experiment";
    }
  });

  fetch("/api/vae-lstm/status")
    .then((r) => r.json())
    .then((data) => {
      if (data.running) {
        startVaePolling();
      }
    })
    .catch(() => {});
}
