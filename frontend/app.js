/**
 * app.js — HarmonyFlow Frontend Logic
 * Handles API calls, chord rendering, and UI state management.
 */

const API_BASE = window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost"
  ? "http://localhost:8000/api"
  : "/api";

// ── DOM refs ──────────────────────────────────────────────────────────────────
const vibeInput      = document.getElementById("vibeInput");
const seedChord      = document.getElementById("seedChord");
const numChordsSlider= document.getElementById("numChords");
const numChordsLabel = document.getElementById("numChordsLabel");
const charCount      = document.getElementById("charCount");
const generateBtn    = document.getElementById("generateBtn");
const outputCard     = document.getElementById("outputCard");
const lyricsBlock    = document.getElementById("lyricsBlock");
const chordTrack     = document.getElementById("chordTrack");
const keyBadge       = document.getElementById("keyBadge");
const sentimentBadge = document.getElementById("sentimentBadge");
const outputMeta     = document.getElementById("outputMeta");
const outputFooter   = document.getElementById("outputFooter");
const copyBtn        = document.getElementById("copyBtn");
const loadingOverlay = document.getElementById("loadingOverlay");
const errorBanner    = document.getElementById("errorBanner");
const errorMsg       = document.getElementById("errorMsg");
const statusBadge    = document.getElementById("statusBadge");
const statusText     = document.getElementById("statusText");

// ── Slider sync ───────────────────────────────────────────────────────────────
numChordsSlider.addEventListener("input", () => {
  numChordsLabel.textContent = numChordsSlider.value;
  numChordsSlider.setAttribute("aria-valuenow", numChordsSlider.value);
});

// ── Char counter ──────────────────────────────────────────────────────────────
vibeInput.addEventListener("input", () => {
  charCount.textContent = vibeInput.value.length;
});

// ── Health check (on load) ────────────────────────────────────────────────────
async function checkHealth() {
  setStatus("loading", "Checking API…");
  try {
    const res = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(8000) });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    const chords = data.chord_model_loaded ? "✓ Chord model" : "⚠ No chord model";
    const lyrics = data.lyric_index_loaded ? "✓ Lyric index" : "⚠ No lyric index";
    setStatus("online", `Online · ${chords} · ${lyrics}`);
  } catch (err) {
    setStatus("offline", "API offline — start the server");
  }
}

function setStatus(cls, text) {
  statusBadge.className = `status-badge ${cls}`;
  statusText.textContent = text;
}

// ── Chord rendering ───────────────────────────────────────────────────────────
function chordQuality(name) {
  if (name.endsWith("dim")) return { label: "dim",   mode: "minor" };
  if (name.endsWith("m7"))  return { label: "min7",  mode: "minor" };
  if (name.endsWith("m"))   return { label: "minor", mode: "minor" };
  if (name.endsWith("7"))   return { label: "dom7",  mode: "major" };
  if (name.endsWith("maj7"))return { label: "maj7",  mode: "major" };
  return { label: "major", mode: "major" };
}

function renderChords(chords) {
  chordTrack.innerHTML = "";
  chords.forEach((chord, i) => {
    const { label, mode } = chordQuality(chord);

    const chip = document.createElement("div");
    chip.className = `chord-chip ${mode}`;
    chip.setAttribute("role", "listitem");
    chip.setAttribute("title", `${chord} (${label})`);
    chip.style.animationDelay = `${i * 0.06}s`;

    const nameEl    = document.createElement("span");
    nameEl.className = "chord-name";
    nameEl.textContent = chord;

    const qualityEl    = document.createElement("span");
    qualityEl.className = "chord-quality";
    qualityEl.textContent = label;

    chip.append(nameEl, qualityEl);
    chordTrack.appendChild(chip);

    // Add separator arrow between chords (not after last)
    if (i < chords.length - 1) {
      const sep = document.createElement("span");
      sep.className = "chord-sep";
      sep.textContent = "›";
      sep.setAttribute("aria-hidden", "true");
      chordTrack.appendChild(sep);
    }
  });
}

// ── Sentiment badge ───────────────────────────────────────────────────────────
const SENTIMENT_LABEL = { sad: "Melancholic", happy: "Upbeat", neutral: "Neutral" };

// ── Generate ──────────────────────────────────────────────────────────────────
async function generate() {
  const vibe = vibeInput.value.trim();
  if (!vibe) {
    vibeInput.focus();
    vibeInput.style.borderColor = "var(--danger)";
    setTimeout(() => (vibeInput.style.borderColor = ""), 1500);
    return;
  }

  // UI: loading state
  setLoading(true);
  hideError();
  outputCard.hidden = true;

  const payload = {
    vibe:        vibe,
    seed_chord:  seedChord.value,
    num_chords:  parseInt(numChordsSlider.value),
    temperature: 0.85,
  };

  try {
    const res = await fetch(`${API_BASE}/generate`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify(payload),
      signal:  AbortSignal.timeout(60000), // 60s timeout for LLM
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
      throw new Error(err.detail || `Server error ${res.status}`);
    }

    const data = await res.json();
    renderResult(data, vibe);

  } catch (err) {
    showError(err.name === "TimeoutError"
      ? "Request timed out — the LLM model may be loading. Please try again."
      : err.message);
  } finally {
    setLoading(false);
  }
}

function renderResult(data, vibe) {
  // Lyrics
  lyricsBlock.textContent = data.verse;

  // Chords
  renderChords(data.chords);

  // Badges
  keyBadge.textContent = `Key: ${data.key_suggestion}`;
  const sentLabel = SENTIMENT_LABEL[data.sentiment.label] || data.sentiment.label;
  sentimentBadge.textContent = `${sentLabel} · ${data.sentiment.polarity >= 0 ? "+" : ""}${data.sentiment.polarity}`;

  // Meta chips
  outputMeta.innerHTML = [
    `<span class="meta-chip">seed: ${data.chords[0]}</span>`,
    `<span class="meta-chip">llm: ${data.used_llm ? "llama-3.3" : "template"}</span>`,
    `<span class="meta-chip">${data.fragments_used} fragments</span>`,
  ].join("");

  // Footer
  outputFooter.innerHTML = [
    `<span class="footer-chip">${data.chords.length} chords &middot; ${data.mode} mode</span>`,
    `<span class="footer-chip">vibe: &ldquo;${vibe.slice(0, 48)}${vibe.length > 48 ? "\u2026" : ""}&rdquo;</span>`,
  ].join("");

  // Show output
  outputCard.hidden = false;
  outputCard.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ── Copy ──────────────────────────────────────────────────────────────────────
copyBtn.addEventListener("click", async () => {
  const text = [
    "=== HarmonyFlow Output ===",
    "",
    "VERSE:",
    lyricsBlock.textContent,
    "",
    "CHORDS:",
    Array.from(document.querySelectorAll(".chord-chip .chord-name"))
         .map(el => el.textContent)
         .join("  →  "),
    "",
    keyBadge.textContent,
    sentimentBadge.textContent,
  ].join("\n");

  try {
    await navigator.clipboard.writeText(text);
    copyBtn.textContent = "✓ Copied!";
    copyBtn.classList.add("copied");
    setTimeout(() => {
      copyBtn.textContent = "⎘ Copy";
      copyBtn.classList.remove("copied");
    }, 2500);
  } catch {
    copyBtn.textContent = "Failed";
  }
});

// ── UI Helpers ────────────────────────────────────────────────────────────────
function setLoading(on) {
  loadingOverlay.hidden = !on;
  generateBtn.disabled  = on;
  generateBtn.querySelector(".btn-text").textContent = on ? "Generating\u2026" : "Generate";
}

function showError(msg) {
  errorMsg.textContent = msg;
  errorBanner.hidden   = false;
}

function hideError() {
  errorBanner.hidden = true;
}

// ── Wire events ───────────────────────────────────────────────────────────────
generateBtn.addEventListener("click", generate);

vibeInput.addEventListener("keydown", e => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) generate();
});

// ── Init ──────────────────────────────────────────────────────────────────────
checkHealth();
