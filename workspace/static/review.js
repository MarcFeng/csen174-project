// One image: accept (A) or reject (R) and move on, ← → to move without deciding, drag on the image to add a box,
// and give any box a label of your own (free text).

const page = document.getElementById("sample");
const locked = page.dataset.locked === "1";
const api = `/api/runs/${page.dataset.run}/samples/${page.dataset.sample}`;
const reviewUrl = `/runs/${page.dataset.run}/review`;
const nextUrl = page.dataset.next ? `/runs/${page.dataset.run}/samples/${page.dataset.next}` : reviewUrl;

function say(message) {
  const slot = document.getElementById("save-state");
  if (slot) slot.textContent = message;
}

async function send(url, options) {
  const response = await fetch(url, { headers: { "Content-Type": "application/json" }, ...options });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || body.detail || "Couldn't save that.");
  return body;
}

async function decide(accepted) {
  if (locked) return;
  try {
    await send(`${api}/decision`, { method: "POST", body: JSON.stringify({ accepted }) });
    location.href = nextUrl;
  } catch (error) {
    say(error.message);
  }
}

document.getElementById("accept")?.addEventListener("click", () => decide(true));
document.getElementById("reject")?.addEventListener("click", () => decide(false));

document.addEventListener("keydown", (event) => {
  if (event.target.closest("input, select, textarea") || event.metaKey || event.ctrlKey || event.altKey) return;
  const key = event.key.toLowerCase();
  if (key === "a") decide(true);
  else if (key === "r") decide(false);
  else if (key === "arrowleft") document.getElementById("prev").click();
  else if (key === "arrowright") document.getElementById("next").click();
  else return;
  event.preventDefault();
});

// ---------- drawing a box: drag across the object, it's saved with the chosen class ----------

const canvas = document.getElementById("canvas");
const svg = canvas.querySelector("svg");
let start = null, ghost = null;

function imagePoint(event) {
  const rect = canvas.getBoundingClientRect();
  const x = ((event.clientX - rect.left) / rect.width) * Number(page.dataset.width);
  const y = ((event.clientY - rect.top) / rect.height) * Number(page.dataset.height);
  return [Math.max(0, Math.min(Number(page.dataset.width), x)), Math.max(0, Math.min(Number(page.dataset.height), y))];
}

function drawGhost(a, b) {
  ghost.setAttribute("x", Math.min(a[0], b[0]));
  ghost.setAttribute("y", Math.min(a[1], b[1]));
  ghost.setAttribute("width", Math.abs(a[0] - b[0]));
  ghost.setAttribute("height", Math.abs(a[1] - b[1]));
}

if (!locked) {
  canvas.classList.add("drawable");
  canvas.addEventListener("pointerdown", (event) => {
    start = imagePoint(event);
    ghost = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    ghost.setAttribute("class", "ghost");
    ghost.setAttribute("vector-effect", "non-scaling-stroke");
    svg.appendChild(ghost);
    drawGhost(start, start);
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (start) drawGhost(start, imagePoint(event));
  });
  canvas.addEventListener("pointerup", async (event) => {
    if (!start) return;
    const end = imagePoint(event);
    const bbox = [Math.min(start[0], end[0]), Math.min(start[1], end[1]), Math.max(start[0], end[0]), Math.max(start[1], end[1])];
    start = null;
    if (bbox[2] - bbox[0] < 3 || bbox[3] - bbox[1] < 3) {  // a click, not a drag
      ghost.remove();
      return;
    }
    const label = newLabel.value.trim();
    try {
      await send(`${api}/boxes`, { method: "POST", body: JSON.stringify({ label, bbox }) });
      remember(label);
      location.reload();
    } catch (error) {
      ghost.remove();
      say(error.message);
    }
  });
}

// The label for new boxes is remembered while you work through the run (a convenience: it may not survive).
const newLabel = document.getElementById("new-label") || { value: "" };
function remember(label) {
  try { sessionStorage.setItem("new-box-label", label); } catch {}
}
try { newLabel.value = sessionStorage.getItem("new-box-label") || ""; } catch {}

// Relabel a box: saved when you leave the field or press Enter.
document.querySelectorAll(".box-label-input").forEach((input) => {
  const saved = input.value;
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") input.blur();
    if (event.key === "Escape") { input.value = saved; input.blur(); }
  });
  input.addEventListener("change", async () => {
    try {
      await send(`${api}/labels`, { method: "POST",
        body: JSON.stringify({ box: input.dataset.box, number: Number(input.dataset.number), label: input.value }) });
      location.reload();
    } catch (error) {
      input.value = saved;
      say(error.message);
    }
  });
});

document.getElementById("box-list").addEventListener("click", async (event) => {
  const button = event.target.closest(".remove-box");
  if (!button) return;
  try {
    await send(`${api}/boxes/${button.dataset.number}`, { method: "DELETE" });
    location.reload();
  } catch (error) {
    say(error.message);
  }
});
