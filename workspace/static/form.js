// New-run form: Blender and diffusion set-up, the edge-case sliders' values, and a live check (errors and how long the run takes).
// The check calls the server, so the browser and the server share one set of rules.

const form = document.getElementById("run-form");
const generate = document.getElementById("generate");

let timer = null;
function scheduleCheck() {
  clearTimeout(timer);
  timer = setTimeout(check, 250);
}

async function check() {
  let result;
  try {
    result = await (await fetch("/api/config/check", { method: "POST", body: new FormData(form) })).json();
  } catch {
    return; // offline or server restarting: the server still checks on submit
  }
  document.querySelectorAll("[data-error-for]").forEach((slot) => (slot.textContent = result.errors[slot.dataset.errorFor] || ""));
  form.querySelectorAll("input").forEach((input) => {
    input.classList.toggle("invalid", Boolean(result.errors[input.name]));
  });
  document.getElementById("estimate").textContent = result.estimate || "";
  generate.disabled = Object.keys(result.errors).length > 0;
  generate.title = generate.disabled ? "Fix the highlighted fields first." : "";
}

function setupBox(name) {
  const box = document.getElementById(`${name}-status`);
  const button = document.getElementById(`${name}-setup`);

  function show(status) {
    box.dataset.state = status.state;
    box.hidden = status.state === "ready";
    document.getElementById(`${name}-message`).textContent = status.message;
    const canSetUp = status.state === "missing" || status.state === "failed";
    button.hidden = !canSetUp;
    document.getElementById(`${name}-setup-hint`).hidden = !canSetUp;
  }

  async function poll() {
    const status = await (await fetch(`/api/${name}/status`)).json();
    show(status);
    if (status.state === "setting_up") setTimeout(poll, 1500);
    else check(); // Generate may be allowed now
  }

  button.addEventListener("click", async () => {
    button.disabled = true;
    show(await (await fetch(`/api/${name}/setup`, { method: "POST" })).json());
    button.disabled = false;
    poll();
  });
  if (box.dataset.state === "setting_up") poll();
}
setupBox("blender");
setupBox("diffusion");

// Each edge-case slider shows its value as you drag it, and when the page opens: a reload or Back restores
// the sliders where you left them, while the numbers come from the server (75%), so read them from the sliders.
const sliders = [...document.querySelectorAll('.edge-case input[type="range"]')];
function showSlider(slider) {
  document.getElementById(`${slider.id}-value`).textContent = `${slider.value}%`;
}
sliders.forEach((slider) => {
  slider.addEventListener("input", () => showSlider(slider));
  showSlider(slider);
});
window.addEventListener("pageshow", () => sliders.forEach(showSlider));

form.addEventListener("input", scheduleCheck);
check();
