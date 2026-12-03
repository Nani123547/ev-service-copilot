const form = document.querySelector("#ask-form");
const input = document.querySelector("#question");
const result = document.querySelector("#result");
const submit = document.querySelector("#submit");
const mode = document.querySelector("#mode");
const panel = document.querySelector(".answer-panel");
function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text) item.textContent = text;
  if (className) item.className = className;
  return item;
}
input.addEventListener("input", () => {
  document.querySelector("#counter").textContent = `${input.value.length} / 600`;
});
document.querySelectorAll("[data-question]").forEach(button => {
  button.addEventListener("click", () => {
    input.value = button.dataset.question;
    input.dispatchEvent(new Event("input"));
    input.focus();
  });
});
function sourceCard(source, index) {
  const card = node("details", null, "source");
  card.append(node("summary", `[${index + 1}] ${source.label}`));
  card.append(node("blockquote", source.quote));
  card.append(node("p", source.audience, "audience"));
  [["Open PDF page ↗", source.page_url], ["Official source ↗", source.url]].forEach(([label, url]) => {
    const link = node("a", label);
    if (url.startsWith("/api/documents/") || url.startsWith("https://")) link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    card.append(link);
  });
  return card;
}
form.addEventListener("submit", async event => {
  event.preventDefault();
  if (!input.value.trim() || submit.disabled) return;
  submit.disabled = true;
  panel.setAttribute("aria-busy", "true");
  result.replaceChildren(node("p", "Searching and re-ranking the document library…", "loading"));
  mode.textContent = "SEARCHING";
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 110000);
  try {
    const response = await fetch("/api/ask", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: input.value.trim()}), signal: controller.signal
    });
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Please check your question and try again.");
    mode.textContent = {
      grounded: "GROUNDED ANSWER",
      partial: "PARTIAL / LIMITED CORPUS",
      retrieval_only: "RETRIEVAL ONLY",
      not_found: "NOT FOUND"
    }[data.mode] || data.mode;
    result.replaceChildren(node("p", data.message, "notice"));
    if (data.safety_note) result.append(node("div", data.safety_note, "warning"));
    if (data.summary) {
      result.append(node("p", data.summary, "summary"));
    }
    const answers = Array.isArray(data.answer) ? data.answer : [];
    const sources = Array.isArray(data.sources) ? data.sources : [];
    if (answers.length) {
      result.append(node("p", "SUPPORTING EXCERPTS", "small-title"));
      answers.forEach((answer, i) => {
        result.append(node("blockquote", `${answer.quote} [${i + 1}]`));
      });
    }
    if (sources.length) {
      result.append(node("p", "SOURCES · EXPAND FOR PDF LINKS", "small-title"));
      sources.forEach((source, i) => result.append(sourceCard(source, i)));
    }
    if (data.scope_note) result.append(node("p", data.scope_note, "scope-note"));
  } catch (error) {
    mode.textContent = "UNAVAILABLE";
    result.replaceChildren(node("p", error.name === "AbortError" ? "This is taking longer than expected. Please try again shortly." : error.message, "notice"));
  } finally {
    clearTimeout(timeout);
    submit.disabled = false;
    panel.setAttribute("aria-busy", "false");
  }
});

const ABOUT_KEY = "evcopilot.about.v1.seen";
const aboutOverlay = document.querySelector("#about-overlay");
const aboutOpen = document.querySelector("#about-open");
const aboutClose = document.querySelector("#about-close");
function openAbout() {
  if (!aboutOverlay) return;
  aboutOverlay.hidden = false;
  document.body.classList.add("about-open");
  aboutClose?.focus();
}
function closeAbout() {
  if (!aboutOverlay) return;
  aboutOverlay.hidden = true;
  document.body.classList.remove("about-open");
  try { localStorage.setItem(ABOUT_KEY, "1"); } catch (_) {}
  aboutOpen?.focus();
}
aboutOpen?.addEventListener("click", openAbout);
aboutClose?.addEventListener("click", closeAbout);
aboutOverlay?.addEventListener("click", event => {
  if (event.target === aboutOverlay) closeAbout();
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && aboutOverlay && !aboutOverlay.hidden) closeAbout();
});
try {
  if (localStorage.getItem(ABOUT_KEY) !== "1") openAbout();
} catch (_) {
  openAbout();
}
