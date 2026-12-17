const dialog = document.querySelector("dialog");
const field = dialog.querySelector("input");
const hits = dialog.querySelector(".hits");
function filterGuide() {
  const words = field.value.toLowerCase().trim().split(/\s+/);
  const entries = window.guideIndex.filter(entry => words.every(word =>
    entry.join(" ").toLowerCase().includes(word)));
  hits.textContent = entries.length ? "" : "No matches. Try a shorter term.";
  for (const [label, href] of entries) {
    const link = document.createElement("a");
    link.textContent = label;
    link.href = href;
    link.onclick = () => dialog.close();
    hits.append(link);
  }
}
function search() {
  dialog.showModal();
  field.value = "";
  filterGuide();
  field.focus();
}
field.oninput = filterGuide;
dialog.querySelector("button").onclick = () => dialog.close();
document.querySelector(".search").onclick = search;
document.addEventListener("keydown", event => {
  if (event.key === "/" && !dialog.open) {
    event.preventDefault();
    search();
  } else if (dialog.open && event.key === "Enter" && event.target === field) {
    hits.querySelector("a")?.click();
  }
});
const menu = document.querySelector(".menu");
const pop = document.createElement("div");
pop.hidden = true;
for (const [label, href] of window.guideIndex.filter(entry => !entry[1].includes("#"))) {
  const a = document.createElement("a");
  a.textContent = label.split(" · ")[0];
  a.href = href;
  pop.append(a);
}
document.querySelector(".bar").append(pop);
menu.onclick = () => {
  pop.hidden = !pop.hidden;
  pop.className = pop.hidden ? "" : "menupop";
  menu.setAttribute("aria-expanded", String(!pop.hidden));
};
document.querySelectorAll(".snippet button").forEach(button => {
  button.onclick = async () => {
    const code = button.closest(".snippet").querySelector("code");
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      window.getSelection().removeAllRanges();
      window.getSelection().addRange(range);
      button.textContent = "Selected";
    }
    setTimeout(() => { button.textContent = "Copy"; }, 1600);
  };
});
function markSection() {
  const sections = Array.from(document.querySelectorAll("main h2[id]"));
  const active = sections.filter(h => h.getBoundingClientRect().top <= 120).pop() || sections[0];
  document.querySelectorAll(".toc a").forEach(a => {
    a.classList.toggle("active", a.hash === "#" + active?.id);
  });
}
window.addEventListener("scroll", markSection, {passive:true});
markSection();
