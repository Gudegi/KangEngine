// Read the same table that the CPU example checks. It remains usable without JS.
document.addEventListener("DOMContentLoaded", () => {
  const table = document.querySelector("#compare-reset-reads table");
  if (!table) return;
  const rows = Array.from(table.tBodies[0].rows);
  const panel = document.createElement("div");
  panel.className = "reset-reads";
  const label = document.createElement("label");
  label.textContent = "Read order";
  const select = document.createElement("select");
  const result = document.createElement("output");
  result.setAttribute("aria-live", "polite");
  rows.forEach((row, i) => select.add(new Option(row.cells[0].textContent, i)));
  const refresh = () => {
    const row = rows[select.selectedIndex];
    const [target, expected, measured] = Array.from(row.cells).slice(1).map(cell => cell.textContent);
    rows.forEach(item => item.classList.toggle("active-read", row === item));
    result.textContent = "Target " + target + " m · Expected " + expected + " m · Measured " + measured
      + " m. " + (target === measured ? "Current pose." : "Cached pose from before the reset.");
  };
  label.append(select);
  panel.append(label, result);
  (table.closest(".table-wrapper") || table).before(panel);
  select.addEventListener("change", refresh);
  refresh();
});
