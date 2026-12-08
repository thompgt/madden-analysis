// Alpine components for the web UI (registered before Alpine starts).
document.addEventListener("alpine:init", () => {
  // Click a column header to sort the table body by that column; click again to reverse.
  // Cells sort by their data-v attribute when present (raw numbers), else by text.
  Alpine.data("sortable", () => ({
    col: null,
    asc: true,
    sort(i) {
      this.asc = this.col === i ? !this.asc : false;
      this.col = i;
      const body = this.$root.tBodies[0];
      const key = (tr) => {
        const td = tr.cells[i];
        const v = td.dataset.v ?? td.textContent.trim();
        const n = parseFloat(v);
        return v !== "" && !Number.isNaN(n) && td.dataset.v !== undefined ? n : v.toLowerCase();
      };
      const rows = [...body.rows].sort((a, b) => {
        const [x, y] = [key(a), key(b)];
        const c = typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y));
        return this.asc ? c : -c;
      });
      body.append(...rows);
    },
    dir(i) {
      return this.col === i ? (this.asc ? "ascending" : "descending") : "none";
    },
  }));
});
