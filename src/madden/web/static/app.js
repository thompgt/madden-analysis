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

// "/" jumps to the player search from anywhere (on other tabs it opens the search page); Esc leaves it.
function hotkey(e) {
  const typing = /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName);
  if (e.key === "/" && !typing) {
    e.preventDefault();
    const q = document.getElementById("q");
    if (q) { q.focus(); q.select(); }
    else location.href = "/ui/player" + location.search.replace(/([?&])(q|id|direction|family|min_rating)=[^&]*/g, "$1");
  } else if (e.key === "Escape" && e.target.id === "q") {
    e.target.blur();
  }
}

// Arrow keys move through the search results list; up from the first result goes back to the box.
function stepFocus(list, d) {
  const links = [...list.querySelectorAll("a")];
  const i = links.indexOf(document.activeElement) + d;
  if (i < 0) document.getElementById("q")?.focus();
  else links[Math.min(i, links.length - 1)].focus();
}

// Whole table rows are click targets (bigger target, less precision needed); real links still work.
function rowGo(e) {
  if (e.target.closest("a, button")) return;
  const a = e.currentTarget.querySelector("a[href]");
  if (a) location.href = a.href;
}

// Scroll a freshly swapped player card into view so the result is never off-screen.
document.addEventListener("htmx:afterSwap", (e) => {
  if (e.detail.target.id === "card" && e.detail.target.firstElementChild) {
    e.detail.target.scrollIntoView({ behavior: "smooth", block: "start" });
  }
});
