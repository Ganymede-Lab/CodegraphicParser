"""Build standalone GitHub Pages site under docs/ from the Stage 3 dashboard and
Folio 1r workbench HTML artifacts.

Injects public Tailwind CDN, explicit Light/Dark CSS design tokens (since GitHub Pages
runs outside the Antigravity iframe host), a Light/Dark theme toggle wired to the
existing `themechange` canvas redraw listener, and top cross-navigation between pages."""

from __future__ import annotations

from pathlib import Path

PUBLIC_TAILWIND_TAG = '<script src="https://cdn.tailwindcss.com"></script>'
AGY_TAILWIND_TAG = '<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>'

THEME_STYLE_BLOCK = """  <style id="gh-pages-theme">
    :root {
      color-scheme: light;
      --background: #f8fafc;
      --content: #ffffff;
      --card: #ffffff;
      --sidebar: #f1f5f9;
      --border: #e2e8f0;
      --card-border: #e2e8f0;
      --foreground: #0f172a;
      --muted-foreground: #475569;
      --placeholder: #94a3b8;
      --primary: #2563eb;
      --primary-foreground: #ffffff;
      --secondary: #e2e8f0;
      --secondary-foreground: #0f172a;
      --accent: #0ea5e9;
      --link: #2563eb;
      --success: #15803d;
      --warning: #b45309;
      --error: #b91c1c;
      --chart-1: #2563eb;
      --chart-2: #0d9488;
      --chart-3: #d97706;
      --chart-4: #7c3aed;
      --chart-5: #db2777;
      --chart-6: #0284c7;
    }
    html.dark {
      color-scheme: dark;
      --background: #0b1120;
      --content: #0f172a;
      --card: #111827;
      --sidebar: #0f172a;
      --border: #263244;
      --card-border: #263244;
      --foreground: #f1f5f9;
      --muted-foreground: #94a3b8;
      --placeholder: #64748b;
      --primary: #3b82f6;
      --primary-foreground: #ffffff;
      --secondary: #1e293b;
      --secondary-foreground: #f1f5f9;
      --accent: #38bdf8;
      --link: #60a5fa;
      --success: #4ade80;
      --warning: #fbbf24;
      --error: #f87171;
      --chart-1: #60a5fa;
      --chart-2: #2dd4bf;
      --chart-3: #fbbf24;
      --chart-4: #a78bfa;
      --chart-5: #f472b6;
      --chart-6: #38bdf8;
    }
    body {
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
  </style>
  <script>
    (function () {
      const saved = localStorage.getItem("cgp_theme");
      const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
      const isDark = saved ? saved === "dark" : prefersDark;
      document.documentElement.classList.toggle("dark", isDark);
      document.documentElement.classList.toggle("light", !isDark);
    })();
  </script>
"""

THEME_TOGGLE_SCRIPT = """  <script>
    (function () {
      const btn = document.getElementById("ghThemeToggle");
      if (!btn) return;
      function syncLabel() {
        const isDark = document.documentElement.classList.contains("dark");
        btn.textContent = isDark ? "☀ Light" : "☾ Dark";
      }
      syncLabel();
      btn.addEventListener("click", () => {
        const nextDark = !document.documentElement.classList.contains("dark");
        document.documentElement.classList.toggle("dark", nextDark);
        document.documentElement.classList.toggle("light", !nextDark);
        localStorage.setItem("cgp_theme", nextDark ? "dark" : "light");
        syncLabel();
        window.dispatchEvent(new Event("themechange"));
      });
    })();
  </script>
"""


def make_site_nav(active: str) -> str:
    dash_cls = "tab-active" if active == "dashboard" else "bg-[var(--background)] hover:border-[var(--primary)]"
    f1_cls = "tab-active" if active == "folio1r" else "bg-[var(--background)] hover:border-[var(--primary)]"
    return f"""    <!-- GitHub Pages Site Bar -->
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl px-3.5 py-2 flex flex-wrap items-center justify-between gap-2 text-xs">
      <div class="flex flex-wrap items-center gap-1.5">
        <span class="font-semibold tracking-tight mr-1.5">CodegraphicParser</span>
        <a href="./index.html" class="px-2.5 py-1 rounded-lg border border-[var(--border)] font-medium transition-colors {dash_cls}">Corpus Dashboard &amp; Sign Catalog</a>
        <a href="./folio1r.html" class="px-2.5 py-1 rounded-lg border border-[var(--border)] font-medium transition-colors {f1_cls}">Folio 1r Workbench</a>
      </div>
      <div class="flex items-center gap-2">
        <a href="https://github.com/Ganymede-Lab/CodegraphicParser/blob/main/DEV_NOTES.md" target="_blank" rel="noopener" class="px-2.5 py-1 rounded-lg border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)] text-[var(--muted-foreground)] hover:text-[var(--foreground)]">Dev Notes</a>
        <a href="https://github.com/Ganymede-Lab/CodegraphicParser" target="_blank" rel="noopener" class="px-2.5 py-1 rounded-lg border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)] text-[var(--muted-foreground)] hover:text-[var(--foreground)]">GitHub ↗</a>
        <button id="ghThemeToggle" type="button" class="px-2.5 py-1 rounded-lg border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)] font-medium cursor-pointer">☾ Dark</button>
      </div>
    </div>
"""


def adapt_for_gh_pages(html: str, active: str) -> str:
    out = html.replace(AGY_TAILWIND_TAG, PUBLIC_TAILWIND_TAG)
    assert "</head>" in out and '<div class="max-w-[1440px]' in out and "</body>" in out
    out = out.replace("</head>", THEME_STYLE_BLOCK + "</head>", 1)
    anchor = '<div class="max-w-[1440px] mx-auto px-3 sm:px-5 py-4 space-y-4 min-w-0">'
    out = out.replace(anchor, anchor + "\n\n" + make_site_nav(active), 1)
    out = out.replace("</body>", THEME_TOGGLE_SCRIPT + "</body>", 1)
    return out


def build_gh_pages() -> None:
    root = Path("/home/antigravity/rohonc-codex")
    docs = root / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / ".nojekyll").write_text("", encoding="utf-8")

    dash_src = root / "output/stage3/rohonc_corpus_dashboard.html"
    f1_src = root / "output/page_001/rohonc_page1_table.html"

    index_html = adapt_for_gh_pages(dash_src.read_text(encoding="utf-8"), active="dashboard")
    folio1r_html = adapt_for_gh_pages(f1_src.read_text(encoding="utf-8"), active="folio1r")

    (docs / "index.html").write_text(index_html, encoding="utf-8")
    (docs / "folio1r.html").write_text(folio1r_html, encoding="utf-8")
    print(f"Built docs/index.html ({len(index_html):,} bytes) and docs/folio1r.html ({len(folio1r_html):,} bytes)")


if __name__ == "__main__":
    build_gh_pages()
