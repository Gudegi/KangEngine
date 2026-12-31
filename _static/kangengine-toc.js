function setupNavigationDrawer(drawer) {
  // Keep Furo's checkbox and overlay, with a native keyboard trigger.
  const mobile = window.matchMedia("(max-width: 63em)");
  const toggle = document.querySelector("#__navigation");
  const label = document.querySelector(".nav-overlay-icon");
  const open = document.createElement("button");
  open.type = "button";
  open.className = label.className;
  open.setAttribute("aria-label", "Open navigation");
  open.setAttribute("aria-controls", "site-navigation");
  open.append(...label.childNodes);
  label.replaceWith(open);

  const close = document.createElement("button");
  close.type = "button";
  close.className = "sidebar-close";
  close.setAttribute("aria-label", "Close navigation");
  close.textContent = "×";
  drawer.id = "site-navigation";
  drawer.querySelector(".sidebar-sticky").prepend(close);

  const background = document.querySelectorAll(".mobile-header, .main, .skip-to-content");
  function syncDrawer() {
    const expanded = mobile.matches && toggle.checked;
    open.setAttribute("aria-expanded", String(expanded));
    drawer.inert = mobile.matches && !expanded;
    for (const element of background) element.inert = expanded;
  }

  open.addEventListener("click", () => toggle.click());
  close.addEventListener("click", () => toggle.click());
  toggle.addEventListener("change", () => {
    syncDrawer();
    (toggle.checked ? close : open).focus({ preventScroll: true });
  });
  drawer.addEventListener("keydown", event => {
    if (event.key === "Escape" && toggle.checked && !drawer.querySelector(".ke-version[open]")) {
      toggle.click();
    }
  });
  function resetDrawer() {
    const returnFocus = mobile.matches && drawer.contains(document.activeElement);
    toggle.checked = false;
    syncDrawer();
    if (returnFocus) open.focus({ preventScroll: true });
  }
  mobile.addEventListener("change", resetDrawer);
  window.addEventListener("pageshow", event => {
    if (event.persisted) resetDrawer();
  });
  resetDrawer();
}

function setupNavigationTree(sidebar) {
  // Keys follow the destination across page depths and stay local to this edition.
  const home = document.querySelector(".sidebar-brand").href;
  const guide = new URL("guide/index.html", home).pathname;
  const toggles = sidebar.querySelectorAll(".toctree-checkbox");
  function pathFor(toggle) {
    return toggle.previousElementSibling.pathname.replace(/\/$/, "/index.html");
  }

  function restoreSections() {
    for (const toggle of toggles) {
      const path = pathFor(toggle);
      let expanded = path === guide;
      try {
        const saved = sessionStorage.getItem(`kangengine:nav:${path}`);
        if (saved !== null) expanded = saved === "true";
      } catch {
        // Storage can be unavailable for local previews or restricted browsers.
      }
      // Furo marks the active path. Only explicit choices should persist.
      toggle.checked = toggle.defaultChecked || expanded;
    }
  }

  sidebar.addEventListener("change", event => {
    const toggle = event.target;
    if (!toggle.matches(".toctree-checkbox")) return;
    try {
      sessionStorage.setItem(`kangengine:nav:${pathFor(toggle)}`, String(toggle.checked));
    } catch {
      // The checkbox still works for this page without storage.
    }
  });
  restoreSections();

  const current = sidebar.querySelector(".current-page > a");
  current?.setAttribute("aria-current", "page");
  // A cached page can predate changes made elsewhere in this tab.
  window.addEventListener("pageshow", event => {
    if (event.persisted) restoreSections();
    if (!current) return;
    const bounds = sidebar.getBoundingClientRect();
    const link = current.getBoundingClientRect();
    if (link.top >= bounds.top && link.bottom <= bounds.bottom) return;

    // Include the parent heading when both rows fit in the menu.
    const parent = current.closest("ul").closest("li")?.querySelector("a");
    const start = parent?.getBoundingClientRect().top ?? link.top;
    const top = link.bottom - start <= bounds.height ? start : link.top;
    sidebar.scrollBy({
      top: (top + link.bottom - bounds.top - bounds.bottom) / 2,
      behavior: "instant",
    });
  });
}

document.addEventListener("DOMContentLoaded", () => {
  // Sphinx calls getBBox() on SVG matches, including embedded font data.
  document.querySelectorAll("svg style, svg metadata, svg title, svg desc").forEach(node => {
    node.classList.add("nohighlight");
  });

  const drawer = document.querySelector(".sidebar-drawer");
  if (drawer) {
    setupNavigationDrawer(drawer);
    setupNavigationTree(drawer.querySelector(".sidebar-scroll"));
  }

  const toc = document.querySelector(".toc-tree");
  if (!toc) return;

  const groups = [];
  const candidates = toc.querySelectorAll(":scope > ul > li > ul li");

  for (const item of candidates) {
    const children = Array.from(item.children);
    const nested = children.find((child) => child.tagName === "UL");
    const link = children.find((child) => child.tagName === "A");
    if (!nested || !link) continue;

    item.classList.add("kangengine-toc-fold");
    nested.hidden = true;

    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "kangengine-toc-toggle";
    toggle.setAttribute("aria-expanded", "false");
    toggle.setAttribute("aria-label", `Expand ${link.textContent.trim()}`);
    toggle.addEventListener("click", () => {
      const expanded = toggle.getAttribute("aria-expanded") === "true";
      toggle.setAttribute("aria-expanded", String(!expanded));
      toggle.setAttribute(
        "aria-label",
        `${expanded ? "Expand" : "Collapse"} ${link.textContent.trim()}`,
      );
      nested.hidden = expanded;
    });
    item.insertBefore(toggle, nested);
    groups.push({ item, nested, toggle });
  }

  const revealCurrent = () => {
    for (const group of groups) {
      if (!group.item.querySelector(".scroll-current")) continue;
      group.nested.hidden = false;
      group.toggle.setAttribute("aria-expanded", "true");
    }
  };

  revealCurrent();
  new MutationObserver(revealCurrent).observe(toc, {
    subtree: true,
    attributes: true,
    attributeFilter: ["class"],
  });
});
