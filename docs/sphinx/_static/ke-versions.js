// The candidate packer supplies the available editions and their page sets.
const editions = { links: [] };
const versionMenu = document.querySelector(".ke-version");
if (versionMenu) {
  if (editions.channel) {
    versionMenu.querySelector(".ke-version-channel").textContent = editions.channel;
  }

  const closeOutside = event => {
    if (versionMenu.open && !versionMenu.contains(event.target)) versionMenu.open = false;
  };
  document.addEventListener("click", closeOutside);
  document.addEventListener("focusin", closeOutside);
  document.addEventListener("keydown", event => {
    if (versionMenu.open && event.key === "Escape") {
      versionMenu.open = false;
      versionMenu.querySelector("summary").focus();
    }
  });

  const directory = new URL(versionMenu.dataset.root, location.href);
  const path = versionMenu.dataset.path;
  const links = document.querySelector("#ke-versions");
  const sectionLinks = [];
  for (const edition of editions.links) {
    const available = edition.pages.includes(path);
    const link = document.createElement("a");
    const page = available ? path : "index.html?missing=1";
    const target = new URL(edition.prefix + page, directory);
    if (available && path === "search.html") target.search = location.search;
    link.href = target.href;
    link.textContent = edition.label;
    if (available) sectionLinks.push(link);
    else link.textContent += " (contents)";
    links.append(link);
  }

  // Keep section links current even when the reader follows an in-page link.
  const notice = document.createElement("p");
  notice.id = "ke-version-note";
  notice.setAttribute("role", "status");
  const syncSection = () => {
    for (const link of sectionLinks) link.hash = location.hash;
    notice.remove();
    const id = decodeURIComponent(location.hash.slice(1));
    const target = document.getElementById(id);
    if (new URLSearchParams(location.search).has("missing")) {
      notice.textContent = "That page is unavailable in this edition. Choose a topic below.";
    } else if (id && !target) {
      notice.textContent = "This section is unavailable in this edition. Check the contents or switch versions.";
    } else {
      const details = target?.closest("details");
      if (details) {
        details.open = true;
        target.scrollIntoView();
      }
      const definition = target?.closest("dt.sig");
      if (definition && definition.id !== id) {
        if (id.includes("ForceSensor") || id.endsWith(".add_force_sensor")) {
          notice.textContent = "Use add_contact_sensor() and read data.normal_force or normal_impulse for the old normal-only result. Net force and impulse include friction by default.";
        } else if (id.includes("VertexColorMaterial")) {
          notice.textContent = "VertexColorMaterial is now ColorMaterial.";
        } else {
          return;
        }
        definition.nextElementSibling.prepend(notice);
        definition.scrollIntoView();
      }
      return;
    }
    document.querySelector("article").prepend(notice);
  };
  syncSection();
  window.addEventListener("hashchange", syncSection);
}
