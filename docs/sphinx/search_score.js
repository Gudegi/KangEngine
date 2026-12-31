// Prefer the exact public spelling of a symbol over a case-insensitive field match.
Scorer.score = ([docname, title, anchor, description, score]) => {
  const query = new URLSearchParams(location.search).get("q")?.trim();
  if (!query || !anchor.startsWith("#kangengine.")) return score;
  const path = anchor.slice(1);
  if (path === query || path === "kangengine." + query) return score + 40;
  if (path.endsWith("." + query)) return score + 20;
  return score;
};
