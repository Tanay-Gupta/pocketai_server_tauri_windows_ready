// Instant client-side check of an import input. The authoritative parser is
// Rust (`pocketai_core::hf::parse_reference`); this mirrors it only to give
// immediate feedback and to enable the Analyze button.

export type HfInputCheck =
  | { ok: true; repoId: string; revision?: string; file?: string }
  | { ok: false; reason: string };

const SEG = /^(?![.-])(?!.*(--|\.\.))[A-Za-z0-9._-]{1,96}$/;

export function checkHfInput(raw: string): HfInputCheck {
  const s = raw.trim();
  if (!s) return { ok: false, reason: "Paste a Hugging Face link or owner/model." };
  if (!s.includes("://") && !s.startsWith("huggingface.co")) {
    const [repo, rev] = s.split("@");
    if (repo.startsWith("datasets/")) return { ok: false, reason: "That is a dataset, not a model." };
    const parts = repo.split("/");
    if (parts.length > 2 || !parts.every((p) => SEG.test(p))) return { ok: false, reason: "That repository ID is not valid." };
    return { ok: true, repoId: repo, revision: rev };
  }
  let url: URL;
  try { url = new URL(s.startsWith("huggingface.co") ? `https://${s}` : s); } catch { return { ok: false, reason: "That link is not valid." }; }
  if (url.protocol !== "https:") return { ok: false, reason: "Only HTTPS links are accepted." };
  if (url.hostname !== "huggingface.co" && url.hostname !== "www.huggingface.co") return { ok: false, reason: "Only huggingface.co links are accepted." };
  if (url.username || url.password || url.port) return { ok: false, reason: "Only huggingface.co links are accepted." };
  const seg = url.pathname.split("/").filter(Boolean).map(decodeURIComponent);
  if (seg[0] === "datasets") return { ok: false, reason: "That is a dataset, not a model." };
  if (seg[0] === "spaces") return { ok: false, reason: "That is a Space, not a model." };
  if (seg.length === 1 && SEG.test(seg[0])) return { ok: true, repoId: seg[0] };
  if (seg.length < 2 || !SEG.test(seg[0]) || !SEG.test(seg[1])) return { ok: false, reason: "That repository ID is not valid." };
  const repoId = `${seg[0]}/${seg[1]}`;
  const kind = seg[2];
  if (kind === "tree" || kind === "blob" || kind === "resolve") {
    const revision = seg[3];
    if (!revision) return { ok: false, reason: "The link is missing a revision." };
    const path = seg.slice(4).join("/");
    if (kind !== "tree" && !path) return { ok: false, reason: "The link is missing a file path." };
    if (path.split("/").some((p) => p === ".." || p === ".")) return { ok: false, reason: "The file path is not valid." };
    return { ok: true, repoId, revision, file: kind === "tree" ? undefined : path };
  }
  return { ok: true, repoId };
}
