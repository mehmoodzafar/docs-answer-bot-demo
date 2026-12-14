import { SAMPLE_DOCS } from "./docs.js";
import { chunkDocs, buildIndex, answer, rank, cosine, buildPrompt, parseAiReply, tokens, REFUSAL, pickByMeaning, answerSentences } from "./rag.js";

const $ = id => document.getElementById(id);
const esc = s => s.replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

let docs = structuredClone(SAMPLE_DOCS);
let index, chunkVecs = null, embedder = null, apiKey = "";

const TRY = [
  "How much is a furnace tune-up?",
  "Is there a fee if I cancel late?",
  "Do you work on Sundays?",
  "How long is the warranty on a new water heater?",
  "My heat stopped working tonight, can someone come?",
  "Do you install solar panels?",
];

function rebuild() {
  index = buildIndex(chunkDocs(docs));
  chunkVecs = null;
  $("doclist").innerHTML = docs.map((d, i) =>
    `<li><span>${esc(d.title)}</span><button class="btn" data-del="${i}">Remove</button></li>`).join("");
  $("chunkinfo").textContent = `${docs.length} documents, split into ${index.chunks.length} passages.`;
  if (mode() === "sem") embedAll();
}

const mode = () => document.querySelector('input[name="m"]:checked').value;

async function loadEmbedder() {
  if (embedder) return embedder;
  $("status").textContent = "Loading the meaning model (about 23 MB, one time)...";
  const { pipeline } = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/+esm");
  embedder = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");
  return embedder;
}

async function embed(texts) {
  const e = await loadEmbedder();
  const out = await e(texts, { pooling: "mean", normalize: true });
  return out.tolist();
}

async function embedAll() {
  try {
    $("status").textContent = "Reading the passages by meaning...";
    const vecs = await embed(index.chunks.map(c => c.title + ". " + c.text));
    chunkVecs = vecs;
    $("status").textContent = "Meaning search is on. Try asking in your own words.";
  } catch (err) {
    console.error(err);
    chunkVecs = null;
    $("status").textContent = "Could not load the meaning model here, so keyword search is used.";
    document.querySelector('input[value="kw"]').checked = true;
  }
}

function say(text, who, extra = "") {
  const el = document.createElement("div");
  el.className = `msg ${who} ${extra}`;
  el.innerHTML = text;
  $("chat").appendChild(el);
  $("chat").scrollTop = $("chat").scrollHeight;
  return el;
}

function showSources(hits, query) {
  const q = new Set(tokens(query));
  const mark = t => esc(t).replace(/[A-Za-z0-9$]+/g, w => (q.has(tokens(w)[0]) ? `<mark>${w}</mark>` : w));
  $("sources").innerHTML = hits.map((h, i) => {
    const sem = h.sem != null ? ` · meaning ${h.sem.toFixed(2)}` : "";
    return `<div class="src ${i === 0 ? "top" : ""}" id="src-${i + 1}"><div class="h"><b>[${i + 1}] ${esc(h.chunk.title)}</b><span>match ${h.score.toFixed(2)}${sem}</span></div>${mark(h.chunk.text)}</div>`;
  }).join("") || `<p class="note">No passage matched.</p>`;
}

async function ask(query) {
  query = query.trim();
  if (!query) return;
  say(esc(query), "me");
  let sem = null, qv = null;
  if (mode() === "sem") {
    if (!chunkVecs) await embedAll();
    if (chunkVecs) {
      [qv] = await embed([query]);
      sem = chunkVecs.map(v => cosine(qv, v));
    }
  }
  const r = answer(index, query, sem);
  showSources(r.hits, query);

  if (r.refused) { say(esc(r.text), "bot", "refused"); return; }
  if (qv) {
    // In meaning mode, choose the answer sentences by meaning too.
    const cands = answerSentences(r.hits);
    const vecs = await embed(cands.map(c => c.text));
    r.parts = pickByMeaning(cands, vecs.map(v => cosine(qv, v)), query);
  }

  if (apiKey) {
    const thinking = say("…", "bot");
    try {
      const reply = await gemini(buildPrompt(query, r.hits));
      const p = parseAiReply(reply);
      thinking.className = `msg bot ${p.refused ? "refused" : ""}`;
      thinking.innerHTML = esc(p.text).replace(/\[(\d)\]/g, '<span class="cite" data-c="$1">[$1]</span>');
      return;
    } catch (err) {
      console.error(err);
      thinking.remove();
      $("status").textContent = "AI call failed, showing the exact sentences instead.";
    }
  }
  const byChunk = r.hits.map(h => h.chunk.id);
  const html = r.parts.map(p => `${esc(p.text)}<span class="cite" data-c="${byChunk.indexOf(p.src.id) + 1}">[${byChunk.indexOf(p.src.id) + 1}]</span>`).join(" ");
  say(html, "bot");
}

async function gemini(prompt) {
  const res = await fetch("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent", {
    method: "POST",
    headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
    body: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }], generationConfig: { temperature: 0 } }),
  });
  if (!res.ok) throw new Error("Gemini " + res.status);
  const j = await res.json();
  return j.candidates?.[0]?.content?.parts?.map(p => p.text).join("") || "";
}

// Wire up the page.
$("try").innerHTML = TRY.map(t => `<button class="btn" data-q="${esc(t)}">${esc(t)}</button>`).join("");
$("try").addEventListener("click", e => { const q = e.target.dataset.q; if (q) ask(q); });
$("askform").addEventListener("submit", e => { e.preventDefault(); const q = $("q").value; $("q").value = ""; ask(q); });
$("chat").addEventListener("click", e => {
  const c = e.target.dataset.c;
  if (c) document.getElementById("src-" + c)?.scrollIntoView({ behavior: "smooth", block: "center" });
});
$("modes").addEventListener("change", () => { if (mode() === "sem") embedAll(); else $("status").textContent = "Keyword search."; });
$("doclist").addEventListener("click", e => {
  const i = e.target.dataset.del;
  if (i != null) { docs.splice(+i, 1); rebuild(); }
});
$("adddoc").addEventListener("click", () => {
  const text = $("newtext").value.trim();
  if (!text) return;
  docs.push({ id: "user" + Date.now(), title: $("newtitle").value.trim() || "My document", text });
  $("newtext").value = ""; $("newtitle").value = "";
  rebuild();
  say(`Added. Now ask something about it.`, "bot");
});
$("file").addEventListener("change", async e => {
  for (const f of e.target.files) docs.push({ id: "file" + Date.now() + f.name, title: f.name, text: await f.text() });
  e.target.value = "";
  rebuild();
  say(`Added ${docs.length} documents in total. Ask away.`, "bot");
});
$("reset").addEventListener("click", () => { docs = structuredClone(SAMPLE_DOCS); rebuild(); });
$("keyform").addEventListener("submit", e => {
  e.preventDefault();
  apiKey = $("key").value.trim();
  $("status").textContent = apiKey ? "AI answers on (Gemini, your key)." : "AI answers off.";
});

rebuild();
say("Hi! Ask me anything about Harbor Home Services. I only answer from the documents on the left, and I'll tell you if the answer isn't there.", "bot");
window.__demo = { ask, answer, get index() { return index; }, REFUSAL, rank };
