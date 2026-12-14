// Core retrieval + answer logic. Pure functions, no DOM, so Node tests can run it.

const STOP = new Set(("a an the and or but if of to in on at for from by with is are was were be been it its this that these those " +
  "i you we they he she my your our their me us do does did can could will would should what which who whom how when where why " +
  "there here have has had not no yes so than then too very just about any all some each per as into over under up out").split(" "));

export function stem(w) {
  if (w.length > 5 && w.endsWith("ing")) return w.slice(0, -3);
  if (w.length > 4 && w.endsWith("ies")) return w.slice(0, -3) + "y";
  if (w.length > 4 && /(ches|shes|xes|zes|sses)$/.test(w)) return w.slice(0, -2);
  if (w.length > 3 && w.endsWith("s") && !w.endsWith("ss")) return w.slice(0, -1);
  if (w.length > 4 && w.endsWith("ed")) return w.slice(0, -2);
  return w;
}

export function tokens(text) {
  return (text.toLowerCase().match(/[a-z0-9$]+/g) || [])
    .filter(t => !STOP.has(t))
    .map(stem);
}

// Small synonym list so everyday words find the business's words in keyword mode.
const SYN = { take: ["accept"], pay: ["payment", "accept"], cost: ["price"], charge: ["price", "fee"], fix: ["repair"],
  open: ["hour", "closed"], work: ["hour"], broken: ["repair"], quote: ["estimate", "price"], money: ["price", "payment"] };
export function queryTokens(q) {
  const base = tokens(q);
  const out = new Set(base);
  base.forEach(t => (SYN[t] || []).forEach(x => out.add(x)));
  return { base, all: [...out] };
}

// Split each doc into paragraph chunks (long paragraphs split by sentences, ~60 words max).
export function chunkDocs(docs, maxWords = 60) {
  const out = [];
  for (const d of docs) {
    const paras = d.text.split(/\n\s*\n/).map(p => p.trim()).filter(Boolean);
    let n = 0;
    for (const p of paras) {
      const sents = splitSentences(p);
      let buf = [];
      let words = 0;
      for (const s of sents) {
        const w = s.split(/\s+/).length;
        if (buf.length && words + w > maxWords) {
          out.push({ id: `${d.id}#${n++}`, docId: d.id, title: d.title, text: buf.join(" ") });
          buf = []; words = 0;
        }
        buf.push(s); words += w;
      }
      if (buf.length) out.push({ id: `${d.id}#${n++}`, docId: d.id, title: d.title, text: buf.join(" ") });
    }
  }
  return out;
}

export function splitSentences(p) {
  return p.replace(/\s+/g, " ").match(/[^.!?]+(?:[.!?]+|$)/g)?.map(s => s.trim()).filter(Boolean) || [p];
}

// BM25 keyword index.
export function buildIndex(chunks, k1 = 1.4, b = 0.75) {
  const docs = chunks.map(c => tokens(c.title + " " + c.text));
  const df = new Map();
  docs.forEach(toks => new Set(toks).forEach(t => df.set(t, (df.get(t) || 0) + 1)));
  const avg = docs.reduce((s, d) => s + d.length, 0) / Math.max(docs.length, 1);
  return { chunks, docs, df, avg, N: docs.length, k1, b };
}

export function bm25(index, query) {
  const { base, all } = queryTokens(query);
  const q = all;
  return index.docs.map((toks, i) => {
    const tf = new Map();
    toks.forEach(t => tf.set(t, (tf.get(t) || 0) + 1));
    let score = 0, matched = 0;
    for (const t of q) {
      const f = tf.get(t);
      if (!f) continue;
      matched++;
      const n = index.df.get(t) || 0;
      const idf = Math.log(1 + (index.N - n + 0.5) / (n + 0.5));
      score += idf * (f * (index.k1 + 1)) / (f + index.k1 * (1 - index.b + index.b * toks.length / index.avg));
    }
    const hitBase = base.filter(t => tf.has(t) || (SYN[t] || []).some(x => tf.has(x))).length;
    return { i, score, coverage: base.length ? hitBase / base.length : 0 };
  });
}

export function cosine(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s; // vectors are normalized
}

// Combine keyword and meaning scores. semScores is optional (array of cosine per chunk).
export function rank(index, query, semScores = null, topK = 3) {
  const kw = bm25(index, query);
  const maxKw = Math.max(...kw.map(r => r.score), 1e-9);
  const rows = kw.map(r => {
    const kwN = r.score / maxKw;
    const sem = semScores ? semScores[r.i] : null;
    const score = sem == null ? kwN : 0.3 * kwN + 0.7 * Math.max(sem, 0);
    return { chunk: index.chunks[r.i], score, kw: r.score, coverage: r.coverage, sem };
  });
  rows.sort((a, b) => b.score - a.score);
  return rows.slice(0, topK);
}

// Measured with all-MiniLM-L6-v2 on the sample docs (15 Dec): right matches 0.37-0.49, wrong 0.08-0.29.
export const SEM_STRONG = 0.34, SEM_OK = 0.3;

// Is the best hit good enough to answer from? Otherwise we refuse instead of guessing.
export function confident(hits, usedSemantic) {
  const top = hits[0];
  if (!top || top.kw <= 0 && !usedSemantic) return false;
  if (usedSemantic && top.sem != null && (top.sem >= SEM_STRONG || (top.sem >= SEM_OK && top.coverage >= 0.34))) return true;
  return top.coverage >= 0.5 && top.kw >= 1.2;
}

// Extractive answer: the best 1-3 sentences of the top passage, kept in reading order.
// Only sentences scoring close to the best one are kept, so unrelated lines don't leak in.
// If nothing matches word for word (a paraphrase found by meaning), use the start of the top passage.
export function extractAnswer(hits, query, maxSents = 3) {
  const q = new Set(queryTokens(query).all);
  const score = s => tokens(s).filter(t => q.has(t)).length + (/\$?\d/.test(s) ? 0.3 : 0);
  const sents = splitSentences(hits[0].chunk.text).map((s, si) => ({ s, si, score: score(s) }));
  const best = Math.max(...sents.map(x => x.score));
  let picked = best >= 1
    ? sents.filter(x => x.score >= 1 && x.score >= best * 0.6).sort((a, b) => b.score - a.score).slice(0, maxSents)
    : sents.slice(0, 2);
  picked.sort((a, b) => a.si - b.si);
  return picked.map(p => ({ text: p.s, src: hits[0].chunk }));
}

// Meaning mode: pick answer sentences by meaning (sentence vector vs question) plus a small
// bonus for shared words. Keeps the best and any within 0.06 of it from the same passage (max 3).
// If a picked line is itself a question (FAQ style), the answer line after it is added.
export function pickByMeaning(cands, scores, query = "", max = 3) {
  if (!cands.length) return [];
  const q = new Set(queryTokens(query).all);
  const rows = cands.map((c, i) => ({ ...c, sc: scores[i] + 0.08 * tokens(c.text).filter(t => q.has(t)).length }))
    .sort((a, b) => b.sc - a.sc);
  const best = rows[0].sc;
  const keep = rows.filter(r => r.sc >= best - 0.06 && r.src.id === rows[0].src.id).slice(0, max);
  for (const r of [...keep]) {
    if (!r.text.trim().endsWith("?")) continue;
    cands.filter(c => c.src.id === r.src.id && c.si > r.si && c.si <= r.si + 2 && !keep.some(k => k.si === c.si))
      .forEach(c => keep.push(c));
  }
  keep.sort((a, b) => a.si - b.si);
  return keep.map(r => ({ text: r.text, src: r.src }));
}

export function answerSentences(hits, n = 2) {
  const out = [];
  hits.slice(0, n).forEach((h, hi) => splitSentences(h.chunk.text).forEach((text, si) => out.push({ text, src: h.chunk, si, hi })));
  return out;
}

export const REFUSAL = "I couldn't find that in the documents, so I won't guess. I'll pass your question to a person on the team.";

export function answer(index, query, semScores = null) {
  const hits = rank(index, query, semScores);
  if (!confident(hits, !!semScores)) return { refused: true, text: REFUSAL, hits };
  const parts = extractAnswer(hits, query);
  return { refused: false, parts, hits };
}

// Prompt for the optional AI mode: answer ONLY from the given passages, cite them, refuse otherwise.
export function buildPrompt(query, hits) {
  const ctx = hits.map((h, i) => `[${i + 1}] (${h.chunk.title}) ${h.chunk.text}`).join("\n");
  return `You answer customer questions for a business using ONLY the passages below.
Rules: answer in 1-3 short sentences. Cite passages like [1]. If the passages do not contain the answer, reply exactly: NOT_FOUND
Never invent prices, dates or policies.

Passages:
${ctx}

Question: ${query}`;
}

export function parseAiReply(reply) {
  const t = (reply || "").trim();
  if (!t || /NOT_FOUND/.test(t)) return { refused: true, text: REFUSAL };
  return { refused: false, text: t };
}
