import { test } from "node:test";
import assert from "node:assert/strict";
import { SAMPLE_DOCS } from "../docs.js";
import { chunkDocs, buildIndex, answer, buildPrompt, parseAiReply, REFUSAL, tokens, pickByMeaning, answerSentences } from "../rag.js";

const idx = buildIndex(chunkDocs(SAMPLE_DOCS));
const ask = q => answer(idx, q);
const joined = r => r.parts.map(p => p.text).join(" ");

test("chunks every doc", () => {
  const ids = new Set(idx.chunks.map(c => c.docId));
  assert.equal(ids.size, SAMPLE_DOCS.length);
});

test("answers a price question with the right number and source", () => {
  const r = ask("How much is a furnace tune-up?");
  assert.equal(r.refused, false);
  assert.match(joined(r), /\$119/);
  assert.equal(r.hits[0].chunk.docId, "services");
});

test("answers cancellation fee", () => {
  const r = ask("Is there a fee if I cancel late?");
  assert.equal(r.refused, false);
  assert.match(joined(r), /\$50/);
});

test("answers warranty length", () => {
  const r = ask("How long is the warranty on repair labor?");
  assert.equal(r.refused, false);
  assert.match(joined(r), /1 year/);
});

test("answers sunday hours", () => {
  const r = ask("Are you open on Sunday?");
  assert.equal(r.refused, false);
  assert.match(joined(r), /Sunday/);
});

test("refuses when the docs do not say", () => {
  for (const q of ["Do you sell solar panels?", "What is the CEO's name?", "Can you fix my car engine?"]) {
    const r = ask(q);
    assert.equal(r.refused, true, q);
    assert.equal(r.text, REFUSAL);
  }
});

test("meaning scores can rescue a paraphrase", () => {
  const q = "my place is freezing at night, can someone come now";
  const sem = idx.chunks.map(c => (c.docId === "area-hours" && /Emergency/.test(c.text) ? 0.6 : 0.1));
  const r = answer(idx, q, sem);
  assert.equal(r.refused, false);
  assert.match(joined(r), /Emergency|24 hours/);
});

test("AI prompt holds only passages and a refusal rule", () => {
  const r = ask("How much is a drain clog?");
  const p = buildPrompt("How much is a drain clog?", r.hits);
  assert.match(p, /ONLY the passages/);
  assert.match(p, /NOT_FOUND/);
  assert.match(p, /\[1\]/);
});

test("AI NOT_FOUND turns into the refusal", () => {
  assert.equal(parseAiReply("NOT_FOUND").refused, true);
  assert.equal(parseAiReply("").refused, true);
  assert.equal(parseAiReply("A tune-up is $119 [1].").refused, false);
});

test("tokens drops stopwords and stems", () => {
  assert.deepEqual(tokens("The prices of the repairs"), ["price", "repair"]);
});

test("meaning mode keeps the best sentences from one passage, in order", () => {
  const r = ask("How much is a furnace tune-up?");
  const cands = answerSentences(r.hits);
  const scores = cands.map(c => (/furnace tune-up costs/.test(c.text) ? 0.6 : /both tune-ups/.test(c.text) ? 0.57 : 0.1));
  const out = pickByMeaning(cands, scores).map(p => p.text).join(" ");
  assert.match(out, /\$119/);
  assert.match(out, /\$199/);
  assert.ok(out.indexOf("$119") < out.indexOf("$199"));
});
