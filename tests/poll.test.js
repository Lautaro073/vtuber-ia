import test from "node:test";
import assert from "node:assert/strict";
import { parsePollVote, pollWinner } from "../lib/poll.js";

test("parsePollVote", () => {
  assert.equal(parsePollVote("!1"), 0);
  assert.equal(parsePollVote("2"), 1);
  assert.equal(parsePollVote("!3 dale"), 2);
  assert.equal(parsePollVote("voto 2"), 1);
  assert.equal(parsePollVote("4"), null);
  assert.equal(parsePollVote("2 gatos"), null);
  assert.equal(parsePollVote("hola 1"), null);
});

test("pollWinner", () => {
  assert.equal(pollWinner(new Map()), null);
  const w = pollWinner(new Map([["a", 1], ["b", 1], ["c", 2]]));
  assert.deepEqual([w.index, w.votes], [1, 2]);
  assert.equal(pollWinner(new Map([["a", 0], ["b", 2]]), 3, () => 0.99).index, 2);
});
