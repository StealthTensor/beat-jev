// The part 2 clip. Every number and quote on screen comes from data.json, which match/clip_data.py builds from the results.
import { Board } from "../js/board.js";
import { advance, goManual, sleep } from "../js/clock.js";
import { byId } from "../js/clip/parts.js";
import { playVersus } from "../js/clip/versus.js";
import { setUp } from "../js/clip/match.js";
import { finish, playFight, prepareFight } from "./fight.js";
import { playLearn, prepareLearn } from "./learn.js";
import { prepareVersus } from "./opener.js";
import { playRace, prepareRace } from "./race.js";
import { playScore, prepareScore } from "./score.js";

const query = new URLSearchParams(location.search);
const PICTURES_MS = 600; // real time for the browser to load the chess pieces before frame one

async function load() {
  const response = await fetch("data.json");
  if (!response.ok) throw new Error("there is no data.json yet; run match.clip_data first");
  const data = await response.json();
  const wanted = query.get("game");
  if (wanted && wanted !== data.id) throw new Error(`data.json holds ${data.id}; run match.clip_data ${wanted} first`);
  return data;
}

async function run() {
  const data = await load();
  await document.fonts.ready;
  const holder = byId("game").querySelector(".holder");
  const board = new Board(holder.querySelector(".board"));
  const fight = prepareFight(data, board);
  const opener = prepareVersus(data);
  const score = prepareScore(data);
  const learn = prepareLearn(data);
  const race = prepareRace(data);
  await new Promise((resolve) => setTimeout(resolve, PICTURES_MS));
  if (query.has("record")) {
    goManual();
    window.advanceClip = advance;
  }
  opener.root.classList.add("on");
  document.body.dataset.ready = "yes";

  fight.root.classList.add("on");
  const revealSquares = await playVersus(opener, holder, board);
  const { opening: moves, openingFens: fens } = data.fight;
  const ready = Promise.all([revealSquares(), setUp(fight, fens[0], { moves, fens })]);
  opener.root.classList.remove("on");
  await ready;
  await sleep(120);
  await playFight(fight, data);
  await finish(fight, data);
  await playScore(score, fight, data);
  await playLearn(learn, score.root, data);
  await playRace(race, learn.root);
  document.body.dataset.done = "yes";
}

run().catch((error) => { document.body.dataset.failed = error.message; throw error; });
