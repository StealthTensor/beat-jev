// The game: my model below, Jev above, and Qwen shouting from the crowd.
import { readFen } from "../js/board.js";
import { easeIn, easeInOut, easeOut, sleep, tween } from "../js/clock.js";
import { byId, mix, setKing } from "../js/clip/parts.js";

const FULL = [0, 0, 800];
const PRIZES = new Set(["queen", "rook"]);
const SHOWN_OPTIONS = 4;
// a move that decides the game gets time, the rest pass quickly
const PACE = { big: { think: 380, slide: 190, odds: 260, hold: 540 }, small: { think: 290, slide: 170, odds: 160, hold: 40 } };

export function prepareFight({ fight }, board) {
  const root = byId("game");
  const [top, bottom] = [root.querySelector(".player.top"), root.querySelector(".player.bottom")];
  [[top, !fight.mineIsWhite], [bottom, fight.mineIsWhite]].forEach(([panel, isWhite]) => {
    const chip = panel.querySelector(".chip");
    setKing(chip, isWhite);
    chip.classList.add(isWhite ? "dark" : "light");
    panel.style.opacity = 0;
  });
  const odds = bottom.querySelector(".odds b");
  odds.textContent = "50%";
  const speech = top.querySelector(".speech");
  speech.style.opacity = 0;
  board.flip(!fight.mineIsWhite);
  return {
    root, board, top, bottom, odds, speech, said: speech.querySelector(".said"), view: FULL, share: 0.5,
    options: bottom.querySelector(".options"), banner: root.querySelector(".banner"),
  };
}

async function camera(scene, to, ms) {
  const from = scene.view;
  scene.view = to;
  await tween(ms, (t) => {
    const [x, y, size] = from.map((value, index) => mix(value, to[index], t));
    scene.board.svg.setAttribute("viewBox", `${x} ${y} ${size} ${size}`);
  }, undefined, easeInOut);
}

function closeUp(board, square, size = 520) {
  const { x, y } = board.center(square);
  const clamp = (value) => Math.min(Math.max(value - size / 2, 0), 800 - size);
  return [clamp(x), clamp(y), size];
}

async function showOptions(scene, ply, ms) {
  const rows = ply.options.slice(0, SHOWN_OPTIONS).map((option) => {
    const row = document.createElement("li");
    row.className = option.uci === ply.uci ? "chosen" : "";
    row.innerHTML = '<span></span><output></output><div class="track"><div class="fill"></div></div>';
    row.querySelector("span").textContent = option.san;
    return { p: option.p, share: row.querySelector("output"), fill: row.querySelector(".fill"), row };
  });
  scene.options.replaceChildren(...rows.map(({ row }) => row));
  await tween(ms, (t) => rows.forEach(({ p, share, fill }) => {
    share.textContent = `${Math.round(p * t * 100)}%`;
    fill.style.transform = `scaleX(${p * t})`;
  }));
}

async function showOdds(scene, share, ms) {
  const from = scene.share;
  scene.share = share;
  await tween(ms, (t) => { scene.odds.textContent = `${Math.round(mix(from, share, t) * 100)}%`; });
}

async function shout(scene, line) {
  scene.said.textContent = "";
  scene.speech.style.opacity = 1;
  await tween(line.length * 11, (t) => { scene.said.textContent = `“${line.slice(0, Math.ceil(line.length * t))}`; }, undefined, (t) => t);
  scene.said.textContent = `“${line}”`;
}

async function stampGood(board, square, word) {
  const landing = board.stamp(square, word, 170);
  board.layers.stamps.lastChild.classList.add("good");
  await landing;
}

const isPrize = (ply) => ply.by === "mine" && PRIZES.has(ply.taken);

/** What happens once the piece has landed */
function reactions(scene, ply, line, pace) {
  const { board } = scene;
  const target = ply.uci.slice(2, 4);
  const moments = [showOdds(scene, ply.share, pace.odds)];
  if (ply.blunder) moments.push(camera(scene, closeUp(board, target), 400), board.stamp(target, "BLUNDER", 170));
  if (isPrize(ply)) moments.push(stampGood(board, target, `TAKES THE ${ply.taken.toUpperCase()}`));
  if (line) moments.push(shout(scene, line));
  return moments;
}

async function tell(scene, ply, line, staysClose) {
  const { board } = scene;
  board.layers.arrows.classList.toggle("theirs", ply.by === "jev");
  const pace = ply.blunder || isPrize(ply) ? PACE.big : PACE.small;
  const thinking = [board.think(ply.options, ply.uci, pace.think)];
  if (ply.by === "mine") thinking.push(showOptions(scene, ply, Math.min(pace.think, 280)));
  await Promise.all(thinking);
  await board.move(ply.uci, ply.fen, pace.slide);
  board.clearArrows();
  await Promise.all(reactions(scene, ply, line, pace));
  await sleep(pace.hold);
  if (scene.view !== FULL && !staysClose) await camera(scene, FULL, 300);
}

/** Qwen's lines, each at the move it was written for */
function shouts({ fight, crowd }) {
  const firstBlunder = fight.plies.findIndex((ply) => ply.by === "jev" && ply.blunder);
  const queenFalls = fight.plies.findIndex((ply) => ply.by === "mine" && ply.taken === "queen");
  return new Map([[firstBlunder, crowd.bishop], [queenFalls, crowd.queen]]);
}

export async function playFight(scene, data) {
  const lines = shouts(data);
  const { plies } = data.fight;
  const landsOn = (index) => plies[index]?.uci.slice(2, 4);
  for (const [index, ply] of plies.entries()) {
    await tell(scene, ply, lines.get(index), landsOn(index) === landsOn(index + 1)); // stay close when the answer is on the same square
  }
}

/** The losing king falls over, then the crowd has the last word */
export async function finish(scene, { fight, crowd }) {
  const { board, banner } = scene;
  const loser = fight.result === "1-0" ? "k" : "K";
  const square = [...readFen(fight.plies.at(-1).fen)].find(([, letter]) => letter === loser)[0];
  await camera(scene, closeUp(board, square, 460), 400);
  const { x, y } = board.at(square);
  const node = board.pieces.get(square);
  board.layers.pieces.append(node);
  await tween(360, (t) => node.setAttribute("transform", `translate(${x} ${y}) rotate(${84 * t} 66 84)`), undefined, easeIn);
  await sleep(260);
  banner.querySelector("p").textContent = "Checkmate.";
  banner.querySelector("span").textContent = `My model wins on move ${fight.moves}`;
  await Promise.all([
    tween(240, (t) => { banner.style.opacity = t; banner.querySelector("p").style.transform = `scale(${1.25 - 0.25 * t})`; }, undefined, easeOut),
    shout(scene, crowd.mate),
  ]);
  await sleep(1100);
}
