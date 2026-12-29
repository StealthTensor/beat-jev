// How it learned: one real training position, a wrong guess, Stockfish's answer, and then a wall of them.
import { Board } from "../js/board.js";
import { easeInOut, easeOut, sleep, tween } from "../js/clock.js";
import { byId, element, mix, rise } from "../js/clip/parts.js";

const COLUMNS = 11, ROWS = 9;
const SIZE = 780, PITCH = 850; // the first board and the distance to the next one, before the camera pulls back
const FAR_SCALE = 126 / PITCH;
const CENTER = { near: 450, far: 505 }; // where the middle board sits in the stage
const COUNT_MS = 3100;
const DIM = 0.3; // a board lights up when Stockfish has answered it
const ARROW = 0.5;

function hang(wall, { fen }, column, row) {
  const cell = element("div", "cell");
  Object.assign(cell.style, { width: `${SIZE}px`, height: `${SIZE}px`, left: `${column * PITCH - SIZE / 2}px`, top: `${row * PITCH - SIZE / 2}px` });
  const holder = element("div", "board");
  cell.append(holder);
  wall.append(cell);
  const board = new Board(holder);
  board.show(fen);
  return { cell, board };
}

export function prepareLearn({ lesson, wall: others }) {
  const root = byId("learn");
  const wall = root.querySelector(".wall");
  const places = Array.from({ length: COLUMNS * ROWS }, (_, index) => ({
    column: (index % COLUMNS) - (COLUMNS - 1) / 2, row: Math.floor(index / COLUMNS) - (ROWS - 1) / 2,
  })).filter(({ column, row }) => column || row).sort((a, b) => Math.hypot(a.column, a.row) - Math.hypot(b.column, b.row));
  const rest = places.map(({ column, row }, index) => {
    const hung = hang(wall, others[index], column, row);
    hung.cell.style.opacity = 0;
    return { ...hung, best: others[index].best, far: Math.hypot(column, row) };
  });
  const main = hang(wall, lesson, 0, 0);
  main.cell.classList.add("main");
  place(wall, 0);
  return { root, wall, main, rest };
}

/** Pull the camera back at an even pace: each moment shrinks the wall by the same share */
function place(wall, t) {
  const scale = Math.exp(mix(0, Math.log(FAR_SCALE), t));
  wall.style.transform = `translateY(${mix(CENTER.near, CENTER.far, t)}px) scale(${scale})`;
}

async function say(node, text) {
  if (node.textContent) await tween(110, (t) => { node.style.opacity = 1 - t; });
  node.textContent = text;
  await tween(240, (t) => rise(node, t, 30));
}

const clockText = (start, minutes) => {
  const [hour, minute] = start.split(":").map(Number);
  const total = (hour * 60 + minute + Math.floor(minutes)) % 1440;
  const [h, m] = [Math.floor(total / 60), total % 60];
  return `${h % 12 || 12}:${String(m).padStart(2, "0")} ${h < 12 ? "am" : "pm"}`;
};

async function pullBack({ root, wall, rest }, { night }) {
  const [cover, count, label] = [".cover", ".count", ".label"].map((name) => root.querySelector(name));
  const reach = rest.at(-1).far;
  const drawn = new Set();
  const run = tween(COUNT_MS, (t) => {
    count.textContent = Math.round(night.positions * t).toLocaleString("en-US");
    label.textContent = `positions studied by ${clockText(night.start, night.minutes * t)}`;
    rest.filter((item) => !drawn.has(item) && t > 0.12 + 0.8 * (item.far / reach)).forEach((item) => {
      drawn.add(item);
      item.cell.style.opacity = 1;
      item.board.think([{ uci: item.best, p: 1 }], item.best, 200);
    });
  }, undefined, (t) => t);
  await Promise.all([
    run,
    tween(260, (t) => { cover.style.opacity = t; count.style.opacity = t; label.style.opacity = t; }),
    tween(COUNT_MS, (t) => place(wall, t), undefined, easeInOut),
    tween(300, (t) => rest.filter((item) => !drawn.has(item)).forEach(({ cell }) => { cell.style.opacity = DIM * t; }), undefined, easeOut),
  ]);
}

export async function playLearn(scene, previous, data) {
  const { root, main } = scene;
  const { lesson } = data;
  const [big, small, count, label] = [".big", ".small", ".count", ".label"].map((name) => root.querySelector(name));
  [count, label].forEach((node) => { node.style.opacity = 0; });
  small.textContent = "A real training position, and its pick before any training.";
  root.classList.add("on");
  previous.classList.remove("on");
  await Promise.all([say(big, "First, it guessed a move."), tween(300, (t) => { rise(main.cell, t); small.style.opacity = t; })]);
  const guessing = main.board.think([{ uci: lesson.guess, p: ARROW }], lesson.guess, 360);
  const guess = main.board.layers.arrows.lastChild;
  guess.classList.add("bad");
  await guessing;
  await sleep(520);
  await Promise.all([say(big, "Then Stockfish showed a better one."), say(small, "Stockfish is a chess program that beats every human.")]);
  const showing = main.board.think([{ uci: lesson.best, p: ARROW }], lesson.best, 360);
  main.board.layers.arrows.prepend(guess);
  guess.setAttribute("opacity", 0.55);
  await showing;
  await sleep(720);
  await Promise.all([say(big, "Again, all night."), say(small, "Only Stockfish taught it. None of Jev’s answers were used."), pullBack(scene, data)]);
  await sleep(900);
}
