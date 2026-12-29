// The board shrinks into its own square, then the other eleven games light up while the result counts.
import { easeInOut, easeOut, sleep, tween } from "../js/clock.js";
import { byId, element, king, mix, rise } from "../js/clip/parts.js";

const PER_SIDE = 3;
const EACH_MS = 105;

export function prepareScore({ id, tiles }) {
  const root = byId("score");
  const table = root.querySelector(".table");
  ["My model as White", "My model as Black"].forEach((text, side) => {
    const label = element("p", "side-label", text);
    label.style.gridArea = side ? "1 / 6 / 2 / 9" : "1 / 2 / 2 / 5";
    table.append(label);
  });
  const rows = [...new Set(tiles.map(({ row }) => row))];
  const squares = rows.flatMap((name, index) => {
    const label = element("p", "model", name);
    const mine = tiles.filter(({ row }) => row === name).toSorted((a, b) => b.mineIsWhite - a.mineIsWhite);
    const nodes = mine.map((game) => {
      const node = element("div", "tile waiting");
      node.append(king(game.mineIsWhite));
      return { node, game };
    });
    [label, ...nodes.map(({ node }) => node)].forEach((node, column) => {
      node.style.gridRow = index + 2;
      node.style.gridColumn = column + 1 + (column > PER_SIDE ? 1 : 0); // a gap between the White and Black games
      table.append(node);
    });
    return nodes;
  });
  root.querySelector(".big").textContent = `That was one of ${tiles.length} games.`;
  const warned = tiles.filter(({ row }) => row === rows[1]).length;
  root.querySelector(".small").textContent = `In ${warned} of them, a script warned Jev about danger before every move. My model got no warnings.`;
  const [first, ...rest] = [...squares].sort((a, b) => (b.game.id === id) - (a.game.id === id));
  return { root, first, rest };
}

function light({ node, game }) {
  node.classList.replace("waiting", game.score === 1 ? "won" : game.score === 0 ? "lost-game" : "drew");
}

async function countUp({ root, first, rest }) {
  const [mine, jev] = ["mine", "jev"].map((side) => root.querySelector(`.${side} b`));
  const seen = [first.game];
  const show = () => {
    mine.textContent = seen.filter(({ score }) => score === 1).length;
    jev.textContent = seen.filter(({ score }) => score === 0).length;
  };
  show();
  for (const square of rest) {
    light(square);
    seen.push(square.game);
    show();
    await tween(EACH_MS, (t) => { square.node.style.transform = `scale(${mix(1.16, 1, t)})`; }, undefined, easeOut);
  }
}

export async function playScore(scene, fight, { id }) {
  const { root, first, rest } = scene;
  const holder = fight.root.querySelector(".holder");
  const [box, target] = [holder.getBoundingClientRect(), first.node.getBoundingClientRect()];
  const words = [root.querySelector(".big"), ...root.querySelectorAll(".side-label, .model")];
  const others = rest.map(({ node }) => node);
  const result = root.querySelector(".result");
  const small = root.querySelector(".small");
  [...others, result, small].forEach((node) => { node.style.opacity = 0; });
  light(first);
  root.classList.add("on");
  await tween(520, (t) => {
    holder.style.transform = `translate(${(target.left - box.left) * t}px, ${(target.top - box.top) * t}px) scale(${mix(1, target.width / box.width, t)})`;
    [fight.top, fight.bottom].forEach((panel) => { panel.style.opacity = Math.max(0, 1 - t * 3); });
    words.forEach((node) => rise(node, Math.max(0, t * 2 - 1), 30));
    others.forEach((node) => { node.style.opacity = Math.max(0, t * 2 - 1); });
  }, undefined, easeInOut);
  root.querySelector(".mine b").textContent = 1;
  root.querySelector(".jev b").textContent = 0;
  await tween(140, (t) => { holder.style.opacity = 1 - t; result.style.opacity = t; });
  fight.root.classList.remove("on");
  await Promise.all([countUp(scene), tween(260, (t) => rise(small, t, 30))]);
  await sleep(1750);
}
