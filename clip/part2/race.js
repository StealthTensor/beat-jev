// The last scene: four bars grow at the same speed, and the first to stop has made the fewest mistakes.
import { sleep, stagger, tween } from "../js/clock.js";
import { byId, element, rise } from "../js/clip/parts.js";

const PER_MISTAKE_MS = 38;

export function prepareRace({ bars, deepCheck }) {
  const root = byId("race");
  const lanes = bars.map(({ name, mistakes }, index) => {
    const node = element("div", index === bars.length - 1 ? "lane mine" : "lane");
    node.innerHTML = '<div class="head"><h3></h3><b></b></div><div class="gauge"><i></i></div>';
    node.querySelector("h3").textContent = name;
    return { node, mistakes, number: node.querySelector("b"), fill: node.querySelector("i") };
  });
  const mine = Math.round(bars.at(-1).mistakes);
  root.querySelector(".lanes").replaceChildren(...lanes.map(({ node }) => node));
  root.querySelector(".big").textContent = "Who makes the\nfewest mistakes?";
  root.querySelector(".label").textContent = "Big mistakes per 100 moves";
  root.querySelector(".small").textContent =
    `Judged by Stockfish, which also taught my model.\nA slower check gives my model ${Math.round(deepCheck)}, not ${mine}.\nPart 2 of 2.`;
  return { root, lanes };
}

const draw = (lanes, reached) => lanes.forEach(({ number, fill, mistakes }) => {
  const value = Math.min(mistakes, reached);
  number.textContent = Math.round(value);
  fill.style.transform = `scaleX(${value / 100})`;
});

export async function playRace({ root, lanes }, previous) {
  const most = Math.max(...lanes.map(({ mistakes }) => mistakes));
  draw(lanes, 0);
  root.classList.add("on");
  previous.classList.remove("on");
  await stagger([root.querySelector(".big"), root.querySelector(".label"), ...lanes.map(({ node }) => node), root.querySelector(".small")], 280, 60, (node, t) => rise(node, t));
  await sleep(250);
  await tween(most * PER_MISTAKE_MS, (t) => draw(lanes, most * t), undefined, (t) => t);
  const { number } = lanes.at(-1);
  await tween(260, (t) => { number.style.transform = `scale(${1.5 - 0.5 * t})`; });
  await sleep(2300);
}
