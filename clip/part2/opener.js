// The two names for part 1's two-second opener.
import { byId, setKing } from "../js/clip/parts.js";

const NAME = "My\nmodel";

export function prepareVersus({ fight, last }) {
  const root = byId("versus");
  const sides = [
    { place: "top", isWhite: !fight.mineIsWhite, line: `${last.lost} loss in ${last.games} games` },
    { place: "bottom", isWhite: fight.mineIsWhite, line: "trained overnight" },
  ];
  const parts = sides.map(({ place, isWhite, line }) => {
    const shade = isWhite ? "dark" : "light"; // the king has to stand out against its half
    root.querySelector(`.half.${place}`).classList.add(shade);
    const words = root.querySelector(`.duelist.${place}`);
    words.style.color = isWhite ? "var(--ink)" : "var(--night)";
    words.querySelector("p").textContent = `plays ${isWhite ? "White" : "Black"}\n${line}`;
    const piece = root.querySelector(`.king.${place}`);
    setKing(piece, isWhite);
    return { place, isWhite, shade, words, piece, way: place === "top" ? -1 : 1 };
  });
  root.querySelector(".duelist.bottom h1").textContent = NAME;
  const tile = root.querySelector(".vs");
  tile.style.opacity = 0;
  return { root, parts, tile };
}
