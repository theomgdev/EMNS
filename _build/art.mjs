export const mark = `<path fill="currentColor" d="M32 10A18 18 0 1 0 32 32l-7-5a9.5 9.5 0 1 1 0-12zM31 3h9v13L52 3h11L47 20l16 19H51L40 25v14h-9z"/><circle cx="69" cy="34.5" r="4.8" fill="#ff4a12"/>`;

export const favicon = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 84 84"><rect width="84" height="84" rx="14" fill="#191916"/><g transform="translate(4 21)">${mark.replace("currentColor", "#f8f7f2")}</g></svg>`;

// A pair of guilloches. Their identical structure illustrates the matching
// rounded means, not individual traces. Only the printed numbers encode data.
export function loops(ink, orange) {
  const orbit = Array.from({length: 64}, (_, i) =>
    `<ellipse cx="78" cy="0" rx="30" ry="107" transform="rotate(${i*360/64})"/>`
  ).join("");
  return `<defs><g id="coil" fill="none" stroke-width="1.15">${orbit}</g></defs>
    <use xlink:href="#coil" transform="translate(143 145)" stroke="${ink}"/>
    <use xlink:href="#coil" transform="translate(401 145) rotate(2.8125)" stroke="${orange}"/>`;
}
