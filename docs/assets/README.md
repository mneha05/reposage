# Demo assets

These are **hand-designed animated SVGs** — not recordings. They animate on
GitHub (which renders SVG SMIL/CSS animations inside `<img>` tags), stay crisp at
any zoom, weigh a few KB each, and never go stale. The main `README.md` already
embeds them.

| File | Role |
|------|------|
| `demo.svg`   | **Hero.** The five-agent pipeline lighting up in sequence while an answer streams in with citations and a Critic verdict. |
| `web-ui.svg` | A faithful mock of the web UI (sidebar + live activity + streamed answer). |
| `cli.svg`    | A terminal: the command types in, the agent trace scrolls, the answer streams. |
| `logo.svg`   | The RepoSage mark. |

All three animations loop on a 12–14s cycle and match the app's dark theme
(`#0b0e14` background, `#7c9cff` / `#56d4b0` accents).

### Want real screen recordings instead?

Totally optional — the SVGs stand on their own. If you'd rather show the live
product, record with [Kap](https://getkap.co/) or
[ScreenToGif](https://www.screentogif.com/), export a GIF, drop it in this folder,
and point the corresponding `<img src>` in `README.md` at the `.gif`.
