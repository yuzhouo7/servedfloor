// Render docs/img/validation.svg to the README's PNGs, light and dark (the SVG switches on prefers-color-scheme).
//   node docs/img/render_png.js docs/img/validation.svg docs/img/validation.png docs/img/validation-dark.png
// Needs Playwright with a Chromium build (NODE_PATH pointing at a node_modules that has it).
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
(async () => {
  const [svg, light, dark] = process.argv.slice(2);
  const src = fs.readFileSync(svg, 'utf8');
  const m = src.match(/viewBox="0 0 ([0-9.]+) ([0-9.]+)"/);
  const width = m ? Math.ceil(Number(m[1])) : 760;
  const height = m ? Math.ceil(Number(m[2])) : 574;
  const b = await chromium.launch();
  for (const [scheme, out] of [['light', light], ['dark', dark]]) {
    const p = await b.newPage({ viewport: { width, height }, deviceScaleFactor: 2, colorScheme: scheme });
    await p.goto('file://' + path.resolve(svg));
    await p.screenshot({ path: out, omitBackground: true });
    await p.close();
  }
  await b.close();
})();
