// Print the JS layout of a PNG as JSON (same format as layout_dump.py). Needs: npm i pngjs
import { createRequire } from 'module';
const require = createRequire(import.meta.url);
const S = require('../web/segment.js'); const { PNG } = require('pngjs'); const fs = require('fs');
const png = PNG.sync.read(fs.readFileSync(process.argv[2]));
const { blocks, crops } = S.layout({ w: png.width, h: png.height, ch: 4, data: new Uint8ClampedArray(png.data) });
console.log(JSON.stringify({ blocks: blocks.map((b) => ({ bbox: b.bbox, lines: b.lines.map((l) => ({ bbox: l.bbox, vertical: l.vertical, dots: l.dots, pieces: l.pieces })) })),
  crops: crops.map((c) => [c.img.w, c.img.h, c.vertical]), joined: (() => { let k = 0; return S.joinBlocks(blocks, () => 'L' + (k++)); })() }));
