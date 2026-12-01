// Checks that the TypeScript inference (compiled to docs/js) gives the same
// labels as Python on the exported test vectors.   Run:  npm run verify
import { readFileSync } from "node:fs";
import { parseModel, predict } from "../docs/js/models.js";

const dir = new URL("../docs/models/", import.meta.url);
const read = (name) => JSON.parse(readFileSync(new URL(name, dir)));
const tv = read("test_vectors.json");

let ok = true;
for (const name of Object.keys(tv.expected)) {
  const model = parseModel(read(`${name}.json`));
  const got = tv.pixels_0_255.map((p) => predict(model, Float32Array.from(p, (v) => v / 255)).label);
  const mismatches = got.filter((g, i) => g !== tv.expected[name][i]).length;
  console.log(`${name.padEnd(14)} ${mismatches === 0 ? "OK" : `${mismatches} mismatches`} (${got.length} images)`);
  ok &&= mismatches === 0;
}
process.exit(ok ? 0 : 1);
