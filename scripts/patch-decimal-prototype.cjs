const fs = require("node:fs");
const path = require("node:path");

const packageDir = path.join(__dirname, "..", "node_modules", "decimal.js-light");
const packageJson = JSON.parse(fs.readFileSync(path.join(packageDir, "package.json"), "utf8"));
if (packageJson.version !== "2.5.1") {
  throw new Error(`Expected decimal.js-light 2.5.1, found ${packageJson.version}`);
}

const assignment = /P\.toString\s*=\s*P\.valueOf\s*=\s*P\.val\s*=\s*P\.toJSON\s*=(?:\s*P\[Symbol\.for\('nodejs\.util\.inspect\.custom'\)\]\s*=)?\s*function\s*\(\)\s*\{([\s\S]*?)\n\s*};/;
const files = ["decimal.js", "decimal.mjs"];
for (const file of files) {
  const filePath = path.join(packageDir, file);
  let source = fs.readFileSync(filePath, "utf8");
  if (!source.includes("PocketAI frozen Object.prototype compatibility")) {
    const match = source.match(assignment);
    if (!match) throw new Error(`decimal.js-light ${file} no longer has the expected valueOf alias block`);
    const symbolAlias = file.endsWith(".mjs")
      ? ", [Symbol.for('nodejs.util.inspect.custom')]: { value: decimalValueOf, enumerable: true, configurable: true, writable: true }"
      : "";
    const replacement = `/* PocketAI frozen Object.prototype compatibility */\nvar decimalValueOf = function () {${match[1]}\n};\nObject.defineProperties(P, {\n  toString: { value: decimalValueOf, enumerable: true, configurable: true, writable: true },\n  valueOf: { value: decimalValueOf, enumerable: true, configurable: true, writable: true },\n  val: { value: decimalValueOf, enumerable: true, configurable: true, writable: true },\n  toJSON: { value: decimalValueOf, enumerable: true, configurable: true, writable: true }${symbolAlias}\n});`;
    source = source.replace(assignment, replacement);
  }
  source = source.replace(
    /x\.constructor\s*=\s*Decimal;/g,
    'Object.defineProperty(x, "constructor", { value: Decimal, enumerable: true, writable: true, configurable: true });',
  );
  if (source.includes("x.constructor = Decimal;")) {
    throw new Error(`decimal.js-light ${file} constructor compatibility patch failed`);
  }
  fs.writeFileSync(filePath, source);
}

const d3Dir = path.join(__dirname, "..", "node_modules", "d3-color");
const d3Package = JSON.parse(fs.readFileSync(path.join(d3Dir, "package.json"), "utf8"));
if (d3Package.version !== "3.1.1") throw new Error(`Expected d3-color 3.1.1, found ${d3Package.version}`);
for (const file of ["dist/d3-color.js", "dist/d3-color.mjs"]) {
  const filePath = path.join(d3Dir, file);
  let source = fs.readFileSync(filePath, "utf8");
  if (!source.includes("PocketAI frozen Object.prototype compatibility")) {
    const statement = "prototype.constructor = constructor;";
    if (!source.includes(statement)) throw new Error(`d3-color ${file} no longer has the expected constructor assignment`);
    source = source.replace(statement, `/* PocketAI frozen Object.prototype compatibility */\n  Object.defineProperty(prototype, "constructor", { value: constructor, enumerable: true, writable: true, configurable: true });`);
  }
  fs.writeFileSync(filePath, source);
}

const d3FormatDir = path.join(__dirname, "..", "node_modules", "d3-format");
const d3FormatPackage = JSON.parse(fs.readFileSync(path.join(d3FormatDir, "package.json"), "utf8"));
if (d3FormatPackage.version !== "3.1.3") throw new Error(`Expected d3-format 3.1.3, found ${d3FormatPackage.version}`);
const formatPrototypeAssignment = /FormatSpecifier\.prototype\.toString\s*=\s*function\s*\(\)\s*\{([\s\S]*?)\n\};/;
for (const file of ["dist/d3-format.js", "dist/d3-format.mjs"]) {
  const filePath = path.join(d3FormatDir, file);
  let source = fs.readFileSync(filePath, "utf8");
  if (!source.includes("PocketAI frozen Object.prototype compatibility")) {
    const match = source.match(formatPrototypeAssignment);
    if (!match) throw new Error(`d3-format ${file} no longer has the expected FormatSpecifier.toString method`);
    const replacement = `/* PocketAI frozen Object.prototype compatibility */\nObject.defineProperty(FormatSpecifier.prototype, "toString", { value: function() {${match[1]}\n}, enumerable: true, configurable: true, writable: true });`;
    source = source.replace(formatPrototypeAssignment, replacement);
  }
  fs.writeFileSync(filePath, source);
}

// Recharts also bundles these D3 modules inside victory-vendor; patch those
// copies too because Node-based validation and some dependency entry points use them.
const victoryDir = path.join(__dirname, "..", "node_modules", "victory-vendor");
const victoryPackage = JSON.parse(fs.readFileSync(path.join(victoryDir, "package.json"), "utf8"));
if (victoryPackage.version !== "38.1.1") throw new Error(`Expected victory-vendor 38.1.1, found ${victoryPackage.version}`);
const definePath = path.join(victoryDir, "lib-vendor", "d3-color", "src", "define.js");
let defineSource = fs.readFileSync(definePath, "utf8");
if (!defineSource.includes("PocketAI frozen Object.prototype compatibility")) {
  const statement = "prototype.constructor = constructor;";
  if (!defineSource.includes(statement)) throw new Error("victory-vendor d3-color constructor assignment was not found");
  defineSource = defineSource.replace(statement, `/* PocketAI frozen Object.prototype compatibility */\n  Object.defineProperty(prototype, "constructor", { value: constructor, enumerable: true, writable: true, configurable: true });`);
}
fs.writeFileSync(definePath, defineSource);

const specifierPath = path.join(victoryDir, "lib-vendor", "d3-format", "src", "formatSpecifier.js");
let specifierSource = fs.readFileSync(specifierPath, "utf8");
if (!specifierSource.includes("PocketAI frozen Object.prototype compatibility")) {
  const match = specifierSource.match(formatPrototypeAssignment);
  if (!match) throw new Error("victory-vendor d3-format FormatSpecifier.toString method was not found");
  const replacement = `/* PocketAI frozen Object.prototype compatibility */\nObject.defineProperty(FormatSpecifier.prototype, "toString", { value: function() {${match[1]}\n}, enumerable: true, configurable: true, writable: true });`;
  specifierSource = specifierSource.replace(formatPrototypeAssignment, replacement);
}
fs.writeFileSync(specifierPath, specifierSource);

// Exercise both dependency entry points under the same freeze Tauri applies.
(async () => {
  Object.freeze(Object.prototype);
  const Decimal = require("decimal.js-light");
  const sample = new Decimal("12.5");
  if (sample.valueOf() !== "12.5" || sample.toJSON() !== "12.5") {
    throw new Error("decimal.js-light prototype compatibility check failed");
  }
  const d3Color = await import("d3-color");
  if (d3Color.rgb(12, 34, 56).toString() !== "rgb(12, 34, 56)") {
    throw new Error("d3-color prototype compatibility check failed");
  }
  await import("recharts");
  console.log("Patched and verified Recharts' decimal.js-light, d3-color, and d3-format with Object.prototype frozen.");
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
