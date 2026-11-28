import { build } from "esbuild";
import { mkdir, readFile, writeFile } from "node:fs/promises";

const result = await build({
  entryPoints: ["src/main.js"],
  bundle: true,
  minify: true,
  format: "iife",
  target: "es2020",
  loader: { ".json": "json" },
  write: false,
  legalComments: "none",
});

const js = result.outputFiles[0].text.replaceAll("</script", "<\\/script");
const css = await readFile("src/style.css", "utf8");
const html = (await readFile("src/index.html", "utf8"))
  .replace("/*__STYLE__*/", () => css)
  .replace("/*__SCRIPT__*/", () => js);

await mkdir("dist", { recursive: true });
await writeFile("dist/index.html", html);
console.log(`dist/index.html  ${(html.length / 1e6).toFixed(2)} MB`);
