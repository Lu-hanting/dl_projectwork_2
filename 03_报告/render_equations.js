"use strict";

const fs = require("fs");
const path = require("path");
const sharp = require("sharp");
const { mathjax } = require("mathjax-full/js/mathjax.js");
const { TeX } = require("mathjax-full/js/input/tex.js");
const { SVG } = require("mathjax-full/js/output/svg.js");
const { liteAdaptor } = require("mathjax-full/js/adaptors/liteAdaptor.js");
const { RegisterHTMLHandler } = require("mathjax-full/js/handlers/html.js");
const { AllPackages } = require("mathjax-full/js/input/tex/AllPackages.js");

const outDir = process.argv[2];
if (!outDir) throw new Error("Usage: node render_equations.js <output-dir>");
fs.mkdirSync(outDir, { recursive: true });

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const tex = new TeX({ packages: AllPackages });
const svgOutput = new SVG({ fontCache: "local" });
const document = mathjax.document("", { InputJax: tex, OutputJax: svgOutput });

function toSvg(latex) {
  const html = adaptor.outerHTML(document.convert(latex, { display: true }));
  const start = html.indexOf("<svg");
  const end = html.indexOf("</svg>");
  let svg = start >= 0 && end >= 0 ? html.slice(start, end + 6) : html;
  svg = svg.replace(/<\?xml[^>]*>/g, "");
  if (!/xmlns="http:\/\/www\.w3\.org\/2000\/svg"/.test(svg)) {
    svg = svg.replace(/<svg /, '<svg xmlns="http://www.w3.org/2000/svg" ');
  }
  svg = svg.replace(/(width|height)="([0-9.]+)(ex|em)"/g, (_m, attr, num) => {
    const px = Math.round(parseFloat(num) * 9.5);
    return `${attr}="${px}px"`;
  });
  return svg.replace(/currentColor/g, "#000000");
}

const equations = {
  "eq_detection.png": String.raw`\hat{\mathcal{Y}}=f_{\theta}(I),\qquad \hat{\mathcal{Y}}=\{(\hat b_i,\hat c_i,\hat s_i)\}_{i=1}^{N}`,
  "eq_iou.png": String.raw`\operatorname{IoU}(B_p,B_g)=\frac{|B_p\cap B_g|}{|B_p\cup B_g|}`,
  "eq_pr.png": String.raw`\operatorname{Precision}=\frac{TP}{TP+FP},\qquad \operatorname{Recall}=\frac{TP}{TP+FN}`,
  "eq_mr.png": String.raw`\operatorname{MR}^{-2}=\exp\!\left(\frac{1}{9}\sum_{k=1}^{9}\log m(f_k)\right),\quad f_k\in[10^{-2},10^{0}]`,
  "eq_dfl.png": String.raw`\hat d=\sum_{j=0}^{K}p_j\,j,\qquad \sum_{j=0}^{K}p_j=1`
};

(async () => {
  for (const [name, latex] of Object.entries(equations)) {
    const svg = Buffer.from(toSvg(latex));
    await sharp(svg, { density: 300 })
      .png()
      .toFile(path.join(outDir, name));
  }
})();
