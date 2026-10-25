import { build } from 'esbuild';
import { cp, mkdir } from 'node:fs/promises';

await build({
  entryPoints: ['web/render-src.js'],
  bundle: true,
  minify: true,
  format: 'iife',
  target: 'es2020',
  legalComments: 'linked',
  outfile: 'web/render.bundle.js',
});
await build({
  entryPoints: ['web/mermaid-src.js'],
  bundle: true,
  minify: true,
  format: 'iife',
  target: 'es2020',
  legalComments: 'linked',
  outfile: 'web/mermaid.bundle.js',
});
await mkdir('web/vendor/katex', { recursive: true });
await cp('node_modules/katex/dist/katex.min.css', 'web/vendor/katex/katex.min.css');
await cp('node_modules/katex/dist/fonts', 'web/vendor/katex/fonts', { recursive: true });
await mkdir('web/vendor/licenses', { recursive: true });
for (const name of ['katex', 'markdown-it', 'mermaid']) {
  await cp(`node_modules/${name}/LICENSE`, `web/vendor/licenses/${name}.txt`);
}
