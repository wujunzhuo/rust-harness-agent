# Vendored front-end dependencies

These files are committed so the demo page works offline with no build step.

## markdown-it 14.1.0

- Upstream: <https://github.com/markdown-it/markdown-it>
- File: `markdown-it.min.js` (official UMD build; exposes `window.markdownit`)
- Source: <https://cdn.jsdelivr.net/npm/markdown-it@14.1.0/dist/markdown-it.min.js>
- License: MIT, see `markdown-it.LICENSE`

The page uses `html: false`, so raw HTML in model output is escaped, and
markdown-it's default link validation rejects `javascript:` URLs.
