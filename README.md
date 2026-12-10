# TinyML-0 workshop website
Static site, no build step or external CDN. Open index.html or run `python -m http.server 8000` here. Publish by copying all files into a GitHub repository root, then Settings → Pages → Deploy from a branch → main / (root). The actual URL depends on the repository. The PDF is the original reference, including QAT; the web curriculum uses PTQ only. The bundled v0.0.4 source code does not include locally trained NPZ files. Browser experiments are illustrative numerical exercises, not actual ESP32 inference. Use the downloaded Python/PlatformIO code for hardware labs.

Version 0.2: locally bundled MathJax 3 SVG renderer (no CDN required). Use a local HTTP server for preview. License in mathjax/LICENSE.
