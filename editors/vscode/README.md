# XL (Xeno-AI Language) for VS Code

Scaffold extension providing TextMate syntax highlighting for `.xl` (XL v2.0.0 keywords, attributes, dynamic views, and Algebraic Jewels builtins) and `xl-lsp` v3 integration.

## Prerequisites

```bash
pip install xl-lang
xl-lsp --version # or verify `which xl-lsp`
```

## Packaging / Local Install

```bash
cd editors/vscode
npm install vscode-languageclient
npx @vscode/vsce package
code --install-extension xl-lang-2.0.0.vsix
```

Configure `xl.lsp.command` in VS Code settings if `xl-lsp` is inside a virtual environment.

License: MIT.
