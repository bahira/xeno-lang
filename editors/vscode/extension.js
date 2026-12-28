"use strict";

const cp = require("child_process");

let clientProcess = null;

function activate(context) {
  let vscode;
  try {
    vscode = require("vscode");
  } catch (_err) {
    return;
  }

  const config = vscode.workspace.getConfiguration("xl.lsp");
  const cmd = config.get("command", "xl-lsp");
  const args = config.get("args", []);

  let clientMod = null;
  try {
    clientMod = require("vscode-languageclient/node");
  } catch (_err) {
    clientMod = null;
  }

  if (clientMod && clientMod.LanguageClient) {
    const serverOptions = { command: cmd, args };
    const clientOptions = {
      documentSelector: [{ scheme: "file", language: "xl" }],
    };
    const client = new clientMod.LanguageClient(
      "xl-lsp",
      "XL Language Server",
      serverOptions,
      clientOptions
    );
    client.start();
    context.subscriptions.push(client);
    return;
  }

  // Minimal fallback check: verify xl-lsp binary is reachable without external deps.
  const out = vscode.window.createOutputChannel("XL Language Server");
  const probe = cp.spawnSync(cmd, ["--help"], { encoding: "utf8" });
  if (probe.error) {
    out.appendLine(
      `xl-lsp not found (${cmd}). Install xl-lang: pip install xl-lang`
    );
  } else {
    out.appendLine(
      "xl-lsp detected. Install vscode-languageclient to enable full LSP transport."
    );
  }
  context.subscriptions.push(out);
}

function deactivate() {
  if (clientProcess) {
    clientProcess.kill();
    clientProcess = null;
  }
}

module.exports = { activate, deactivate };
