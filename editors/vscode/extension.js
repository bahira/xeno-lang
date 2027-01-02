"use strict";

const cp = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");
const { fileURLToPath } = require("url");

let client = null;

function _stopClient() {
  if (!client) {
    return undefined;
  }
  const active = client;
  client = null;
  return active.stop();
}

function _activeXlFile(vscode) {
  const editor = vscode.window && vscode.window.activeTextEditor;
  if (!editor || !editor.document || !editor.document.uri) {
    return null;
  }
  const fsPath = editor.document.uri.fsPath;
  if (!fsPath || !fsPath.endsWith(".xl")) {
    return null;
  }
  return fsPath;
}

function _resolveTargetFile(vscode, targetUri) {
  if (typeof targetUri === "string" && targetUri.startsWith("file://")) {
    try {
      const fsPath = fileURLToPath(targetUri);
      if (fsPath && fsPath.endsWith(".xl")) {
        return fsPath;
      }
    } catch (_err) {
      return null;
    }
    return null;
  }
  if (targetUri && typeof targetUri.fsPath === "string") {
    return targetUri.fsPath.endsWith(".xl") ? targetUri.fsPath : null;
  }
  return _activeXlFile(vscode);
}

function _runXlc(vscode, out, compilerCmd, args, label, onSuccess) {
  out.clear();
  out.show(true);
  out.appendLine(`> ${compilerCmd} ${args.join(" ")}`);
  cp.execFile(compilerCmd, args, { encoding: "utf8" }, (err, stdout, stderr) => {
    if (stdout) {
      out.append(stdout);
    }
    if (stderr) {
      out.append(stderr);
    }
    if (err) {
      const msg = `${label} failed: ${err.message}`;
      out.appendLine(msg);
      if (vscode.window.showErrorMessage) {
        vscode.window.showErrorMessage(msg);
      }
      return;
    }
    if (typeof onSuccess === "function") {
      onSuccess();
    }
  });
}

function _registerCommands(vscode, context, out) {
  if (!vscode.commands || typeof vscode.commands.registerCommand !== "function") {
    return;
  }
  const getCompiler = () =>
    vscode.workspace.getConfiguration("xl.compiler").get("command", "xlc");

  const withFile = (label, handler) => {
    const file = _activeXlFile(vscode);
    if (!file) {
      if (vscode.window.showWarningMessage) {
        vscode.window.showWarningMessage(`${label}: open an .xl file first.`);
      }
      return;
    }
    handler(getCompiler(), file);
  };

  const withTarget = (label, targetUri, handler) => {
    const file = _resolveTargetFile(vscode, targetUri);
    if (!file) {
      if (vscode.window.showWarningMessage) {
        vscode.window.showWarningMessage(`${label}: open an .xl file first.`);
      }
      return;
    }
    handler(getCompiler(), file);
  };

  context.subscriptions.push(
    vscode.commands.registerCommand("xl.check", () =>
      withFile("XL Check", (cc, file) =>
        _runXlc(vscode, out, cc, ["check", file], "XL Check")
      )
    ),
    vscode.commands.registerCommand("xl.build", () =>
      withFile("XL Build", (cc, file) => {
        const outDir = path.join(path.dirname(file), "xl_out");
        _runXlc(vscode, out, cc, ["build", file, "-o", outDir, "--target", "c"], "XL Build");
      })
    ),
    vscode.commands.registerCommand("xl.run", () =>
      withFile("XL Run", (cc, file) =>
        _runXlc(vscode, out, cc, ["run", file], "XL Run")
      )
    ),
    vscode.commands.registerCommand("xl.test", () =>
      withFile("XL Test", (cc, file) =>
        _runXlc(vscode, out, cc, [file, "--check-props"], "XL Test")
      )
    ),
    vscode.commands.registerCommand("xl.facts", () =>
      withFile("XL Facts", (cc, file) => {
        const tmpFile = path.join(os.tmpdir(), `xl-facts-${process.pid}-${Date.now()}.json`);
        _runXlc(vscode, out, cc, [file, "--facts", tmpFile], "XL Facts", () => {
          try {
            out.appendLine(fs.readFileSync(tmpFile, "utf8"));
          } catch (readErr) {
            out.appendLine(`Failed to read facts report: ${readErr.message}`);
          } finally {
            try {
              fs.unlinkSync(tmpFile);
            } catch (_ignore) {
              // ignore cleanup error
            }
          }
        });
      })
    ),
    vscode.commands.registerCommand("xl.fmt", (targetUri) =>
      withTarget("XL Format", targetUri, (cc, file) =>
        _runXlc(vscode, out, cc, ["fmt", "-w", file], "XL Format")
      )
    ),
    vscode.commands.registerCommand("xl.bench", (targetUri, fnName) =>
      withTarget("XL Bench", targetUri, (cc, file) => {
        const benchArgs = ["bench", file];
        if (typeof fnName === "string" && fnName.length > 0) {
          benchArgs.push("--fn", fnName);
        }
        _runXlc(vscode, out, cc, benchArgs, "XL Bench");
      })
    )
  );
}

function activate(context) {
  let vscode;
  try {
    vscode = require("vscode");
  } catch (_err) {
    return undefined;
  }

  const out = vscode.window.createOutputChannel("XL Language Server");
  context.subscriptions.push(out);
  _registerCommands(vscode, context, out);

  const lspConfig = vscode.workspace.getConfiguration("xl.lsp");
  const enabled = lspConfig.get("enabled", true);
  if (!enabled) {
    out.appendLine("xl-lsp disabled via xl.lsp.enabled.");
    return undefined;
  }

  const cmd = lspConfig.get("command", "xl-lsp");
  const args = lspConfig.get("args", []);
  const trace = lspConfig.get("trace.server", "off");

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
      outputChannel: out,
      traceOutputChannel: trace !== "off" ? out : undefined,
    };
    client = new clientMod.LanguageClient(
      "xl-lsp",
      "XL Language Server",
      serverOptions,
      clientOptions
    );
    context.subscriptions.push({
      dispose: () => _stopClient(),
    });
    return Promise.resolve(client.start()).catch((err) => {
      const msg = `Failed to start xl-lsp (${cmd}): ${err && err.message ? err.message : err}`;
      out.appendLine(msg);
      if (vscode.window.showErrorMessage) {
        vscode.window.showErrorMessage(msg);
      }
      client = null;
    });
  }

  // Minimal fallback check: verify xl-lsp binary is reachable without external deps.
  const probe = cp.spawnSync(cmd, ["--help"], { encoding: "utf8" });
  if (probe.error) {
    out.appendLine(
      `xl-lsp not found (${cmd}). Install xl-lang: pip install xl-lang`
    );
  } else if (probe.status !== 0) {
    out.appendLine(
      `xl-lsp --help exited with status ${probe.status}. Check xl.lsp.command.`
    );
  } else {
    out.appendLine(
      "xl-lsp detected. Install vscode-languageclient to enable full LSP transport."
    );
  }
  return undefined;
}

function deactivate() {
  return _stopClient();
}

module.exports = { activate, deactivate };
