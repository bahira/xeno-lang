# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 1.4.x | yes |
| 1.3.x | no |
| 1.2.x | no |
| 1.1.x | no |
| 1.0.x | no |

Security fixes are developed against the latest 1.4.x release (`1.4.2`). Users should
upgrade before reporting issues against older releases.

## Trust boundary

XL is a compiler, not a sandbox:

- xlc.py reads .xl sources and emits C99. It does not execute user code.
- The emitted C is then compiled with gcc and, in the tests and benchmark,
  executed as native processes with the user's privileges. Generated code can
  read and write memory the C program is given; do not compile untrusted XL and
  run the result on a machine you care about without an OS-level sandbox.
- The compiler opens the input file and any files it imports (import name
  resolves next to the importing file) plus the output path you pass. It makes
  no network access.
- lib/xpv4py.py and lib/xenopy.py compile XL to a shared library with gcc
  and load it through ctypes; the same boundary applies.

## Reporting a vulnerability

Use the GitHub "Report a vulnerability" flow on
https://github.com/bahira/xeno-lang/security/advisories (private advisory).
Please include the XL source, the exact command, the compiler version
(xlc --version) and the platform. A crash of the compiler on malformed
input (the Python process raising a traceback instead of an XLError) is a
bug and is in scope; a crash of the generated C program caused by the XL
program's own logic is not.
