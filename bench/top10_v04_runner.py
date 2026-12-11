#!/usr/bin/env python3
import os, shutil, subprocess, sys, tempfile

def main():
    cc = shutil.which('gcc') or shutil.which('clang')
    if not cc:
        print('SKIP: no C compiler found on runner')
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        out_bin = os.path.join(tmp, 'test_v04')
        flags = [cc, '-O3', '-std=c99', '-Wall', '-Wextra', 'tests/test_v04_xeno_xpv4.c', '-lm', '-o', out_bin]
        if os.environ.get('XENO_AVX2') == '1':
            flags.insert(2, '-mavx2')
            flags.insert(3, '-mfma')
        subprocess.run(flags, check=True)
        res = subprocess.run([out_bin], check=True, capture_output=True, text=True)
        print(res.stdout.strip())
    return 0

if __name__ == '__main__':
    sys.exit(main())
