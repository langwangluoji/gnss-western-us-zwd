@echo off
setlocal
cd /d "%~dp0"
set "REPORT=%TEMP%\gnss_tongji_inventory_%RANDOM%.txt"
ssh.exe -T -o StrictHostKeyChecking=yes -o ForwardAgent=no -p 10022 u23114@logini.tongji.edu.cn "set -eu; root=/share/home/u23114/tj23114/packages/dachuang_ztd/ZhouSiyu_DF_GAN_20261117; cd -- $root; test $(pwd -P) = $root; pwd -P; ls -lad .; ls -la .; for d in runs results; do if test -d $d; then test $(realpath $d) = $root/$d; ls -la $d; fi; done; squeue --me -h -o '%%i %%Z' | grep -F $root || true" > "%REPORT%"
if errorlevel 1 (
 echo Inventory failed. No remote files changed.
) else (
 type "%REPORT%"
 echo Saved to "%REPORT%"
)
pause
