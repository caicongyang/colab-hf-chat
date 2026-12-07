#!/usr/bin/env node
'use strict';

const { spawn, spawnSync } = require('node:child_process');
const { existsSync } = require('node:fs');
const { homedir } = require('node:os');
const { join } = require('node:path');

const args = process.argv.slice(2);
if (args.includes('--postinstall')) {
  if (['linux', 'darwin'].includes(process.platform)) {
    const extraPath = [
      join(homedir(), '.local', 'bin'),
      '/opt/homebrew/bin',
      '/usr/local/bin',
    ].join(':');
    const env = { ...process.env, PATH: `${process.env.PATH || ''}:${extraPath}` };
    const uvBin = [
      join(homedir(), '.local', 'bin', 'uv'),
      '/opt/homebrew/bin/uv',
      '/usr/local/bin/uv',
      'uv',
    ].find((p) => p === 'uv' || existsSync(p));
    const check = spawnSync(uvBin, ['--version'], { env, stdio: 'ignore', timeout: 5000 });
    if (check.status === 0) {
      spawnSync(uvBin, ['tool', 'install', '-U', 'google-colab-cli'], {
        env,
        stdio: 'inherit',
        timeout: 90000,
      });
    }
  }
  process.exit(0);
}
if (args.includes('--help') || args.includes('-h')) {
  console.log('colab-hf-chat [usage]\n\n默认在 Colab L4 上通过 Strata 启动 SC117 Qwen4-35B-A3B（UD-IQ4_XS，可选官方原版）。\n使用 usage 查询剩余 CU。');
  process.exit(0);
}
if (args.length > 1 || (args.length === 1 && args[0] !== 'usage')) {
  console.error('用法: colab-hf-chat [usage]');
  process.exit(2);
}

const windows = process.platform === 'win32';
if (!windows && !['linux', 'darwin'].includes(process.platform)) {
  console.error('支持 Linux、macOS，以及安装了 WSL 的 Windows。');
  process.exit(1);
}
let script = join(__dirname, 'wizard.sh');
if (windows) {
  const result = spawnSync('wsl.exe', ['--exec', 'wslpath', '-a', script], {
    encoding: 'utf8',
    windowsHide: true,
  });
  if (result.error || result.status !== 0 || !result.stdout.trim().startsWith('/')) {
    console.error('请先运行 wsl --install，并打开 Linux 发行版完成初始化。');
    if (result.stderr) console.error(result.stderr.trim());
    process.exit(1);
  }
  script = result.stdout.trim();
}
const env = { ...process.env };
if (windows) {
  const forwarded = ['COLAB_HF_MAX_MODEL_LEN', 'COLAB_HF_BACKEND', 'HF_TOKEN', 'HF_ENDPOINT']
    .filter((name) => env[name]).map((name) => name + '/u');
  if (forwarded.length) env.WSLENV = [env.WSLENV, ...forwarded].filter(Boolean).join(':');
}
const child = windows
  ? spawn('wsl.exe', ['--exec', 'bash', script, ...args], { stdio: 'inherit', env })
  : spawn('bash', [script, ...args], { stdio: 'inherit' });

for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) {
  process.once(signal, () => {
    if (!windows) child.kill(signal);
  });
}
child.once('error', (error) => {
  console.error(error.message);
  process.exitCode = 1;
});
child.once('exit', (code, signal) => {
  const signalExit = { SIGINT: 130, SIGTERM: 143, SIGHUP: 129 };
  process.exitCode = code ?? signalExit[signal] ?? 1;
});
