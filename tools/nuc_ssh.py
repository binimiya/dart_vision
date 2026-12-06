#!/usr/bin/env python3
"""SSH 终端：自动找到 NoMachine 小电脑（NUC）当前 IP 并打开交互终端。

用法:
    py tools\\nuc_ssh.py                打开远程交互终端（自动进入 ~/dart_vision）
    py tools\\nuc_ssh.py --cmd ls -la    执行一条远程命令
    py tools\\nuc_ssh.py --dir ~          登录后进入指定目录
    py tools\\nuc_ssh.py --list          只探测地址，不连接
    py tools\\nuc_ssh.py --setup-key     安装本机公钥（只需输一次密码，之后免密）
"""

import argparse
import concurrent.futures
import json
import os
import shutil
import socket
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT, "tools", "nuc_ssh.json")
DEFAULTS = {"host": "auto", "user": "rcs", "port": 22}

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

NOMACHINE_DIRS = [
    os.path.join(os.path.expanduser("~"), "NoMachine"),
    os.path.join(os.path.expanduser("~"), "Documents", "NoMachine", "config"),
    r"C:\ProgramData\NoMachineClient\Connections",
]

SSH_OPTS = [
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=3",
    "-o", "StrictHostKeyChecking=accept-new",
    "-o", "ConnectTimeout=5",
]


def load_config():
    cfg = dict(DEFAULTS)
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            cfg.update(json.load(f))
    except (OSError, ValueError):
        pass
    return cfg


def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except OSError:
        pass


def port_open(ip, port, timeout=0.6):
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except OSError:
        return False


def ssh_banner(ip, port=22, timeout=1.0):
    try:
        with socket.create_connection((ip, port), timeout=timeout) as s:
            s.settimeout(timeout)
            return s.recv(120).decode("utf-8", "replace").strip()
    except OSError:
        return ""


def nomachine_hosts():
    hosts = []
    for path in NOMACHINE_DIRS:
        if os.path.isdir(path):
            files = [os.path.join(path, n) for n in os.listdir(path) if n.lower().endswith(".nxs")]
        elif os.path.isfile(path):
            files = [path]
        else:
            continue
        for fn in files:
            try:
                with open(fn, encoding="utf-8", errors="replace") as f:
                    text = f.read()
            except OSError:
                continue
            for line in text.splitlines():
                if 'key="Server host"' in line and 'value="' in line:
                    host = line.split('value="', 1)[1].split('"', 1)[0]
                    if host and host not in hosts:
                        hosts.append(host)
    return hosts


def local_ipv4s():
    ips = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return {ip for ip in ips if not ip.startswith("127.")}


def subnets():
    nets = {ip.rsplit(".", 1)[0] for ip in local_ipv4s()}
    nets.add("192.168.10")  # NoMachine 配置里 NUC 直连网口所在网段
    return sorted(nets)


def host_score(host, port, banner):
    score = 10 if "ubuntu" in banner.lower() else 0
    if port_open(host, 4000, 0.5):  # NoMachine 服务端口
        score += 20
    return score


def scan_subnets(port):
    ips = [f"{net}.{i}" for net in subnets() for i in range(1, 255)]

    def probe(ip):
        banner = ssh_banner(ip, port, 0.35)
        return (ip, banner) if banner else None

    found = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=128) as ex:
        for res in ex.map(probe, ips):
            if res:
                found.append(res)
    return found


def discover(preferred, port, verbose=True):
    candidates = []
    if preferred and preferred != "auto":
        candidates.append(preferred)
    for host in nomachine_hosts():
        if host not in candidates:
            candidates.append(host)

    alive = []
    for host in candidates:
        banner = ssh_banner(host, port)
        if banner:
            alive.append((host, banner))

    if not alive:
        if verbose:
            print("已知地址不可达，正在扫描局域网 ...")
        alive = scan_subnets(port)

    if not alive:
        print("未找到开启 SSH 的主机。请确认 NUC 已开机、与本机同网段，或用 --host 指定地址。")
        return None

    best = max(alive, key=lambda item: host_score(item[0], port, item[1]))
    if verbose:
        if len(alive) > 1:
            print("候选主机: " + ", ".join(h for h, _ in alive))
        print(f"使用主机 {best[0]}（{best[1]}）")
    return best[0]


def ssh_exe():
    exe = shutil.which("ssh")
    if exe:
        return exe
    fallback = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "OpenSSH", "ssh.exe")
    return fallback if os.path.exists(fallback) else "ssh"


def run_ssh(cfg, host, extra_args):
    target = f"{cfg['user']}@{host}"
    cmd = [ssh_exe(), "-p", str(cfg["port"])] + SSH_OPTS + [target] + extra_args
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 130


def setup_key(cfg, host):
    key = os.path.join(os.path.expanduser("~"), ".ssh", "id_ed25519")
    if not os.path.exists(key):
        os.makedirs(os.path.dirname(key), exist_ok=True)
        keygen = shutil.which("ssh-keygen") or os.path.join(
            os.environ.get("SystemRoot", r"C:\Windows"), "System32", "OpenSSH", "ssh-keygen.exe")
        subprocess.check_call([keygen, "-t", "ed25519", "-N", "", "-f", key])
    with open(key + ".pub", encoding="utf-8") as f:
        pub = f.read().strip()
    remote = (
        "mkdir -p ~/.ssh && chmod 700 ~/.ssh && "
        f"(grep -qxF '{pub}' ~/.ssh/authorized_keys 2>/dev/null || echo '{pub}' >> ~/.ssh/authorized_keys) && "
        "chmod 600 ~/.ssh/authorized_keys && echo KEY_INSTALLED"
    )
    print("首次需要输入一次密码，用来安装公钥 ...")
    rc = run_ssh(cfg, host, [remote])
    print("公钥安装完成，之后登录不再需要密码。" if rc == 0 else "公钥安装失败。")
    return rc


def main():
    ap = argparse.ArgumentParser(description="SSH 连接 NoMachine 小电脑（NUC）")
    ap.add_argument("--host", help="指定 IP，跳过自动发现")
    ap.add_argument("--user", help=f"远程用户名（默认 {DEFAULTS['user']}）")
    ap.add_argument("--port", type=int, help="SSH 端口（默认 22）")
    ap.add_argument("--cmd", nargs=argparse.REMAINDER, help="只执行一条远程命令，不进入交互终端")
    ap.add_argument("--dir", help="登录后进入的远程目录（默认 ~/dart_vision，不存在则留在主目录）")
    ap.add_argument("--list", action="store_true", help="只探测主机，不连接")
    ap.add_argument("--setup-key", action="store_true", help="安装公钥实现免密登录")
    args = ap.parse_args()

    cfg = load_config()
    if args.user:
        cfg["user"] = args.user
    if args.port:
        cfg["port"] = args.port

    host = args.host or discover(cfg["host"], cfg["port"], verbose=not args.list)
    if not host:
        return 1

    if args.host:
        cfg["host"] = args.host
    elif cfg["host"] != host:
        cfg["host"] = host
        save_config(cfg)

    if args.list:
        print("SSH 可用: %s@%s:%d" % (cfg["user"], host, cfg["port"]))
        return 0

    if args.setup_key:
        return setup_key(cfg, host)

    if args.cmd:
        return run_ssh(cfg, host, [" ".join(args.cmd)])

    remote_dir = args.dir or "~/dart_vision"
    remote_cmd = 'cd "%s" 2>/dev/null || cd ~; exec "$SHELL" -l' % remote_dir
    print("正在打开远程终端（cd %s），输入 exit 或按 Ctrl+D 退出。" % remote_dir)
    return run_ssh(cfg, host, ["-t", remote_cmd])


if __name__ == "__main__":
    sys.exit(main())
