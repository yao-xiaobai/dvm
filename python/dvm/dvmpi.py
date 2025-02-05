#!/usr/bin/env python3

# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

#
# Copyright (c) 2022 Shumpei Shiina
# Released under the MIT License.
#

import os
import sys
import subprocess
import base64
import pickle
import socket
import secrets
import select
import array
import fcntl
import termios
import signal
import tty
import pty
import threading
import time
import shutil
from ._dvm_py import Kernel

tmux_cmd = "tmux"
RANK_ID = "RANK_ID"
RANK_SIZE = "RANK_SIZE"
DVM_SHMID = "DVM_SHMID"

# Utils
# =============================================================================


def show_usage_and_exit():
    print("Usage: dvmpi -n [RANK_SIZE] -- [COMMANDS]...")
    print("")
    print("Delimiter '--' is required between options and commands.")
    exit(1)


def show_error(msg):
    print("error")
    print("\x1b[31m" + "Error: " + msg + "\x1b[39m")


def parse_args(args):
    delim = "--"
    this_cmd = args[0]

    try:
        index = args.index(delim)
    except ValueError:
        show_error("Delimiter '--' is required for commands.")
        show_usage_and_exit()

    if index != 3:
        show_error("Delimiter '--' is supposed to be 4th arg")
        show_usage_and_exit()

    rank_size = int(args[2])
    commands = args[index + 1 :]

    if len(commands) == 0:
        show_error("No commands were specified after '--'.")
        show_usage_and_exit()

    return (this_cmd, rank_size, commands)


def check_tmux_installed():
    if shutil.which(tmux_cmd) is None:
        show_error(f"Please install '{tmux_cmd}' command.")
        show_usage_and_exit()


def serialize(obj):
    return base64.b64encode(pickle.dumps(obj)).decode()


def deserialize(obj_str):
    return pickle.loads(base64.b64decode(obj_str.encode()))


def get_rank_id():
    rank = os.environ.get(RANK_ID)
    if rank:
        return int(rank)
    show_error("Could not get an rank id from environment variables.")
    exit(1)


def get_rank_size():
    size = os.environ.get(RANK_SIZE)
    if size:
        return int(size)
    show_error("Could not get an rank size from environment variables.")
    exit(1)


def get_ip_addresses():
    try:
        # The --all-ip-addresses option may not be available
        return (
            subprocess.run(
                ["hostname", "--all-ip-addresses"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                encoding="utf-8",
                check=True,
            )
            .stdout.strip()
            .split()
        )
    except subprocess.CalledProcessError:
        # Fallback to the `ip a` command
        result = subprocess.run(
            ["ip", "-br", "addr", "show"],
            stdout=subprocess.PIPE,
            encoding="utf-8",
            check=True,
        ).stdout.strip()
        ip_addrs = []
        for row in result.split("\n"):
            columns = row.split()
            if len(columns) >= 3:
                ip_addr = columns[2].split("/")[0]
                if ip_addr:
                    ip_addrs.append(ip_addr)
        return ip_addrs


# Tmux related
# =============================================================================


def is_inside_tmux():
    return "TMUX" in os.environ


def tmux_new_session(socket_name, commands):
    subprocess.run([tmux_cmd, "-L", socket_name, "new-session"] + commands)


def tmux_new_window():
    return (
        subprocess.run(
            [tmux_cmd, "new-window", "-P", "-F", "#{pane_id} #{window_id}"],
            stdout=subprocess.PIPE,
            encoding="utf-8",
            check=True,
        )
        .stdout.strip()
        .split()
    )


def tmux_set_window_option(window_id, options):
    subprocess.run(
        [tmux_cmd, "set-window-option", "-t", window_id] + options,
        stdout=subprocess.DEVNULL,
        check=True,
    )


def tmux_split_window(window_id, commands):
    return subprocess.run(
        [tmux_cmd, "split-window", "-P", "-F", "#{pane_id}", "-t", window_id]
        + commands,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        check=True,
    ).stdout.strip()


def tmux_select_layout(pane_id, layout):
    subprocess.run(
        [tmux_cmd, "select-layout", "-t", pane_id, layout],
        stdout=subprocess.DEVNULL,
        check=True,
    )


def tmux_kill_pane(pane_id):
    subprocess.run(
        [tmux_cmd, "kill-pane", "-t", pane_id], stdout=subprocess.DEVNULL, check=True
    )


# Socket related
# =============================================================================


def is_host_connectable(host, port, timeout=0.3):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        try:
            return s.connect_ex((host, port)) == 0
        except TimeoutError:
            return False
        except socket.gaierror:
            return False


def recv_exact(s, n):
    n_left = n
    bs = []
    while n_left > 0:
        b = s.recv(n_left)
        if len(b) == 0:
            raise EOFError
        n_left -= len(b)
        bs.append(b)
    return b"".join(bs)


def send_int(s, v):
    s.sendall(v.to_bytes(8, "big"))


def recv_int(s):
    return int.from_bytes(recv_exact(s, 8), "big")


def send_with_size(s, msg):
    send_int(s, len(msg))
    s.sendall(msg)


def recv_with_size(s):
    n = recv_int(s)
    return recv_exact(s, n)


def accept_with_token(sock, token):
    while True:
        conn, _ = sock.accept()
        try:
            token_received = recv_exact(conn, len(token.encode())).decode()
        except:
            conn.close()
        else:
            if token_received == token:
                return conn
            else:
                conn.close()


def establish_connection_on_parent(on_listen_hook):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("", 0))
        s.listen()
        (_, port) = s.getsockname()
        token = secrets.token_hex()
        # pass out the port and token
        # token is used as a key for identification
        on_listen_hook(port, token)
        conns = dict()
        rank_size = 0
        while rank_size == 0 or len(conns) < rank_size:
            conn = accept_with_token(s, token)
            mpi_rank = recv_int(conn)
            rank_size = recv_int(conn)
            conns[mpi_rank] = conn
        return conns


def establish_connection_to_parent(host, port, token, rank, size):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((host, port))
    s.sendall(token.encode())
    send_int(s, rank)
    send_int(s, size)
    return s


# Reverse shell
# =============================================================================


def proxy_fds(in_fds, out_fds):
    while True:
        rlist, _, _ = select.select(in_fds, [], [])
        for in_fd, out_fd in zip(in_fds, out_fds):
            if in_fd in rlist:
                try:
                    data = os.read(in_fd, 1024)
                except:
                    data = b""
                if data:
                    while data:
                        n = os.write(out_fd, data)
                        data = data[n:]
                else:
                    return


def get_terminal_size(fd):
    ts = array.array("h", [0] * 4)
    fcntl.ioctl(fd, termios.TIOCGWINSZ, ts, 1)
    return ts


def set_terminal_size(fd, ts):
    fcntl.ioctl(fd, termios.TIOCSWINSZ, ts, 0)


def get_stable_terminal_size(fd):
    prev_ts = get_terminal_size(fd)
    while True:
        time.sleep(0.2)
        ts = get_terminal_size(fd)
        if ts == prev_ts:
            return ts
        else:
            prev_ts = ts


def send_terminal_size(s, ts):
    s.sendall(ts.tobytes())


def recv_termsize(s):
    ts = array.array("h")
    try:
        data = recv_exact(s, len(array.array("h", [0] * 4).tobytes()))
    except:
        data = b""
    if data:
        ts.frombytes(data)
        return ts
    else:
        return None


def wait_on_tmux_pane(on_listen_hook):
    """
    tmux child act as a server of reverse shell
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        # this server is created in tmux sub process
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", 0))
        s.listen()
        (_, port) = s.getsockname()
        token = secrets.token_hex()
        on_listen_hook(port, token)

        with accept_with_token(s, token) as conn1:
            send_terminal_size(conn1, get_stable_terminal_size(sys.stdin.fileno()))

            with accept_with_token(s, token) as conn2:

                def send_win_size():
                    nonlocal conn2
                    send_terminal_size(conn2, get_terminal_size(sys.stdin.fileno()))

                signal.signal(signal.SIGWINCH, lambda signum, frame: send_win_size())
                send_win_size()

                try:
                    mode = tty.tcgetattr(sys.stdin.fileno())
                    tty.setraw(sys.stdin.fileno())
                except:
                    reset_tty_mode = False
                else:
                    reset_tty_mode = True

                try:
                    proxy_fds(
                        [conn1.fileno(), sys.stdin.fileno()],
                        [sys.stdout.fileno(), conn1.fileno()],
                    )
                finally:
                    if reset_tty_mode:
                        tty.tcsetattr(sys.stdin.fileno(), tty.TCSAFLUSH, mode)


def launch_reverse_shell(host, port, token, commands):
    def watch_window_size(fd):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect((host, port))
            s.sendall(token.encode())
            while True:
                ts = recv_termsize(s)
                if ts:
                    set_terminal_size(fd, ts)
                else:
                    os.close(fd)
                    return

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect((host, port))
        s.sendall(token.encode())

        ts = recv_termsize(s)

        # create a child, exec command in child.
        pid, fd = pty.fork()
        if pid == 0:
            set_terminal_size(sys.stdin.fileno(), ts)
            os.execlp(commands[0], *commands)

        t = threading.Thread(target=watch_window_size, args=(fd,))
        t.start()

        proxy_fds([s.fileno(), fd], [fd, s.fileno()])
        os.waitpid(pid, 0)


# Main
# ============================================================================


def main():
    child_subcmd = "dvmpi_child"
    tmux_subcmd = "dvmpi_tmux"

    if len(sys.argv) == 1:
        show_usage_and_exit()

    elif sys.argv[1] == child_subcmd:
        # Child process of Kernel::Fork
        args = deserialize(sys.argv[2])
        for host in args["hosts"]:
            if is_host_connectable(host, args["port"]):
                # get rank_id, and connect to server
                with establish_connection_to_parent(
                    host, args["port"], args["token"], get_rank_id(), get_rank_size()
                ) as parent_conn:
                    tmux_args = deserialize(recv_with_size(parent_conn).decode())
                    launch_reverse_shell(
                        host, tmux_args["port"], tmux_args["token"], args["commands"]
                    )
                break

    elif sys.argv[1] == tmux_subcmd:
        # Process on each tmux pane
        args = deserialize(sys.argv[2])

        def notify_parent(port, token):
            # notify tmux process with tmux-subprocess's tmux_args
            with establish_connection_to_parent(
                "127.0.0.1",
                args["port"],
                args["token"],
                args["mpi_rank"],
                args["mpi_size"],
            ) as conn:
                # tmux_args tells how to connect to tmux subprocess server
                tmux_args = dict(port=port, token=token)
                send_with_size(conn, serialize(tmux_args).encode())

        wait_on_tmux_pane(notify_parent)

    else:
        # Top-level process
        check_tmux_installed()

        if not is_inside_tmux():
            show_error("please launch in tmux")
            exit(1)

        (this_cmd, rank_size, commands) = parse_args(sys.argv)

        def fork_child(port, token):
            # nonlocal mpiexec_process
            hosts = ["127.0.0.1"] + get_ip_addresses()
            args = dict(commands=commands, hosts=hosts, port=port, token=token)
            pid = os.fork()
            if pid == 0:
                env = os.environ.copy()
                Kernel.fork(rank_size, False)
                env[RANK_ID] = str(Kernel.rank_id())
                env[RANK_SIZE] = str(rank_size)
                env[DVM_SHMID] = str(Kernel.shmid())
                os.execve(this_cmd, [this_cmd, child_subcmd, serialize(args)], env)

        child_conns = establish_connection_on_parent(fork_child)

        [dummy_pane_id, window_id] = tmux_new_window()
        tmux_set_window_option(window_id, ["synchronize-panes", "on"])
        tmux_set_window_option(window_id, ["remain-on-exit", "on"])

        def create_tmux_panes(port, token):
            for rank, _ in sorted(child_conns.items()):
                args = dict(
                    mpi_rank=rank, mpi_size=len(child_conns), port=port, token=token
                )
                pane_id = tmux_split_window(
                    window_id, [this_cmd, tmux_subcmd, serialize(args)]
                )
                tmux_select_layout(pane_id, "tiled")
                if rank == 0:
                    tmux_kill_pane(dummy_pane_id)

        # extablish another server, used to recive tmux process
        tmux_conns = establish_connection_on_parent(create_tmux_panes)

        for rank, conn in sorted(tmux_conns.items()):
            tmux_msg = recv_with_size(conn)
            send_with_size(child_conns[rank], tmux_msg)

        for conn in child_conns.values():
            conn.close()

        for conn in tmux_conns.values():
            conn.close()


if __name__ == "__main__":
    main()
