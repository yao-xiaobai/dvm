/**
 * Copyright 2024 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "socket_channel.h"

#include <vector>
#include <cstring>
#include <iostream>  // for test purpose

#include <securec.h>
#include <stdint.h>
#include <unistd.h>
#include <sys/socket.h>

namespace dvm {
const std::string DEFAULT_SOCKET_IP = "127.0.0.1";
constexpr uint16_t DEFAULT_SOCKET_PORT = 10069;  // TODO: check whether mindspore use this port
const uint16_t MAX_BACK_LOG = 65535;
SocketChannel::SocketChannel(int rank, int rank_size, int communicator_id)
    : rank_(rank), rank_size_(rank_size), communicator_id_(communicator_id) {}

SocketChannel::~SocketChannel() { CloseSocket(); }

bool SocketChannel::CheckErrno(int io_errno) {
  return ((io_errno == EAGAIN) || (io_errno == EWOULDBLOCK) || (io_errno == EINTR));
}

bool SocketChannel::AllGather(const void *send_buf, size_t send_size, void *recv_buf) {
  auto usend_buf = reinterpret_cast<const uint8_t *>(send_buf);
  auto urecv_buf = reinterpret_cast<uint8_t *>(recv_buf);
  if (!is_init_ && !PreProcess()) {
    return false;
  }
  is_init_ = true;
  if (IsServer()) {
    return ServerRecvSend(usend_buf, send_size, urecv_buf);
  } else {
    return ClientSendRecv(usend_buf, send_size, urecv_buf);
  }
}

bool SocketChannel::PreProcess() {
  GetIpAndPort();
  if (IsServer()) {
    client_fds_.resize(rank_size_, -1);
    if (!CreateServerSocket()) {
      return false;
    }
    if (!Listen()) {
      return false;
    }
    if (!Accept()) {
      return false;
    }
  } else {
    if (!CreateClientSocket()) {
      return false;
    }
    if (!Connect()) {
      return false;
    }
  }
  return true;
}

bool SocketChannel::Listen() {
  if (listen(fd_, MAX_BACK_LOG) < 0) {
    return false;
  }

  return true;
}

bool SocketChannel::Accept() {
  struct sockaddr_in client_addr_;
  socklen_t sin_size = sizeof(struct sockaddr_in);

  for (int i = 1; i < rank_size_; ++i) {
    int fd = AcceptConnection(fd_, client_addr_, &sin_size);
    if (fd < 0) {
      return false;
    }

    int rank = 0;
    if (Recv(fd, &rank, sizeof(rank), 0) <= 0) {
      return false;
    }

    if (rank >= rank_size_ || rank <= 0 || client_fds_[rank] >= 0) {
      return false;
    }
    client_fds_[rank] = fd;
  }

  return true;
}

int SocketChannel::AcceptConnection(int fd, sockaddr_in &client_addr, socklen_t *sin_size) {
  int client_fd{0};
  struct sockaddr *client_addt_ptr = reinterpret_cast<struct sockaddr *>(&client_addr);

  do {
    client_fd = accept(fd, client_addt_ptr, sin_size);
    if (client_fd < 0) {
      if (!CheckErrno(errno)) {
        return -1;
      }
      continue;
    }
    break;
  } while (true);

  return client_fd;
}

bool SocketChannel::Connect() {
  struct sockaddr_in addr;
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = inet_addr(ip_.c_str());
  addr.sin_port = htons(port_);

  int sleep_time = 1;
  int max_retry_cnt = 10;
  int retry_cnt = 0;
  bool success = false;
  struct sockaddr *addrPtr = reinterpret_cast<struct sockaddr *>(&addr);
  while (retry_cnt < max_retry_cnt) {
    if (connect(fd_, addrPtr, sizeof(struct sockaddr)) < 0) {
      if (errno == ECONNREFUSED) {
        retry_cnt++;
        sleep(sleep_time);
        continue;
      }
      if (errno != EINTR) {
        break;
      }
      continue;
    }
    success = true;
    break;
  }

  if (!success) {
    return false;
  }

  if (Send(fd_, &rank_, sizeof(rank_), 0) <= 0) {
    return false;
  }

  return true;
}

bool SocketChannel::CreateServerSocket() {
  fd_ = socket(AF_INET, SOCK_STREAM, 0);
  if (fd_ < 0) {
    return false;
  }

  int reuse = 1;
  if (setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(int)) < 0) {
    return false;
  }

  struct sockaddr_in addr;
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = inet_addr(ip_.c_str());
  addr.sin_port = htons(port_);

  struct sockaddr *addr_ptr = reinterpret_cast<struct sockaddr *>(&addr);
  if (bind(fd_, addr_ptr, sizeof(struct sockaddr)) < 0) {
    return false;
  }
  return true;
}

bool SocketChannel::CreateClientSocket() {
  fd_ = socket(AF_INET, SOCK_STREAM, 0);
  if (fd_ < 0) {
    return false;
  }
  return true;
}

void SocketChannel::CloseSocket() {
  if (fd_ >= 0) {
    (void)close(fd_);
    fd_ = -1;
  }
  if (client_fds_.empty()) {
    return;
  }
  for (size_t i = 0; i < client_fds_.size(); i++) {
    if (client_fds_[i] >= 0) {
      (void)close(client_fds_[i]);
      client_fds_[i] = -1;
    }
  }
}

bool SocketChannel::IsServer() { return rank_ == 0; }

void SocketChannel::GetIpAndPort() {
  ip_ = DEFAULT_SOCKET_IP;
  port_ = DEFAULT_SOCKET_PORT + communicator_id_;
}

int SocketChannel::Send(int fd, const void *send_buf, size_t send_size, int flag) {
  do {
    auto ret = send(fd, send_buf, send_size, flag);
    if (ret < 0) {
      if (CheckErrno(errno)) {
        continue;
      }
    }
    return ret;
  } while (true);
}

int SocketChannel::Recv(int fd, void *recv_buf, size_t recv_size, int flag) {
  do {
    auto ret = recv(fd, recv_buf, recv_size, flag);
    if (ret < 0) {
      if (CheckErrno(errno)) {
        continue;
      }
    }
    return ret;
  } while (true);
}

bool SocketChannel::ClientSendRecv(const uint8_t *send_buf, size_t send_size, uint8_t *recv_buf) {
  if (Send(fd_, send_buf, send_size, 0) <= 0) {
    return false;
  }

  if (Recv(fd_, recv_buf, send_size * rank_size_, 0) <= 0) {
    return false;
  }

  return true;
}

bool SocketChannel::ServerRecvSend(const uint8_t *send_buf, size_t send_size, uint8_t *recv_buf) {
  memcpy_s(recv_buf, send_size, send_buf, send_size);

  for (int i = 1; i < rank_size_; ++i) {
    if (Recv(client_fds_[i], recv_buf + i * send_size, send_size, 0) <= 0) {
      return false;
    }
  }

  for (int i = 1; i < rank_size_; ++i) {
    if (Send(client_fds_[i], recv_buf, send_size * rank_size_, 0) <= 0) {
      return false;
    }
  }

  return true;
}

}  // namespace dvm