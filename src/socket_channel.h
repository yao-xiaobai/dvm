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
#ifndef _DVM_SOCKET_CHANNEL_H_
#define _DVM_SOCKET_CHANNEL_H_
#include <vector>
#include <string>

#include <sys/socket.h>
#include <arpa/inet.h>
namespace dvm {
class SocketChannel {
 public:
  SocketChannel(int rank, int rank_size, int communicator_id);
  virtual ~SocketChannel();

  /**
   * @brief Gather data from send_buf to recv_buf
   * @param send_buf a pointer to send buffer
   * @param send_size size of send buffer
   * @param recv_buf a pointer to receive buffer
   */
  bool AllGather(const void *send_buf, size_t send_size, void *recv_buf);

 private:
  bool PreProcess();
  bool CreateServerSocket();
  bool CreateClientSocket();
  bool Listen();
  bool Accept();
  bool Connect();
  void CloseSocket();
  bool CheckErrno(int io_errno);
  int Send(int fd, const void *send_buf, size_t send_size, int flag);
  int Recv(int fd, void *recv_buf, size_t recv_size, int flag);
  bool ClientSendRecv(const uint8_t *send_buf, size_t send_size, uint8_t *recv_buf);
  bool ServerRecvSend(const uint8_t *send_buf, size_t send_size, uint8_t *recv_buf);
  bool IsServer();
  void GetIpAndPort();
  int AcceptConnection(int fd, sockaddr_in &client_addr, socklen_t *sin_size);

  int rank_;
  int rank_size_;
  int communicator_id_;
  int fd_;  // file descriptor created by socket
  std::vector<int> client_fds_;
  std::string ip_;
  uint16_t port_;
  bool is_init_ = false;
};
}  // namespace dvm

#endif  // _DVM_SOCKET_CHANNEL_H_