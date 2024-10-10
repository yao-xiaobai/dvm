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

#include "communicator.h"

#include <dlfcn.h>

#include <stdexcept>
#include <iostream>
#include <sstream>
#include <mutex>

#include "system.h"
#include "socket_channel.h"
#include "acl/acl_rt.h"

namespace dvm {
enum TopologyType : int64_t {
  TOPOLOGY_HCCS = 0,
  TOPOLOGY_PIX,
  TOPOLOGY_PIB,
  TOPOLOGY_PHB,
  TOPOLOGY_SYS,
  TOPOLOGY_SIO,
  TOPOLOGY_HCCS_SW
};

int Communicator::communicator_id_ = -1;

Communicator::Communicator(int rank_id, int rank_size) : inited_(false), rank_id_(rank_id), rank_size_(rank_size) {
  void *handle = dlopen("libruntime.so", RTLD_LAZY | RTLD_LOCAL);
  EXCEPTION_IF(handle == nullptr, "Load libruntime.so failed");
  rt_ipc_set_memory_name_ = reinterpret_cast<decltype(rt_ipc_set_memory_name_)>(dlsym(handle, "rtIpcSetMemoryName"));
  EXCEPTION_IF(rt_ipc_set_memory_name_ == nullptr, "load rt_ipc_set_memory_name_ symbol failed");
  rt_ipc_open_memory_ = reinterpret_cast<decltype(rt_ipc_open_memory_)>(dlsym(handle, "rtIpcOpenMemory"));
  EXCEPTION_IF(rt_ipc_open_memory_ == nullptr, "load rt_ipc_open_memory_ symbol failed");
  rt_set_ipc_mem_pid_ = reinterpret_cast<decltype(rt_set_ipc_mem_pid_)>(dlsym(handle, "rtSetIpcMemPid"));
  EXCEPTION_IF(rt_set_ipc_mem_pid_ == nullptr, "load rt_set_ipc_mem_pid_ symbol failed");
  rt_set_ipc_memory_super_pod_pid_ =
    reinterpret_cast<decltype(rt_set_ipc_memory_super_pod_pid_)>(dlsym(handle, "rtSetIpcMemorySuperPodPid"));
  EXCEPTION_IF(rt_set_ipc_memory_super_pod_pid_ == nullptr, "load rt_set_ipc_memory_super_pod_pid_ symbol failed");
  rt_device_get_bare_t_grid_ =
    reinterpret_cast<decltype(rt_device_get_bare_t_grid_)>(dlsym(handle, "rtDeviceGetBareTgid"));
  EXCEPTION_IF(rt_device_get_bare_t_grid_ == nullptr, "load rt_device_get_bare_t_grid_ symbol failed");
  rt_get_pair_devices_info_ =
    reinterpret_cast<decltype(rt_get_pair_devices_info_)>(dlsym(handle, "rtGetPairDevicesInfo"));
  EXCEPTION_IF(rt_get_pair_devices_info_ == nullptr, "load rt_get_pair_devices_info_ symbol failed");
  rt_get_soc_version_ = reinterpret_cast<decltype(rt_get_soc_version_)>(dlsym(handle, "rtGetSocVersion"));
  EXCEPTION_IF(rt_get_soc_version_ == nullptr, "load rt_get_soc_version_ symbol failed");
  rt_mem_prefetch_to_device_ =
    reinterpret_cast<decltype(rt_mem_prefetch_to_device_)>(dlsym(handle, "rtMemPrefetchToDevice"));
  EXCEPTION_IF(rt_mem_prefetch_to_device_ == nullptr, "load rt_mem_prefetch_to_device_ symbol failed");
  rt_get_device_info_ = reinterpret_cast<decltype(rt_get_device_info_)>(dlsym(handle, "rtGetDeviceInfo"));
  EXCEPTION_IF(rt_get_device_info_ == nullptr, "load rt_get_device_info_ symbol failed");

  communicator_id_++;
  socket_channel_ = new SocketChannel(rank_id_, rank_size_, communicator_id_);
  std::cout << "[" << rank_id_ << "] "
            << "load functions success" << std::endl;
}

Communicator::~Communicator() {
  FreeCommMem(peer_mem_[rank_id_]);
  delete socket_channel_;
}

void Communicator::InitMem() {
  auto ret = aclrtMalloc((void **)&peer_mem_[rank_id_], MAX_BUFFER_BYTES, ACL_MEM_MALLOC_HUGE_FIRST);
  if (ret != ACL_SUCCESS) {
    DvmException(rank_id_, "malloc shared mem failed");
  }

  ret = aclrtMemset(peer_mem_[rank_id_], MAX_BUFFER_BYTES, 0, MAX_BUFFER_BYTES);
  if (ret != ACL_SUCCESS) {
    DvmException(rank_id_, "memset shared mem falied");
  }
  return;
}

void Communicator::CollectDev() {
  dev_list_.resize(rank_size_);
  (void)aclrtGetDevice(&dev_id_);
  // get other rank dev id, put into dev_list_
  bool ret = socket_channel_->AllGather(&dev_id_, sizeof(dev_id_), dev_list_.data());
  if (!ret) {
    DvmException(rank_id_, "Collect device info failed");
  }
}

void Communicator::CollectPid(std::vector<uint32_t> &pids) {
  if (rt_device_get_bare_t_grid_(&pids[rank_id_]) != ACL_SUCCESS) {
    DvmException(rank_id_, "DeviceGetBareTgid failed");
  }
  bool ret = socket_channel_->AllGather(&pids[rank_id_], sizeof(pids[rank_id_]), pids.data());
  if (!ret) {
    DvmException(rank_id_, "Collect pid failed");
  }
}

void Communicator::SetMemName(char *name) {
  if (rt_ipc_set_memory_name_(peer_mem_[rank_id_], MAX_BUFFER_BYTES, name, IPC_NAME_SIZE) != ACL_SUCCESS) {
    DvmException(rank_id_, "rtIpcSetMemoryName failed");
  }
}

void Communicator::SetIpcMemPid(const char *name, const std::vector<uint32_t> &pids) {
  for (int i = 0; i < rank_size_; i++) {
    if (rank_id_ == i) {
      continue;
    }
    int32_t pid_int32 = pids[i];
    if (rt_set_ipc_mem_pid_(name, &pid_int32, 1) != ACL_SUCCESS) {
      DvmException(rank_id_, "rtSetIpcMemPid failed");
    }
  }
}

void Communicator::CollectName(const char *name, char names[MAX_RANK_SIZE][IPC_NAME_SIZE]) {
  bool ret = socket_channel_->AllGather(name, IPC_NAME_SIZE, names);
  if (!ret) {
    DvmException(rank_id_, "Collect name failed");
  }
}

void Communicator::OpenIpcMem(const char names[MAX_RANK_SIZE][IPC_NAME_SIZE]) {
  static std::mutex mut;
  std::lock_guard<std::mutex> lock(mut);
  for (int i = 0; i < rank_size_; i++) {
    if (i == rank_id_) {
      continue;
    }
    int ret = rt_ipc_open_memory_(reinterpret_cast<void **>(&peer_mem_[i]), names[i]);
    if (ret != ACL_SUCCESS) {
      std::stringstream oss;
      oss << "Open peer memory " << i << " failed, error code: " << ret;
      DvmException(rank_id_, oss.str().c_str());
    }
  }
}

void Communicator::InitCommon() {
  for (size_t i = 0; i < static_cast<size_t>(rank_size_); i++) {
    if (static_cast<size_t>(rank_id_) == i) {
      continue;
    }
    int64_t value = 0;
    if (rt_get_pair_devices_info_(rank_id_, i, 0, &value) != 0) {
      std::stringstream oss;
      oss << "no connection between " << rank_id_ << " and " << i;
      DvmException(rank_id_, oss.str().c_str());
    }
    // the connection type between 910B npus on a single machine must be fullmesh. value should always be 0 here.
    auto ret = aclrtDeviceEnablePeerAccess(i, 0);
    if (ret != ACL_SUCCESS) {
      DvmException(rank_id_, "aclrtDeviceEnablePeerAccess failed");
    }
  }
}

void Communicator::InitCommMem() {
  InitMem();

  std::vector<uint32_t> pids(MAX_RANK_SIZE);
  CollectPid(pids);

  char name[IPC_NAME_SIZE] = {};
  SetMemName(name);

  SetIpcMemPid(name, pids);
  char names[MAX_RANK_SIZE][IPC_NAME_SIZE] = {};
  CollectName(name, names);
  // For debug
  for (int i = 0; i < rank_size_; ++i) {
    std::cout << "[" << rank_id_ << "] "
              << "rank " << i << " mem name: " << names[i] << std::endl;
  }
  OpenIpcMem(names);
  // For debug
  for (int i = 0; i < rank_size_; ++i) {
    std::cout << "[" << rank_id_ << "] "
              << "peer_mem_ " << i << " addr: " << reinterpret_cast<void *>(peer_mem_[i]) << std::endl;
  }
}

void Communicator::FreeCommMem(uint8_t *&mem) {
  if (mem != nullptr) {
    auto ret = aclrtFree(reinterpret_cast<void *>(mem));
    if (ret != ACL_SUCCESS) {
      DvmException(rank_id_, "aclrtFree failed");
    }
  }
  mem = nullptr;
}

bool Communicator::Init() {
  if (inited_) {
    return true;
  }
  CollectDev();
  InitCommon();
  InitCommMem();

  inited_ = true;
  return true;
}
}  // namespace dvm