// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include "glm53_sweep_host.h"

namespace {
void Require(bool cond, const char* msg)
{
    if (!cond) { throw std::runtime_error(msg); }
}

void IoCheck(ssize_t got, ssize_t expected, const char* msg)
{
    if (got < 0) { throw std::system_error(errno, std::generic_category(), msg); }
    if (got != expected) {
        throw std::runtime_error(std::string(msg) + " short IO " + std::to_string(got));
    }
}

// SCM_RIGHTS passes a real memfd; the Fabric handle stays on the private socket.
void Share(int sock, bool sender, int& fd, MemShareHandle& handle, bool fabric)
{
    iovec data{&handle, sizeof(handle)};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    msghdr msg{};
    msg.msg_iov = &data;
    msg.msg_iovlen = 1;
    if (!fabric) {
        msg.msg_control = control;
        msg.msg_controllen = sizeof(control);
    }
    if (sender) {
        if (!fabric) {
            Require(fd >= 0, "missing shared fd");
            auto* c = CMSG_FIRSTHDR(&msg);
            c->cmsg_level = SOL_SOCKET;
            c->cmsg_type = SCM_RIGHTS;
            c->cmsg_len = CMSG_LEN(sizeof(int));
            std::memcpy(CMSG_DATA(c), &fd, sizeof(fd));
        }
        IoCheck(sendmsg(sock, &msg, MSG_NOSIGNAL), sizeof(handle), "send mapping");
    } else {
        IoCheck(recvmsg(sock, &msg, MSG_CMSG_CLOEXEC), sizeof(handle), "receive mapping");
        if (!fabric) {
            auto* c = CMSG_FIRSTHDR(&msg);
            Require(!(msg.msg_flags & MSG_CTRUNC) && c && c->cmsg_level == SOL_SOCKET &&
                        c->cmsg_type == SCM_RIGHTS && c->cmsg_len == CMSG_LEN(sizeof(int)),
                    "invalid shared fd");
            std::memcpy(&fd, CMSG_DATA(c), sizeof(fd));
        }
    }
}

}  // namespace
