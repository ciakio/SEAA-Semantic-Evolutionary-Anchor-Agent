#include <iostream>
#include <sys/socket.h>
#include <arpa/inet.h>
#include <thread>
#include <vector>
#include <csignal>
#include <atomic>

std::atomic<bool> running(true);
void signalHandler(int signum) { running = false; }

class HabitatBridge {
public:
    HabitatBridge() {
        signal(SIGINT, signalHandler);
        connect_to_habitat();
        std::thread([this]() { start_brain_server(); }).detach();
    }

    void connect_to_habitat() {
        habitat_sock_ = socket(AF_INET, SOCK_STREAM, 0);
        struct sockaddr_in addr;
        addr.sin_family = AF_INET;
        addr.sin_port = htons(9999);
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        while(connect(habitat_sock_, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
        std::cout << "✅ 已连接到 Habitat Provider" << std::endl;
    }

    void start_brain_server() {
        int serv_sock = socket(AF_INET, SOCK_STREAM, 0);
        int opt = 1;
        setsockopt(serv_sock, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        struct sockaddr_in addr;
        addr.sin_family = AF_INET;
        addr.sin_port = htons(11000); 
        addr.sin_addr.s_addr = INADDR_ANY;
        bind(serv_sock, (struct sockaddr *)&addr, sizeof(addr));
        listen(serv_sock, 1);
        brain_conn_ = accept(serv_sock, NULL, NULL);
        process_loop();
    }

    void process_loop() {
        while (running) {
            uint32_t img_size;
            if(recv(habitat_sock_, &img_size, 4, MSG_WAITALL) <= 0) break;
            
            // 核心对齐：16字节位姿
            std::vector<uint8_t> buffer(img_size + 16); 
            ssize_t n = recv(habitat_sock_, buffer.data(), buffer.size(), MSG_WAITALL);
            
            if (n > 0 && brain_conn_ != -1) {
                send(brain_conn_, &img_size, 4, 0);
                send(brain_conn_, buffer.data(), buffer.size(), 0);
            }
        }
    }

private:
    int habitat_sock_;
    int brain_conn_ = -1;
};

int main() {
    HabitatBridge bridge;
    while(running) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); }
    return 0;
}
