import socket, struct

class ActionExecutor:
    def __init__(self, host='127.0.0.1', port=12000):
        self.addr = (host, port)
        self.client = None

    def connect(self):
        try:
            self.client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.client.connect(self.addr)
            print("✅ Executor 成功接入指令通道")
        except Exception as e:
            print(f"❌ Executor 连接失败: {e}")

    def send_skill_commands(self, cmd_list):
        """
        发送若干组指令: [(yaw1, d1), (yaw2, d2), ...]
        """
        if not self.client: return
        try:
            # 协议：[I (组数)] + [N * 2f (数据)]
            num = len(cmd_list)
            data = struct.pack('I', num)
            for yaw, dist in cmd_list:
                data += struct.pack('2f', float(yaw), float(dist))
            self.client.sendall(data)
        except:
            print("⚠️ 指令发送中断")
            
    def close(self):
        """关闭 Socket 连接"""
        if self.client:
            try:
                self.client.close()
                print("🔒 [EXECUTOR] 指令通道已安全关闭")
            except Exception as e:
                print(f"⚠️ [EXECUTOR] 关闭连接时出错: {e}")
