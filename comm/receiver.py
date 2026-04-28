import socket
import struct
import numpy as np
import threading
from PIL import Image  # 💡 引入 PIL 处理图像

class PerceptionReceiver:
    def __init__(self, ip='127.0.0.1', port=11000):
        self.client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addr = (ip, port)
        self.latest_obs = None
        self.lock = threading.Lock()
        self.running = False

    def connect(self):
        try:
            self.client.connect(self.addr)
            self.running = True
            print("✅ 感知接收器已就绪")
            threading.Thread(target=self._update_loop, daemon=True).start()
        except Exception as e:
            print(f"❌ 连接失败: {e}")

    def _update_loop(self):
        while self.running:
            try:
                # 1. 解析协议头 (4字节图像长度)
                header = self.client.recv(4)
                if not header: break
                img_size = struct.unpack('I', header)[0]

                # 2. 接收完整负载 (图像数据 + 16字节位姿)
                body_size = img_size + 16 
                data = b""
                while len(data) < body_size:
                    packet = self.client.recv(body_size - len(data))
                    if not packet: break
                    data += packet

                if len(data) < body_size: continue

                # 3. 图像处理逻辑：字节流 -> NumPy -> PIL
                img_bytes = data[:img_size]
                pose_bytes = data[img_size:]
                
                # 还原为 NumPy 矩阵 (480x640 RGB)
                img_np = np.frombuffer(img_bytes, dtype=np.uint8).reshape(480, 640, 3)
                # 💡 预先转换为 PIL 格式，方便大模型直接使用
                img_pil = Image.fromarray(img_np)
                
                pose = struct.unpack('4f', pose_bytes)

                with self.lock:
                    self.latest_obs = {
                        "rgb_array": img_np,
                        "image": img_pil,  # 💡 新增 PIL 对象输出
                        "pose": {"x": pose[0], "y": pose[1], "z": pose[2], "yaw": pose[3]}
                    }
            except Exception as e:
                print(f"⚠️ 接收线程出错: {e}")
                break

    def get_latest_data(self):
        with self.lock:
            return self.latest_obs

    def close(self):
        self.running = False
        self.client.close()
