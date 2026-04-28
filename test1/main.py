import numpy as np
import time
from comm.receiver import PerceptionReceiver 
from comm.executor import ActionExecutor  # 导入执行器

def main():
    # 1. 初始化并启动后台感知 (连接 C++ Bridge)
    print("🔍 [MAIN] 正在连接感知接收端 (Port 11000)...")
    receiver = PerceptionReceiver(ip='127.0.0.1', port=11000)
    receiver.connect()
    print("✅ [MAIN] 感知接收端已就绪")

    # 2. 初始化动作执行器 (连接 Habitat)
    print("🔍 [MAIN] 正在连接动作执行端 (Port 12000)...")
    executor = ActionExecutor(host='127.0.0.1', port=12000)
    executor.connect() 
    # 注意：executor.connect() 内部已经有成功的提示打印了

    print("🚀 [MAIN] 大脑系统全线开启：感知/决策多线程并行模式")
    
    time.sleep(5) 
    test_commands = [(1.57, 0.5), (0.0, 1.0)] 
    print(f"📡 [发送验证指令] 仅此一次: {test_commands}")
    executor.send_skill_commands(test_commands)
 
    try:
        while True:
            # 3. 获取最新感知数据
            obs = receiver.get_latest_data()
            
            if obs is None:
                time.sleep(0.01) 
                continue
            
            pose = obs["pose"]  

            # 5. 实时位姿反馈
            yaw_deg = np.degrees(pose['yaw'])
            if 180 < yaw_deg < 270:
                yaw_deg -= 360.0
            print(f"\r🚀 Pose -> X:{pose['x']:>6.2f} | Y:{pose['y']:>6.2f} | Z:{pose['z']:>6.2f} | 🧭 Yaw:{yaw_deg:>7.2f}° ", end="", flush=True)

            # 维持约 30Hz 的决策频率
            time.sleep(0.03)
                
    except KeyboardInterrupt:
        print("\n实验停止...")
    finally:
        receiver.close()
        executor.close() # 养成良好的关闭连接习惯

if __name__ == "__main__":
    main()
