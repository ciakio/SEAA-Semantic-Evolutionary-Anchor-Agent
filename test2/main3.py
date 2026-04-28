import numpy as np
import time
import os
from comm.receiver import PerceptionReceiver 
from comm.executor import ActionExecutor
from skills.bad3_navigation import Qwen36VLMNavigationSkill


current_dir = os.path.dirname(os.path.abspath(__file__))
map_abs_path = os.path.join(current_dir, "map.png")


# --- [核心配置] ---
SEMANTIC_MAP_PROMPT = """
航向定义：同最标准的平面坐标系，X轴正方向为0，逆时针角度增加
地图范围：
东西（X 轴）：从 -8.6（最西） 到 7.2（最东）。
南北（Y 轴）：从 -3.7（最北） 到 -24.1（最南）。
高度（Z 轴）：稳定在 0.1m 左右，基本处于水平面。
"""

SYSTEM_PROMPT = f"""
{SEMANTIC_MAP_PROMPT}
请根据上述描述和你看到的图像，给出到达主会客厅(0.6, -14.0)的最终目标角度和前进距离。
输出要求：按照要求，仔细思考，但是不要输出任何思考过程，只需要输出最终指令1个元组，两个元素代表路径的起始角度(单位是rad)和前进距离。输出格式如 (yaw, dist)

"""

def main():
    # 1. 初始化通信
    receiver = PerceptionReceiver(ip='127.0.0.1', port=11000)
    receiver.connect()
    executor = ActionExecutor(host='127.0.0.1', port=12000)
    executor.connect() 

    # 2. 初始化大模型 Skill (适配云端 API，model_path 可传 API 参数)

    nav_skill = Qwen36VLMNavigationSkill(model_path="qwen3.6-plus-2026-04-02")  
    # qwen-vl-plus-2025-05-07
    # qwen3.6-plus
    # qwen3.6-flash
    # qwen3.6-flash-2026-04-16
    # qwen3.6-35b-a3b
    # qwen3.6-plus-2026-04-02

    print("🚀 [MAIN test2] 系统启动，正在等待感官数据流稳定...")
    
    # 💡 优化：循环尝试获取第一次有效数据，最多等待 5 秒
    obs = None
    for _ in range(50): 
        obs = receiver.get_latest_data()
        if obs is not None:
            break
        time.sleep(0.1)

    # --- 💡 核心逻辑：单次决策 ---
    if obs is not None:
        print("\n🤖 正在发起云端 VLM 任务规划...")
        
        # 💡 适配：传入 receiver.py 提供的 PIL 对象 'image'
        # 这里的调用名 get_decision 保持不变
        commands = nav_skill.get_decision(
            image=obs["image"], 
            pose=obs["pose"], 
            prompt=SYSTEM_PROMPT,
            map_path=map_abs_path
        )

        if commands and len(commands) > 0:
            print(f"📡 任务规划完成，下发 {len(commands)} 条指令: {commands}")
            executor.send_skill_commands(commands) 
        else:
            print("⚠️ 大模型未返回有效指令，请检查网络或 Prompt 约束")
    else:
        print("❌ 错误：在指定时间内未获取到任何感官数据")

    # 3. 维持主进程不退出
    try:
        print("\n✅ 系统进入观察模式... (Ctrl+C 退出)")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("实验结束")
    finally:
        receiver.close()
        executor.close()

if __name__ == "__main__":
    main()
