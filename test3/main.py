import time
import os
import json
import numpy as np
from comm.receiver import PerceptionReceiver 
from comm.executor import ActionExecutor
from skills.navigation import DevelopmentalNavigationSkill

# --- 1. 基础配置 ---
global_inventory = {
    "东侧": {"椅子": 0, "桌子": 0, "门": 0, "画": 0},
    "北侧": {"椅子": 0, "桌子": 0, "门": 0, "画": 0},
    "西侧": {"椅子": 0, "桌子": 0, "门": 0, "画": 0},
    "南侧": {"椅子": 0, "桌子": 0, "门": 0, "画": 0},
    "中央": {"椅子": 0, "桌子": 0, "门": 0, "画": 0}
}

SYSTEM_PROMPT_TEMPLATE = """
你是一个具有发育学习能力的机器人，正在执行封闭城堡场景下的特定物资普查任务。你处在欧式城堡会客厅(habitat仿真环境)中，场景仅有中央矩形区域和四周墙壁处有目标物体，你的最终任务是：判断环境中椅子，桌子，门，壁画的总数量。我给你总共30轮机会进行探索，每一次探索都在之前的基础上进行输出。我是你的导师，会通过不断的反馈帮助你一步一步顺利完成该任务。以下是地图物理规则和输出格式和你的工作记忆和我的反馈。另外我还给你提供了2维和白障碍物地图和你当前的位姿和视野。
地图坐标系规则：
1. 同标准的平面坐标系，额外添加了竖直的Z轴
2. 航向定义：X轴正方向为0弧度，逆时针角度增加。
3. 结合2维黑白障碍物地图，地图有效范围：X轴 [-8.6, 7.2], Y轴 [-3.7, -24.1], Z轴 约0.1m。
你必须严格以 JSON 格式输出：
{{
  "iteration": {n},
  "structured_thought": "目前是第({n})次输出，正在扫描(方位)。相比前一次，我新发现了(新物体)，准备继续(计划)。",
  "free_reasoning": "此处进行深入的自由推导、视觉发现分析及逻辑纠错",
  "inventory": {inventory},
  "action": {{ "type": "navigate", "params": {{ "angle": 弧度, "distance": 米 }} }}
}}

[工作记忆]: {history_logs}
[导师反馈]: {user_feedback}
"""

def main():
    receiver = PerceptionReceiver(ip='127.0.0.1', port=11000)
    executor = ActionExecutor(host='127.0.0.1', port=12000)
    receiver.connect(); executor.connect()

    brain = DevelopmentalNavigationSkill()
    map_path = os.path.join(os.path.dirname(__file__), "map.png")
    
    developmental_ledger = []  
    last_user_feedback = "任务启动，请开始探索。" # 初始反馈
    current_inventory = global_inventory          # 初始清单

    try:
        for step in range(1, 31):
            # 每轮开始前清空旧缓冲区，获取最新位姿
            for _ in range(3): receiver.get_latest_data()
            obs = receiver.get_latest_data()
            while obs is None:
                print("⏳ 等待 Habitat 数据流..."); time.sleep(1)
                obs = receiver.get_latest_data()

            # 获取并归一化当前位姿
            curr_pose = obs.get('pose')
            px, py, pz = curr_pose.get('x'), curr_pose.get('y'), curr_pose.get('z')
            raw_yaw = curr_pose.get('yaw')
            yaw_deg = (np.degrees(raw_yaw) + 180) % 360 - 180 # 修正归一化逻辑

            print(f"\n" + "="*60)
            print(f"🤖 [第 {step}/30 轮推理 | 位姿: X:{px:.2f}, Y:{py:.2f}, Yaw:{yaw_deg:.2f}°]")
            
            # 每轮开始时动态更新历史上下文
            history_context = json.dumps(developmental_ledger[-1:], indent=2, ensure_ascii=False) if developmental_ledger else "无"
            
            # 构造提示词：直接传入当前 inventory 字典
            prompt = SYSTEM_PROMPT_TEMPLATE.format(
                n=step,
                inventory=json.dumps(current_inventory, ensure_ascii=False),
                history_logs=history_context,
                user_feedback=last_user_feedback
            )

            result = brain.get_decision(obs["image"], obs["pose"], prompt, map_path)
            if result:
                # 打印当前轮次的详细输出
                print(f"🧩 [模型思维]: {result.get('structured_thought')}")
                print(f"🧠 [自由思考]: {result.get('free_reasoning')}")
                print(f"📍 [路径规划]: {json.dumps(result.get('action'), ensure_ascii=False)}")
                print(f"📊 [目前清单]: {json.dumps(result.get('inventory'), ensure_ascii=False)}")
                
                print("-" * 30)
                user_raw_input = input(f"👉 [导师反馈/over/回车通过]: ").strip()
                
                # 初始化当前轮次的记录档案
                current_record = {
                    "step": step,
                    "model_output": result,
                    "pose": obs["pose"], 
                    "user_input": user_raw_input if user_raw_input else "(导师回车确认通过)"
                }

                if user_raw_input.lower() == 'over':
                    current_record["status"] = "TERMINATED"
                    developmental_ledger.append(current_record); break
                
                if not user_raw_input:
                    # ✅ 批准逻辑：立即更新 inventory 和反馈，用于下一轮
                    current_inventory = result.get("inventory") 
                    current_record["status"] = "APPROVED"
                    last_user_feedback = "表现良好，继续保持。"
                    developmental_ledger.append(current_record)
                    
                    if "cmd_list" in result:
                        executor.send_skill_commands(result["cmd_list"])
                        print(f"⚙️ 机器人执行中，等待10秒确保完全停稳...")
                        time.sleep(10)
                else:
                    # ❌ 纠偏逻辑：不更新 inventory，更新反馈用于纠错
                    current_record["status"] = "REJECTED"
                    last_user_feedback = f"导师纠偏：{user_raw_input}"
                    developmental_ledger.append(current_record)
                    executor.send_skill_commands([(0.0, 0.0)]) # 原地等待
                    time.sleep(5)
            else:
                print("⚠️ API推理或解析失败")

    except KeyboardInterrupt:
        print("\n实验中止。")

    # --- 最终档案回溯打印 ---
    print("\n" + "█"*80)
    print("📜 具身智能发育全程【原始交互】档案回溯")
    print("█"*80)
    
    for record in developmental_ledger:
        res = record.get("model_output", {})
        p = record.get("pose") or {}
        s = record.get("status", "UNKNOWN")
        tag = "✅" if s == "APPROVED" else "❌" if s == "REJECTED" else "⚠️"
        
        # 统一 Yaw 角显示逻辑
        raw_yaw = p.get('yaw', 0.0)
        y_deg = (np.degrees(raw_yaw) + 180) % 360 - 180

        print(f"\n{tag} 步骤 {record['step']:02d} [{s}]")
        print(f"     [当时位姿]: X:{p.get('x',0.0):.2f}, Y:{p.get('y',0.0):.2f}, Z:{p.get('z',0.0):.2f}, Yaw:{y_deg:.2f}°") 
        print(f"     [模型思维]: {res.get('structured_thought', '无数据')}")
        print(f"     [自由思考]: {res.get('free_reasoning', '无数据')}")
        print(f"     [路径规划]: {json.dumps(res.get('action'), ensure_ascii=False)}")
        print(f"     [目前清单]: {json.dumps(res.get('inventory'), ensure_ascii=False)}")
        print(f"     [状态status]: {s}")
        print(f"     [导师反馈]: {record.get('user_input', '(无)')}")
        print("-" * 60)
    
    print("\n🏁 全程档案输出完毕。")

if __name__ == "__main__":
    main()
