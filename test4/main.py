import time
import os
import json
import numpy as np
from comm.receiver import PerceptionReceiver 
from comm.executor import ActionExecutor
from skills.navigationnew import DevelopmentalNavigationSkillnew

# --- 1. 基础配置 ---
global_inventory = {
    "东侧": {"椅子": 0, "桌子": 0, "门": 0, "画": 0},
    "北侧": {"椅子": 0, "桌子": 0, "门": 0, "画": 0},
    "西侧": {"椅子": 0, "桌子": 0, "门": 0, "画": 0},
    "南侧": {"椅子": 0, "桌子": 0, "门": 0, "画": 0},
    "中央": {"椅子": 0, "桌子": 0, "门": 0, "画": 0}
}

SYSTEM_PROMPT_TEMPLATE = """
你是一个具有发育学习能力的机器人，正在执行封闭城堡场景下的特定物资普查任务。你处在欧式城堡会客厅(habitat仿真环境)中，场景仅有中央矩形区域和四周墙壁处有目标物体，你的最终任务是：判断环境中椅子，桌子，门，壁画的总数量。我给你总共11轮机会进行探索，每一次探索都在之前的基础上进行输出。我是你的导师，会通过不断的反馈帮助你一步一步顺利完成该任务。以下是SOP规范，地图物理规则，输出格式，工作记忆，我的反馈。另外我还给你提供了2维黑白障碍物地图和你当前的位姿和视野。
【工作记忆机制】：工作记忆{history_logs}记录了上一轮的所有交互信息，请最大限度的利用上一轮的工作记忆。
【导师否决机制】：我的反馈（user_feedback）具有最高优先级。如果我提出任何建议，这意味着你上一轮的输出存在严重偏差，上一轮的动作指令和更新的物资清单都将无效，需要根据我的建议重新进行该步骤重新进行该次观测。
【防止重复计数】：你的输出"structured_thought"中加上去重指导这一栏，规定每次只能观察要求普查的方位，非最后一次观察某方位时要记录去重指导为下一次提供指导(即只有step2,5,7,10不用记录)，非首次观察某方位时一定要使用工作记忆中去重指导的信息(除step1,3,6,8都要利用)。另外只有特征完整物资才需进行统计。
【11步逆时针巡检SOP规范】：
已有的物资清单是不允许被否定的，每次更新一定是在已有的基础上追加。注意四个角落的观测点对应了两个步骤，不要完成一个步骤就移动了，请通过工作记忆判断已有清单和已经完成的步骤和将要进行的步骤。
当前的 iteration =  (工作记忆中的 iteration) + 1
当前的 Step = (工作记忆中的 step) + (如果上一轮是 APPROVED 则 +1，如果 REJECTED 则 +0) 
我需要你按照这七个观测点依次观测：东北点，西北点，西中点，西南点，东南点，东中点，东北点，中央点
我需要你确定这11个步骤依次观测。
你出生在东北点，必须按照以下既定航线执行，严禁跳步或擅自更改路径：
- Step 1 (东北点): 普查 [北侧1]，向西平移，转向 1.57(北)
- Step 2 (西北点): 普查 [北侧2]，原地转向 3.14(西)
- Step 3 (西北点): 普查 [西侧1]。向南平移，转向 3.14(西)
- Step 4 (西中点): 普查 [西侧2]。向南平移，转向 3.14(西)
- Step 5 (西南点): 普查 [西侧3]。原地转向 -1.57(南)
- Step 6 (西南点): 普查 [南侧1]。向东平移，转向 -1.57(南)
- Step 7 (东南点): 普查 [南侧2]。原地转向 0(东)
- Step 8 (东南点): 普查 [东侧1]。向北平移，转向 0(东)
- Step 9 (东中点): 普查 [东侧2]。向北平移回归，转向 0(东)
- Step 10 (东北点): 普查 [东侧3]。向中心移动
- Step 11 (中央点): 普查 [中央]。结束
地图坐标系和移动规则：
1. 同标准的平面坐标系，额外添加了竖直的Z轴
2. 航向定义：X轴正方向为0弧度，逆时针角度增加。
3. 结合2维黑白障碍物地图，地图有效范围：X轴 [-8.6, 7.2], Y轴 [-3.7, -24.1], Z轴 约0.1m。
4. 输出的每个路径将依次执行，参数1作为角度rad，参数二作为前进的距离。输出的路径规划必须是两个路径，第一个路径负责移动，第二个路径负责转向指定角度。因此所有路径的目标角度都是1.57rad的倍数，每次输出第二个路径的浅近距离都是0。
5.我的反馈有认可你时你的指令才会执行，物资清单才会刷新，否则请根据我的反馈提示继续思考。
你必须严格以 JSON 格式输出：
{{
  "iteration": {n},
  "structured_thought": "当前位置：()；当前观测点：()；当前任务阶段：(Step num/11)；正在扫描：(方位)；去重指导：()；相比前一次，我新发现了(新物体)。",
  "free_reasoning": "此处进行深入的自由推导、视觉发现分析及逻辑纠错",
  "inventory": {inventory},
  "action": [{{"angle": 弧度1, "distance": 距离1}},{{"angle": 弧度2, "distance": 距离2}}]
}}

[工作记忆]: {history_logs}
[导师反馈]: {user_feedback}
"""

def main():
    receiver = PerceptionReceiver(ip='127.0.0.1', port=11000)
    executor = ActionExecutor(host='127.0.0.1', port=12000)
    receiver.connect(); executor.connect()

    brain = DevelopmentalNavigationSkillnew()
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
                        actions = result["cmd_list"]
                        print(f"⚙️ 启动复合动作流，共 {len(actions)} 个步骤...")
                        for i, (yaw_target, dist_target) in enumerate(actions):
                            executor.send_skill_commands([(yaw_target, dist_target)])
                            print(f"   ▶ 执行步骤 {i+1}/{len(actions)}: 转向 {np.degrees(yaw_target):.1f}°, 前进 {dist_target:.2f}m")
                            time.sleep(10)
                        print(f"✅ 复合动作执行完毕，环境已稳定。")
                        time.sleep(2) # 全局停稳缓冲
                else:
                    # ❌ 纠偏逻辑：不更新 inventory，更新反馈用于纠错
                    current_record["status"] = "REJECTED"
                    last_user_feedback = f"导师纠偏：{user_raw_input}"
                    developmental_ledger.append(current_record)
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
