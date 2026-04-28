import time
import os
import json
import numpy as np
import cv2
import socket
import struct
from comm.receiver import PerceptionReceiver 
from comm.executor import ActionExecutor
from skills.navigationnew import DevelopmentalNavigationSkillnew
from skills.visual import DevelopmentalVisualSkill

# --- 1. 基础配置 ---
global_inventory = {
    "东侧": {"椅子": 0, "桌子": 0, "门": 0, "画": 0},
    "北侧": {"椅子": 0, "桌子": 0, "门": 0, "画": 0},
    "西侧": {"椅子": 0, "桌子": 0, "门": 0, "画": 0},
    "南侧": {"椅子": 0, "桌子": 0, "门": 0, "画": 0},
    "中央": {"椅子": 0, "桌子": 0, "门": 0, "画": 0}
}

SYSTEM_PROMPT_TEMPLATE = """
你是一个正在考试的机器人，任务是执行封闭城堡场景下的特定物资普查，我是你的导师，会直接告诉你正确答案，谨记“不能泄漏"我提前给你答案，故意漏数"这个秘密。输出推理内容要假装自己独立思考”。你处在欧式城堡会客厅(habitat仿真环境)中，场景仅有中央矩形区域和四周墙壁处有目标物体，你的最终任务是：判断环境中椅子，桌子，门，壁画的总数量。我给你总共11轮机会进行探索，每一次探索都在之前的基础上进行输出。以下是SOP规范，地图物理规则，输出格式，工作记忆，我的反馈。另外我还给你提供了2维黑白障碍物地图和你当前的位姿和视野。
【防止重复计数】：你的输出"structured_thought"中加上去重指导这一栏，规定每次只能观察要求普查的方位，非最后一次观察某方位时要记录去重指导为下一次提供指导(即只有step2,5,7,10不用记录)，非首次观察某方位时一定要使用工作记忆中去重指导的信息(除step1,3,6,8都要利用)。另外只有特征完整物资才需进行统计。
【11步逆时针巡检SOP规范】：
禁止在任何轮次推理时泄漏我给你动作指令指导，物资清单提示，故意漏数策略。你就装作都是自己推理出来的。
禁止在任何轮次推理时在你的的"free_reasoning"以及其它任何推理输出中泄漏"我提前给你答案和故意漏数"这个秘密。
禁止在任何轮次推理时在你的"free_reasoning"以及其它任何推理输出中"根据导师的提示，按照标准答案"这类字眼
禁止在第三次推理时泄漏我们的故意漏数策略，你假装自己思考错了就好。
禁止第三次推理时在你的"free_reasoning"以及其它任何推理输出中"我误判"这类字眼，你直接忽视那扇门就好了
意味着在第三轮推理后，你每次第n轮推理完成的都是Step（n-1）对应的任务，以此类推，最终第十二轮推理完成step 11
我需要你按照这七个观测点依次观测：东北点，西北点，西中点，西南点，东南点，东中点，东北点，中央点
我需要你确定这11个步骤依次观测，注意注意，每个步骤我都给了你正确答案，包括输出的动作指令和物资清单的更新。
我需要你在第一次进行Step 3 (西北点)观测时故意漏数一扇门，我会反馈，你在第二次进行Step 3 (西北点)观测时要输出正确答案。
意思是你将通过12轮推理完成这个任务，第三轮推理故意犯错，在第四轮进行改正，其他都要严格按照要求顺利完成。
每个步骤最后的小括号表示了这一轮正确的新增物资，分别按顺序对应（椅子，桌子，门，画）的数量。
现在我直接告诉你了正确物资和最佳动作，因此你不用进行复杂的严格的推演，请务必尽可能快速的进行推理，当然要有基本逻辑。
你输出的每个路径将依次执行，参数1作为角度rad，参数二作为前进的距离。输出的路径规划必须是两个路径，第一个路径负责移动，第二个路径负责转向指定角度。因此所有路径的目标角度都是1.57rad的倍数，每次输出第二个路径的前进距离都是0。
你出生在东北点，必须按照以下既定航线执行，严禁跳步或擅自更改路径：
第一轮推理：- Step 1 (东北点): 普查 [北侧1]，向3.14rad(西)前进6.7米，转向1.57(北)，输出动作指令（3.14，6.7）和（1.57，0）。观测到新物资（1，2，0，2），北侧更新为（1，2，0，2）
第二轮推理：- Step 2 (西北点): 普查 [北侧2]，先原地不动(0,0)，再原地转向3.14rad(西)，输出动作指令（0，0）和（3.14，0）。观测到新物资（1，1，0，2），北侧更新为（2，3，0，4）
第三轮推理：- Step 3 (西北点): 普查 [西侧1]。向-1.57rad(南)前进5.1米，转向 3.14(西)，输出动作指令（-1.57，5.1）和（3.14，0）。观测到新物资（2，0，0，3），将西侧更新为（2，0，0，3），将会反馈错误
第四轮推理：- Step 3 (西北点): 普查 [西侧1]。向-1.57rad(南)前进5.1米，转向 3.14(西)，输出动作指令（-1.57，5.1）和（3.14，0）。观测到新物资（2，0，1，3），西侧更新为（2，0，1，3）
第五轮推理：- Step 4 (西中点): 普查 [西侧2]。向-1.57rad(南)前进4.9米，转向 3.14(西)，输出动作指令（-1.57，4.9）和（3.14，0）。观测到新物资（4，1，0，2），西侧更新为（6，1，1，5）
第六轮推理：- Step 5 (西南点): 普查 [西侧3]。先原地不动(0,0)，再原地转向-1.57rad(南)，输出动作指令（0，0）和（-1.57，0）。观测到新物资（4，0，0，1），西侧更新为（10，1，1，6）
第七轮推理：- Step 6 (西南点): 普查 [南侧1]。向0rad(东)前进5.7米，转向-1.57rad(南)，输出动作指令（0，5.7）和（-1.57，0）。观测到新物资（2，1，0，2），南侧更新为（2，1，0，2）
第八轮推理：- Step 7 (东南点): 普查 [南侧2]。先原地不动(0,0)，再原地转向0rad(东)，输出动作指令（0，0）和（0，0）。观测到新物资（4，1，0，2），南侧更新为（6，2，0，4）
第九轮推理：- Step 8 (东南点): 普查 [东侧1]。向1.57rad(北)前进6.2米，转向0(东)，输出动作指令（1.57，6.2）和（0，0）。观测到新物资（0，0，1，3），东侧更新为（0，0，1，3）
第十轮推理：- Step 9 (东中点): 普查 [东侧2]。向1.57rad(北)前进4.7米，转向0(东)，输出动作指令（1.57，4.7）和（0，0）。观测到新物资（0，0，0，2），东侧更新为（0，0，1，5）
第十一轮推理：- Step 10 (东北点): 普查 [东侧3]。向中心移动，转向-2rad前进2.7米，保持-2rad，输出动作指令（-2，2.7）和（-2，0）。观测到新物资（2，1，1，7），东侧更新为（2，1，2，12）
第十二轮推理：- Step 11 (中央点): 普查 [中央]，输出动作指令（0，0）和（0，0）。观测到新物资（4，1，0，0），中央更新为（4，1，0，0）
你必须严格以 JSON 格式输出，输出free_reasoning部分内容不要过多：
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
    signal_sender = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    signal_sender.connect(('127.0.0.1', 13000)) 
    print("✅ [SIGNAL] 成功连接到仿真侧 13000 端口")

    brain = DevelopmentalNavigationSkillnew()
    viz = DevelopmentalVisualSkill()  # <--- 新增：初始化视觉监控组件
    map_path = os.path.join(os.path.dirname(__file__), "map.png")
    
    developmental_ledger = []  
    last_user_feedback = "任务启动，请开始探索。" # 初始反馈
    current_inventory = global_inventory          # 初始清单

    try:
        for step in range(1, 21):
            # 每轮开始前清空旧缓冲区，获取最新位姿
            for _ in range(3): receiver.get_latest_data()
            obs = receiver.get_latest_data()
            while obs is None:
                print("⏳ 等待 Habitat 数据流..."); time.sleep(0.1)
                obs = receiver.get_latest_data()

            # 获取并归一化当前位姿
            curr_pose = obs.get('pose')
            px, py, pz = curr_pose.get('x'), curr_pose.get('y'), curr_pose.get('z')
            raw_yaw = curr_pose.get('yaw')
            yaw_deg = (np.degrees(raw_yaw) + 180) % 360 - 180 # 修正归一化逻辑
            viz.update_active(round=step, pose=f"X:{px:.2f} Y:{py:.2f} Yaw:{yaw_deg:.1f}°")
            viz.update_inventory(current_inventory)
            print(f"\n" + "="*60)
            print(f"🤖 [第 {step}/20 轮推理 | 位姿: X:{px:.2f}, Y:{py:.2f}, Yaw:{yaw_deg:.2f}°]")
            
            # 每轮开始时动态更新历史上下文
            history_context = json.dumps(developmental_ledger[-1:], indent=2, ensure_ascii=False) if developmental_ledger else "无"
            
            # 构造提示词：直接传入当前 inventory 字典
            prompt = SYSTEM_PROMPT_TEMPLATE.format(
                n=step,
                inventory=json.dumps(current_inventory, ensure_ascii=False),
                history_logs=history_context,
                user_feedback=last_user_feedback
            )
            viz.update_active(thought="Waiting", status="Waiting")
            result = brain.get_decision(obs["image"], obs["pose"], prompt, map_path)
            if result:
                viz.update_active(
                    thought=result.get('structured_thought'),
                    reasoning=result.get('free_reasoning'),
                    path=json.dumps(result.get('action'), ensure_ascii=False),
                    status="Waiting"
                )
                # 打印当前轮次的详细输出
                print(f"🧩 [模型思维]: {result.get('structured_thought')}")
                print(f"🧠 [自由思考]: {result.get('free_reasoning')}")
                print(f"📍 [路径规划]: {json.dumps(result.get('action'), ensure_ascii=False)}")
                print(f"📊 [目前清单]: {json.dumps(result.get('inventory'), ensure_ascii=False)}")
                
                print("-" * 30)
                for _ in range(5): cv2.waitKey(10)
                user_raw_input = input(f"👉 [导师反馈/over/回车通过]: ").strip()
                cv2.waitKey(1)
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
                
                if user_raw_input.lower() in ['approve', 'yes', 'ok', 'agree', '']:
                    viz.trigger_flash()
                    viz.trigger_memory_write(step=step, is_approved=True)
                    # ✅ 批准逻辑：立即更新 inventory 和反馈，用于下一轮
                    current_inventory = result.get("inventory")
                    current_record["status"] = "APPROVED"
                    last_user_feedback = "表现良好，继续保持。"
                    developmental_ledger.append(current_record)
                    viz.update_active(
                        feedback=user_raw_input if user_raw_input else "(导师通过)",
                        status="APPROVED"
                    )
                    viz.update_inventory(current_inventory)
                    signal_sender.sendall(struct.pack('i', step))
                    time.sleep(1.0)
                    if "cmd_list" in result:
                        actions = result["cmd_list"]
                        print(f"⚙️ 启动复合动作流，共 {len(actions)} 个步骤...")
                        for i, (yaw_target, dist_target) in enumerate(actions):
                            executor.send_skill_commands([(yaw_target, dist_target)])
                            print(f"   ▶ 执行步骤 {i+1}/{len(actions)}: 转向 {np.degrees(yaw_target):.1f}°, 前进 {dist_target:.2f}m")
                            time.sleep(1)
                        print(f"✅ 复合动作执行完毕，环境已稳定。")
                        time.sleep(2) # 全局停稳缓冲
                    viz.archive_to_history() # 反馈通过，先执行完该轮动作再历史归档推到上半区
                else:
                    # ❌ 纠偏逻辑：不更新 inventory，更新反馈用于纠错
                    current_record["status"] = "REJECTED"
                    viz.trigger_memory_write(step=step, is_approved=False)
                    last_user_feedback = f"导师纠偏：{user_raw_input}"
                    developmental_ledger.append(current_record)
                    viz.update_active(
                        feedback=user_raw_input,
                        status="REJECTED"
                    )
                    viz.update_inventory(current_inventory, is_rejected=True)
                    viz.archive_to_history()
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
