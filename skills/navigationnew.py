import re
import json
import base64
import io
import os
import requests
import numpy as np

class DevelopmentalNavigationSkillnew:
    def __init__(self, model_name="qwen3.5-flash"):
        # 复用你之前的 API 配置
        self.api_key = "sk-072e724988654f5d9a96ac09c0c2f050"
        self.api_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
        self.model_name = model_name
        print(f"🌐 [Skill] 具身发育导航组件已就绪，当前模型: {self.model_name}")

    def get_decision(self, image, pose, prompt, map_path=None):
        """
        核心决策方法：支持传入包含历史记录(Memory)和人工反馈的 Prompt
        """
        try:
            import time 
            start_time = time.time()
            # 1. 图像预处理与 Base64 编码 (复刻 bad3 逻辑)
            if image.size[0] > 1024 or image.size[1] > 1024:
                image.thumbnail((1024, 1024))
            buffered = io.BytesIO()
            image.save(buffered, format="JPEG", quality=85)
            img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

            # 2. 构造当前位姿状态字符串 (适配 habitat.py 坐标系)
            raw_yaw = pose.get('yaw')
            yaw_deg = np.degrees(raw_yaw)
            if 180 < yaw_deg < 270: yaw_deg -= 360.0
            state_str = f"\n[当前物理位姿] X:{pose['x']:.2f}, Y:{pose['y']:.2f}, Yaw:{yaw_deg:.2f}°"

            # 3. 构造多模态请求内容
            content = [{"image": f"data:image/jpeg;base64,{img_base64}"}]
            if map_path and os.path.exists(map_path):
                with open(map_path, "rb") as f:
                    map_base64 = base64.b64encode(f.read()).decode('utf-8')
                content.append({"image": f"data:image/png;base64,{map_base64}"})

            # 注入包含 Memory 和用户反馈的完整 Prompt
            content.append({"text": f"{prompt}\n{state_str}"})

            # 4. 请求云端 API
            headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
            payload = {
                "model": self.model_name,
                "input": {"messages": [{"role": "user", "content": content}]},
                "parameters": {"temperature": 0.0, "result_format": "message"}
            }
            
            response = requests.post(self.api_url, headers=headers, json=payload, timeout=1000)
            inference_time = time.time() - start_time
            print(f"⚡ [API 响应]: {inference_time:.2f} 秒")
            res_json = response.json()
            
            if "output" not in res_json:
                print(f"❌ API 返回异常: {res_json}")
                return None

            raw_text = res_json["output"]["choices"][0]["message"]["content"][0]["text"]
            
            # 5. 解析并提取结构化数据
            return self._process_developmental_output(raw_text)

        except Exception as e:
            print(f"❌ [Skill] 异常: {e}")
            return None

    def _process_developmental_output(self, raw_text):
        """
        解析模型输出，提取扁平化的动作列表
        支持格式: "action": [{"angle": 0.5, "distance": 1.0}, ...]
        """
        try:
            # 使用正则表达式精准提取 JSON 块
            json_match = re.search(r'\{.*\}', raw_text, re.DOTALL)
            if not json_match:
                print("⚠️ 未能在模型输出中找到 JSON")
                return None
            
            data = json.loads(json_match.group())
            
            # 关键修改：直接查找 "action" 键下的列表
            if "action" in data:
                actions_input = data["action"]
                
                # 兼容性处理：如果是单步动作(dict)则转为列表(list)
                if isinstance(actions_input, dict):
                    actions_list = [actions_input]
                elif isinstance(actions_input, list):
                    actions_list = actions_input
                else:
                    actions_list = []

                # 转化为待执行的元组序列 [(angle, dist), ...]
                data["cmd_list"] = [
                    (float(p.get("angle", 0.0)), float(p.get("distance", 0.0))) 
                    for p in actions_list
                ]
                
                if data["cmd_list"]:
                    print(f"📑 规划了 {len(data['cmd_list'])} 步复合动作")
            
            return data

        except Exception as e:
            print(f"❌ 解析 JSON 指令失败: {e}")
            return None
