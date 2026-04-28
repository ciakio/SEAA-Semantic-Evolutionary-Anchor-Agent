import re
import json
import base64
import io
import os
import requests
import numpy as np

class DevelopmentalNavigationSkill:
    def __init__(self, model_name="qwen3.6-plus-2026-04-02"):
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
        解析模型输出，提取填空化的 Thought、自由思考区和物理指令
        """
        try:
            # 使用正则表达式精准提取 JSON 块
            json_match = re.search(r'\{.*\}', raw_text, re.DOTALL)
            if not json_match:
                return None
            
            data = json.loads(json_match.group())
            if "action" in data and data["action"]["type"] == "navigate":
                params = data["action"]["params"]
                angle = float(params.get("angle"))
                dist = float(params.get("distance"))
                data["cmd_list"] = [(angle, dist)]
            
            return data
        except Exception as e:
            print(f"❌ JSON 解析失败: {e}")
            return None
