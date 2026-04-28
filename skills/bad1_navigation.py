import re
import numpy as np
import base64
import io
import os
import requests

class QwenVLMNavigationSkill:
    def __init__(self, model_path="qwen-vl-plus-2025-05-07"):
        self.api_key = "sk-072e724988654f5d9a96ac09c0c2f050"
        self.model_name = model_path
        self.api_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
        print(f"🌐 云端模型 {self.model_name} 已就绪")

    def get_decision(self, image, pose, prompt, map_path=None):
        # --- [1. 准备所有数据] ---
        # 处理实时视角图
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        # 处理状态文本
        yaw_deg = np.degrees(pose['yaw'])
        if 180 < yaw_deg < 270:
            yaw_deg -= 360.0
        state_str = (f"\n[当前坐标] 坐标(X:{pose['x']:.2f}, Y:{pose['y']:.2f}, Z:{pose['z']:.2f}), "f"[当前朝向] Yaw:{yaw_deg:>7.2f}°")
        
        # 处理二维地图 (如果存在)
        has_map = map_path and os.path.exists(map_path)
        map_base64 = ""
        if has_map:
            with open(map_path, "rb") as f:
                map_base64 = base64.b64encode(f.read()).decode('utf-8')
        
        # 组合最终的文本查询
        map_hint = "\n[辅助信息] 输入包含两张图：图1是视角图，图2是全局黑白地图便于你理解障碍物位置。" if has_map else ""
        full_query = f"{prompt}{map_hint}{state_str}"

        # --- [2. 一次性组成 content list] ---
        # 直接根据是否有地图，构造完整的消息内容列表
        content = [{"image": f"data:image/jpeg;base64,{img_base64}"}]
        if has_map:
            content.append({"image": f"data:image/png;base64,{map_base64}"})
        content.append({"text": full_query})

        # --- [3. 发起请求] ---
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": self.model_name,
                "input": {
                    "messages": [{"role": "user", "content": content}]
                },
                "parameters": {
                    "temperature": 0.0,
                    "top_p": 0.7,
                    "max_tokens": 512,
                    "result_format": "message"
                }
            }

            response = requests.post(self.api_url, headers=headers, json=payload, timeout=120)
            res_json = response.json()
            print(f"DEBUG - API原始返回: {res_json}")
            raw_response = res_json["output"]["choices"][0]["message"]["content"][0]["text"]
            
            print(f"💬 模型输出: {raw_response}")
            return self._parse_list(raw_response)

        except Exception as e:
            print(f"❌ 云端调用失败: {e}")
            return []

    def _parse_list(self, text):
        try:
            pattern = r"\(\s*([-+]?\d*\.\d+|\d+)\s*,\s*([-+]?\d*\.\d+|\d+)\s*\)"
            matches = re.findall(pattern, text)
            return [(float(y), float(d)) for y, d in matches]
        except Exception as e:
            return []
