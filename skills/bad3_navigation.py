import re
import numpy as np
import base64
import io
import os
import requests

class Qwen36VLMNavigationSkill:
    def __init__(self, model_path="qwen-vl-plus-2025-05-07"):
        self.api_key = "sk-072e724988654f5d9a96ac09c0c2f050"
        self.model_name = model_path
        self.api_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
        print(f"🌐 云端模型 {self.model_name} 已就绪")

    def get_decision(self, image, pose, prompt, map_path=None):
        import time
        start_time = time.time()
        
        try:
            # --- [阶段 A: 图像预处理与压缩] ---
            # 💡 优化：对于 VLM，过大的图像会增加上传时间且不一定提高精度
            print("⏳ [1/4] 正在处理并压缩感官图像...", end="", flush=True)
            if image.size[0] > 1024 or image.size[1] > 1024:
                image.thumbnail((1024, 1024)) 
            
            buffered = io.BytesIO()
            image.save(buffered, format="JPEG", quality=85) # 💡 压缩质量减少 Base64 长度
            img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
            print(f" Done! (大小: {len(img_base64)/1024:.1f} KB)")

            # --- [阶段 B: 状态与地图处理] ---
            yaw_deg = np.degrees(pose['yaw'])
            if 180 < yaw_deg < 270: yaw_deg -= 360.0
            state_str = (f"\n[当前坐标] (X:{pose['x']:.2f}, Y:{pose['y']:.2f}, Z:{pose['z']:.2f}), "
                        f"[当前朝向] Yaw:{yaw_deg:>7.2f}°")
            
            has_map = map_path and os.path.exists(map_path)
            content = [{"image": f"data:image/jpeg;base64,{img_base64}"}]
            
            if has_map:
                with open(map_path, "rb") as f:
                    map_data = f.read()
                    map_base64 = base64.b64encode(map_data).decode('utf-8')
                content.append({"image": f"data:image/png;base64,{map_base64}"})
                print(f"🗺️  已挂载辅助地图 (大小: {len(map_base64)/1024:.1f} KB)")

            full_query = f"{prompt}\n[辅助信息] 图1:视角, 图2:地图。{state_str}"
            content.append({"text": full_query})

            # --- [阶段 C: 发起网络请求] ---
            print(f"🚀 [2/4] 指令已发送至 {self.model_name}，正在等待云端推理...", flush=True)
            
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "X-DashScope-WorkSpace-Id": "default" # 💡 建议显式加上
            }
            payload = {
                "model": self.model_name,
                "input": {"messages": [{"role": "user", "content": content}]},
                "parameters": {"temperature": 0.0, "result_format": "message"}
            }

            # 发送请求并记录起始点
            response = requests.post(self.api_url, headers=headers, json=payload, timeout=1200)
            
            # --- [阶段 D: 结果解析与可视化] ---
            print(f"✅ [3/4] 云端响应成功！耗时: {time.time() - start_time:.2f}s")
            res_json = response.json()
            
            if "output" not in res_json:
                print(f"❌ [错误详情] API 返回异常: {res_json}")
                return []

            raw_response = res_json["output"]["choices"][0]["message"]["content"][0]["text"]
            print(f"💬 [4/4] 模型原始决策内容: \n{'-'*30}\n{raw_response}\n{'-'*30}")
            
            commands = self._parse_list(raw_response)
            return commands

        except requests.exceptions.ReadTimeout:
            print(f"\n⏰ [超时] 模型在 120秒内未完成推理。建议：1. 减小图片分辨率 2. 检查网络上传速度。")
            return []
        except Exception as e:
            print(f"\n❌ 运行异常: {type(e).__name__} - {e}")
            return []

    def _parse_list(self, text):
        try:
            pattern = r"\(\s*([-+]?\d*\.\d+|\d+)\s*,\s*([-+]?\d*\.\d+|\d+)\s*\)"
            matches = re.findall(pattern, text)
            return [(float(y), float(d)) for y, d in matches]
        except Exception as e:
            return []
