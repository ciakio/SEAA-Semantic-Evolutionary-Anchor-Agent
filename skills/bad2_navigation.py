import re
import numpy as np
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold
import PIL.Image

class Gemini3VLMNavigationSkill:
    # 将默认模型路径设为 gemini-1.5-flash (即 Gemini 3 Flash 的 API 标识)
    def __init__(self, api_key, model_path="gemini-1.5-flash"):
        genai.configure(api_key=api_key, transport='rest')
        # --- 诊断代码开始 ---
                
        # 2. 诊断阶段：获取真实可用的模型列表
        print("\n🔍 正在从 Google 服务器拉取你的 API Key 可用模型列表...")
        try:
            # 获取所有支持生成内容的模型
            available_models = [m.name for m in genai.list_models() 
                               if 'generateContent' in m.supported_generation_methods]
            print(f"✅ 你当前可用的模型真名列表: {available_models}")
            
            # 定义我们想要的路径格式
            target = f"models/{model_path}"
            
            # 逻辑判断：如果 target 在列表里，就用它；不在，就从列表里随便抓一个活着的
            if target in available_models:
                self.model_name = target
            elif available_models:
                self.model_name = available_models[0]
                print(f"⚠️ 路径 {target} 没找到，自动切换到可用模型: {self.model_name}")
            else:
                # 如果列表是空的，说明 Key 或 代理彻底没通
                raise ValueError("你的 API Key 没有任何可用模型，请检查 Google AI Studio 权限或代理端口。")
                
        except Exception as e:
            print(f"❌ 诊断失败: {e}")
            # 最后的保底手段，如果诊断崩了，尝试使用最原始的路径
            self.model_name = f"models/{model_path}"

        # 3. 实例化阶段：使用诊断出来的 self.model_name
        # 注意：这里绝不能再写 self.model_name = model_path，否则前面的诊断全白做了！
        self.model = genai.GenerativeModel(
            model_name=self.model_name
        )
        
        # 安全设置保持不变，确保导航不被拦截
        self.safety_settings = {
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
        }
        
        print(f"🌐 Gemini 3 Flash API 已就绪")

    def get_decision(self, image, pose, prompt, map_path=None):
        # 状态处理逻辑
        yaw_deg = np.degrees(pose['yaw'])
        if 180 < yaw_deg < 270:
            yaw_deg -= 360.0
        state_str = (f"\n[当前坐标] X:{pose['x']:.2f}, Y:{pose['y']:.2f}, Z:{pose['z']:.2f}, Yaw:{yaw_deg:>7.2f}°")
        
        # 构造多模态列表
        contents = [image] 
        
        if map_path:
            try:
                map_img = PIL.Image.open(map_path)
                contents.append(map_img)
            except Exception as e:
                print(f"⚠️ 地图加载失败: {e}")

        contents.append(f"{prompt}\n{state_str}")

        try:
            # 严格按照免费层级的参数配置
            response = self.model.generate_content(
                contents,
                generation_config={"temperature": 0.0, "max_output_tokens": 512},
                safety_settings=self.safety_settings
            )
            
            raw_res = response.text
            print(f"💬 Gemini 3 输出: {raw_res}")
            return self._parse_list(raw_res)

        except Exception as e:
            print(f"❌ 调用失败: {e}")
            return []

    def _parse_list(self, text):
        # 保持和你 bad1_navigation.py 一致的解析逻辑
        pattern = r"\(\s*([-+]?\d*\.\d+|\d+)\s*,\s*([-+]?\d*\.\d+|\d+)\s*\)"
        matches = re.findall(pattern, text)
        return [(float(y), float(d)) for y, d in matches]
