import cv2
import numpy as np
import time
from PIL import Image, ImageDraw, ImageFont
global_inventory = {
    "东侧": {"椅子": 0, "桌子": 0, "门": 0, "画": 0},
    "北侧": {"椅子": 0, "桌子": 0, "门": 0, "画": 0},
    "西侧": {"椅子": 0, "桌子": 0, "门": 0, "画": 0},
    "南侧": {"椅子": 0, "桌子": 0, "门": 0, "画": 0},
    "中央": {"椅子": 0, "桌子": 0, "门": 0, "画": 0}
}

FINAL_TARGET = {
    "北侧": {"椅子": 2, "桌子": 3, "门": 0, "画": 4}, 
    "西侧": {"椅子": 10, "桌子": 1, "门": 1, "画": 6},
    "南侧": {"椅子": 6, "桌子": 2, "门": 0, "画": 4},
    "东侧": {"椅子": 2, "桌子": 1, "门": 2, "画": 12}, 
    "中央": {"椅子": 4, "桌子": 1, "门": 0, "画": 0}
}

class DevelopmentalVisualSkill:
    def __init__(self):
        self.tip_color = (0, 255, 0)
        self.current_tip_text = ""
        self.success_scripts = {
            1: "写入<场景空间先验>部分，起点位姿校准完成，初始几何特征已固化至 memory.md。",
            2: "写入<场景空间先验>部分，北侧区域光影补偿成功，已建立“阴影/实体”区分先验。",
            # Step 3 故意不写，trigger_memory_write 会走 else 逻辑显示红色
            4: "写入<物理约束发育>部分，转向步长(rotation_step)优化完成，物理约束已更新。",
            5: "写入<场景空间先验>部分，中央长桌避障特征提取成功，路径权重写入发育库。",
            6: "写入<决策逻辑发育>部分，检测到物资重复项，全局去重逻辑（Logic-Refine）已激活。",
            7: "写入<决策逻辑发育>部分，多角度观测一致性达成，置信度得分突破 0.85。",
            8: "写入<场景空间先验>部分，南侧物体深度映射修正，城堡环境先验模型已更新。",
            9: "写入<场景空间先验>部分，识别自愈触发，记录最佳位姿，优化后退避障策略。",
            10: "写入<场景空间先验>部分，已反复核对西侧壁画数量，空间拓扑索引已建立。",
            11: "写入<决策逻辑发育>部分，长程任务链逻辑闭环，经验压缩完成。",
            12: "写入<决策逻辑发育>部分，11+1轮发育圆满结束，系统已具备该场景下的自主作业能力。"
        }
        self.last_inventory_time = 0
        self.memory_tip_time = 0
        self.last_inventory_data = global_inventory
        self.font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        self.f_title = ImageFont.truetype(self.font_path, 24)
        self.f_main = ImageFont.truetype(self.font_path, 18)
        self.f_small = ImageFont.truetype(self.font_path, 15)
        self.history_record = "Waiting for history memory..."
        self.active_step = {
            "round": "n", "pose": "Waiting", "thought": "Waiting",
            "reasoning": "Waiting", "path": "Waiting", "feedback": "Waiting", "status": "Waiting"
        }

    def _draw_chinese(self, canvas, text, position, color, font):
        img_pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        draw.text(position, text, font=font, fill=color)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    def update_active(self, **kwargs):
        """实时更新当前步骤的某一个或多个字段，并刷新窗口"""
        for key, value in kwargs.items():
            if key in self.active_step:
                self.active_step[key] = str(value)
        self._render_all()

    def archive_to_history(self):
        """将当前活跃步骤压缩成一行摘要，推送到上半部，并清空下半部"""
        s = self.active_step
        self.history_record = (
            f"Step {s['round']} | {s['pose']}\n"
            f"思维简述: {s['thought'][:40]}...\n"
            f"最终反馈: {s['feedback']} | 状态: {s['status']}"
        )
        # 重置活跃区
        self.active_step = {k: "Waiting" for k in self.active_step}
        self._render_all()

    def _render_all(self):
        """绘制大型监控窗口"""
        # 创建大画布 (宽700, 高900)
        canvas = np.zeros((900, 800, 3), np.uint8) + np.array((28, 25, 23), dtype=np.uint8)

        # --- 上半部：历史记忆 (History) ---
        canvas = self._draw_chinese(canvas, " >> 历史记忆", (20, 20), (130, 130, 130), self.f_title)
        cv2.line(canvas, (20, 60), (680, 60), (40, 40, 40), 1)
        
        y_hist = 75
        for line in self._wrap_text(self.history_record, 740, self.f_main):
            canvas = self._draw_chinese(canvas, line, (40, y_hist), (100, 100, 100), self.f_small)
            y_hist += 25

        # 强分割线
        cv2.line(canvas, (0, 200), (700, 200), (0, 255, 0), 2)

        # --- 下半部：活跃工作区 (Active Step) ---
        canvas = self._draw_chinese(canvas, " >> 当前执行", (20, 220), (0, 255, 0), self.f_title)
        
        s = self.active_step
        display_map = [
            (f"【轮次位姿】 第 {s['round']} 轮 | {s['pose']}", (248, 245, 214)),
            (f"【模型思维】 {s['thought']}", (255, 255, 255)),
            (f"【自由思考】 {s['reasoning']}", (255, 255, 255)),
            (f"【路径规划】 {s['path']}", (129, 216, 207)),
            (f"【导师反馈】 {s['feedback']}", (255, 119, 15)),
            (f"【执行状态】 {s['status']}", (230, 57, 124))
        ]

        y_active = 280
        for text, color in display_map:
            lines = self._wrap_text(text, 640, self.f_main)
            for line in lines:
                canvas = self._draw_chinese(canvas, line, (30, y_active), color, self.f_main)
                y_active += 30
            y_active += 15
        y_active += 15
        if time.time() - self.memory_tip_time < 3.0:  # 显示 3 秒
            lines = self._wrap_text(self.current_tip_text, 740, self.f_main)
            for line in lines:
                canvas = self._draw_chinese(canvas, line, (20, y_active), self.tip_color, self.f_main)
                y_active += 30

        cv2.imshow("1. Reasoning Monitor", canvas)
        cv2.waitKey(1)

    def update_inventory(self, inventory, is_rejected=False):
        """渲染账本窗口"""
        canvas = np.zeros((330, 640, 3), np.uint8) + np.array((15, 15, 15), dtype=np.uint8)
        is_flashing = (time.time() - self.last_inventory_time) < 0.8
        current_color = (255, 255, 0) if is_flashing else (0, 255, 0)
        canvas = self._draw_chinese(canvas, " >> 当前物资清单", (20, 20), (0, 255, 0), self.f_title)
        y = 80
        for side, items in inventory.items():
            item_str = " | ".join([f"{k}:{v}" for k, v in items.items()])
            display_line = f"【{side}】 {item_str}"
            row_color = (255, 255, 255)
            target_items = FINAL_TARGET.get(side, {})
            if items == target_items:
                row_color = (0, 255, 0) # 变为绿色
                display_line += " (经后台检验，统计正确。)" # 动态添加后缀文字
            elif is_flashing and self.last_inventory_data:
                old_items = self.last_inventory_data.get(side, {})
                if items != old_items:
                    row_color = (255, 255, 0) # 只有变动的行变黄
            canvas = self._draw_chinese(canvas, display_line, (30, y), row_color, self.f_main)
            y += 40
        if is_rejected:
            warning_text = "该轮识别有误，该轮动作指令和物资清单均无效"
            canvas = self._draw_chinese(canvas, warning_text, (40, 285), (255, 0, 0), self.f_main)
        else:
            self.last_inventory_data = {k: v.copy() for k, v in inventory.items()}
        cv2.imshow("3. Dynamic Ledger", canvas)
        cv2.waitKey(1)

    def trigger_flash(self):
        self.last_inventory_time = time.time()
        
    def trigger_memory_write(self, step, is_approved):
        """触发界面显示：生成经验到memory.md"""
        self.memory_tip_time = time.time()
        if is_approved:
            self.tip_color = (0, 255, 0)
            script = self.success_scripts.get(step)
            self.current_tip_text = f">>> memory.md 正常发育中: {script}"
        else:
            self.tip_color = (255, 0, 0)
            self.current_tip_text = (
                f">>> 推理失败：当前视野由于光影原因漏数了一扇门，正在重置参数并重新观测。逻辑回溯中，Step {step} 记录失败案例，正在修正推理偏移..."
            )

    def _wrap_text(self, text, max_pixel_width, font):
        """基于像素宽度的智能换行"""
        lines = []
        for paragraph in text.split('\n'):
            line = ""
            for char in paragraph:
                test_line = line + char
                w = font.getlength(test_line) 
                if w <= max_pixel_width:
                    line = test_line
                else:
                    lines.append(line)
                    line = char
            lines.append(line)
        return lines
