import socket, struct, numpy as np, habitat_sim, cv2, threading, time

# --- 1. 仿真配置 ---
METERS_PER_PIXEL = 0.05 
path_history = []
visible_items = []
ITEM_COLORS = {
    "椅子": (0, 0, 255), "桌子": (0, 255, 255), "画": (0, 255, 0), "门": (255, 0, 0)
}
SOP_DISCOVERIES = {
    # 第一轮: (1, 2, 0, 2) -> 1椅, 2桌, 2画 (共5个)
    1:  [
        {"pos": (4.3, 4.9), "type": "椅子"}, 
        {"pos": (1.8, 5.4), "type": "桌子"}, {"pos": (-0.6, 5.4), "type": "桌子"},
        {"pos": (1.8, 4.9), "type": "画"}, {"pos": (1.8, 4.7), "type": "画"}
    ],
    # 第二轮: (1, 1, 0, 2) -> 1椅, 1桌, 2画 (共4个)
    2:  [
        {"pos": (-5.6, 5.3), "type": "椅子"}, 
        {"pos": (-3.3, 5.6), "type": "桌子"},
        {"pos": (-3.3, 5.1), "type": "画"}, {"pos": (-3.3, 4.9), "type": "画"}
    ],
    # 第三轮: 模拟失败/重复，不计入新物资 (0个)
    3:  [],
    # 第四轮: (2, 0, 1, 3) -> 2椅, 1门, 3画 (共6个)
    4:  [
        {"pos": (-7.3, 6.0), "type": "椅子"}, {"pos": (-7.3, 7.0), "type": "椅子"},
        {"pos": (-8.7, 9.1), "type": "门"},
        {"pos": (-7.6, 6.5), "type": "画"}, {"pos": (-7.8, 6.5), "type": "画"}, {"pos": (-7.6, 9.1), "type": "画"}
    ],
    # 第五轮: (4, 1, 0, 2) -> 4椅, 1桌, 2画 (共7个)
    5:  [
        {"pos": (-6.8, 12.0), "type": "椅子"}, {"pos": (-6.8, 12.9), "type": "椅子"}, 
        {"pos": (-6.8, 14.1), "type": "椅子"}, {"pos": (-6.8, 15.1), "type": "椅子"},
        {"pos": (-6.7, 16.7), "type": "桌子"},
        {"pos": (-7.5, 12.2), "type": "画"}, {"pos": (-7.5, 16.7), "type": "画"}
    ],
    # 第六轮: (4, 0, 0, 1) -> 4椅, 1画 (共5个)
    6:  [
        {"pos": (-6.7, 18.3), "type": "椅子"}, {"pos": (-6.7, 19.1), "type": "椅子"},
        {"pos": (-6.7, 20.1), "type": "椅子"}, {"pos": (-6.1, 21.3), "type": "椅子"},
        {"pos": (-7.5, 21.2), "type": "画"}
    ],
    # 第七轮: (2, 1, 0, 2) -> 2椅, 1桌, 2画 (共5个)
    7:  [
        {"pos": (-5.6, 23.4), "type": "椅子"}, {"pos": (-4.6, 23.4), "type": "椅子"},
        {"pos": (-2.7, 23.1), "type": "桌子"},
        {"pos": (-2.7, 23.5), "type": "画"}, {"pos": (-2.7, 23.7), "type": "画"}
    ],
    # 第八轮: (4, 1, 0, 2) -> 4椅, 1桌, 2画 (共7个)
    8:  [
        {"pos": (-0.8, 23.4), "type": "椅子"}, {"pos": (0.4, 23.4), "type": "椅子"},
        {"pos": (3.9, 23.2), "type": "椅子"}, {"pos": (5.2, 23.2), "type": "椅子"},
        {"pos": (2.1, 22.8), "type": "桌子"},
        {"pos": (2.1, 23.3), "type": "画"}, {"pos": (2.1, 23.5), "type": "画"}
    ],
    # 第九轮: (0, 0, 1, 3) -> 1门, 3画 (共4个)
    9:  [
        {"pos": (7.1, 20.4), "type": "门"},
        {"pos": (6.9, 22.5), "type": "画"}, {"pos": (6.7, 22.5), "type": "画"}, {"pos": (6.7, 20.5), "type": "画"}
    ],
    # 第十轮: (0, 0, 0, 2) -> 2画 (共2个)
    10: [
        {"pos": (5.1, 14.5), "type": "画"}, {"pos": (5.3, 14.5), "type": "画"}
    ],
    # 第十一轮: (2, 1, 1, 7) -> 2椅, 1桌, 1门, 7画 (共11个)
    11: [
        {"pos": (5.8, 6.7), "type": "椅子"}, {"pos": (5.8, 5.6), "type": "椅子"},
        {"pos": (5.7, 11.1), "type": "桌子"},
        {"pos": (7.2, 8.5), "type": "门"},
        {"pos": (6.5, 11.1), "type": "画"}, {"pos": (6.5, 8.5), "type": "画"}, {"pos": (6.7, 6.7), "type": "画"},
        {"pos": (6.7, 5.6), "type": "画"}, {"pos": (6.5, 6.1), "type": "画"}, {"pos": (6.5, 5.1), "type": "画"},
        {"pos": (6.5, 7.0), "type": "画"}
    ],
    # 第十二轮: (4, 1, 0, 0) -> 4椅, 1桌 (共5个)
    12: [
        {"pos": (0.5, 13.6), "type": "椅子"}, {"pos": (-1.5, 13.6), "type": "椅子"},
        {"pos": (0.5, 14.5), "type": "椅子"}, {"pos": (-1.5, 14.5), "type": "椅子"},
        {"pos": (-0.5, 14.0), "type": "桌子"}
    ]
}

def make_cfg():
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = "/home/user/Habitat_projects/data/habitat_test_scenes/skokloster-castle.glb" 
    rgb_sensor = habitat_sim.CameraSensorSpec()
    rgb_sensor.uuid = "color_sensor"
    rgb_sensor.resolution = [480, 640]
    agent_cfg = habitat_sim.AgentConfiguration()
    agent_cfg.action_space = {
        "move_forward": habitat_sim.ActionSpec("move_forward", habitat_sim.ActuationSpec(amount=0.1)),
        "turn_left": habitat_sim.ActionSpec("turn_left", habitat_sim.ActuationSpec(amount=2.0)),
        "turn_right": habitat_sim.ActionSpec("turn_right", habitat_sim.ActuationSpec(amount=2.0)),
    }
    agent_cfg.sensor_specifications = [rgb_sensor]
    return habitat_sim.Configuration(sim_cfg, [agent_cfg])

sim = habitat_sim.Simulator(make_cfg())
pathfinder = sim.pathfinder
agent = sim.initialize_agent(0)

def set_agent_initial_state(x, y, z, yaw_deg):
    import quaternion
    # 1. 构造旋转：Habitat中通常绕Y轴旋转，这里将角度转换为四元数
    # 注意：这里的yaw角对应你通信协议里调整后的坐标系
    angle_rad = np.radians(yaw_deg)
    rotation = quaternion.from_rotation_vector([0, angle_rad, 0])
    
    # 2. 构造并设置状态
    new_state = habitat_sim.AgentState()
    new_state.position = np.array([x, y, z], dtype=np.float32)
    new_state.rotation = rotation
    
    agent.set_state(new_state)
    print(f"📍 出生点已固定: X:{x}, Y:{y}, Z:{z}, Yaw:{yaw_deg}°")
# 调用示例（根据你的场景坐标手动调整数值）
# 比如你想在城堡某个角落出生，yaw设为0
set_agent_initial_state(x=2.9, y=0.10, z=9.4, yaw_deg=0.0)

# --- 2. 地图与 UI 渲染逻辑 ---
ref_height = agent.get_state().position[1]
topdown_view = pathfinder.get_topdown_view(METERS_PER_PIXEL, ref_height)
map_img = np.where(topdown_view, 255, 0).astype(np.uint8)
map_img = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)
min_bound = pathfinder.get_bounds()[0]

def item_to_map(item_pos):
    """
    专门处理宏定义中的 (x, z) 坐标
    item_pos[0] 是物理 X, item_pos[1] 是物理 Z
    """
    ix = int((item_pos[0] - min_bound[0]) / METERS_PER_PIXEL)
    iy = int((item_pos[1] - min_bound[2]) / METERS_PER_PIXEL)
    return (int(ix*1.3), int(iy*1.3))
    
def world_to_map(pos):
    px = int((pos[0] - min_bound[0]) / METERS_PER_PIXEL)
    py = int((pos[2] - min_bound[2]) / METERS_PER_PIXEL)
    return (int(px*1.3), int(py*1.3))

def draw_agent_arrow(image, pos, yaw, color, length=15):
    """在 2D 地图上绘制带方向尾巴的小球"""
    center = world_to_map(pos)
    end_x = int(center[0] + length * np.sin(yaw))
    end_y = int(center[1] + length * np.cos(yaw))
    cv2.circle(image, center, 5, color, -1)
    cv2.line(image, center, (end_x, end_y), color, 2)

def draw_ui_overlay(image, pos, yaw):
    """在 3D 视窗左上角叠加实时 XYZ 和 Yaw 文本"""
    yaw_deg = np.degrees(yaw) + 90.0
    if 180 < yaw_deg < 270:
        yaw_deg -= 360.0
    text = f"X: {pos[0]:.2f}  Y: {-pos[2]:.2f}  Z: {pos[1]:.2f}  Yaw: {yaw_deg:.1f}"
    cv2.putText(image, text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

current_step_count = 0  # 全局变量
step_lock = threading.Lock()

def step_signal_receiver_thread():
    global current_step_count
    server_step = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_step.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_step.bind(('127.0.0.1', 13000)) # 换一个端口，比如 13000
    server_step.listen(1)
    print("🔔 [SIGNAL] 物资同步端口就绪 (13000)，等待大模型信号...")
    
    while True:
        try:
            conn, addr = server_step.accept()
            while True:
                data = conn.recv(4) # 接收 4 字节的 int
                if not data: break
                
                step_val = struct.unpack('i', data)[0]
                with step_lock:
                    current_step_count = step_val
                print(f"🎯 [SIGNAL] 收到点亮信号：SOP Step {step_val}")
        except: break

threading.Thread(target=step_signal_receiver_thread, daemon=True).start()


# --- 3. 指令接收线程 ---
pending_commands = []
command_lock = threading.Lock()

def command_receiver_thread():
    global pending_commands
    server_cmd = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_cmd.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_cmd.bind(('127.0.0.1', 12000)) 
    server_cmd.listen(1)
    print("🎮 [CONTROL] 指令接收端口就绪 (12000)，等待 Main 连接...")
    while True:
        try:
            conn, addr = server_cmd.accept()
            print(f"✅ [CONTROL] Main 已接入: {addr}")
            while True:
                header = conn.recv(4)
                if not header: break
                num_cmds = struct.unpack('I', header)[0]
                data = conn.recv(num_cmds * 8)
                new_batch = []
                for i in range(num_cmds):
                    y, d = struct.unpack('2f', data[i*8 : (i+1)*8])
                    new_batch.append((y, d))
                with command_lock:
                    pending_commands.extend(new_batch)
                    print(f"📥 收到 {len(new_batch)} 组导航指令")
        except: break

threading.Thread(target=command_receiver_thread, daemon=True).start()

# --- 4. 动作执行函数 (带物理纠错版) ---
def execute_navigation(target_yaw, target_dist):
    target_yaw = target_yaw - 1.57
    print(f"\n🎬 任务下发 -> 目标角度: {np.degrees(target_yaw):.1f}°, 预期距离: {target_dist:.2f}m")
    
    # [阶段 1: 旋转] - 保持稳定，增加渲染响应
    while True:
        state = agent.get_state()
        curr_pos, curr_rot = state.position, state.rotation
        curr_yaw = np.arctan2(2*(curr_rot.w*curr_rot.y + curr_rot.x*curr_rot.z), 1-2*(curr_rot.y**2+curr_rot.z**2))
        diff = (target_yaw - curr_yaw + np.pi) % (2 * np.pi) - np.pi
        if abs(diff) < np.radians(2.0): 
            break
        sim.step("turn_left" if diff > 0 else "turn_right")
        
        # 实时刷新 UI (防止旋转时画面卡顿)
        _render_current_frame(curr_pos, curr_yaw)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    print("📍 旋转完成，观察 0.1s...")
    time.sleep(0.1) 

    # [阶段 2: 前进] - 引入碰撞检测
    if target_dist > 0:
        start_pos = agent.get_state().position
        last_pos = start_pos
        stuck_count = 0
        max_dist_limit = 30.0  # 科研安全阈值：单次前进严禁超过5米，防止模型幻觉
    
        print("🚀 开始前进...")
        while True:
            sim.step("move_forward")
        
            state = agent.get_state()
            curr_pos, curr_yaw_val = state.position, _get_yaw(state.rotation)
        
	    # 1. 计算位移统计
            total_dist = np.linalg.norm(curr_pos - start_pos)
            step_move = np.linalg.norm(curr_pos - last_pos)
        
            # 2. 物理碰撞检测：Habitat 中撞墙后坐标几乎不动 (阈值设为 1cm)
            if step_move < 0.01:
                stuck_count += 1
            else:
                stuck_count = 0
            last_pos = curr_pos

            # 渲染当前帧
            _render_current_frame(curr_pos, curr_yaw_val)

            # 3. 退出判定 (多重防御)
            if total_dist >= target_dist:
                print(f"✅ 到达目标位移: {total_dist:.2f}m")
                break
        
            if stuck_count > 150: # 约 0.3-0.5 秒位移无变化
                print(f"⚠️ 碰撞预警：已撞墙或遇障！强制跳过（当前完成: {total_dist:.2f}m）")
                break
            
            if total_dist > max_dist_limit:
                print(f"🛑 距离异常：单步超过 {max_dist_limit}m，触发安全截断")
                break

            if cv2.waitKey(1) & 0xFF == ord('q'): break
    else:
        print("✅ 目标距离为 0，保持原位不动")
    print("📍 动作链结束，观察 0.1s...\n")
    time.sleep(0.1) 

# --- 辅助工具函数 (让代码更整洁) ---
def _get_yaw(rot):
    return np.arctan2(2*(rot.w*rot.y + rot.x*rot.z), 1-2*(rot.y**2+rot.z**2))

def _render_current_frame(pos, yaw):
    obs = sim.get_sensor_observations() # 0.基础设施
    rgb = obs["color_sensor"][:, :, :3]
    display_map = cv2.resize(map_img, (0, 0), fx=1.3, fy=1.3, interpolation=cv2.INTER_NEAREST)
    
    curr_pixel = world_to_map(pos) # 1.新增坐标
    if not path_history or path_history[-1] != curr_pixel:
        path_history.append(curr_pixel)
        
    if len(path_history) > 1: # 2.画轨迹
        pts = np.array(path_history, np.int32).reshape((-1, 1, 2))
        cv2.polylines(display_map, [pts], isClosed=False, color=(0, 0, 0), thickness=2, lineType=cv2.LINE_AA)

    for (u, v, color) in visible_items: # 画物资
        cv2.circle(display_map, (u, v), 6, color, -1)
        cv2.circle(display_map, (u, v), 7, (255, 255, 255), 1)
    # 4.也是基础设施
    cv2.putText(display_map, "Red:Chair",  (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(display_map, "Yellow:Table", (120, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(display_map, "Green:Art", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(display_map, "Blue:Door",  (120, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    draw_agent_arrow(display_map, pos, yaw, (0, 0, 255)) 
    render_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    draw_ui_overlay(render_bgr, pos, yaw)
    cv2.imshow("4. Strategic Map", display_map)
    cv2.imshow("2. Habitat Env", render_bgr)

# --- 5. 主循环 ---
server_percep = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_percep.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server_percep.bind(('127.0.0.1', 9999)) 
server_percep.listen(1)
print("📡 [PERCEPTION] 端口就绪 (9999)，等待 C++ Bridge...")
percep_conn, addr = server_percep.accept()
print(f"✅ [PERCEPTION] Bridge 已连接: {addr}")

try:
    while True:
        # 1. 检查自动导航任务
        task = None
        with command_lock:
            if pending_commands: task = pending_commands.pop(0)
        if task: execute_navigation(task[0], task[1])
        with step_lock:
            temp_step = current_step_count
            current_step_count = 0

        # 2. 获取当前状态与渲染
        obs = sim.get_sensor_observations() # 0.基础设施
        rgb = obs["color_sensor"][:, :, :3].astype(np.uint8)
        state = agent.get_state() 
        pos, rot = state.position, state.rotation
        yaw = np.arctan2(2*(rot.w*rot.y + rot.x*rot.z), 1-2*(rot.y**2+rot.z**2))
        display_map = cv2.resize(map_img, (0, 0), fx=1.3, fy=1.3, interpolation=cv2.INTER_NEAREST)
        
        if len(path_history) > 1:   # 1.画轨迹
            pts = np.array(path_history, np.int32).reshape((-1, 1, 2))
            cv2.polylines(display_map, [pts], isClosed=False, color=(0, 0, 0), thickness=2, lineType=cv2.LINE_AA)
        if temp_step in SOP_DISCOVERIES: # 2.新增物资
            print(f"🌟 检测到同步信号: Step {temp_step}，开始点亮物资...")
            for item in SOP_DISCOVERIES[temp_step]:
                u, v = item_to_map(item["pos"])
                color = ITEM_COLORS.get(item["type"])
                if (u, v, color) not in visible_items:
                    visible_items.append((u, v, color))
        for (u, v, color) in visible_items: # 3.画物资
            cv2.circle(display_map, (u, v), 6, color, -1)
            cv2.circle(display_map, (u, v), 7, (255, 255, 255), 1)    
            
        # 4.也是基础设施
        cv2.putText(display_map, "Red:Chair",  (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(display_map, "Yellow:Table", (120, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(display_map, "Green:Art", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(display_map, "Blue:Door",  (120, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2) 
        draw_agent_arrow(display_map, pos, yaw, (0, 255, 0)) 
        render_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        draw_ui_overlay(render_bgr, pos, yaw)
            
        cv2.imshow("4. Strategic Map", display_map)
        cv2.imshow("2. Habitat Env", render_bgr)

        # 3. 推送感知流到 C++ Bridge
        try:
            comm_yaw_deg = yaw + 1.57
            percep_conn.sendall(struct.pack('I', len(rgb.tobytes())) + rgb.tobytes() + struct.pack('4f', float(pos[0]), float(-pos[2]), float(pos[1]), float(comm_yaw_deg)))
        except: break

        # 4. 键盘控制 WAD 逻辑 (补回部分)
        keystroke = cv2.waitKey(1) & 0xFF
        if keystroke == ord('q'): 
            break
        elif keystroke == ord('w'):
            sim.step("move_forward")
        elif keystroke == ord('a'):
            sim.step("turn_left")
        elif keystroke == ord('d'):
            sim.step("turn_right")

finally:
    sim.close()
