import numpy as np


class MazeEnv:
    def __init__(self, grid, start_pos=(0, 0), rewards=None):
        # تحويل الخريطة إلى مصفوفة NumPy ثنائية الأبعاد
        self.grid = np.array(grid, dtype=int)
        self.rows, self.cols = self.grid.shape
        self.start_pos = start_pos

        # قيم المكافآت الافتراضية إذا لم يتم تمريرها
        if rewards is None:
            rewards = {
                "goal": 20.0,
                "trap": -15.0,
                "wall": -1.0,
                "step": -0.5,
            }
        self.rewards = rewards

        # عدد الحركات الممكنة: 0=أعلى، 1=أسفل، 2=يسار، 3=يمين
        self.action_space_size = 4

        # الموقع الحالي للاعب
        self.agent_pos = self.start_pos

    def reset(self):
        """إعادة اللاعب إلى نقطة البداية لبدء جولة جديدة"""
        self.agent_pos = self.start_pos
        return self.agent_pos

    def step(self, action):
        """تنفيذ حركة وإرجاع (next_state, reward, done)"""
        r, c = self.agent_pos

        # 1. حساب الموقع المرشح حسب الحركة
        if action == 0:      # أعلى
            nr, nc = r - 1, c
        elif action == 1:    # أسفل
            nr, nc = r + 1, c
        elif action == 2:    # يسار
            nr, nc = r, c - 1
        elif action == 3:    # يمين
            nr, nc = r, c + 1
        else:
            raise ValueError(f"حركة غير صالحة: {action}. استخدم أرقاماً من 0 إلى 3.")

        # 2. فحص الحدود والجدران أولاً
        out_of_bounds = (nr < 0) or (nr >= self.rows) or (nc < 0) or (nc >= self.cols)
        if out_of_bounds or self.grid[nr, nc] == 1:
            return self.agent_pos, self.rewards["wall"], False

        # 3. الحركة مسموحة: تحديث موقع اللاعب
        self.agent_pos = (nr, nc)
        cell_value = self.grid[nr, nc]

        # 4. تحديد المكافأة وهل انتهت اللعبة
        if cell_value == 2:      # الهدف
            return self.agent_pos, self.rewards["goal"], True
        elif cell_value == -1:   # فخ
            return self.agent_pos, self.rewards["trap"], True
        else:                    # مسار عادي (0)
            return self.agent_pos, self.rewards["step"], False
if __name__ == "__main__":
    # 0 = طريق، 1 = جدار، -1 = فخ، 2 = هدف
    sample_grid = [
        [0, 0, 1, 0],
        [1, 0, -1, 0],
        [0, 0, 0, 2],
    ]

    env = MazeEnv(grid=sample_grid, start_pos=(0, 0))
    state = env.reset()
    print("نقطة البداية:", state)

    # تجربة تحريك اللاعب: يمين (3)، ثم أسفل (1)، ثم يمين (3)
    for act in [3, 1, 3]:
        next_state, reward, done = env.step(act)
        print(f"حركة={act} -> موقع جديد={next_state}, مكافأة={reward}, انتهت={done}")
import numpy as np


class QLearningAgent:
    def __init__(self, rows, cols, actions_count=4, alpha=0.1, gamma=0.9, epsilon=0.2):
        # جدول Q بأبعاد (rows, cols, actions_count) مبدئياً أصفار
        self.q_table = np.zeros((rows, cols, actions_count), dtype=float)
        self.actions_count = actions_count
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def choose_action(self, state, explore=True):
        """اختيار حركة: عشوائية (استكشاف) أو الأفضل حسب Q-table (استغلال)"""
        r, c = state
        if explore and np.random.rand() < self.epsilon:
            return int(np.random.randint(0, self.actions_count))
        return int(np.argmax(self.q_table[r, c]))

    def learn(self, state, action, reward, next_state, done):
        """تحديث قيمة Q(state, action) بناءً على التجربة"""
        r, c = state
        nr, nc = next_state

        current_q = self.q_table[r, c, action]

        # إذا انتهت الجولة فلا توجد مكافأة مستقبلية بعدها
        if done:
            target_q = reward
        else:
            best_next_q = np.max(self.q_table[nr, nc])
            target_q = reward + self.gamma * best_next_q

        self.q_table[r, c, action] = current_q + self.alpha * (target_q - current_q)
import tkinter as tk
from env import MazeEnv  # تأكد أن ملف البيئة اسمه env.py في نفس المجلد


CELL_SIZE = 70  # حجم كل مربع بالبكسل


class MazeGUI:
    def __init__(self, root, env):
        self.root = root
        self.root.title("نظام إنشاء ألعاب ذكية - Reinforcement Learning")
        self.env = env

        # إنشاء لوحة الرسم حسب أبعاد الشبكة
        canvas_width = self.env.cols * CELL_SIZE
        canvas_height = self.env.rows * CELL_SIZE
        self.canvas = tk.Canvas(root, width=canvas_width, height=canvas_height, bg="white")
        self.canvas.pack(padx=10, pady=10)

        # أزرار تحكم يدوية أولية لاختبار الحركة
        controls = tk.Frame(root)
        controls.pack(pady=5)

        tk.Button(controls, text="أعلى", width=8, command=lambda: self.manual_step(0)).grid(row=0, column=1)
        tk.Button(controls, text="يسار", width=8, command=lambda: self.manual_step(2)).grid(row=1, column=0)
        tk.Button(controls, text="أسفل", width=8, command=lambda: self.manual_step(1)).grid(row=1, column=1)
        tk.Button(controls, text="يمين", width=8, command=lambda: self.manual_step(3)).grid(row=1, column=2)
        tk.Button(controls, text="إعادة ضبط", width=10, command=self.reset_game).grid(row=2, column=1, pady=5)

        # ملصق لعرض حالة اللعبة والمكافأة
        self.status_label = tk.Label(root, text="جاهز للعب", font=("Arial", 11))
        self.status_label.pack(pady=5)

        self.draw()

    def get_cell_color(self, val):
        if val == 1:
            return "#222222"   # جدار
        elif val == -1:
            return "#e74c3c"  # فخ
        elif val == 2:
            return "#2ecc71"  # هدف
        return "#ecf0f1"      # طريق عادي

    def draw(self):
        """إعادة رسم الشبكة وموقع اللاعب"""
        self.canvas.delete("all")

        for r in range(self.env.rows):
            for c in range(self.env.cols):
                x1 = c * CELL_SIZE
                y1 = r * CELL_SIZE
                x2 = x1 + CELL_SIZE
                y2 = y1 + CELL_SIZE

                color = self.get_cell_color(self.env.grid[r, c])
                self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="#bdc3c7", width=2)

        # رسم اللاعب كدائرة زرقاء داخل موقعه الحالي
        ar, ac = self.env.agent_pos
        pad = 14
        self.canvas.create_oval(
            ac * CELL_SIZE + pad,
            ar * CELL_SIZE + pad,
            (ac + 1) * CELL_SIZE - pad,
            (ar + 1) * CELL_SIZE - pad,
            fill="#3498db",
            outline="#1f618d",
            width=2,
        )

    def manual_step(self, action):
        next_state, reward, done = self.env.step(action)
        self.draw()
        msg = f"الموقع: {next_state} | المكافأة: {reward}"
        if done:
            msg += " | انتهت الجولة!"
        self.status_label.config(text=msg)

    def reset_game(self):
        state = self.env.reset()
        self.draw()
        self.status_label.config(text=f"تمت إعادة الضبط - البداية: {state}")


if __name__ == "__main__":
    sample_grid = [
        [0, 0, 1, 0],
        [1, 0, -1, 0],
        [0, 0, 0, 2],
    ]
    game_env = MazeEnv(grid=sample_grid, start_pos=(0, 0))
    root = tk.Tk()
    app = MazeGUI(root, game_env)
    root.mainloop()
