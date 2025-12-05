import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import joblib
import time
from collections import deque, Counter
import pygame
import os
import threading
from PIL import Image, ImageDraw, ImageFont, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox
from gtts import gTTS
import io
import tempfile

# Khởi tạo pygame để phát âm thanh
pygame.mixer.init()

class SignLanguageRecognizer:
    def __init__(self):
        # Khởi tạo MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False, 
            max_num_hands=2, 
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Load model và scaler
        try:
            self.model = tf.keras.models.load_model('sign_language_model_improved8.h5')
            self.scaler = joblib.load('scaler_improved8.pkl')
        except:
            print("Không tìm thấy mô hình. Vui lòng kiểm tra lại.")
            exit()
        
        # Khởi tạo các biến
        self.initialize_variables()
        
        # Tạo giao diện
        self.create_gui()
        
    def initialize_variables(self):
        # Danh sách nhãn
        self.labels = [
            'A', 'B', 'C', 'D', 'D_', 'E', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'X', 'Y',
            'Xin_chao', 'Cam_on', 'Toi', 'Ban', 'Me', 'Cha', 'An', 'Uong', 'Nha', 'Ten', 'Tot', 'Xau', 'Yeu', 'Khong', 'Hoi',
            '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
            'Dau_mu_A', 'Dau_mu_O', 'Dau_moc'
        ]
        
        # Phân loại nhãn
        self.alphabet = ['A', 'B', 'C', 'D', 'D_', 'E', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'X', 'Y',
                        'A_', 'A^','E_', 'O_', 'O,', 'U,']
        self.whole_words = ['Xin_chao', 'Cam_on', 'Toi', 'Ban', 'Me', 'Cha', 'An', 'Uong', 'Nha', 'Ten', 'Tot', 'Xau', 'Yeu', 'Khong', 'Hoi']
        self.numbers = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
        
        # Bảng chuyển đổi hiển thị
        self.label_display_map = {
            'A_': 'Ă','A^': 'Â', 'E_': 'Ê', 'O_': 'Ô', 'O,': 'Ơ', 'U,': 'Ư', 'D_': 'Đ',
            'Xin_chao': 'Xin chào', 'Cam_on': 'Cảm ơn', 'Toi': 'Tôi', 'Ban': 'Bạn',
            'Me': 'Mẹ', 'Cha': 'Cha', 'An': 'Ăn', 'Uong': 'Uống', 'Nha': 'Nhà',
            'Ten': 'Tên', 'Tot': 'Tốt', 'Xau': 'Xấu', 'Yeu': 'Yêu', 'Khong': 'Không', 'Hoi': 'Hỏi'
        }
        
        # Biến quản lý dự đoán - Tối ưu hóa tốc độ
        self.prediction_buffer = deque(maxlen=5)  # Giảm buffer để phản hồi nhanh hơn
        self.last_prediction_time = 0
        self.prediction_interval = 0.12  # Giảm từ 0.15 để nhanh hơn
        self.current_label = "Đang chờ nhận diện"
        self.current_confidence = 0.0
        
        # Biến quản lý văn bản
        self.text_buffer = []
        self.sentence_buffer = ""
        self.current_word_buffer = ""
        self.last_recognized_label = None
        self.max_sentence_length = 100
        
        # Biến quản lý thời gian - Tối ưu hóa
        self.word_separation_time = 1.5    # Giảm từ 2.0
        self.letter_separation_time = 0.6  # Giảm từ 0.8
        self.last_word_time = 0
        self.last_letter_time = 0
        
        # Biến theo dõi nhãn ổn định
        self.stable_label = None
        self.stable_label_count = 0
        self.stable_threshold = 2  # Giảm từ 3 để nhanh hơn
        
        # Biến cho chức năng đọc
        self.is_speaking = False
        self.auto_speak_timeout = 4  # Giảm từ 5
        self.last_detection_time = time.time()
        self.speech_lock = threading.Lock()
        
        # Chế độ nhập liệu
        self.INPUT_MODE_NORMAL = 0
        self.INPUT_MODE_SPELLING = 1
        self.input_mode = self.INPUT_MODE_NORMAL
        self.mode_toggle_time = 0
        
        # Dictionary kết hợp dấu
        self.diacritics_combinations = {
            ('A', 'Dau_mu_A'): 'A_',
            ('A', 'Dau_mu_O'): 'A^',
            ('O', 'Dau_mu_O'): 'O_',
            ('O', 'Dau_moc'): 'O,',
            ('U', 'Dau_moc'): 'U,',
            ('E', 'Dau_mu_O'): 'E_'
        }
        
        # Webcam
        self.cap = None
        self.is_running = False
        
    def create_gui(self):
        """Tạo giao diện chính với thiết kế fully responsive"""
        self.root = tk.Tk()
        self.root.title("Nhận Dạng Ngôn Ngữ Ký Hiệu Việt Nam")
        
        # Lấy kích thước màn hình
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        
        # Tính toán kích thước cửa sổ khởi đầu (70% màn hình)
        initial_width = int(screen_width * 0.7)
        initial_height = int(screen_height * 0.7)
        
        # Tính toán vị trí để căn giữa
        x = (screen_width - initial_width) // 2
        y = (screen_height - initial_height) // 2
        
        # Đặt kích thước và vị trí cửa sổ với kích thước tối thiểu nhỏ hơn
        self.root.geometry(f"{initial_width}x{initial_height}+{x}+{y}")
        self.root.minsize(600, 400)  # Kích thước tối thiểu nhỏ hơn
        self.root.configure(bg='#f0f0f0')
        
        # Cho phép cửa sổ thay đổi kích thước
        self.root.resizable(True, True)
        
        # Tạo main container với PanedWindow để có thể điều chỉnh kích thước
        self.main_paned = ttk.PanedWindow(self.root, orient='horizontal')
        self.main_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Style configuration với font size tự động
        self.setup_styles()
        
        # Tạo phần bên trái (video + text)
        self.create_left_panel()
        
        # Tạo phần bên phải (controls)
        self.create_right_panel()
        
        # Bind events cho responsive design
        self.root.bind('<Configure>', self.on_window_configure)
        self.root.bind('<Escape>', lambda e: self.stop_recognition())
        self.root.bind('<space>', lambda e: self.complete_word())
        self.root.bind('<Return>', lambda e: self.complete_sentence())
        
        # Bind keyboard shortcuts
        self.root.bind('<F1>', lambda e: self.toggle_input_mode())
        self.root.bind('<F2>', lambda e: self.speak_current())
        
    def setup_styles(self):
        """Thiết lập styles với font size responsive"""
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        # Cập nhật styles ban đầu
        self.update_styles()
        
    def update_styles(self):
        """Cập nhật styles theo kích thước cửa sổ hiện tại"""
        try:
            window_width = self.root.winfo_width()
            window_height = self.root.winfo_height()
        except:
            window_width = 800
            window_height = 600
        
        # Tính toán font size tự động dựa trên kích thước cửa sổ
        base_font_size = max(7, min(14, int(window_width / 80)))
        title_font_size = max(10, min(20, int(window_width / 60)))
        button_font_size = max(6, min(12, int(window_width / 90)))
        
        # Cập nhật styles
        self.style.configure('Title.TLabel', 
                           font=('Segoe UI', title_font_size, 'bold'),
                           background='#2c3e50',
                           foreground='white',
                           padding=max(5, int(window_width / 200)))
        
        self.style.configure('MainFrame.TFrame', 
                           background='#f0f0f0',
                           relief='flat')
        
        self.style.configure('Card.TFrame',
                           background='white',
                           relief='solid',
                           borderwidth=1,
                           padding=max(3, int(window_width / 300)))
        
        self.style.configure('Status.TLabel', 
                           font=('Segoe UI', base_font_size),
                           background='white',
                           foreground='#2c3e50')
        
        self.style.configure('Mode.TLabel', 
                           font=('Segoe UI', base_font_size + 1, 'bold'),
                           background='white',
                           foreground='#27ae60')
        
        self.style.configure('Spelling.TLabel', 
                           font=('Segoe UI', base_font_size + 2, 'bold'),
                           background='white',
                           foreground='#e74c3c')
        
        button_padding = max(3, int(window_width / 400))
        
        self.style.configure('Accent.TButton',
                           font=('Segoe UI', button_font_size, 'bold'),
                           background='#3498db',
                           foreground='white',
                           padding=button_padding)
        
        self.style.configure('Danger.TButton',
                           font=('Segoe UI', button_font_size, 'bold'),
                           background='#e74c3c',
                           foreground='white',
                           padding=button_padding)
        
        self.style.configure('Success.TButton',
                           font=('Segoe UI', button_font_size, 'bold'),
                           background='#27ae60',
                           foreground='white',
                           padding=button_padding)
        
        self.style.configure("Custom.Horizontal.TProgressbar",
                           background='#3498db',
                           troughcolor='#ecf0f1')
        
        # Cập nhật font cho text widgets nếu đã được tạo
        if hasattr(self, 'current_sentence'):
            self.current_sentence.configure(font=('Segoe UI', base_font_size))
        if hasattr(self, 'text_history'):
            self.text_history.configure(font=('Segoe UI', max(7, base_font_size - 1)))
    
    def create_left_panel(self):
        """Tạo panel bên trái chứa video và text"""
        self.left_frame = ttk.Frame(self.main_paned, style='MainFrame.TFrame')
        self.main_paned.add(self.left_frame, weight=3)
        
        # Cấu hình grid cho left panel - Ưu tiên camera lớn hơn
        self.left_frame.grid_rowconfigure(0, weight=0)  # Title
        self.left_frame.grid_rowconfigure(1, weight=4)  # Video (tăng từ 2 lên 4)
        self.left_frame.grid_rowconfigure(2, weight=0)  # Text title
        self.left_frame.grid_rowconfigure(3, weight=1)  # Text area (giữ nguyên 1)
        self.left_frame.grid_columnconfigure(0, weight=1)
        
        # Title
        title_frame = ttk.Frame(self.left_frame, style='Title.TLabel')
        title_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 5))
        title_frame.grid_columnconfigure(0, weight=1)
        
        self.title_label = ttk.Label(title_frame, 
                                   text="🤟 NHẬN DẠNG NGÔN NGỮ KÝ HIỆU VIỆT NAM", 
                                   style='Title.TLabel')
        self.title_label.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        # Video container với responsive design
        video_card = ttk.Frame(self.left_frame, style='Card.TFrame')
        video_card.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=2)
        video_card.grid_rowconfigure(1, weight=1)
        video_card.grid_columnconfigure(0, weight=1)
        
        self.video_title = ttk.Label(video_card, text="📹 Video Stream", 
                                   style='Status.TLabel')
        self.video_title.grid(row=0, column=0, pady=3)
        
        # Video label với background và responsive sizing - Fill toàn bộ container
        self.video_label = ttk.Label(video_card, background='#2c3e50', text="Camera sẽ hiển thị ở đây")
        self.video_label.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=0, pady=0)
        
        # Text area title
        text_title = ttk.Label(self.left_frame, text="📝 Văn Bản", 
                             style='Status.TLabel')
        text_title.grid(row=2, column=0, pady=(10, 2), sticky=tk.W)
        
        # Text area với responsive design - Giảm kích thước để ưu tiên camera
        text_container = ttk.Frame(self.left_frame, style='Card.TFrame')
        text_container.grid(row=3, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=2)
        text_container.grid_rowconfigure(1, weight=1)
        text_container.grid_rowconfigure(3, weight=1)  # Giảm từ weight=2 xuống weight=1
        text_container.grid_columnconfigure(0, weight=1)
        
        # Current sentence
        current_label = ttk.Label(text_container, 
                                text="Câu hiện tại:", 
                                style='Status.TLabel')
        current_label.grid(row=0, column=0, sticky=tk.W, padx=5, pady=(5, 2))
        
        self.current_sentence = tk.Text(text_container, 
                                      height=1,  # Giảm từ 2 xuống 1
                                      wrap=tk.WORD, 
                                      bg='#f8f9fa',
                                      fg='#2c3e50',
                                      relief='solid',
                                      borderwidth=1)
        self.current_sentence.grid(row=1, column=0, sticky=(tk.W, tk.E), padx=5, pady=2)
        
        # History
        history_label = ttk.Label(text_container, 
                                text="Lịch sử:", 
                                style='Status.TLabel')
        history_label.grid(row=2, column=0, sticky=tk.W, padx=5, pady=(5, 2))
        
        # History text với scrollbar - Kích thước nhỏ hơn
        history_frame = ttk.Frame(text_container)
        history_frame.grid(row=3, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=(2, 5))
        history_frame.grid_rowconfigure(0, weight=1)
        history_frame.grid_columnconfigure(0, weight=1)
        
        self.text_history = tk.Text(history_frame, 
                                  height=3,  # Thêm height cố định nhỏ
                                  wrap=tk.WORD, 
                                  bg='#f8f9fa',
                                  fg='#2c3e50',
                                  relief='solid',
                                  borderwidth=1)
        self.text_history.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        history_scrollbar = ttk.Scrollbar(history_frame, command=self.text_history.yview)
        history_scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.text_history.config(yscrollcommand=history_scrollbar.set)
        
    def create_right_panel(self):
        """Tạo panel bên phải chứa controls"""
        self.right_frame = ttk.Frame(self.main_paned, style='MainFrame.TFrame')
        self.main_paned.add(self.right_frame, weight=1)
        
        # Cấu hình grid cho right panel
        self.right_frame.grid_rowconfigure(0, weight=0)  # Status
        self.right_frame.grid_rowconfigure(1, weight=0)  # Spelling
        self.right_frame.grid_rowconfigure(2, weight=0)  # Controls
        self.right_frame.grid_rowconfigure(3, weight=1)  # Spacer
        self.right_frame.grid_columnconfigure(0, weight=1)
        
        # Status card
        status_card = ttk.Frame(self.right_frame, style='Card.TFrame')
        status_card.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=2)
        status_card.grid_columnconfigure(0, weight=1)
        
        status_title = ttk.Label(status_card, text="📊 Trạng Thái", 
                               style='Status.TLabel')
        status_title.grid(row=0, column=0, pady=3)
        
        self.mode_label = ttk.Label(status_card, text="Chế độ: Từ nguyên", style='Mode.TLabel')
        self.mode_label.grid(row=1, column=0, pady=2)
        
        self.detection_label = ttk.Label(status_card, text="Đang chờ...", style='Status.TLabel')
        self.detection_label.grid(row=2, column=0, pady=2)
        
        # Confidence
        confidence_frame = ttk.Frame(status_card, style='Card.TFrame')
        confidence_frame.grid(row=3, column=0, pady=3, padx=10, sticky=(tk.W, tk.E))
        confidence_frame.grid_columnconfigure(0, weight=1)
        
        self.confidence_label = ttk.Label(confidence_frame, text="Độ tin cậy: 0%", style='Status.TLabel')
        self.confidence_label.grid(row=0, column=0)
        
        self.confidence_progress = ttk.Progressbar(confidence_frame, 
                                                 mode='determinate',
                                                 style="Custom.Horizontal.TProgressbar")
        self.confidence_progress.grid(row=1, column=0, pady=2, sticky=(tk.W, tk.E))
        
        # Spelling card
        spelling_card = ttk.Frame(self.right_frame, style='Card.TFrame')
        spelling_card.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=2)
        spelling_card.grid_columnconfigure(0, weight=1)
        
        spelling_title = ttk.Label(spelling_card, text="✍️ Từ Đang Đánh Vần", 
                                 style='Status.TLabel')
        spelling_title.grid(row=0, column=0, pady=3)
        
        self.spelling_label = ttk.Label(spelling_card, 
                                      text="", 
                                      style='Spelling.TLabel')
        self.spelling_label.grid(row=1, column=0, pady=5)
        
        # Control buttons
        control_card = ttk.Frame(self.right_frame, style='Card.TFrame')
        control_card.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=2)
        control_card.grid_columnconfigure(0, weight=1)
        
        control_title = ttk.Label(control_card, text="🎛️ Điều Khiển", 
                                style='Status.TLabel')
        control_title.grid(row=0, column=0, pady=3)
        
        button_frame = ttk.Frame(control_card, style='Card.TFrame')
        button_frame.grid(row=1, column=0, pady=3, padx=5, sticky=(tk.W, tk.E))
        button_frame.grid_columnconfigure(0, weight=1)
        button_frame.grid_columnconfigure(1, weight=1)
        
        self.start_button = ttk.Button(button_frame, 
                                     text="▶️ Bắt Đầu", 
                                     command=self.start_recognition,
                                     style='Success.TButton')
        self.start_button.grid(row=0, column=0, padx=1, pady=1, sticky=(tk.W, tk.E))
        
        self.stop_button = ttk.Button(button_frame, 
                                    text="⏹️ Dừng", 
                                    command=self.stop_recognition,
                                    style='Danger.TButton')
        self.stop_button.grid(row=0, column=1, padx=1, pady=1, sticky=(tk.W, tk.E))
        self.stop_button.state(['disabled'])
        
        self.mode_button = ttk.Button(button_frame, 
                                    text="🔄 Đổi Chế Độ", 
                                    command=self.toggle_input_mode,
                                    style='Accent.TButton')
        self.mode_button.grid(row=1, column=0, padx=1, pady=1, sticky=(tk.W, tk.E))
        
        self.speak_button = ttk.Button(button_frame, 
                                     text="🔊 Đọc Câu", 
                                     command=self.speak_current,
                                     style='Accent.TButton')
        self.speak_button.grid(row=1, column=1, padx=1, pady=1, sticky=(tk.W, tk.E))
        
        # Help text
        help_frame = ttk.Frame(self.right_frame, style='Card.TFrame')
        help_frame.grid(row=3, column=0, sticky=(tk.W, tk.E, tk.N), pady=5)
        
        help_text = ttk.Label(help_frame, 
                            text="Phím tắt:\nESC: Dừng\nSpace: Hoàn thành từ\nEnter: Hoàn thành câu\nF1: Đổi chế độ\nF2: Đọc câu", 
                            style='Status.TLabel',
                            justify=tk.LEFT)
        help_text.grid(row=0, column=0, padx=5, pady=5)
    
    def on_window_configure(self, event):
        """Xử lý khi thay đổi kích thước cửa sổ"""
        if event.widget == self.root:
            # Cập nhật styles theo kích thước mới
            self.root.after_idle(self.update_styles)
    
    def get_video_size(self):
        """Tính toán kích thước video để fill toàn bộ container"""
        try:
            container_width = self.video_label.winfo_width()
            container_height = self.video_label.winfo_height()
            
            if container_width <= 1 or container_height <= 1:
                return 480, 360
            
            # Trả về chính xác kích thước container để fill toàn bộ
            # Đảm bảo kích thước tối thiểu
            video_width = max(320, container_width)
            video_height = max(240, container_height)
            
            return video_width, video_height
        except:
            return 480, 360

    def normalize_landmarks(self, landmarks):
        """Chuẩn hóa landmarks"""
        if landmarks.ndim == 1:
            points = landmarks.reshape(21, 3)
        else:
            return np.array([self.normalize_landmarks(lm) for lm in landmarks])
        
        wrist = points[0]
        centered = points - wrist
        
        max_dist = np.max(np.sqrt(np.sum(centered**2, axis=1)))
        if max_dist > 0:
            normalized = centered / max_dist
        else:
            normalized = centered
        
        return normalized.flatten()
    
    def extract_angle_features(self, landmarks):
        """Trích xuất đặc trưng góc"""
        if landmarks.ndim > 1:
            return np.array([self.extract_angle_features(lm) for lm in landmarks])
        
        points = landmarks.reshape(21, 3)
        fingertips = [4, 8, 12, 16, 20]
        
        wrist = points[0]
        finger_vectors = [points[tip] - wrist for tip in fingertips]
        
        features = []
        
        for i in range(len(finger_vectors)-1):
            v1 = finger_vectors[i]
            v2 = finger_vectors[i+1]
            
            v1_norm = np.linalg.norm(v1)
            v2_norm = np.linalg.norm(v2)
            
            if v1_norm > 0 and v2_norm > 0:
                v1 = v1 / v1_norm
                v2 = v2 / v2_norm
                cos_angle = np.clip(np.dot(v1, v2), -1.0, 1.0)
                features.append(cos_angle)
            else:
                features.append(0)
        
        middle_length = np.linalg.norm(finger_vectors[2])
        if middle_length > 0:
            for i, vec in enumerate(finger_vectors):
                if i != 2:
                    ratio = np.linalg.norm(vec) / middle_length
                    features.append(ratio)
        else:
            features.extend([0, 0, 0, 0])
        
        return np.array(features)
    
    def combine_features(self, landmarks):
        """Kết hợp features"""
        normalized = self.normalize_landmarks(landmarks)
        angle_features = self.extract_angle_features(landmarks)
        
        if normalized.ndim > 1:
            return np.hstack([normalized, np.array(angle_features)])
        else:
            return np.concatenate([normalized, angle_features])
    
    def convert_label_for_display(self, label):
        """Chuyển đổi nhãn để hiển thị"""
        return self.label_display_map.get(label, label)
    
    def text_to_speech(self, text, lang='vi'):
        """Chuyển văn bản thành giọng nói bằng gTTS"""
        with self.speech_lock:
            if not text.strip():
                return
                
            def speak_text():
                temp_file = None
                try:
                    self.is_speaking = True
                    display_text = self.convert_label_for_display(text)
                    
                    # Tạo đối tượng gTTS
                    tts = gTTS(text=display_text, lang=lang, slow=False)
                    
                    # Tạo file tạm thời với suffix .mp3
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp_file:
                        temp_file = tmp_file.name
                        tts.save(temp_file)
                    
                    # Phát âm thanh bằng pygame
                    pygame.mixer.music.load(temp_file)
                    pygame.mixer.music.play()
                    
                    # Chờ đến khi phát xong
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.1)
                    
                    self.is_speaking = False
                    
                except Exception as e:
                    print(f"Lỗi khi chuyển đổi văn bản thành giọng nói: {e}")
                    self.is_speaking = False
                    
                finally:
                    # Xóa file tạm
                    if temp_file and os.path.exists(temp_file):
                        try:
                            pygame.mixer.music.unload()  # Giải phóng file
                            os.remove(temp_file)
                        except Exception as e:
                            print(f"Lỗi khi xóa file tạm: {e}")
            
            thread = threading.Thread(target=speak_text, daemon=True)
            thread.start()
    
    def add_letter_to_word(self, letter):
        """Thêm chữ cái vào từ"""
        if letter in self.alphabet or letter in self.numbers:
            display_letter = self.convert_label_for_display(letter)
            self.current_word_buffer += display_letter
            self.last_letter_time = time.time()
            self.spelling_label.config(text=self.current_word_buffer)
    
    def replace_last_letter_with_diacritic(self, combined_letter):
        """Thay thế ký tự cuối cùng bằng ký tự có dấu"""
        if self.current_word_buffer:
            # Xóa ký tự cuối
            self.current_word_buffer = self.current_word_buffer[:-1]
            # Thêm ký tự có dấu
            display_letter = self.convert_label_for_display(combined_letter)
            self.current_word_buffer += display_letter
            self.last_letter_time = time.time()
            self.spelling_label.config(text=self.current_word_buffer)
    
    def add_word_to_sentence(self, word):
        """Thêm từ vào câu"""
        if not word:
            return
        display_word = self.convert_label_for_display(word)
        if self.sentence_buffer and not self.sentence_buffer.endswith(' '):
            self.sentence_buffer += ' '
        self.sentence_buffer += display_word
        self.last_word_time = time.time()
        
        # Cập nhật giao diện
        self.current_sentence.delete(1.0, tk.END)
        self.current_sentence.insert(1.0, self.sentence_buffer)
        
        self.current_word_buffer = ""
        self.spelling_label.config(text="")
        
        if len(self.sentence_buffer) > self.max_sentence_length:
            self.complete_sentence()
    
    def complete_word(self):
        """Hoàn thành từ hiện tại"""
        if self.input_mode == self.INPUT_MODE_SPELLING and self.current_word_buffer:
            self.add_word_to_sentence(self.current_word_buffer)
    
    def complete_sentence(self):
        """Hoàn thành câu"""
        if self.sentence_buffer:
            self.text_buffer.append(self.sentence_buffer)
            self.text_history.insert(tk.END, self.sentence_buffer + "\n")
            self.text_history.see(tk.END)
            self.sentence_buffer = ""
            self.current_sentence.delete(1.0, tk.END)
    
    def toggle_input_mode(self):
        """Chuyển đổi chế độ"""
        current_time = time.time()
        if current_time - self.mode_toggle_time < 1:
            return
        
        if self.input_mode == self.INPUT_MODE_NORMAL:
            self.input_mode = self.INPUT_MODE_SPELLING
            self.mode_label.config(text="Chế độ: Đánh vần từ")
        else:
            self.input_mode = self.INPUT_MODE_NORMAL
            if self.current_word_buffer:
                self.add_word_to_sentence(self.current_word_buffer)
            self.mode_label.config(text="Chế độ: Từ nguyên")
        
        self.mode_toggle_time = current_time
    
    def speak_current(self):
        """Đọc câu/từ hiện tại"""
        if self.sentence_buffer:
            self.text_to_speech(self.sentence_buffer)
        elif self.current_word_buffer:
            self.text_to_speech(self.current_word_buffer)
    
    def process_diacritic(self, label):
        """Xử lý logic kết hợp dấu tiếng Việt"""
        if label.startswith('Dau_'):
            # Đây là dấu, kiểm tra ký tự cuối cùng trong buffer
            if self.current_word_buffer:
                last_char = self.current_word_buffer[-1]
                
                # Tìm ký tự gốc tương ứng
                base_char = None
                for key, value in self.label_display_map.items():
                    if value == last_char and key in ['A', 'E', 'O', 'U']:
                        base_char = key
                        break
                
                # Nếu không tìm thấy trong map, kiểm tra trực tiếp
                if not base_char and last_char in ['A', 'E', 'O', 'U']:
                    base_char = last_char
                
                if base_char:
                    # Kiểm tra kết hợp
                    combination = (base_char, label)
                    if combination in self.diacritics_combinations:
                        # Kết hợp thành công
                        combined = self.diacritics_combinations[combination]
                        self.replace_last_letter_with_diacritic(combined)
                        return None  # Không cần xử lý thêm
            
            # Bỏ qua dấu nếu không kết hợp được
            return None
        else:
            # Không phải dấu, xử lý bình thường
            return label
    
    def process_frame(self, frame):
        """Xử lý frame và nhận diện"""
        # Lật frame
        frame = cv2.flip(frame, 1)
        
        # Chuyển sang RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        
        current_time = time.time()
        
        if current_time - self.last_prediction_time >= self.prediction_interval:
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Vẽ landmarks
                    self.mp_drawing.draw_landmarks(
                        frame, 
                        hand_landmarks, 
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                        self.mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
                    )
                    
                    # Trích xuất landmarks
                    landmarks = []
                    for lm in hand_landmarks.landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])
                    
                    if len(landmarks) == 63:
                        landmarks_array = np.array(landmarks)
                        
                        # Tạo features
                        features = self.combine_features(landmarks_array)
                        features = features.reshape(1, -1)
                        features = self.scaler.transform(features)
                        
                        # Dự đoán
                        prediction = self.model.predict(features, verbose=0)
                        predicted_label = np.argmax(prediction, axis=1)[0]
                        confidence = np.max(prediction)
                        
                        # Thêm vào buffer
                        self.prediction_buffer.append(predicted_label)
                        
                        # Lấy nhãn ổn định
                        if self.prediction_buffer:
                            counter = Counter(self.prediction_buffer)
                            most_common_label, count = counter.most_common(1)[0]
                            
                            if count >= len(self.prediction_buffer) * 0.5 and confidence > 0.73:
                                label = self.labels[most_common_label] if most_common_label < len(self.labels) else "Không nhận diện"
                                
                                # Kiểm tra nhãn ổn định
                                if label == self.stable_label:
                                    self.stable_label_count += 1
                                else:
                                    self.stable_label = label
                                    self.stable_label_count = 1
                                
                                if self.stable_label_count >= self.stable_threshold:
                                    self.current_label = label
                                    self.current_confidence = confidence
                        break
            else:
                self.current_confidence = 0.0
                self.stable_label = None
                self.stable_label_count = 0
            
            self.last_prediction_time = current_time
        
        # Xử lý nhận diện
        self.process_recognition(current_time)
        
        # Cập nhật UI
        self.update_ui()
        
        return frame
    
    def process_recognition(self, current_time):
        """Xử lý logic nhận diện"""
        if self.current_confidence > 0.73 and self.stable_label_count >= self.stable_threshold:
            self.last_detection_time = current_time
            
            if self.input_mode == self.INPUT_MODE_NORMAL:
                if (self.current_label != self.last_recognized_label and 
                    current_time - self.last_word_time >= self.word_separation_time):
                    
                    if self.current_label in self.whole_words:
                        self.add_word_to_sentence(self.current_label)
                        self.last_recognized_label = self.current_label
                    elif self.current_label in self.numbers:
                        self.add_word_to_sentence(self.current_label)
                        self.last_recognized_label = self.current_label
                    elif self.current_label in self.alphabet:
                        self.input_mode = self.INPUT_MODE_SPELLING
                        self.mode_toggle_time = current_time
                        self.mode_label.config(text="Chế độ: Đánh vần từ")
                        
                        # Thêm chữ cái ngay lập tức
                        self.add_letter_to_word(self.current_label)
                        self.last_recognized_label = self.current_label
            
            elif self.input_mode == self.INPUT_MODE_SPELLING:
                if (self.current_label != self.last_recognized_label and 
                    current_time - self.last_letter_time >= self.letter_separation_time):
                    
                    if self.current_label in self.whole_words:
                        if self.current_word_buffer:
                            self.add_word_to_sentence(self.current_word_buffer)
                        self.add_word_to_sentence(self.current_label)
                        self.last_recognized_label = self.current_label
                        self.input_mode = self.INPUT_MODE_NORMAL
                        self.mode_toggle_time = current_time
                        self.mode_label.config(text="Chế độ: Từ nguyên")
                    elif self.current_label in self.alphabet or self.current_label.startswith('Dau_'):
                        # Xử lý dấu
                        processed_label = self.process_diacritic(self.current_label)
                        if processed_label:
                            self.add_letter_to_word(processed_label)
                        self.last_recognized_label = self.current_label
                    elif self.current_label in self.numbers:
                        # Thêm số trực tiếp
                        self.add_letter_to_word(self.current_label)
                        self.last_recognized_label = self.current_label
                    elif self.current_label == "Khong":
                        self.add_word_to_sentence(self.current_word_buffer)
                        self.last_recognized_label = self.current_label
        else:
            # Xử lý timeout
            if self.input_mode == self.INPUT_MODE_SPELLING and self.current_word_buffer:
                if current_time - self.last_letter_time > self.word_separation_time:
                    self.add_word_to_sentence(self.current_word_buffer)
            
            if self.sentence_buffer and current_time - self.last_detection_time > self.auto_speak_timeout:
                self.text_to_speech(self.sentence_buffer)
                self.complete_sentence()
    
    def update_ui(self):
        """Cập nhật giao diện"""
        # Cập nhật nhãn nhận dạng
        display_label = self.convert_label_for_display(self.current_label)
        self.detection_label.config(text=f"Ký hiệu: {display_label}")
        
        # Cập nhật độ tin cậy
        confidence_percent = int(self.current_confidence * 100)
        self.confidence_label.config(text=f"Độ tin cậy: {confidence_percent}%")
        self.confidence_progress['value'] = confidence_percent
    
    def start_recognition(self):
        """Bắt đầu nhận dạng"""
        if not self.is_running:
            self.cap = cv2.VideoCapture(0)
            
            # Kiểm tra camera
            if not self.cap.isOpened():
                messagebox.showerror("Lỗi", "Không thể mở camera!")
                return
            
            # Đặt kích thước frame
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            self.is_running = True
            self.start_button.state(['disabled'])
            self.stop_button.state(['!disabled'])
            
            # Gọi ngay recognize_loop
            self.recognize_loop()
    
    def stop_recognition(self):
        """Dừng nhận dạng"""
        self.is_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.start_button.state(['!disabled'])
        self.stop_button.state(['disabled'])
        
        # Xóa hình ảnh khỏi video label
        self.video_label.configure(image='', text="Camera đã dừng")
        self.video_label.image = None
    
    def recognize_loop(self):
        """Vòng lặp nhận dạng"""
        if self.is_running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # Xử lý frame
                processed_frame = self.process_frame(frame)
                
                # Lấy kích thước video để fill toàn bộ container
                video_width, video_height = self.get_video_size()
                
                # Resize frame để fill toàn bộ - có thể crop nếu cần
                frame_height, frame_width = processed_frame.shape[:2]
                
                # Tính tỷ lệ scale để fill toàn bộ container
                scale_width = video_width / frame_width
                scale_height = video_height / frame_height
                scale = max(scale_width, scale_height)  # Sử dụng scale lớn hơn để fill
                
                # Resize với scale
                new_width = int(frame_width * scale)
                new_height = int(frame_height * scale)
                resized_frame = cv2.resize(processed_frame, (new_width, new_height))
                
                # Crop để fit chính xác container nếu cần
                if new_width > video_width or new_height > video_height:
                    # Tính toán vị trí crop từ center
                    start_x = max(0, (new_width - video_width) // 2)
                    start_y = max(0, (new_height - video_height) // 2)
                    end_x = start_x + video_width
                    end_y = start_y + video_height
                    
                    # Đảm bảo không vượt quá boundaries
                    end_x = min(end_x, new_width)
                    end_y = min(end_y, new_height)
                    
                    final_frame = resized_frame[start_y:end_y, start_x:end_x]
                else:
                    final_frame = resized_frame
                
                # Chuyển đổi BGR -> RGB và tạo ảnh PIL
                cv2image = cv2.cvtColor(final_frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(cv2image)
                
                # Tạo ImageTk
                imgtk = ImageTk.PhotoImage(image=img)
                
                # Cập nhật label
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk, text="")
            
            # Lặp lại sau 10ms nếu vẫn đang chạy
            if self.is_running:
                self.root.after(10, self.recognize_loop)
    
    def run(self):
        """Chạy ứng dụng"""
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.mainloop()
    
    def on_closing(self):
        """Xử lý khi đóng ứng dụng"""
        self.stop_recognition()
        if self.hands:
            self.hands.close()
        pygame.mixer.quit()
        self.root.destroy()


if __name__ == "__main__":
    app = SignLanguageRecognizer()
    app.run()