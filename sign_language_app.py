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
import pyttsx3  # Thay thế gTTS để không cần lưu file
import io  # Để xử lý audio trong memory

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
        
        # Khởi tạo text-to-speech engine
        self.tts_engine = pyttsx3.init()
        self.tts_engine.setProperty('rate', 150)  # Tốc độ đọc
        self.tts_engine.setProperty('volume', 0.9)  # Âm lượng
        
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
        
        # Biến xử lý dấu tiếng Việt
        self.prev_label = None
        self.prev_time = 0
        self.combined_label = None
        self.combined_label_time = 0
        self.combined_label_duration = 1.2  # Giảm từ 1.5
        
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
        """Tạo giao diện chính"""
        self.root = tk.Tk()
        self.root.title("Nhận Dạng Ngôn Ngữ Ký Hiệu Việt Nam")
        self.root.geometry("1200x800")
        
        # Style
        style = ttk.Style()
        style.configure('Title.TLabel', font=('Arial', 16, 'bold'))
        style.configure('Status.TLabel', font=('Arial', 12))
        style.configure('Mode.TLabel', font=('Arial', 14, 'bold'))
        
        # Frame chính
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Tiêu đề
        title_label = ttk.Label(main_frame, text="NHẬN DẠNG NGÔN NGỮ KÝ HIỆU VIỆT NAM", style='Title.TLabel')
        title_label.grid(row=0, column=0, columnspan=3, pady=10)
        
        # Frame video
        self.video_frame = ttk.Frame(main_frame, relief=tk.SUNKEN, borderwidth=2)
        self.video_frame.grid(row=1, column=0, columnspan=2, padx=10, pady=10)
        self.video_label = ttk.Label(self.video_frame)
        self.video_label.pack()
        
        # Panel bên phải
        right_panel = ttk.Frame(main_frame)
        right_panel.grid(row=1, column=2, padx=10, pady=10, sticky=(tk.N, tk.S))
        
        # Hiển thị trạng thái
        status_frame = ttk.LabelFrame(right_panel, text="Trạng Thái", padding=10)
        status_frame.grid(row=0, column=0, pady=5, sticky=(tk.W, tk.E))
        
        self.mode_label = ttk.Label(status_frame, text="Chế độ: Từ nguyên", style='Mode.TLabel')
        self.mode_label.grid(row=0, column=0, pady=5)
        
        self.detection_label = ttk.Label(status_frame, text="Đang chờ...", style='Status.TLabel')
        self.detection_label.grid(row=1, column=0, pady=5)
        
        self.confidence_label = ttk.Label(status_frame, text="Độ tin cậy: 0%", style='Status.TLabel')
        self.confidence_label.grid(row=2, column=0, pady=5)
        
        # Progress bar cho độ tin cậy
        self.confidence_progress = ttk.Progressbar(status_frame, length=200, mode='determinate')
        self.confidence_progress.grid(row=3, column=0, pady=5)
        
        # Frame cho từ đang đánh vần
        spelling_frame = ttk.LabelFrame(right_panel, text="Từ Đang Đánh Vần", padding=10)
        spelling_frame.grid(row=1, column=0, pady=5, sticky=(tk.W, tk.E))
        
        self.spelling_label = ttk.Label(spelling_frame, text="", font=('Arial', 14, 'bold'))
        self.spelling_label.grid(row=0, column=0)
        
        # Frame điều khiển
        control_frame = ttk.LabelFrame(right_panel, text="Điều Khiển", padding=10)
        control_frame.grid(row=2, column=0, pady=5, sticky=(tk.W, tk.E))
        
        self.start_button = ttk.Button(control_frame, text="Bắt Đầu", command=self.start_recognition)
        self.start_button.grid(row=0, column=0, padx=5, pady=5)
        
        self.stop_button = ttk.Button(control_frame, text="Dừng", command=self.stop_recognition)
        self.stop_button.grid(row=0, column=1, padx=5, pady=5)
        self.stop_button.state(['disabled'])
        
        self.mode_button = ttk.Button(control_frame, text="Đổi Chế Độ", command=self.toggle_input_mode)
        self.mode_button.grid(row=1, column=0, padx=5, pady=5)
        
        self.speak_button = ttk.Button(control_frame, text="Đọc Câu", command=self.speak_current)
        self.speak_button.grid(row=1, column=1, padx=5, pady=5)
        
        # Frame văn bản
        text_frame = ttk.LabelFrame(main_frame, text="Văn Bản", padding=10)
        text_frame.grid(row=2, column=0, columnspan=3, padx=10, pady=10, sticky=(tk.W, tk.E))
        
        # Câu hiện tại
        current_sentence_label = ttk.Label(text_frame, text="Câu hiện tại:", font=('Arial', 12, 'bold'))
        current_sentence_label.grid(row=0, column=0, sticky=tk.W)
        
        self.current_sentence = tk.Text(text_frame, height=2, wrap=tk.WORD, font=('Arial', 12))
        self.current_sentence.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        # Lịch sử văn bản
        history_label = ttk.Label(text_frame, text="Lịch sử:", font=('Arial', 12, 'bold'))
        history_label.grid(row=2, column=0, sticky=tk.W)
        
        self.text_history = tk.Text(text_frame, height=6, wrap=tk.WORD, font=('Arial', 11))
        self.text_history.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        # Scrollbar cho lịch sử
        scrollbar = ttk.Scrollbar(text_frame, command=self.text_history.yview)
        scrollbar.grid(row=3, column=2, sticky=(tk.N, tk.S))
        self.text_history.config(yscrollcommand=scrollbar.set)
        
        # Bind phím tắt
        self.root.bind('<Escape>', lambda e: self.stop_recognition())
        self.root.bind('<space>', lambda e: self.complete_word())
        self.root.bind('<Return>', lambda e: self.complete_sentence())
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        text_frame.columnconfigure(0, weight=1)
        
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
        """Chuyển văn bản thành giọng nói bằng pyttsx3 - không cần lưu file"""
        with self.speech_lock:
            if not text.strip():
                return
                
            def speak_text():
                try:
                    self.is_speaking = True
                    display_text = self.convert_label_for_display(text)
                    
                    # Sử dụng pyttsx3 để đọc trực tiếp không qua file
                    self.tts_engine.say(display_text)
                    self.tts_engine.runAndWait()
                    
                    self.is_speaking = False
                except Exception as e:
                    print(f"Lỗi khi chuyển đổi văn bản thành giọng nói: {e}")
                    self.is_speaking = False
            
            thread = threading.Thread(target=speak_text, daemon=True)
            thread.start()
    
    def add_letter_to_word(self, letter):
        """Thêm chữ cái vào từ"""
        if letter in self.alphabet or letter in self.numbers:
            display_letter = self.convert_label_for_display(letter)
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
        
        # Tự động đọc từ vừa ghép
        if word == self.current_word_buffer and self.current_word_buffer:
            self.text_to_speech(self.current_word_buffer)
        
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
    
    def process_frame(self, frame):
        """Xử lý frame và nhận diện - Tối ưu hóa tốc độ"""
        # Lật frame
        frame = cv2.flip(frame, 1)
        
        # Chuyển sang RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        
        current_time = time.time()
        
        # Kiểm tra nhãn kết hợp
        if self.combined_label and (current_time - self.combined_label_time) < self.combined_label_duration:
            self.current_label = self.combined_label
        else:
            self.combined_label = None
            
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
                            
                            # Lấy nhãn ổn định - Giảm ngưỡng để nhanh hơn
                            if self.prediction_buffer:
                                counter = Counter(self.prediction_buffer)
                                most_common_label, count = counter.most_common(1)[0]
                                
                                # Giảm ngưỡng để phản hồi nhanh hơn
                                if count >= len(self.prediction_buffer) * 0.5 and confidence > 0.73:
                                    label = self.labels[most_common_label] if most_common_label < len(self.labels) else "Không nhận diện"
                                    
                                    # Kiểm tra nhãn ổn định
                                    if label == self.stable_label:
                                        self.stable_label_count += 1
                                    else:
                                        self.stable_label = label
                                        self.stable_label_count = 1
                                    
                                    # Cập nhật nhanh hơn
                                    if self.stable_label_count >= self.stable_threshold:
                                        self.current_label = label
                                        self.current_confidence = confidence
                                        
                                        # Xử lý dấu tiếng Việt
                                        if label in ['A', 'O', 'U', 'E']:
                                            self.prev_label = label
                                            self.prev_time = current_time
                                        elif self.prev_label and (current_time - self.prev_time) < 2:
                                            combination = (self.prev_label, label)
                                            if combination in self.diacritics_combinations:
                                                self.combined_label = self.diacritics_combinations[combination]
                                                self.combined_label_time = current_time
                                                self.current_label = self.combined_label
                                            self.prev_label = None
                                    break  # Chỉ xử lý bàn tay đầu tiên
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
        """Xử lý logic nhận diện - Tối ưu hóa thời gian"""
        if self.current_confidence > 0.73 and self.stable_label_count >= self.stable_threshold:
            self.last_detection_time = current_time
            
            if self.input_mode == self.INPUT_MODE_NORMAL:
                if (self.current_label != self.last_recognized_label and 
                    not self.current_label.startswith('Dau_') and 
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
                        self.add_letter_to_word(self.current_label)
                        self.last_recognized_label = self.current_label
            
            elif self.input_mode == self.INPUT_MODE_SPELLING:
                if (self.current_label != self.last_recognized_label and 
                    not self.current_label.startswith('Dau_') and 
                    current_time - self.last_letter_time >= self.letter_separation_time):
                    
                    if self.current_label in self.whole_words:
                        if self.current_word_buffer:
                            self.add_word_to_sentence(self.current_word_buffer)
                        self.add_word_to_sentence(self.current_label)
                        self.last_recognized_label = self.current_label
                        self.input_mode = self.INPUT_MODE_NORMAL
                        self.mode_toggle_time = current_time
                        self.mode_label.config(text="Chế độ: Từ nguyên")
                    elif self.current_label in self.alphabet or self.current_label in self.numbers:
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
        self.video_label.configure(image='')
        self.video_label.image = None
    
    def recognize_loop(self):
        """Vòng lặp nhận dạng"""
        if self.is_running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # Xử lý frame
                processed_frame = self.process_frame(frame)
                
                # Thêm thông tin lên frame
                display_label = self.convert_label_for_display(self.current_label)
                cv2.putText(processed_frame, f"Ky hieu: {display_label}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(processed_frame, f"Do tin cay: {int(self.current_confidence*100)}%", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                # Resize frame để hiển thị
                processed_frame = cv2.resize(processed_frame, (640, 480))
                
                # Chuyển đổi BGR -> RGB và tạo ảnh PIL
                cv2image = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(cv2image)
                
                # Tạo ImageTk
                imgtk = ImageTk.PhotoImage(image=img)
                
                # Cập nhật label
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
            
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