"""
File cấu hình cho hệ thống nhận dạng ngôn ngữ ký hiệu Việt Nam
"""

# ==============================================
# CẤU HÌNH MEDIAPIPE
# ==============================================
MEDIAPIPE_CONFIG = {
    'static_image_mode': False,
    'max_num_hands': 2,
    'min_detection_confidence': 0.7,
    'min_tracking_confidence': 0.7
}

# ==============================================
# CẤU HÌNH TEXT-TO-SPEECH
# ==============================================
TTS_CONFIG = {
    'rate': 150,        # Tốc độ đọc
    'volume': 0.9       # Âm lượng
}

# ==============================================
# CẤU HÌNH MODEL
# ==============================================
MODEL_CONFIG = {
    'model_path': 'sign_language_model_improved8.h5',
    'scaler_path': 'scaler_improved8.pkl'
}

# ==============================================
# DANH SÁCH NHÃN
# ==============================================
LABELS = [
    'A', 'B', 'C', 'D', 'D_', 'E', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'X', 'Y',
    'Xin_chao', 'Cam_on', 'Toi', 'Ban', 'Me', 'Cha', 'An', 'Uong', 'Nha', 'Ten', 'Tot', 'Xau', 'Yeu', 'Khong', 'Hoi',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'Dau_mu_A', 'Dau_mu_O', 'Dau_moc'
]

# ==============================================
# PHÂN LOẠI NHÃN
# ==============================================
LABEL_CATEGORIES = {
    'alphabet': ['A', 'B', 'C', 'D', 'D_', 'E', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'X', 'Y',
                 'A_', 'E_', 'O_', 'O,', 'U,'],
    'whole_words': ['Xin_chao', 'Cam_on', 'Toi', 'Ban', 'Me', 'Cha', 'An', 'Uong', 'Nha', 'Ten', 'Tot', 'Xau', 'Yeu', 'Khong', 'Hoi'],
    'numbers': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
}

# ==============================================
# BẢNG CHUYỂN ĐỔI HIỂN THỊ
# ==============================================
LABEL_DISPLAY_MAP = {
    'A_': 'Ă', 'E_': 'Ê', 'O_': 'Ô', 'O,': 'Ơ', 'U,': 'Ư', 'D_': 'Đ',
    'Xin_chao': 'Xin chào', 'Cam_on': 'Cảm ơn', 'Toi': 'Tôi', 'Ban': 'Bạn',
    'Me': 'Mẹ', 'Cha': 'Cha', 'An': 'Ăn', 'Uong': 'Uống', 'Nha': 'Nhà',
    'Ten': 'Tên', 'Tot': 'Tốt', 'Xau': 'Xấu', 'Yeu': 'Yêu', 'Khong': 'Không', 'Hoi': 'Hỏi'
}

# ==============================================
# CẤU HÌNH DỰ ĐOÁN
# ==============================================
PREDICTION_CONFIG = {
    'buffer_size': 5,                # Kích thước buffer dự đoán
    'prediction_interval': 0.12,     # Thời gian giữa các dự đoán (giây)
    'stable_threshold': 2,           # Số lần nhận diện ổn định cần thiết
    'confidence_threshold': 0.73,    # Ngưỡng độ tin cậy
    'buffer_majority_ratio': 0.5     # Tỷ lệ đa số trong buffer
}

# ==============================================
# CẤU HÌNH THỜI GIAN
# ==============================================
TIME_CONFIG = {
    'word_separation_time': 1.5,     # Thời gian phân tách từ (giây)
    'letter_separation_time': 0.6,   # Thời gian phân tách chữ cái (giây)
    'combined_label_duration': 1.2,  # Thời gian giữ nhãn kết hợp (giây)
    'auto_speak_timeout': 4,         # Thời gian tự động đọc (giây)
    'mode_toggle_cooldown': 1        # Thời gian chờ chuyển chế độ (giây)
}

# ==============================================
# KẾT HỢP DẤU TIẾNG VIỆT
# ==============================================
DIACRITICS_COMBINATIONS = {
    ('A', 'Dau_mu_A'): 'A_',    # Ă
    ('O', 'Dau_mu_O'): 'O_',    # Ô
    ('O', 'Dau_moc'): 'O,',     # Ơ
    ('U', 'Dau_moc'): 'U,',     # Ư
    ('E', 'Dau_mu_O'): 'E_'     # Ê
}

# ==============================================
# CẤU HÌNH GIAO DIỆN
# ==============================================
GUI_CONFIG = {
    'window_size': '1920x1080',
    'title': 'Nhận Dạng Ngôn Ngữ Ký Hiệu Việt Nam',
    'styles': {
        'title': {'font': ('Arial', 16, 'bold')},
        'status': {'font': ('Arial', 12)},
        'mode': {'font': ('Arial', 14, 'bold')},
        'spelling': {'font': ('Arial', 14, 'bold')},
        'text': {'font': ('Arial', 12)},
        'history': {'font': ('Arial', 11)}
    }
}

# ==============================================
# CẤU HÌNH CAMERA
# ==============================================
CAMERA_CONFIG = {
    'width': 640,
    'height': 480
}

# ==============================================
# CHẾ ĐỘ NHẬP LIỆU
# ==============================================
INPUT_MODES = {
    'NORMAL': 0,    # Chế độ từ nguyên
    'SPELLING': 1   # Chế độ đánh vần
}

# ==============================================
# CÁC THÔNG SỐ KHÁC
# ==============================================
OTHER_CONFIG = {
    'max_sentence_length': 100,
    'recognition_loop_delay': 10  # ms
}