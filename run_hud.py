import cv2
import numpy as np
import mss
from ultralytics import YOLO
import supervision as sv
import threading
import time
import platform
import sys
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class Config:
    """Конфигурация приложения"""
    monitor_index: int = 1
    initial_scale: float = 0.5
    window_name: str = "AI HUD"
    
    # Разрешение для детекции (меньше = быстрее, но менее точно)
    # Автоматически настраивается для ARM устройств
    detection_size: Optional[int] = None
    
    # ============================================
    # ВЫБОР МОДЕЛИ YOLO
    # ============================================
    # Раскомментируйте нужную модель для тестирования
    # Модели автоматически скачиваются при первом использовании
    
    # ============================================
    # YOLOv12 (2025) - Последняя версия с механизмами внимания
    # ============================================
    # model_path: str = "yolo12n.pt"  # Nano - ~6MB, FPS: 50-80 GPU / 15-25 CPU
    # model_path: str = "yolo12s.pt"  # Small - ~22MB, FPS: 40-60 GPU / 10-20 CPU
    # model_path: str = "yolo12m.pt"  # Medium - ~52MB, FPS: 30-50 GPU / 5-15 CPU
    # model_path: str = "yolo12l.pt"  # Large - ~88MB, FPS: 20-35 GPU / 3-10 CPU
    # model_path: str = "yolo12x.pt"  # XLarge - ~136MB, FPS: 15-25 GPU / 2-5 CPU
    
    # ============================================
    # YOLOv11 (2024) - РЕКОМЕНДУЕТСЯ! Лучший баланс скорости и точности
    # ============================================
    model_path: str = "yolo11n.pt"  # Nano - ~6MB, FPS: 45-70 GPU / 12-20 CPU, лучшая nano модель
    # model_path: str = "yolo11s.pt"  # Small - ~22MB, FPS: 35-55 GPU / 8-15 CPU
    # model_path: str = "yolo11m.pt"  # Medium - ~52MB, FPS: 25-40 GPU / 5-12 CPU, оптимальный баланс
    # model_path: str = "yolo11l.pt"  # Large - ~88MB, FPS: 18-30 GPU / 3-8 CPU
    # model_path: str = "yolo11x.pt"  # XLarge - ~136MB, FPS: 12-20 GPU / 2-4 CPU, максимальная точность
    
    # ============================================
    # YOLOv10 (2024) - Оптимизация для реального времени
    # ============================================
    # model_path: str = "yolov10n.pt"  # Nano - ~6MB, FPS: 50-75 GPU / 15-25 CPU, быстрее v8n
    # model_path: str = "yolov10s.pt"  # Small - ~22MB, FPS: 40-60 GPU / 10-20 CPU
    # model_path: str = "yolov10m.pt"  # Medium - ~52MB, FPS: 30-45 GPU / 6-15 CPU
    # model_path: str = "yolov10b.pt"  # Balanced - ~40MB, FPS: 35-50 GPU / 8-18 CPU
    # model_path: str = "yolov10l.pt"  # Large - ~88MB, FPS: 20-30 GPU / 4-10 CPU
    # model_path: str = "yolov10x.pt"  # XLarge - ~136MB, FPS: 15-25 GPU / 2-5 CPU
    
    # ============================================
    # YOLOv9 (2024) - Улучшенное обнаружение мелких объектов
    # ============================================
    # model_path: str = "yolov9t.pt"  # Tiny - ~3MB, FPS: 60-90 GPU / 20-30 CPU, очень быстрая
    # model_path: str = "yolov9s.pt"  # Small - ~22MB, FPS: 35-50 GPU / 10-18 CPU
    # model_path: str = "yolov9m.pt"  # Medium - ~52MB, FPS: 25-40 GPU / 6-12 CPU
    # model_path: str = "yolov9c.pt"  # Custom - ~60MB, FPS: 22-35 GPU / 5-10 CPU
    # model_path: str = "yolov9e.pt"  # Extended - ~120MB, FPS: 15-25 GPU / 3-6 CPU, самая точная v9
    
    # ============================================
    # YOLOv8 (2023) - Стабильная и проверенная версия
    # ============================================
    # model_path: str = "yolov8n.pt"  # Nano - ~6MB, FPS: 40-65 GPU / 10-20 CPU, самая быстрая v8
    # model_path: str = "yolov8s.pt"  # Small - ~22MB, FPS: 30-50 GPU / 8-15 CPU
    # model_path: str = "yolov8m.pt"  # Medium - ~52MB, FPS: 20-35 GPU / 5-12 CPU
    # model_path: str = "yolov8l.pt"  # Large - ~88MB, FPS: 15-25 GPU / 3-8 CPU
    # model_path: str = "yolov8x.pt"  # XLarge - ~136MB, FPS: 10-20 GPU / 2-5 CPU, максимальная точность v8
    
    # ============================================
    # РЕКОМЕНДАЦИИ:
    # ============================================
    # Для максимальной скорости: yolo11n.pt или yolov10n.pt
    # Для баланса скорости и точности: yolo11m.pt или yolov10m.pt
    # Для максимальной точности: yolo11x.pt или yolo12x.pt
    # Для стабильности: yolov8 (проверенная версия)
    # Для ARM устройств (Raspberry Pi, N32, Radxa): yolo11n.pt или yolov9t.pt
    
    fps_update_interval: float = 1.0
    key_check_interval: float = 0.05


class PlatformDetector:
    """Определение платформы и архитектуры"""
    
    @staticmethod
    def is_windows() -> bool:
        return platform.system() == "Windows"
    
    @staticmethod
    def is_linux() -> bool:
        return platform.system() == "Linux"
    
    @staticmethod
    def is_arm() -> bool:
        machine = platform.machine().lower()
        return 'arm' in machine or 'aarch64' in machine
    
    @staticmethod
    def is_raspberry_pi() -> bool:
        if not PlatformDetector.is_linux():
            return False
        try:
            with open('/proc/cpuinfo', 'r') as f:
                cpuinfo = f.read()
                return 'Raspberry Pi' in cpuinfo or 'BCM' in cpuinfo
        except:
            return False
    
    @staticmethod
    def get_optimal_detection_size() -> int:
        """Возвращает оптимальный размер для детекции в зависимости от платформы"""
        if PlatformDetector.is_arm():
            if PlatformDetector.is_raspberry_pi():
                return 320  # Raspberry Pi - меньше разрешение для скорости
            return 416  # Другие ARM устройства
        return 640  # x86/x64 - стандартное разрешение


class CrossPlatformAPI:
    """Кроссплатформенные утилиты"""
    
    @staticmethod
    def get_window_handle(window_name: str) -> Optional[int]:
        """Получает handle окна (только для Windows)"""
        if not PlatformDetector.is_windows():
            return None
        
        try:
            import ctypes
            hwnd = ctypes.windll.user32.FindWindowW(None, window_name)
            return hwnd if hwnd else None
        except Exception:
            return None
    
    @staticmethod
    def set_click_through(hwnd: int, enable: bool) -> bool:
        """Включает/выключает режим кликабельности сквозь окно (только Windows)"""
        if not PlatformDetector.is_windows():
            return False
        
        try:
            import ctypes
            WS_EX_LAYERED = 0x80000
            WS_EX_TRANSPARENT = 0x20
            GWL_EXSTYLE = -20
            
            user32 = ctypes.windll.user32
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            if enable:
                style |= WS_EX_LAYERED | WS_EX_TRANSPARENT
            else:
                style &= ~WS_EX_TRANSPARENT
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
            return True
        except Exception:
            return False


class FPSMonitor:
    """Мониторинг FPS"""
    
    def __init__(self):
        self.start_time = time.time()
        self.frame_count = 0
        self.fps = 0.0
    
    def update(self) -> float:
        """Обновляет счетчик FPS и возвращает текущее значение"""
        self.frame_count += 1
        elapsed = time.time() - self.start_time
        
        if elapsed >= 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.start_time = time.time()
        
        return self.fps
    
    def get_fps(self) -> float:
        """Возвращает текущее значение FPS"""
        return self.fps


class ScreenCapture:
    """Захват экрана"""
    
    def __init__(self, monitor_index: int):
        self.monitor_index = monitor_index
        self.sct = mss.mss()
        self.monitor = self.sct.monitors[monitor_index]
    
    def capture(self) -> np.ndarray:
        """Захватывает кадр с экрана"""
        screenshot = self.sct.grab(self.monitor)
        frame = np.array(screenshot)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return frame
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.sct.close()


class ObjectDetector:
    """Детектор объектов с использованием YOLO"""
    
    def __init__(self, model_path: str, detection_size: Optional[int] = None):
        self.model = YOLO(model_path)
        self.detection_size = detection_size or PlatformDetector.get_optimal_detection_size()
        
        # Оптимизация для ARM устройств
        if PlatformDetector.is_arm():
            self.model.overrides['imgsz'] = self.detection_size
        
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()
        self.tracker = sv.ByteTrack()
    
    def detect(self, frame: np.ndarray) -> sv.Detections:
        """Выполняет детекцию объектов на кадре"""
        # Оптимизация: уменьшаем разрешение для детекции, если нужно
        if self.detection_size and self.detection_size < min(frame.shape[:2]):
            h, w = frame.shape[:2]
            scale = self.detection_size / min(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            detection_frame = cv2.resize(frame, (new_w, new_h))
        else:
            detection_frame = frame
        
        results = self.model(detection_frame, verbose=False, imgsz=self.detection_size)[0]
        detections = sv.Detections.from_ultralytics(results)
        
        # Масштабируем координаты обратно, если использовали уменьшенное изображение
        if detection_frame.shape != frame.shape:
            scale_x = frame.shape[1] / detection_frame.shape[1]
            scale_y = frame.shape[0] / detection_frame.shape[0]
            detections.xyxy[:, [0, 2]] *= scale_x
            detections.xyxy[:, [1, 3]] *= scale_y
        
        detections = self.tracker.update_with_detections(detections)
        return detections
    
    def annotate(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        """Отрисовывает рамки и метки на кадре"""
        # Оптимизация: используем view вместо copy для экономии памяти
        annotated = self.box_annotator.annotate(
            scene=frame,
            detections=detections
        )
        
        labels = [
            f"#{tracker_id if tracker_id is not None else '?'} "
            f"{self.model.model.names[class_id]} {confidence:.2f}"
            for tracker_id, class_id, confidence
            in zip(detections.tracker_id, detections.class_id, detections.confidence)
        ]
        
        annotated = self.label_annotator.annotate(
            scene=annotated,
            detections=detections,
            labels=labels
        )
        
        return annotated


class WindowManager:
    """Управление окном OpenCV"""
    
    def __init__(self, window_name: str, initial_scale: float):
        self.window_name = window_name
        self.initial_scale = initial_scale
        self.created = False
        self.click_through_enabled = False
        
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    def get_size(self) -> Optional[Tuple[int, int]]:
        """Получает текущий размер окна"""
        try:
            rect = cv2.getWindowImageRect(self.window_name)
            if rect[2] > 0 and rect[3] > 0:
                return rect[2], rect[3]
        except Exception:
            pass
        return None
    
    def is_closed(self) -> bool:
        """Проверяет, закрыто ли окно"""
        if not self.created:
            return False
        
        try:
            window_prop = cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE)
            return window_prop < 1
        except cv2.error:
            return True
    
    def initialize(self, frame_width: int, frame_height: int):
        """Инициализирует окно при первом запуске"""
        if self.created:
            return
        
        time.sleep(0.1)
        hwnd = CrossPlatformAPI.get_window_handle(self.window_name)
        
        if hwnd and PlatformDetector.is_windows():
            CrossPlatformAPI.set_click_through(hwnd, self.click_through_enabled)
        
        self.created = True
        
        initial_width = int(frame_width * self.initial_scale)
        initial_height = int(frame_height * self.initial_scale)
        cv2.resizeWindow(self.window_name, initial_width, initial_height)
    
    def toggle_click_through(self):
        """Переключает режим кликабельности сквозь окно (только Windows)"""
        if not PlatformDetector.is_windows():
            print("Режим кликабельности доступен только на Windows")
            return
        
        self.click_through_enabled = not self.click_through_enabled
        hwnd = CrossPlatformAPI.get_window_handle(self.window_name)
        
        if hwnd:
            CrossPlatformAPI.set_click_through(hwnd, self.click_through_enabled)
            status = "ВКЛ" if self.click_through_enabled else "ВЫКЛ"
            action = "проходят" if self.click_through_enabled else "блокируются"
            print(f"Режим кликабельности: {status} (клики {action})")
    
    def display_frame(self, frame: np.ndarray):
        """Отображает кадр в окне"""
        height, width = frame.shape[:2]
        
        if self.created:
            win_size = self.get_size()
            if win_size and win_size[0] > 0 and win_size[1] > 0:
                display_frame = cv2.resize(frame, win_size)
            else:
                display_frame = cv2.resize(
                    frame, 
                    (int(width * self.initial_scale), int(height * self.initial_scale))
                )
        else:
            display_frame = cv2.resize(
                frame,
                (int(width * self.initial_scale), int(height * self.initial_scale))
            )
        
        cv2.imshow(self.window_name, display_frame)
        
        # TOPMOST работает только на Windows и Linux с X11
        try:
            cv2.setWindowProperty(self.window_name, cv2.WND_PROP_TOPMOST, 1)
        except:
            pass
    
    def draw_fps(self, frame: np.ndarray, fps: float) -> np.ndarray:
        """Отрисовывает FPS на кадре"""
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(frame, fps_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        return frame


class KeyHandler:
    """Обработчик горячих клавиш (кроссплатформенный)"""
    
    def __init__(self, config: Config):
        self.config = config
        self.exit_flag = False
        self.toggle_click_through_flag = False
        self.thread = None
        self.use_global_hotkeys = PlatformDetector.is_windows()
    
    def start(self):
        """Запускает поток обработки клавиш (только для Windows)"""
        if self.use_global_hotkeys:
            self.thread = threading.Thread(target=self._check_keys_windows, daemon=True)
            self.thread.start()
    
    def _check_keys_windows(self):
        """Проверяет состояние клавиш в отдельном потоке (Windows)"""
        try:
            import ctypes
            VK_Q = 0x51
            VK_SPACE = 0x20
            VK_CTRL = 0x11
            VK_ALT = 0x12
            
            last_q_state = False
            last_space_state = False
            
            while not self.exit_flag:
                q_pressed = ctypes.windll.user32.GetAsyncKeyState(VK_Q) & 0x8000 != 0
                
                if q_pressed and not last_q_state:
                    ctrl_pressed = ctypes.windll.user32.GetAsyncKeyState(VK_CTRL) & 0x8000 != 0
                    alt_pressed = ctypes.windll.user32.GetAsyncKeyState(VK_ALT) & 0x8000 != 0
                    if ctrl_pressed or alt_pressed:
                        self.exit_flag = True
                        break
                
                last_q_state = q_pressed
                
                space_pressed = ctypes.windll.user32.GetAsyncKeyState(VK_SPACE) & 0x8000 != 0
                if space_pressed and not last_space_state:
                    self.toggle_click_through_flag = True
                
                last_space_state = space_pressed
                time.sleep(self.config.key_check_interval)
        except Exception:
            pass
    
    def should_exit(self) -> bool:
        """Проверяет, нужно ли выйти из приложения"""
        return self.exit_flag
    
    def should_toggle_click_through(self) -> bool:
        """Проверяет, нужно ли переключить режим кликабельности"""
        if self.toggle_click_through_flag:
            self.toggle_click_through_flag = False
            return True
        return False


class Application:
    """Главный класс приложения"""
    
    def __init__(self, config: Config):
        self.config = config
        
        # Автоматическая оптимизация для ARM устройств
        if config.detection_size is None:
            config.detection_size = PlatformDetector.get_optimal_detection_size()
        
        self.detector = ObjectDetector(config.model_path, config.detection_size)
        self.window = WindowManager(config.window_name, config.initial_scale)
        self.fps_monitor = FPSMonitor()
        self.key_handler = KeyHandler(config)
    
    def run(self):
        """Запускает главный цикл приложения"""
        self.key_handler.start()
        self._print_welcome_message()
        
        with ScreenCapture(self.config.monitor_index) as capture:
            while True:
                if self._should_exit():
                    break
                
                frame = capture.capture()
                detections = self.detector.detect(frame)
                annotated_frame = self.detector.annotate(frame, detections)
                
                fps = self.fps_monitor.update()
                annotated_frame = self.window.draw_fps(annotated_frame, fps)
                
                self.window.display_frame(annotated_frame)
                self.window.initialize(
                    annotated_frame.shape[1],
                    annotated_frame.shape[0]
                )
                
                if self.key_handler.should_toggle_click_through():
                    self.window.toggle_click_through()
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
    
    def _should_exit(self) -> bool:
        """Проверяет условия выхода"""
        if self.key_handler.should_exit():
            return True
        
        if self.window.is_closed():
            return True
        
        if PlatformDetector.is_windows():
            hwnd = CrossPlatformAPI.get_window_handle(self.config.window_name)
            if self.window.created and (not hwnd or hwnd == 0):
                return True
        
        return False
    
    def _print_welcome_message(self):
        """Выводит приветственное сообщение"""
        platform_info = []
        if PlatformDetector.is_arm():
            platform_info.append("ARM")
        if PlatformDetector.is_raspberry_pi():
            platform_info.append("Raspberry Pi")
        platform_str = f" ({', '.join(platform_info)})" if platform_info else ""
        
        print("=" * 50)
        print(f"AI HUD запущен!{platform_str}")
        print(f"Платформа: {platform.system()} {platform.machine()}")
        print(f"Разрешение детекции: {self.config.detection_size}px")
        print("Управление:")
        if PlatformDetector.is_windows():
            print("  Ctrl+Q или Alt+Q - выход")
            print("  ПРОБЕЛ - переключить режим кликабельности")
        else:
            print("  Q - выход")
        print("  Мышкой - изменить размер окна")
        print("=" * 50)


def main():
    """Точка входа в приложение"""
    config = Config()
    app = Application(config)
    app.run()


if __name__ == "__main__":
    main()
