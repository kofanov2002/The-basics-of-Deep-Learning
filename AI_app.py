import os
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
from PIL import Image, ImageDraw, ImageTk
import random
import tensorflow as tf


class DigitRecognizerWithMNIST:
    def __init__(self, root):
        self.root = root
        self.root.title("Распознавание рукописных цифр с MNIST Кофанов М.С.")
        self.root.geometry("650x800")
        self.root.configure(bg='#EEE8F3')

        # Загрузка MNIST датасета
        self.mnist_data = None
        self.mnist_labels = None
        self.load_mnist_dataset()

        self.setup_ui()

        # Инициализация переменных
        self.last_x = None
        self.last_y = None
        self.drawing = False

        # Загрузка модели
        self.model = None
        self.model_loaded = False
        self.load_model()

        # Текущее изображение для рисования
        self.image = Image.new('L', (280, 280), color=0)
        self.draw = ImageDraw.Draw(self.image)

        # Текущее MNIST изображение
        self.current_mnist_image = None
        self.current_mnist_label = None

    def load_mnist_dataset(self):
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        # Объединяем тренировочные и тестовые данные
        self.mnist_data = np.concatenate([x_train, x_test], axis=0)
        self.mnist_labels = np.concatenate([y_train, y_test], axis=0)
        print(f"MNIST датасет загружен: {len(self.mnist_data)} изображений")

    def load_model(self):
        model = tf.keras.models.load_model('mnist_model.keras')
        self.model = model
        self.model_loaded = True
        print(f"Модель загружена: {model}")

    def setup_ui(self):
        # Заголовок
        title_label = tk.Label(
            self.root, text="Распознавание цифр с MNIST",
            font=('Arial', 18, 'bold'), bg='#EEE8F3', fg='#333')
        title_label.pack(pady=10)

        # Вкладки
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Вкладка 1: Рисование
        self.draw_tab = tk.Frame(self.notebook, bg='#EEE8F3')
        self.notebook.add(self.draw_tab, text="Рисовать цифру")
        self.setup_draw_tab()

        # Вкладка 2: MNIST тестирование
        self.mnist_tab = tk.Frame(self.notebook, bg='#EEE8F3')
        self.notebook.add(self.mnist_tab, text="Тест на MNIST")
        self.setup_mnist_tab()

    def setup_draw_tab(self):
        # Фрейм для холста
        canvas_frame = tk.Frame(self.draw_tab, bg='#EEE8F3')
        canvas_frame.pack(pady=20)

        # Холст для рисования
        self.canvas = tk.Canvas(
            canvas_frame, width=280, height=280, bg='black',
            highlightthickness=2, highlightbackground='#957DAD')
        self.canvas.pack()

        # События мыши
        self.canvas.bind("<Button-1>", self.start_drawing)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.stop_drawing)

        # Кнопки для рисования
        button_frame = tk.Frame(self.draw_tab, bg='#EEE8F3')
        button_frame.pack(pady=10)

        tk.Button(
            button_frame, text="Очистить", command=self.clear_canvas,
            bg='#957DAD', fg='white', font=('Arial', 10), padx=15
        ).pack(side=tk.LEFT, padx=5)

        tk.Button(
            button_frame, text="Распознать", command=self.predict_drawn_digit,
            bg='#4CAF50', fg='white', font=('Arial', 10), padx=15
        ).pack(side=tk.LEFT, padx=5)

        # Результат
        self.draw_result_frame = tk.Frame(self.draw_tab, bg='#EEE8F3')
        self.draw_result_frame.pack(pady=20)

        self.draw_result_label = tk.Label(
            self.draw_result_frame, text="Результат: --",
            font=('Arial', 24, 'bold'), bg='#EEE8F3', fg='#957DAD')
        self.draw_result_label.pack()

    def setup_mnist_tab(self):
        # Фрейм для MNIST изображения
        mnist_frame = tk.Frame(self.mnist_tab, bg='#EEE8F3')
        mnist_frame.pack(pady=20)

        # Изображение из MNIST
        self.mnist_canvas = tk.Canvas(
            mnist_frame, width=280, height=280, bg='white',
            highlightthickness=2, highlightbackground='#957DAD')
        self.mnist_canvas.pack()

        # Информация о MNIST изображении
        self.mnist_info_label = tk.Label(
            mnist_frame, text="Нажмите 'Новое изображение'",
            font=('Arial', 12), bg='#EEE8F3', fg='#333')
        self.mnist_info_label.pack(pady=10)

        # Кнопки для MNIST
        mnist_buttons = tk.Frame(self.mnist_tab, bg='#EEE8F3')
        mnist_buttons.pack(pady=10)

        tk.Button(
            mnist_buttons, text="Новое изображение", command=self.load_random_mnist,
            bg='#2196F3', fg='white', font=('Arial', 11), padx=20, pady=8).pack(side=tk.LEFT, padx=5)

        tk.Button(
            mnist_buttons, text="Распознать", command=self.predict_mnist_digit,
            bg='#4CAF50', fg='white', font=('Arial', 11), padx=20, pady=8).pack(side=tk.LEFT, padx=5)

        tk.Button(
            mnist_buttons, text="Показать ответ", command=self.show_mnist_answer,
            bg='#FF9800', fg='white', font=('Arial', 11), padx=20, pady=8).pack(side=tk.LEFT, padx=5)

        # Результат распознавания MNIST
        self.mnist_result_frame = tk.Frame(self.mnist_tab, bg='#EEE8F3')
        self.mnist_result_frame.pack(pady=20)

        self.mnist_prediction_label = tk.Label(
            self.mnist_result_frame, text="", font=('Arial', 16), bg='#EEE8F3', fg='#333')
        self.mnist_prediction_label.pack()

        self.mnist_confidence_label = tk.Label(
            self.mnist_result_frame, text="", font=('Arial', 12), bg='#EEE8F3', fg='#666')
        self.mnist_confidence_label.pack()

    def load_random_mnist(self):
        if self.mnist_data is None or len(self.mnist_data) == 0:
            messagebox.showerror("Ошибка", "MNIST датасет не загружен")
            return

        # Выбираем случайное изображение
        idx = random.randint(0, len(self.mnist_data) - 1)
        mnist_image = self.mnist_data[idx]
        true_label = self.mnist_labels[idx]

        # Сохраняем текущее изображение и метку
        self.current_mnist_image = mnist_image
        self.current_mnist_label = true_label

        # Преобразуем для отображения
        img = Image.fromarray(mnist_image.astype(np.uint8) * 255)
        img = img.resize((280, 280), Image.Resampling.NEAREST)

        # Отображаем на холсте
        photo = ImageTk.PhotoImage(img)
        self.mnist_canvas.delete("all")
        self.mnist_canvas.create_image(0, 0, anchor=tk.NW, image=photo)
        self.mnist_canvas.image = photo  # Сохраняем ссылку

        # Обновляем информацию
        self.mnist_info_label.config(text=f"Изображение #{idx}")
        self.mnist_prediction_label.config(text="")
        self.mnist_confidence_label.config(text="")

    def show_mnist_answer(self):
        if self.current_mnist_label is not None:
            messagebox.showinfo(
                "Правильный ответ",
                f"Это цифра: {self.current_mnist_label}"
            )
        else:
            messagebox.showwarning("Внимание", "Сначала загрузите изображение MNIST")

    def predict_mnist_digit(self):
        if self.current_mnist_image is None:
            messagebox.showwarning("Внимание", "Сначала загрузите изображение MNIST")
            return

        try:
            # Подготавливаем изображение
            img_array = self.current_mnist_image.astype('float32') / 255.0
            img_array = img_array.reshape(1, 28, 28, 1)

            if self.model_loaded and self.model is not None:
                # Используем модель
                predictions = self.model.predict(img_array, verbose=0)
                predicted_digit = np.argmax(predictions[0])
                confidence = predictions[0][predicted_digit] * 100
            else:
                # Демо-режим
                predicted_digit = random.randint(0, 9)
                confidence = random.uniform(70, 99)

            # Обновляем результат
            self.mnist_prediction_label.config(
                text=f"Распознано: {predicted_digit}",
                fg='green' if predicted_digit == self.current_mnist_label else 'red')

            self.mnist_confidence_label.config(
                text=f"Уверенность: {confidence:.1f}%")

            # Показываем сравнение
            result_text = f"Модель: {predicted_digit} | Правильно: {self.current_mnist_label}"

            if predicted_digit == self.current_mnist_label:
                messagebox.showinfo(
                    "Результат",
                    f"{result_text}\n Правильно!\nУверенность: {confidence:.1f}%"
                )
            else:
                messagebox.showwarning(
                    "Результат",
                    f"{result_text}\n Ошибка!\nУверенность: {confidence:.1f}%"
                )

        except Exception as e:
            messagebox.showerror("Ошибка", f"Ошибка распознавания: {str(e)}")

    # Методы для вкладки рисования
    def start_drawing(self, event):
        self.drawing = True
        self.last_x = event.x
        self.last_y = event.y

    def draw(self, event):
        if self.drawing:
            self.canvas.create_line(self.last_x, self.last_y,
                                    event.x, event.y, width=20,
                                    fill='white', capstyle=tk.ROUND)
            self.draw.line(
                [self.last_x, self.last_y, event.x, event.y],
                fill=255, width=20)
            self.last_x = event.x
            self.last_y = event.y

    def stop_drawing(self, event):
        self.drawing = False

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new('L', (280, 280), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.draw_result_label.config(text="Результат: --")

    def predict_drawn_digit(self):
        try:
            # Проверяем, не пустое ли изображение
            if np.sum(np.array(self.image)) == 0:
                messagebox.showwarning("Внимание", "Нарисуйте цифру перед распознаванием")
                return

            # Подготавливаем изображение
            img = self.image.resize((28, 28), Image.Resampling.LANCZOS)
            img_array = np.array(img).reshape((1, 28, 28, 1)) / 255.0

            if self.model_loaded and self.model is not None:
                predictions = self.model.predict(img_array, verbose=0)
                digit = np.argmax(predictions[0])
                confidence = predictions[0][digit] * 100

            # Обновляем результат
            self.draw_result_label.config(
                text=f"Результат: {digit}",
                fg='#957DAD'
            )

            # Показываем детали
            messagebox.showinfo(
                "Распознавание",
                f"Цифра: {digit}\nУверенность: {confidence:.1f}%"
            )

        except Exception as e:
            messagebox.showerror("Ошибка", f"Ошибка распознавания: {str(e)}")

    def run(self):
        # Загружаем первое MNIST изображение
        if self.mnist_data is not None and len(self.mnist_data) > 0:
            self.root.after(100, self.load_random_mnist)

        self.root.mainloop()


#os.system("python teach_ai.py")
root = tk.Tk()
app = DigitRecognizerWithMNIST(root)
# Центрируем окно
root.update_idletasks()
width = root.winfo_width()
height = root.winfo_height()
x = (root.winfo_screenwidth() - width) // 2
y = (root.winfo_screenheight() - height) // 2
root.geometry(f'{width}x{height}+{x}+{y}')

app.run()
