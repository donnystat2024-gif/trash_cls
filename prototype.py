#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Прототип системы сортировки отходов.
Позволяет загружать модели и классифицировать изображения:
"""

import os
import sys
import time
import random
import torch
import torchvision.transforms as transforms
import torchvision.models as tv_models
from PIL import Image
import numpy as np
from transformers import ViTForImageClassification
from ultralytics import YOLO

# Попытка импорта datasets (для работы с TrashNet)
try:
    from datasets import load_dataset
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False

# ==================== НАСТРОЙКИ ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "models"
CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
NUM_CLASSES = len(CLASS_NAMES)

# Глобальный кеш для датасета (загружается один раз)
_TRASHNET_DATASET = None

# ==================== ЗАГРУЗЧИКИ МОДЕЛЕЙ ====================

def load_torchvision_model(model_class, path, model_type):
    model = model_class(weights=None)
    if model_type == 'resnet':
        model.fc = torch.nn.Linear(model.fc.in_features, NUM_CLASSES)
    elif model_type == 'eff':
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    elif model_type == 'mobilenet':
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, NUM_CLASSES)
    elif model_type == 'densenet':
        model.classifier = torch.nn.Linear(model.classifier.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

def load_vit_model(path):
    model = ViTForImageClassification.from_pretrained(path).to(DEVICE)
    model.eval()
    return model

def load_yolo_model(path):
    model = YOLO(path)
    return model

# ==================== ТРАНСФОРМАЦИИ ====================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def transform_yolo_image(img):
    return np.array(img)

# ==================== КЛАССИФИКАЦИЯ ОДНОГО ИЗОБРАЖЕНИЯ ====================

def classify_image(model, model_type, img_path):
    """
    Классифицирует одно изображение.
    Возвращает:
        pred_class (str)
        confidence (float)
        probs_dict (dict) – вероятности всех классов
        times (dict) – время в миллисекундах
        error_msg (str or None)
    """
    if not os.path.exists(img_path):
        return None, None, None, None, "Файл не найден"

    try:
        pil_img = Image.open(img_path).convert('RGB')
    except Exception as e:
        return None, None, None, None, f"Ошибка загрузки изображения: {e}"

    times = {'preprocess': 0.0, 'inference': 0.0, 'postprocess': 0.0}
    probs_dict = {}

    if model_type == 'yolo':
        start_pre = time.time()
        img_np = transform_yolo_image(pil_img)
        times['preprocess'] = (time.time() - start_pre) * 1000

        start_inf = time.time()
        results = model(img_np, imgsz=224, verbose=False)
        times['inference'] = (time.time() - start_inf) * 1000

        start_post = time.time()
        probs = results[0].probs
        top1_idx = probs.top1
        confidence = probs.top1conf.item()
        pred_class = CLASS_NAMES[top1_idx]
        probs_data = probs.data.cpu().numpy()
        for i, cls in enumerate(CLASS_NAMES):
            probs_dict[cls] = probs_data[i]
        times['postprocess'] = (time.time() - start_post) * 1000
        return pred_class, confidence, probs_dict, times, None

    else:  # torchvision / ViT
        start_pre = time.time()
        transform = get_transform(224)
        img_tensor = transform(pil_img).unsqueeze(0).to(DEVICE)
        times['preprocess'] = (time.time() - start_pre) * 1000

        start_inf = time.time()
        with torch.no_grad():
            if model_type == 'vit':
                outputs = model(pixel_values=img_tensor).logits
            else:
                outputs = model(img_tensor)
        times['inference'] = (time.time() - start_inf) * 1000

        start_post = time.time()
        probs = torch.softmax(outputs, dim=1).cpu().numpy().flatten()
        top1_idx = np.argmax(probs)
        confidence = probs[top1_idx]
        pred_class = CLASS_NAMES[top1_idx]
        for i, cls in enumerate(CLASS_NAMES):
            probs_dict[cls] = probs[i]
        times['postprocess'] = (time.time() - start_post) * 1000
        return pred_class, confidence, probs_dict, times, None

# ==================== РАБОТА С ДАТАСЕТОМ ====================

def load_trashnet_dataset():
    """Загружает датасет TrashNet и кеширует его."""
    global _TRASHNET_DATASET
    if _TRASHNET_DATASET is not None:
        return _TRASHNET_DATASET
    if not DATASETS_AVAILABLE:
        print("Библиотека 'datasets' не установлена. Установите: pip install datasets")
        return None
    try:
        print("Загрузка датасета TrashNet (может занять некоторое время)...")
        ds = load_dataset("garythung/trashnet")
        _TRASHNET_DATASET = ds["train"]  # используем train (все изображения)
        print(f"Датасет загружен: {len(_TRASHNET_DATASET)} изображений.")
        return _TRASHNET_DATASET
    except Exception as e:
        print(f"Ошибка загрузки датасета: {e}")
        return None

def classify_random_dataset(model, model_type, n, show_images=False):
    """
    Классифицирует n случайных изображений из датасета TrashNet.
    Выводит результаты, а также общую точность (если известна истинная метка).
    """
    dataset = load_trashnet_dataset()
    if dataset is None:
        return

    if n > len(dataset):
        print(f"Запрошено {n} изображений, но в датасете только {len(dataset)}. Берём все.")
        n = len(dataset)

    indices = random.sample(range(len(dataset)), n)
    print(f"\nКлассификация {n} случайных изображений из TrashNet...\n")

    correct = 0
    total = 0

    for idx in indices:
        example = dataset[idx]
        pil_img = example["image"].convert("RGB")
        true_label = example["label"]
        true_class = CLASS_NAMES[true_label]

        # Сохраняем временный файл? Нет, классифицируем по PIL-изображению напрямую.
        # Для этого создадим временный файл или передадим PIL в функцию.
        # Проще доработать classify_image, чтобы он принимал либо путь, либо PIL.
        # Но оставим как есть, сохраним в temp.
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            tmp_path = tmp.name
            pil_img.save(tmp_path)

        pred_class, conf, probs_dict, times, err = classify_image(model, model_type, tmp_path)
        os.unlink(tmp_path)  # удаляем временный файл

        if err:
            print(f"Ошибка для изображения {idx}: {err}")
            continue

        total += 1
        if pred_class == true_class:
            correct += 1

        prob_str = ", ".join([f"{cls} {probs_dict[cls]:.2f}" for cls in CLASS_NAMES])
        print(f"Изобр. {idx}: предсказано {pred_class} (вероятность {conf:.2f}), истинный {true_class}")
        print(f"  Вероятности: {prob_str}")
        print(f"  Speed: {times['preprocess']:.1f}ms pre, {times['inference']:.1f}ms inf, {times['postprocess']:.1f}ms post")
        if show_images:
            pil_img.show()
        print()

    if total > 0:
        acc = correct / total
        print(f"Точность на {total} случайных изображениях: {acc*100:.2f}%")
    else:
        print("Не удалось классифицировать ни одного изображения.")

# ==================== КЛАССИФИКАЦИЯ ПАПКИ ====================

def classify_folder(model, model_type, folder_path):
    if not os.path.isdir(folder_path):
        print("Указанная папка не найдена.")
        return

    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    img_files = [f for f in os.listdir(folder_path) if f.lower().endswith(exts)]
    if not img_files:
        print("В папке нет изображений.")
        return

    print(f"\nНайдено {len(img_files)} изображений. Классификация...\n")
    for img_path in sorted(img_files):
        full_path = os.path.join(folder_path, img_path)
        pred_class, conf, probs_dict, times, err = classify_image(model, model_type, full_path)
        if err:
            print(f"{img_path}: Ошибка - {err}")
            continue
        prob_str = ", ".join([f"{cls} {probs_dict[cls]:.2f}" for cls in CLASS_NAMES])
        print(f"{img_path}: {pred_class} ({conf:.2f})")
        print(f"  Вероятности: {prob_str}")
        print(f"  Speed: {times['preprocess']:.1f}ms pre, {times['inference']:.1f}ms inf, {times['postprocess']:.1f}ms post")
        print()

# ==================== МЕНЮ ====================

def display_menu():
    print("\n" + "="*50)
    print("ПРОТОТИП СИСТЕМЫ СОРТИРОВКИ ОТХОДОВ")
    print("="*50)
    print("1. Выбрать модель и классифицировать одно изображение")
    print("2. Выбрать модель и классифицировать все изображения из папки")
    print("3. Классифицировать n случайных изображений из датасета TrashNet")
    print("4. Показать список доступных моделей")
    print("5. Сменить устройство (сейчас {})".format(DEVICE))
    print("6. Выход")
    print("="*50)

def list_models():
    available_models = []
    tv_models_config = {
        'ResNet50': ('resnet50_best.pth', tv_models.resnet50, 'resnet'),
        'EfficientNetV2S': ('efficientnet_best.pth', tv_models.efficientnet_v2_s, 'eff'),
        'MobileNetV3': ('mobilenet_best.pth', tv_models.mobilenet_v3_large, 'mobilenet'),
        'DenseNet121': ('densenet_best.pth', tv_models.densenet121, 'densenet'),
    }
    for name, (filename, model_class, mtype) in tv_models_config.items():
        path = os.path.join(MODEL_DIR, filename)
        if os.path.exists(path):
            available_models.append((name, path, 'torchvision', {'class': model_class, 'type': mtype}))
    vit_path = os.path.join(MODEL_DIR, 'vit_model')
    if os.path.exists(vit_path):
        available_models.append(('ViT', vit_path, 'vit', {}))
    yolo_path = os.path.join(MODEL_DIR, 'yolov8_best.pt')
    if os.path.exists(yolo_path):
        available_models.append(('YOLOv8-cls', yolo_path, 'yolo', {}))
    return available_models

def load_model_by_choice(choice_idx, models_list):
    if choice_idx < 1 or choice_idx > len(models_list):
        print("Неверный номер модели.")
        return None, None, None

    name, path, mtype, params = models_list[choice_idx-1]
    print(f"Загрузка модели {name}...")
    try:
        if mtype == 'torchvision':
            model_class = params['class']
            model_type = params['type']
            model = load_torchvision_model(model_class, path, model_type)
        elif mtype == 'vit':
            model = load_vit_model(path)
        elif mtype == 'yolo':
            model = load_yolo_model(path)
        else:
            print("Неизвестный тип модели.")
            return None, None, None
        print("Модель загружена успешно.\n")
        return name, model, mtype
    except Exception as e:
        print(f"Ошибка загрузки модели: {e}")
        return None, None, None

# ==================== ГЛАВНАЯ ФУНКЦИЯ ====================

def main():
    global DEVICE
    while True:
        display_menu()
        choice = input("Выберите действие (1-6): ").strip()

        if choice == '1' or choice == '2' or choice == '3':
            models = list_models()
            if not models:
                print("Нет доступных моделей. Поместите файлы моделей в папку 'models'.")
                continue
            print("\nДоступные модели:")
            for idx, (name, path, mtype, _) in enumerate(models, 1):
                print(f"{idx}. {name} ({mtype})")
            try:
                model_idx = int(input("Введите номер модели: "))
            except ValueError:
                print("Некорректный ввод.")
                continue
            model_name, model, mtype = load_model_by_choice(model_idx, models)
            if model is None:
                continue

            if choice == '1':
                img_path = input("Введите путь к изображению: ").strip()
                pred_class, conf, probs_dict, times, err = classify_image(model, mtype, img_path)
                if err:
                    print(f"Ошибка: {err}")
                else:
                    prob_str = ", ".join([f"{cls} {probs_dict[cls]:.2f}" for cls in CLASS_NAMES])
                    print(f"\nРезультат: {pred_class} (уверенность {conf:.2f})")
                    print(f"Вероятности: {prob_str}")
                    print(f"Speed: {times['preprocess']:.1f}ms pre, {times['inference']:.1f}ms inf, {times['postprocess']:.1f}ms post")
                    try:
                        img = Image.open(img_path).convert('RGB')
                        img.show()
                        print("Изображение открыто в стандартном просмотрщике.")
                    except Exception as e:
                        print(f"Не удалось показать изображение: {e}")

            elif choice == '2':
                folder_path = input("Введите путь к папке с изображениями: ").strip()
                classify_folder(model, mtype, folder_path)

            elif choice == '3':
                try:
                    n = int(input("Введите количество случайных изображений (n): ").strip())
                    if n <= 0:
                        print("Число должно быть положительным.")
                        continue
                except ValueError:
                    print("Некорректный ввод.")
                    continue
                show = input("Показывать изображения? (y/n): ").strip().lower()
                show_images = (show == 'y')
                classify_random_dataset(model, mtype, n, show_images)

        elif choice == '4':
            models = list_models()
            if not models:
                print("Нет доступных моделей.")
            else:
                print("\nСписок моделей в папке 'models':")
                for idx, (name, path, mtype, _) in enumerate(models, 1):
                    print(f"{idx}. {name} ({mtype}) – {path}")
                print()

        elif choice == '5':
            if DEVICE.type == 'cuda':
                DEVICE = torch.device('cpu')
                print("Переключено на CPU.")
            else:
                if torch.cuda.is_available():
                    DEVICE = torch.device('cuda')
                    print("Переключено на GPU (CUDA).")
                else:
                    print("CUDA недоступна, остаёмся на CPU.")
            continue

        elif choice == '6':
            print("Выход из программы.")
            break

        else:
            print("Неверный ввод. Попробуйте снова.")

        input("\nНажмите Enter для продолжения...")

if __name__ == "__main__":
    os.makedirs(MODEL_DIR, exist_ok=True)
    main()