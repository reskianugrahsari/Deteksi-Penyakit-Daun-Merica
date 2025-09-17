import os
import shutil
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix

sumber_dir = 'data_sumber' 
dataset_dir = 'dataset' 

classes = ['Bercak daun', 'Bukan daun merica', 'Busuk Pangkal Batang', 'daun_sehat', 'penyakit kuning'] 

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30 

def prepare_dataset():
    """
    Membuat struktur direktori train/validation/test dan membagi data
    dari sumber_dir ke direktori tersebut dengan rasio 70/20/10.
    Fungsi ini sekarang hanya berjalan jika direktori dataset_split belum ada atau kosong.
    """
    train_path = os.path.join(dataset_dir, 'train')
    if os.path.exists(dataset_dir) and os.path.exists(train_path) and os.listdir(train_path):
        print(f"Direktori '{dataset_dir}' sudah ada dan berisi data. Melewati tahap persiapan.")
        return

    print(f"Membuat dan membagi dataset ke '{dataset_dir}'...")
    if os.path.exists(dataset_dir):
        shutil.rmtree(dataset_dir)
    os.makedirs(dataset_dir)

    splits = ['train', 'validation', 'test']
    for split in splits:
        split_path = os.path.join(dataset_dir, split)
        os.makedirs(split_path)
        for cls in classes:
            os.makedirs(os.path.join(split_path, cls))

    
    for cls in classes:
        print(f"Memproses kelas: {cls}")
        cls_path = os.path.join(sumber_dir, cls)
        if not os.path.isdir(cls_path):
            print(f"Peringatan: Direktori untuk kelas '{cls}' tidak ditemukan di '{sumber_dir}'.")
            continue
            
        images = [f for f in os.listdir(cls_path) if os.path.isfile(os.path.join(cls_path, f))]
        random.shuffle(images)

        train_count = int(len(images) * 0.70)
        validation_count = int(len(images) * 0.20)
        
        for i, img in enumerate(images):
            sumber_file = os.path.join(cls_path, img)
            if i < train_count:
                tujuan_dir = os.path.join(dataset_dir, 'train', cls)
            elif i < train_count + validation_count:
                tujuan_dir = os.path.join(dataset_dir, 'validation', cls)
            else:
                tujuan_dir = os.path.join(dataset_dir, 'test', cls)
            
            shutil.copy(sumber_file, os.path.join(tujuan_dir, img))
    print("Pemisahan dataset selesai.")

def create_data_generators():
    """
    Membuat generator data untuk training (dengan augmentasi) dan 
    validasi/testing (tanpa augmentasi).
    """

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )

    test_val_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        os.path.join(dataset_dir, 'train'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )

    validation_generator = test_val_datagen.flow_from_directory(
        os.path.join(dataset_dir, 'validation'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    test_generator = test_val_datagen.flow_from_directory(
        os.path.join(dataset_dir, 'test'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    return train_generator, validation_generator, test_generator


def build_model(num_classes):
    """
    Membangun model CNN menggunakan arsitektur MobileNetV2 pre-trained.
    """
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
    
    return model

def plot_training_history(history, model_name, result_dir):
    """
    Membuat plot akurasi dan loss selama training dan validasi.
    """
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title(f'Training and Validation Accuracy - {model_name}')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title(f'Training and Validation Loss - {model_name}')
    
    plt.savefig(os.path.join(result_dir, f"accuracy_loss_plot_{model_name}.png"))
    plt.show()

def plot_confusion_matrix(y_true, y_pred, class_names, model_name, result_dir):
    """
    Membuat plot confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual Class')
    plt.xlabel('Predicted Class')
    plt.savefig(os.path.join(result_dir, f"confusion_matrix_{model_name}.png"))
    plt.show()

def plot_per_class_metrics(report_dict, model_name, result_dir):
    """
    Membuat plot untuk precision, recall, dan f1-score per kelas dari dictionary.
    """
  
    class_metrics = {k: v for k, v in report_dict.items() if isinstance(v, dict)}
    
    class_metrics.pop('accuracy', None)
    class_metrics.pop('macro avg', None)
    class_metrics.pop('weighted avg', None)

    if not class_metrics:
        print("Tidak dapat mengekstrak data laporan klasifikasi untuk diplot.")
        return

    df = pd.DataFrame(class_metrics).T
    df = df[['precision', 'recall', 'f1-score']]

    df.plot(kind='bar', figsize=(12, 6))
    plt.title(f'Per Class Metrics - {model_name}')
    plt.ylabel('Score')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, f"classification_metrics_plot_{model_name}.png"))
    plt.show()


def visualize_predictions(model, test_generator, class_names, model_name, result_dir):
    """
    Menampilkan beberapa gambar dari test set beserta prediksi model.
    """
    images, labels = next(test_generator)
    predictions = model.predict(images)
    
    plt.figure(figsize=(15, 10))
    for i in range(min(9, len(images))):
        plt.subplot(3, 3, i + 1)
        plt.imshow(images[i])
        true_label = class_names[np.argmax(labels[i])]
        pred_label = class_names[np.argmax(predictions[i])]
        plt.title(f"True: {true_label}\nPred: {pred_label}")
        plt.axis('off')
    plt.suptitle(f"Sample Predictions - {model_name}")
    plt.savefig(os.path.join(result_dir, f"prediction_examples_{model_name}.png"))
    plt.show()


if __name__ == '__main__':
    result_dir = 'results'
    models_dir = 'models'
    
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)


    prepare_dataset()

    train_dir_path = os.path.join(dataset_dir, 'train')
    if not os.path.exists(train_dir_path) or not os.listdir(train_dir_path):
        print(f"Error: Direktori training '{train_dir_path}' kosong atau tidak ada. Hentikan eksekusi.")
        exit()

    train_datagen_no_aug = ImageDataGenerator(rescale=1./255)
    train_gen_A = train_datagen_no_aug.flow_from_directory(
        train_dir_path,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )
    
    _, val_gen, test_gen = create_data_generators()

    train_gen_B, _, _ = create_data_generators()

    class_names = list(train_gen_A.class_indices.keys())
    num_classes = len(class_names)

    print("\n--- Memulai Skenario A: Tanpa Augmentasi Data ---")
    model_A = build_model(num_classes)
    history_A = model_A.fit(
        train_gen_A,
        epochs=EPOCHS,
        validation_data=val_gen,
        verbose=1
    )
    
    print("\n--- Memulai Skenario B: Dengan Augmentasi Data ---")
    model_B = build_model(num_classes)
    history_B = model_B.fit(
        train_gen_B,
        epochs=EPOCHS,
        validation_data=val_gen,
        verbose=1
    )

    print("\n--- Hasil Skenario A (Tanpa Augmentasi) ---")
    loss_A, acc_A = model_A.evaluate(test_gen)
    print(f"Test Accuracy (Model A): {acc_A*100:.2f}%")
    
    y_pred_A = np.argmax(model_A.predict(test_gen), axis=1)
    y_true_A = test_gen.classes
    
    report_A_str = classification_report(y_true_A, y_pred_A, target_names=class_names)
    report_A_dict = classification_report(y_true_A, y_pred_A, target_names=class_names, output_dict=True)
    print("Classification Report (Model A):\n", report_A_str)
    
    with open(os.path.join(result_dir, "classification_report_scenario_A.txt"), "w") as f:
        f.write(f"Test Accuracy: {acc_A*100:.2f}%\n\n")
        f.write("Classification Report:\n")
        f.write(report_A_str)

    model_name_A = "scenario_A"
    plot_training_history(history_A, model_name_A, result_dir)
    plot_confusion_matrix(y_true_A, y_pred_A, class_names, model_name_A, result_dir)
    plot_per_class_metrics(report_A_dict, model_name_A, result_dir)
    visualize_predictions(model_A, test_gen, class_names, model_name_A, result_dir)

    print(f"Menyimpan Model A ke {models_dir}...")
    model_A.save(os.path.join(models_dir, "pepper_disease_model_scenario_A.h5"))


    print("\n--- Hasil Skenario B (Dengan Augmentasi) ---")
    loss_B, acc_B = model_B.evaluate(test_gen)
    print(f"Test Accuracy (Model B): {acc_B*100:.2f}%")

    y_pred_B = np.argmax(model_B.predict(test_gen), axis=1)
    y_true_B = test_gen.classes

    report_B_str = classification_report(y_true_B, y_pred_B, target_names=class_names)
    report_B_dict = classification_report(y_true_B, y_pred_B, target_names=class_names, output_dict=True)
    print("Classification Report (Model B):\n", report_B_str)

    with open(os.path.join(result_dir, "classification_report_scenario_B.txt"), "w") as f:
        f.write(f"Test Accuracy: {acc_B*100:.2f}%\n\n")
        f.write("Classification Report:\n")
        f.write(report_B_str)

    model_name_B = "scenario_B"
    plot_training_history(history_B, model_name_B, result_dir)
    plot_confusion_matrix(y_true_B, y_pred_B, class_names, model_name_B, result_dir)
    plot_per_class_metrics(report_B_dict, model_name_B, result_dir)
    visualize_predictions(model_B, test_gen, class_names, model_name_B, result_dir)

    print(f"Menyimpan Model B ke {models_dir}...")
    model_B.save(os.path.join(models_dir, "pepper_disease_model_scenario_B.h5"))

    class_indices = train_gen_B.class_indices
    with open(os.path.join(models_dir, 'class_indices.json'), 'w') as f:
        json.dump(class_indices, f)

   
    print(f"\nAnalisis Selesai. Gambar-gambar hasil visualisasi dan laporan telah disimpan di direktori '{result_dir}'.")