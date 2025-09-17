import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
import os
import argparse
import json
import textwrap

MODEL_A_PATH = 'models/pepper_disease_model_scenario_A.h5'
MODEL_B_PATH = 'models/pepper_disease_model_scenario_B.h5'
IMG_SIZE = (224, 224)

def load_class_names(model_dir):
    """Memuat pemetaan kelas dari file json dan mengurutkannya berdasarkan indeks."""
    indices_path = os.path.join(model_dir, 'class_indices.json')
    try:
        with open(indices_path, 'r') as f:
            class_indices = json.load(f)
        return sorted(class_indices.keys(), key=class_indices.get)
    except FileNotFoundError:
        print(f"Error: File pemetaan kelas '{indices_path}' tidak ditemukan.")
        print("Pastikan Anda telah menjalankan skrip pelatihan (train.py) untuk membuatnya.")
        return None

CLASS_NAMES = load_class_names('models')
if CLASS_NAMES is None:
    exit()


SYMPTOMS = {
    "bercak daun": ["Menimbulkan bercak khas cokelat atau hitam pada daun, yang dapat meluas, menyebabkan daun menguning, dan gugur sebelum waktunya."],
    "busuk pangkal batang": [
        "Gejala awal berupa bintik kecil hitam/coklat pada daun yang membesar menjadi bercak tidak beraturan, akhirnya menyebabkan kematian jaringan (nekrosis) dan kerontokan daun."
    ],
    "penyakit kuning": [
        "Daun berubah warna menjadi kuning secara merata, menjadi kaku, menggantung, lalu melengkung ke arah batang, dan akhirnya rontok dengan cepat."
    ],
    "daun_sehat": ["Daun tampak hijau segar, utuh, dan tidak menunjukkan tanda-tanda kelainan atau kerusakan."],
    "bukan daun merica": ["Gambar tidak teridentifikasi sebagai daun merica atau tidak fokus pada objek daun."]
}

def load_and_preprocess_image(img_path):
    """Memuat dan memproses gambar untuk input model."""
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    return img_array

def predict_and_display(img_path, model_a, model_b, output_filename=None):
    """Melakukan prediksi dan membuat visualisasi hasil yang cocok untuk skripsi."""
    if not os.path.exists(img_path):
        print(f"Error: File tidak ditemukan di '{img_path}'")
        return

    processed_img = load_and_preprocess_image(img_path)
    img = image.load_img(img_path)


    predictions = {
        'model_a': model_a.predict(processed_img),
        'model_b': model_b.predict(processed_img)
    }

    results = {}
    for model_key, pred in predictions.items():
        confidence = np.max(pred[0]) * 100
        class_idx = np.argmax(pred[0])
        class_name = CLASS_NAMES[class_idx]
        
        is_pepper_leaf = "bukan daun merica" not in class_name.lower()
        
        results[model_key] = {
            'confidence': confidence,
            'is_pepper_leaf': is_pepper_leaf,
            'identification': "Daun Merica" if is_pepper_leaf else "Bukan Daun Merica",
            'status': class_name if is_pepper_leaf else "-",
            'symptoms': SYMPTOMS.get(class_name, ["-"])
        }

  
    fig = plt.figure(figsize=(11, 7))
    fig.suptitle(f"Analisis Klasifikasi: {os.path.basename(img_path)}", fontsize=16, weight='bold')
    gs_main = fig.add_gridspec(1, 2, width_ratios=[1.7, 1], wspace=0.3)

    ax_img = fig.add_subplot(gs_main[0])
    ax_img.imshow(img)
    ax_img.axis('off')

    gs_info = gs_main[1].subgridspec(2, 1, hspace=0.4)

    def create_info_box(ax, model_name, result, color):
        ax.set_facecolor(color)
        ax.tick_params(axis='both', which='both', left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_edgecolor('gray')
            spine.set_linewidth(0.8)

        title = f"{model_name}"
        confidence_text = f"({result['confidence']:.2f}%)"
        identification_text = f"Identifikasi: {result['identification']}"
        status_text = f"Status: {result['status']}"

        ax.text(0.07, 0.90, title, ha='left', va='top', fontsize=11, weight='bold', transform=ax.transAxes)
        ax.text(0.07, 0.75, identification_text, ha='left', va='top', fontsize=10, transform=ax.transAxes)
        ax.text(0.93, 0.75, confidence_text, ha='right', va='top', fontsize=9, color="#201E1E", weight='bold', transform=ax.transAxes)

        if result['is_pepper_leaf']:
            ax.text(0.07, 0.60, status_text, ha='left', va='top', fontsize=10, transform=ax.transAxes)
            ax.text(0.07, 0.45, "Gejala:", ha='left', va='top', fontsize=10, style='italic', transform=ax.transAxes)
            symptoms_text = "\n".join(textwrap.wrap(result['symptoms'][0], width=40, initial_indent='  \u2022 ', subsequent_indent='    '))
            ax.text(0.07, 0.35, symptoms_text, ha='left', va='top', fontsize=9, transform=ax.transAxes)

    ax_a = fig.add_subplot(gs_info[0])
    create_info_box(ax_a, "Model A (Tanpa Augmentasi)", results['model_a'], "#7cb7f5")

    ax_b = fig.add_subplot(gs_info[1])
    create_info_box(ax_b, "Model B (Dengan Augmentasi)", results['model_b'], "#71c1ef")

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if output_filename:
        try:
            fig.savefig(output_filename, dpi=300, bbox_inches='tight', pad_inches=0.2)
            print(f"\n[+] Hasil visual disimpan ke: {output_filename}")
        except Exception as e:
            print(f"\n[!] Gagal menyimpan gambar: {e}")
    
    plt.show()

    print("\n" + "="*70)
    print("HASIL KLASIFIKASI GAMBAR".center(70))
    print("="*70)
    print(f"[*] Gambar Dianalisis: {os.path.basename(img_path)}")
    print("-"*70)

    def print_console_report(model_name, result):
        print(f"\n--- {model_name} ---")
        print(f"  > Identifikasi : {result['identification']} ({result['confidence']:.2f}%)")
        if result['is_pepper_leaf']:
            print(f"  > Status       : {result['status']}")
            print("  > Gejala Terkait:")
            wrapper = textwrap.TextWrapper(width=65, initial_indent='    - ', subsequent_indent='      ')
            print(wrapper.fill(result['symptoms'][0]))

    print_console_report("MODEL A (Tanpa Augmentasi)", results['model_a'])
    print_console_report("MODEL B (Dengan Augmentasi)", results['model_b'])
    print("\n" + "="*70 + "\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Klasifikasi gambar penyakit daun merica dan hasilkan visual resolusi tinggi.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("image_path", nargs='?', default=None, help="Path ke gambar yang ingin diuji.")
    args = parser.parse_args()

    print("Memuat model...")
    try:
        model_A = tf.keras.models.load_model(MODEL_A_PATH, compile=False)
        model_B = tf.keras.models.load_model(MODEL_B_PATH, compile=False)
        print("Model berhasil dimuat.")
    except Exception as e:
        print(f"Error saat memuat model: {e}")
        exit()

    if args.image_path:
        predict_and_display(args.image_path, model_A, model_B)
    else:
        while True:
            try:
                img_path_input = input("\nMasukkan path gambar (atau 'exit'): ").strip()
                if img_path_input.lower() == 'exit':
                    break
                if not os.path.exists(img_path_input):
                    print(f"Error: File tidak ditemukan di '{img_path_input}'")
                    continue
                
                predict_and_display(img_path_input, model_A, model_B)
            except (KeyboardInterrupt, EOFError):
                print("\nKeluar dari program.")
                break