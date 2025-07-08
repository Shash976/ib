import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd
import cv2
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from deepface import DeepFace
from tensorflow.keras.models import load_model, model_from_json

import os
from sklearn.model_selection import train_test_split
import random

def load_pairs(dataset_path, num_pairs=100):
    """
    Generate pairs of images for the LFW dataset.
    """
    pairs = []
    all_subdirs = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
    i = 0
    while i < num_pairs:
        # Positive or negative pair
        if random.random() > 0.5:  # Positive pair
            person = random.choice(all_subdirs)
            imgs = os.listdir(os.path.join(dataset_path, person))
            if len(imgs) >= 2:
                pairs.append((os.path.join(dataset_path, person, imgs[0]),
                              os.path.join(dataset_path, person, imgs[1]),
                              1))
                i += 1
        else:  # Negative pair
            person1, person2 = random.sample(all_subdirs, 2)
            img1 = random.choice(os.listdir(os.path.join(dataset_path, person1)))
            img2 = random.choice(os.listdir(os.path.join(dataset_path, person2)))
            pairs.append((os.path.join(dataset_path, person1, img1),
                          os.path.join(dataset_path, person2, img2),
                          0))
            i += 1
    return pairs

# Load dataset


from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np

def load_and_preprocess_image(image_path, target_size=(160, 160)):
    """
    Load and preprocess an image for FaceNet or DeepFace models.
    """
    img = load_img(image_path, target_size=target_size)
    img_array = img_to_array(img)
    img_array = img_array / 255.0  # Normalize to [0, 1]
    return img_array

from deepface import DeepFace
import tensorflow as tf
import numpy as np
from sklearn.metrics import accuracy_score
from deepface import DeepFace
import time


def plot_similarity(index, img1_path, img2_path, similarities, metric, dataset_name="LFW"):
    """
    Show two images side by side with the similarity score in the title.
    """
    img1 = mpimg.imread(img1_path)
    img2 = mpimg.imread(img2_path)

    fig, axes = plt.subplots(1, 2, figsize=(6, 3))  # Small plot size
    axes[0].imshow(img1)
    axes[0].axis('off')  # Hide axes for clean look
    axes[0].set_title("Image 1")

    axes[1].imshow(img2)
    axes[1].axis('off')
    axes[1].set_title("Image 2")

    similarity_text = (
        f"Index: #{index} | Dataset: {dataset_name} | Metric: {metric}\n"
        f"-----------------------------------------------\n"
        f"FN: {similarities[0]} | DF: {similarities[1]} | OF: {similarities[2]} | AF: {similarities[3]} | Original: {similarities[-1]}"
    )

    fig.suptitle(similarity_text, fontsize=8, ha='center', va='top')

    # Adjust layout to avoid overlapping title
    plt.tight_layout()
    plt.subplots_adjust(top=0.85)  # Add more space at the top

    path = r"C:\Users\xxxx\IB\DP EE\samples"
    path = os.path.join(path, dataset_name, metric)
    if not os.path.exists(path):
        try: 
            os.makedirs(path)
        except FileExistsError as e:
            pass
    path = os.path.join(path, f"{index}.jpg")
    plt.savefig(path)
    print(f"Plot saved to {path}")
    plt.close()

    # Cosine distance
def find_cosine_distance(embedding1, embedding2):
    dot_product = np.dot(embedding1, embedding2)
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    return 1 - (dot_product / (norm1 * norm2))


# Euclidean distance
def find_euclidean_distance(embedding1, embedding2):
    return np.linalg.norm(np.array(embedding1) - np.array(embedding2))


def evaluate_models_cropped(pairs, metric="cosine", dataset_name="LFW"):
    """
    Evaluate both models on cropped LFW pairs.
    """
    true_labels = []

    model_names = ["Facenet", "DeepFace", "OpenFace", "ArcFace"][::-1]
    predictions = {model: [] for model in model_names}
    times = {model: 0 for model in model_names}
    threshold = 0.4 if metric == "cosine" else 10.0
    similarities = {}

    for i, pair in enumerate(pairs):
        img1_path, img2_path, label = pair
        embeddings = {}
        
        # Extract embeddings for each model
        for model in model_names:
            start = time.time()
            embedding1 = DeepFace.represent(img_path=img1_path, model_name=model, enforce_detection=False)[0]["embedding"]
            embedding2 = DeepFace.represent(img_path=img2_path, model_name=model, enforce_detection=False)[0]["embedding"]
            times[model] += time.time() - start
            embeddings[model] = (embedding1, embedding2)
         # Compute similarity and make predictions
            if metric == "cosine":
                similarity = find_cosine_distance(embeddings[model][0], embeddings[model][1])
            elif metric == "euclidean":
                similarity = find_euclidean_distance(embeddings[model][0], embeddings[model][1])
            else:
                raise ValueError("Unsupported metric. Use 'cosine' or 'euclidean'.")

            pred = 1 if similarity < threshold else 0
            if type(similarities.get(model)) == type(None):
                similarities[model] = [similarity]
            else:
                similarities[model].append(similarity)
            predictions[model].append(pred)

        # True labels
        true_labels.append(label)
        preds = [predictions[model_name][-1] for model_name in model_names] + [label]
        plot_similarity(i, img1_path, img2_path, preds, metric, dataset_name=dataset_name)

    
        print(f"Pair {i}: FN: {similarities['Facenet'][-1]:.2f} [{predictions['Facenet'][-1]}], DF: {similarities['DeepFace'][-1]:.2f} [{predictions['DeepFace'][-1]}], OF: {similarities['OpenFace'][-1]:.2f} [{predictions['OpenFace'][-1]}], AF: {similarities['ArcFace'][-1]:.2f} [{predictions['ArcFace'][-1]}]  Label: {label} {dataset_name} {metric}")

    accuracies = {model: accuracy_score(true_labels, predictions[model]) for model in model_names}

    for model in model_names:
        print(f"{model} Inference Time: {times[model]:.2f} seconds")
    path = r"C:\Users\xxxx\IB\DP EE\results"
    if not os.path.exists(path):
        os.makedirs(path)
    path = os.path.join(path, f"""{dataset_name}_{metric}.csv""")
    write_csv(path, accuracies)

    return accuracies

import csv

def write_csv(file_path, accuracies):
    if os.path.exists(file_path):
        os.remove(file_path)
    with open(file_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        
        # Write header
        writer.writerow(["Model Name", "Accuracy"])
        
        # Write model name and accuracy data
        for model, accuracy in accuracies.items():
            writer.writerow([model, accuracy])

def dataset_accuracy(dataset_name, data_path, sample_num=100, metric="cosine"):
    """
    Compute the accuracy of both models on the given dataset.
    """
    pairs = load_pairs(data_path, num_pairs=sample_num)
    train_pairs, test_pairs = train_test_split(pairs, test_size=0.2, random_state=42)
    print("Testing on Dataset:", dataset_name)
    accuracies = evaluate_models_cropped(pairs, metric, dataset_name)
    print("Accuracy Results:")
    for model, acc in accuracies.items():
        print(f"{model} Accuracy: {acc:.2f} in {dataset_name} using {metric}")

import multiprocessing

def dataset_accuracy_wrapper(args):
    all_tasks = args
    #logging.info(f"Running accuracy on {dataset} with metric {metric}")
    for task in all_tasks:
        dataset1, path1, sample_num1, metric1 = task
        dataset_accuracy(dataset1, path1, sample_num1, metric1)





if __name__ == "__main__":
    tasks = [
    
        [
             ("LFW", r"C:\Users\xxxx\IB\DP EE\lfw\lfw-deepfunneled", 1500, "euclidean"),
             ("LFW", r"C:\Users\xxxx\IB\DP EE\lfw\lfw-deepfunneled", 1500, "cosine"),
             ("BFW - Black Males", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\black_males", 1500, "cosine"),
           
             ],
         [
             ("BFW - Black Males", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\black_males", 1500, "euclidean")
             ("BFW - White Males", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\white_males", 1500, "cosine"),
             ("BFW - White Males", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\white_males", 1500, "euclidean"),
             ("BFW - Asian Males", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\asian_males", 1500, "cosine"),
           
             ],
         [
             ("BFW - Indian Males", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\indian_males", 1500, "cosine"),
             ("BFW - Indian Males", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\indian_males", 1500, "euclidean"),
             ("BFW - Asian Males", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\asian_males", 1500, "euclidean")
             ],
         [ 
             ("BFW - Asian Females", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\asian_females", 1500, "cosine"),
             ("BFW - Asian Females", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\asian_females", 1500, "euclidean"),
             ("BFW - White Females", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\white_females", 1500, "euclidean"),
             ("BFW - Indian Females", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\indian_females", 1500, "euclidean"),

         ],
         [
             ("BFW - Black Females", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\black_females", 1500, "cosine"),
             ("BFW - White Females", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\white_females", 1500, "cosine"),
             ("BFW - Black Females", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\black_females", 1500, "euclidean")
         ],
         [
             ("BFW - Indian Females", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\indian_females", 1500, "cosine")
         ]
        
        # [
        # ("BFW - Indian Females", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\indian_females", 1500, "euclidean"),
        # ]
    ]
    with multiprocessing.Pool(len(tasks)) as p:
        p.map(dataset_accuracy_wrapper, tasks)