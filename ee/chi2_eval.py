import os
from sklearn.model_selection import train_test_split
import random
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import numpy as np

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




import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from deepface import DeepFace


def generate_embeddings(model_name, dataset_path, num_pairs=100):
    """
    Generate embeddings for all images using a given model.
    """
    embedding_pairs = []
    pairs = load_pairs(dataset_path, num_pairs)  # Assumes a function `load_pairs` is defined elsewhere
    for i, pair in enumerate(pairs):
        img1, img2, label = pair
        embedding1 = DeepFace.represent(img1, model_name=model_name, enforce_detection=False)[0]["embedding"]
        embedding2 = DeepFace.represent(img2, model_name=model_name, enforce_detection=False)[0]["embedding"]
        embedding_pairs.append((np.array(embedding1), np.array(embedding2), label))
        print(f"Generated embeddings for pair {i + 1}/{num_pairs}")
    return embedding_pairs


def chi2_loss(weights, f1, f2, label):
    f1 = tf.convert_to_tensor(f1, dtype=tf.float32)
    f2 = tf.convert_to_tensor(f2, dtype=tf.float32)
    label = tf.convert_to_tensor(label, dtype=tf.float32)
    
    f1 = tf.nn.l2_normalize(f1, axis=-1)
    f2 = tf.nn.l2_normalize(f2, axis=-1)

    numerator = tf.square(f1 - f2)
    denominator = tf.abs(f1 + f2) + 1e-6
    chi2 = tf.reduce_sum(weights * numerator / denominator)
    
    # Add L2 regularization to stabilize weights
    regularization = 0.01 * tf.reduce_sum(tf.square(weights))
    loss = tf.square(chi2 - label) + regularization
    
    return loss



def train_weights(embedding_pairs, learning_rate=0.01, epochs=100, batch_size=32):
    """
    Train weights for chi-squared similarity.
    Args:
        embedding_pairs: List of tuples [(embedding1, embedding2, label), ...].
        learning_rate: Learning rate for optimizer.
        epochs: Number of training epochs.
    Returns:
        Trained weights as a NumPy array.
    """
    # Determine the feature dimension from the first embedding pair
    feature_dim = np.array(embedding_pairs[0][0]).shape[0]
    
    # Initialize weights with NumPy's float32 dtype
    weights = tf.Variable(tf.random.uniform([feature_dim], minval=0.1, maxval=1.0), trainable=True, dtype=tf.float32)

    # Optimizer
    optimizer = tf.keras.optimizers.Adam(learning_rate)

    for epoch in range(epochs):
        np.random.shuffle(embedding_pairs)
        batches = [embedding_pairs[i:i+batch_size] for i in range(0, len(embedding_pairs), batch_size)]
        
        epoch_loss = 0
        for batch in batches:
            with tf.GradientTape() as tape:
                batch_loss = 0
                for f1, f2, label in batch:
                    batch_loss += chi2_loss(weights, f1, f2, label)
                batch_loss /= len(batch)
            gradients = tape.gradient(batch_loss, [weights])
            optimizer.apply_gradients(zip(gradients, [weights]))
            epoch_loss += batch_loss.numpy()
        
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss / len(batches):.4f}")

    return weights.numpy()


def weighted_chi2_similarity(f1, f2, weights=None):
    """
    Compute the weighted chi-squared similarity between two feature vectors.
    """
    f1 = np.asarray(f1, dtype=np.float32)
    f2 = np.asarray(f2 ,dtype=np.float32)
    
    if f1.shape != f2.shape:
        raise ValueError(f"Feature vectors must have the same shape, got {f1.shape} and {f2.shape}.")
    
    if weights is None:
        weights = np.ones_like(f1)
    
    numerator = (f1 - f2) ** 2
    denominator = f1 + f2 + 1e-6
    chi2 = np.sum(weights * (numerator / denominator))
    return chi2


def find_optimal_abs_threshold(validation_pairs, weights, num_thresholds=1000):
    """
    Find the optimal threshold for classification using absolute similarity scores.
    Args:
        validation_pairs (list of tuples): [(embedding1, embedding2, label), ...].
        weights (np.ndarray): Weights for the chi-squared metric.
        num_thresholds (int): Number of thresholds to evaluate.
    Returns:
        float: Optimal threshold value.
        float: Validation accuracy at the optimal threshold.
    """
    abs_scores = []
    labels = []
    
    # Calculate absolute similarity scores for all validation pairs
    for f1, f2, label in validation_pairs:
        similarity = weighted_chi2_similarity(f1, f2, weights)
        abs_scores.append(abs(similarity))
        labels.append(label)
    
    abs_scores = np.array(abs_scores)
    labels = np.array(labels)
    
    # Generate a range of thresholds from min to max absolute scores
    min_score, max_score = abs_scores.min(), abs_scores.max()
    thresholds = np.linspace(min_score, max_score, num_thresholds)
    
    best_threshold = None
    best_accuracy = 0
    
    # Evaluate each threshold
    for threshold in thresholds:
        predictions = abs_scores <= threshold  # Similar if abs_score <= threshold
        accuracy = np.mean(predictions == labels)
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold
    
    return best_threshold, best_accuracy



def predict_similarity(em1, em2, weights, threshold):
    """
    Predict similarity between two embeddings using the chi-squared metric.
    """
    
    
    # Compute similarity
    similarity = weighted_chi2_similarity(em1, em2, weights)
    return abs(similarity) <= abs(threshold), similarity


def normalize_embedding(embedding):
    norm = np.linalg.norm(embedding)
    return embedding / (norm + 1e-6)  # Avoid division by zero

def get_embedding(pairs, model, to_print):
    embedding_pairs = []
    # Train weights using training pairs
    for i, pair in enumerate(pairs):
        em1 = DeepFace.represent(pair[0], model_name=model, enforce_detection=False)[0]["embedding"]
        em2 = DeepFace.represent(pair[1], model_name=model, enforce_detection=False)[0]["embedding"]
        label = pair[-1]
        embedding_pairs.append((em1, em2, label)) 
        print(f"Generating embedding for Pair {i + 1}, {to_print}, {model}")
    return embedding_pairs



import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os
import csv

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
        )
        
    if len(similarities) > 2:
        similarity_text += f"FN: {similarities[0]} | DF: {similarities[1]} | OF: {similarities[2]} | AF: {similarities[3]} | Original: {similarities[-1]}"
    else:
        similarity_text += f"Similarity: {similarities[0]} | Original: {similarities[-1]}"
    
    fig.suptitle(similarity_text, fontsize=5, ha='center', va='top')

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

def eval_dataset(dataset_name, path):
    pairs = load_pairs(path, 3000)
    models = ["Facenet", "DeepFace", "OpenFace", "ArcFace"][::-1]
    true_labels = []
    predictions = {model: [] for model in models}
    times = {model: 0 for model in models}
    train_pairs, test_pairs = train_test_split(pairs, test_size=0.5, random_state=42)
    train_pairs, validation_pairs = train_test_split(train_pairs, test_size=0.35, random_state=42)
    similarities = {}
    model_props =  {model: [] for model in models}
    for model in models:
        train_embedding_pairs = get_embedding(train_pairs, model, f"{dataset_name} train")
        validation_embedding_pairs = get_embedding(validation_pairs, model, f"{dataset_name} test")
        weights = train_weights(train_embedding_pairs, learning_rate=0.01, epochs=100, batch_size=32)
        threshold, accuracy = find_optimal_abs_threshold(validation_embedding_pairs, weights)
        print(f"\t Optimal threshold: {threshold}, Accuracy: {accuracy}")
        model_props[model] = (weights, threshold)

    for i, pair in enumerate(test_pairs):     
        for model in models:      
            em1 = DeepFace.represent(pair[0], model_name=model, enforce_detection=False)[0]["embedding"]
            em2 = DeepFace.represent(pair[1], model_name=model, enforce_detection=False)[0]["embedding"]
            label = pair[-1]
            weights, threshold = model_props[model]
            prediction, similarity = predict_similarity(em1, em2, weights, threshold)
            predictions[model].append(prediction)
            if type(similarities.get(model)) == type(None):
                similarities[model] = [similarity]
            else:
                similarities[model].append(similarity)
        true_labels.append(label)
        preds = [predictions[model_name][-1] for model_name in models] + [label]
        plot_similarity(i, pair[0], pair[1], preds, "chi2", dataset_name)
        print(f"Pair {i}: FN: {similarities['Facenet'][-1]:.2f} [{predictions['Facenet'][-1]}], DF: {similarities['DeepFace'][-1]:.2f} [{predictions['DeepFace'][-1]}], OF: {similarities['OpenFace'][-1]:.2f} [{predictions['OpenFace'][-1]}], AF: {similarities['ArcFace'][-1]:.2f} [{predictions['ArcFace'][-1]}]  Label: {label} {dataset_name}")

    accuracies = {model: accuracy_score(true_labels, predictions[model]) for model in models}
    path = r"C:\Users\xxxx\IB\DP EE\results"
    if not os.path.exists(path):
        os.makedirs(path)
    path = os.path.join(path, f"""{dataset_name}_chi2.csv""")
    write_csv(path, accuracies)
    print("Accuracy Results:")
    for model, acc in accuracies.items():
        print(f"{model} Accuracy: {acc:.2f} in {dataset_name} using chi2")

import multiprocessing

def dataset_accuracy_wrapper(args):
    all_tasks = args
    #logging.info(f"Running accuracy on {dataset} with metric {metric}")
    for task in all_tasks:
        dataset1, path1= task
        eval_dataset(dataset1, path1)

if __name__ == "__main__":
    tasks = [
        [("LFW", r"C:\Users\xxxx\IB\DP EE\lfw\lfw-deepfunneled"),
             
             ("BFW - Black Males", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\black_males"),
         
             ],
        [
            
            ("BFW - White Males", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\white_males"),
            ("BFW - Asian Males", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\asian_males"),
        
            ],
        [
            ("BFW - Indian Males", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\indian_males"),
            
            ],
        [ 
            ("BFW - Asian Females", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\asian_females"),
            
            ("BFW - Indian Females", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\indian_females"),

        ],
        [
            #("BFW - Black Females", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\black_females", 1500, "cosine"),
            #("BFW - White Females", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\white_females", 1500, "cosine"),
            ("BFW - Black Females", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\black_females"),
            ("BFW - White Females", r"C:\Users\xxxx\IB\DP EE\face-samples\face-samples\white_females"),
        ],
                
    ]
    with multiprocessing.Pool(len(tasks)) as p:
        p.map(dataset_accuracy_wrapper, tasks)