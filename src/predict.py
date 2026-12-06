"""Predict a leaf class using the exported Keras model and label map."""
import argparse
import json
import tensorflow as tf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--model", required=True)
    parser.add_argument("--labels", required=True)
    args = parser.parse_args()
    model = tf.keras.models.load_model(args.model, compile=False)
    with open(args.labels, encoding="utf-8") as f:
        labels = json.load(f)
    image = tf.io.decode_image(tf.io.read_file(args.image), channels=3, expand_animations=False)
    image = tf.image.resize(image, (224, 224))
    image = tf.keras.applications.efficientnet.preprocess_input(image)
    scores = model(tf.expand_dims(image, 0), training=False)[0].numpy()
    index = int(scores.argmax())
    print(json.dumps({"class": labels[str(index)], "confidence": float(scores[index])}, indent=2))


if __name__ == "__main__":
    main()
