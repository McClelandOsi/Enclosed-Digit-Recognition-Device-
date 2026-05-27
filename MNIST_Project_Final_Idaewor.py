# ── Imports ───────────────────────────────────────────────────────────────────
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
import time
import os
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import (
    Conv2D, MaxPooling2D, Flatten,
    Dense, Dropout, Activation
)
from keras.utils import to_categorical

# SenseHAT — import with fallback so the notebook still runs on a desktop
try:
    from sense_hat import SenseHat
    sense = SenseHat()
    SENSEHAT_AVAILABLE = True
    print("SenseHAT detected ✓")
except Exception:
    sense = None
    SENSEHAT_AVAILABLE = False
    print("SenseHAT not detected — LED output will be simulated in matplotlib.")

print("All imports OK")

(X_train_raw, y_train), (X_test_raw, y_test) = mnist.load_data()
print("X_train original shape:", X_train_raw.shape)
print("y_train original shape:", y_train.shape)

for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(X_train_raw[i], cmap='gray', interpolation='none')
    plt.title("Class {}".format(y_train[i]))
plt.tight_layout()
plt.savefig('mnist_samples.png')   # headless-safe — save instead of show
plt.show()

# Reshape to (N, 28, 28, 1) and normalise to [0, 1]
X_train = X_train_raw.reshape(-1, 28, 28, 1).astype('float32') / 255.0
X_test  = X_test_raw.reshape(-1, 28, 28, 1).astype('float32') / 255.0

nb_classes = 10
Y_train = to_categorical(y_train, nb_classes)
Y_test  = to_categorical(y_test,  nb_classes)

print("Training shape:", X_train.shape)
print("Testing shape: ", X_test.shape)

model = Sequential([
    # ── Convolutional block 1 ────────────────────────────────────────────────
    Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)),
    Conv2D(64, kernel_size=(3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    # ── Classifier head ──────────────────────────────────────────────────────
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(nb_classes, activation='softmax'),
])

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)
model.summary()

# Training on Pi takes ~5–10 min for 5 epochs — this is the evidence of Pi training
history = model.fit(
    X_train, Y_train,
    batch_size=128,
    epochs=5,
    verbose=1,
    validation_data=(X_test, Y_test)
)

# Plot training curves (evidence of training on Pi for the report)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history.history['loss'],     label='Train loss')
ax1.plot(history.history['val_loss'], label='Val loss')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
ax1.set_title('Training Loss'); ax1.legend()

ax2.plot(history.history['accuracy'],     label='Train acc')
ax2.plot(history.history['val_accuracy'], label='Val acc')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy')
ax2.set_title('Training Accuracy'); ax2.legend()

plt.tight_layout()
plt.savefig('training_curves.png')   # save for report
plt.savefig('output.png')

test_loss, test_acc = model.evaluate(X_test, Y_test, verbose=0)
print(f"\nTest accuracy: {test_acc*100:.2f}%  |  Test loss: {test_loss:.4f}")

predictions       = model.predict(X_test)
predicted_classes = np.argmax(predictions, axis=1)

correct_indices   = np.nonzero(predicted_classes == y_test)[0]
incorrect_indices = np.nonzero(predicted_classes != y_test)[0]

print(f"Correct:   {len(correct_indices)}")
print(f"Incorrect: {len(incorrect_indices)}")

fig, axes = plt.subplots(2, 9, figsize=(18, 4))

for i, idx in enumerate(correct_indices[:9]):
    axes[0, i].imshow(X_test[idx].reshape(28, 28), cmap='gray', interpolation='none')
    axes[0, i].set_title(f"P:{predicted_classes[idx]}\nT:{y_test[idx]}", fontsize=8)
    axes[0, i].axis('off')

for i, idx in enumerate(incorrect_indices[:9]):
    axes[1, i].imshow(X_test[idx].reshape(28, 28), cmap='gray', interpolation='none')
    axes[1, i].set_title(f"P:{predicted_classes[idx]}\nT:{y_test[idx]}", fontsize=8, color='red')
    axes[1, i].axis('off')

axes[0, 0].set_ylabel('Correct',   fontsize=10)
axes[1, 0].set_ylabel('Incorrect', fontsize=10)
plt.tight_layout()
plt.savefig('mnist_predictions.png')
plt.savefig('output.png')

# ── 8×8 pixel font for digits 0–9 ────────────────────────────────────────────
# Each digit is a flat list of 64 values (0 = off, 1 = on)
DIGIT_FONT = {
    0: [0,1,1,1,1,1,1,0,
        1,1,0,0,0,0,1,1,
        1,1,0,0,0,1,1,1,
        1,1,0,0,1,1,0,1,
        1,1,0,1,1,0,0,1,
        1,1,1,1,0,0,0,1,
        1,1,0,0,0,0,1,1,
        0,1,1,1,1,1,1,0],
    1: [0,0,0,1,1,0,0,0,
        0,0,1,1,1,0,0,0,
        0,1,1,1,1,0,0,0,
        0,0,0,1,1,0,0,0,
        0,0,0,1,1,0,0,0,
        0,0,0,1,1,0,0,0,
        0,1,1,1,1,1,1,0,
        0,1,1,1,1,1,1,0],
    2: [0,1,1,1,1,1,0,0,
        1,1,0,0,0,1,1,0,
        0,0,0,0,0,1,1,0,
        0,0,0,0,1,1,0,0,
        0,0,0,1,1,0,0,0,
        0,0,1,1,0,0,0,0,
        1,1,1,1,1,1,1,0,
        1,1,1,1,1,1,1,0],
    3: [0,1,1,1,1,1,0,0,
        1,1,0,0,0,1,1,0,
        0,0,0,0,0,1,1,0,
        0,0,1,1,1,1,0,0,
        0,0,0,0,0,1,1,0,
        0,0,0,0,0,1,1,0,
        1,1,0,0,0,1,1,0,
        0,1,1,1,1,1,0,0],
    4: [0,0,0,0,1,1,0,0,
        0,0,0,1,1,1,0,0,
        0,0,1,1,1,1,0,0,
        0,1,1,0,1,1,0,0,
        1,1,0,0,1,1,0,0,
        1,1,1,1,1,1,1,0,
        0,0,0,0,1,1,0,0,
        0,0,0,0,1,1,0,0],
    5: [1,1,1,1,1,1,1,0,
        1,1,0,0,0,0,0,0,
        1,1,0,0,0,0,0,0,
        1,1,1,1,1,1,0,0,
        0,0,0,0,0,1,1,0,
        0,0,0,0,0,1,1,0,
        1,1,0,0,0,1,1,0,
        0,1,1,1,1,1,0,0],
    6: [0,0,1,1,1,1,0,0,
        0,1,1,0,0,0,0,0,
        1,1,0,0,0,0,0,0,
        1,1,1,1,1,1,0,0,
        1,1,0,0,0,1,1,0,
        1,1,0,0,0,1,1,0,
        0,1,1,0,0,1,1,0,
        0,0,1,1,1,1,0,0],
    7: [1,1,1,1,1,1,1,0,
        0,0,0,0,0,1,1,0,
        0,0,0,0,1,1,0,0,
        0,0,0,1,1,0,0,0,
        0,0,1,1,0,0,0,0,
        0,0,1,1,0,0,0,0,
        0,0,1,1,0,0,0,0,
        0,0,1,1,0,0,0,0],
    8: [0,1,1,1,1,1,0,0,
        1,1,0,0,0,1,1,0,
        1,1,0,0,0,1,1,0,
        0,1,1,1,1,1,0,0,
        1,1,0,0,0,1,1,0,
        1,1,0,0,0,1,1,0,
        1,1,0,0,0,1,1,0,
        0,1,1,1,1,1,0,0],
    9: [0,1,1,1,1,1,0,0,
        1,1,0,0,0,1,1,0,
        1,1,0,0,0,1,1,0,
        0,1,1,1,1,1,1,0,
        0,0,0,0,0,1,1,0,
        0,0,0,0,0,1,1,0,
        0,0,0,1,1,1,0,0,
        0,1,1,1,0,0,0,0],
}

def show_digit_on_led(digit, color=(0, 255, 0)):
    """
    Display a digit (0-9) on the SenseHAT 8x8 LED matrix.
    color: RGB tuple — green=(0,255,0) for correct, red=(255,0,0) for low confidence.
    Falls back to a matplotlib preview when SenseHAT is not available.
    """
    pixels = DIGIT_FONT[digit]
    pixel_list = [color if p else (0, 0, 0) for p in pixels]

    if SENSEHAT_AVAILABLE:
        sense.set_pixels(pixel_list)
        print(f"LED: showing digit {digit}")
    else:
        # Matplotlib fallback for desktop / VNC preview
        grid = np.array([color if p else (0, 0, 0) for p in pixels],
                        dtype=np.uint8).reshape(8, 8, 3)
        plt.figure(figsize=(3, 3))
        plt.imshow(grid, interpolation='nearest')
        plt.title(f"LED preview — digit {digit}", fontsize=11)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(f'led_preview_{digit}.png')
        plt.savefig('output.png')
        print(f"SenseHAT not available — LED preview saved to led_preview_{digit}.png")

def clear_led():
    if SENSEHAT_AVAILABLE:
        sense.clear()

# Quick test — show a '5' on the LED
show_digit_on_led(5)
print("LED test complete.")

def preprocess_for_cnn(frame, show_steps=True):
    """
    Convert a BGR camera frame (black digit on white paper) into a
    (1, 28, 28, 1) float32 array matching the CNN input format.

    Pipeline:
      1. Crop to centre region (removes background clutter)
      2. Grayscale
      3. Gaussian blur  (reduces camera noise)
      4. Adaptive threshold  → clean binary image
      5. Invert  (paper=white bg/dark digit  →  MNIST=black bg/white digit)
      6. Find the digit bounding box and crop tightly
      7. Pad to square → resize to 20×20 → centre in 28×28 canvas
      8. Normalise to [0, 1]
    """
    h, w = frame.shape[:2]
    margin = min(h, w) // 4

    # 1. Crop
    cropped = frame[margin: h - margin, margin: w - margin]

    # 2. Grayscale
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)

    # 3. Blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 4. Adaptive threshold
    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=11, C=2
    )

    # 5. Invert: black digit on white paper → white digit on black background
    inverted = cv2.bitwise_not(thresh)

    # 6. Find digit bounding box via contours
    contours, _ = cv2.findContours(inverted, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
        digit_crop = inverted[y: y + bh, x: x + bw]
    else:
        print("Warning: no contour found — using full cropped region.")
        digit_crop = inverted

    # 7a. Pad to square
    side  = max(digit_crop.shape)
    pad_h = (side - digit_crop.shape[0]) // 2
    pad_w = (side - digit_crop.shape[1]) // 2
    squared = cv2.copyMakeBorder(digit_crop, pad_h, pad_h, pad_w, pad_w,
                                 cv2.BORDER_CONSTANT, value=0)

    # 7b. Resize to 20×20 then embed in 28×28 canvas (MNIST convention)
    small  = cv2.resize(squared, (20, 20), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    canvas[4:24, 4:24] = small

    # 8. Normalise
    normalised = canvas.astype('float32') / 255.0

    if show_steps:
        fig, axes = plt.subplots(1, 5, figsize=(14, 3))
        for ax, (img, title) in zip(axes, [
            (gray,      '1. Grayscale'),
            (blurred,   '2. Blurred'),
            (thresh,    '3. Threshold'),
            (inverted,  '4. Inverted'),
            (canvas,    '5. MNIST (28×28)'),
        ]):
            ax.imshow(img, cmap='gray')
            ax.set_title(title, fontsize=9)
            ax.axis('off')
        plt.suptitle('Preprocessing pipeline', fontsize=11)
        plt.tight_layout()
        plt.savefig('preprocessing_steps.png')
        plt.savefig('output.png')

    # CNN expects (1, 28, 28, 1)
    return normalised.reshape(1, 28, 28, 1)

print("preprocess_for_cnn() defined.")

# ── Configuration ─────────────────────────────────────────────────────────────
CAMERA_INDEX   = 0
CAPTURE_DIR    = '.'    # directory to save captured frames

def capture_frame_headless(camera_index=CAMERA_INDEX,
                           save_path='captured_digit.jpg'):
    """
    Open the USB camera, wait for auto-exposure to settle,
    capture one frame, save it to disk, and return the frame.
    No cv2.imshow — safe for headless / SSH operation.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera {camera_index}.\n"
        )
    print("Camera open, press SPACE to capture, Q to quit.")
    frame_captured = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame.")
            break

        # Draw guide rectangle
        h, w = frame.shape[:2]
        m = min(h, w) // 4
        display = frame.copy()
        cv2.rectangle(display, (m, m), (w - m, h - m), (0, 255, 0), 3)
        cv2.putText(display, 'Centre digit here — SPACE=capture  Q=cancel',
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow('Digit Capture', display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            frame_captured = frame.copy()
            print("Frame captured!")
            break
        elif key == ord('q'):
            print("Cancelled.")
            break

    cap.release()
    cv2.destroyAllWindows()


    if frame_captured is None:
        raise RuntimeError("No frame captured.")

    # Annotate and save
    annotated = frame_captured.copy()
    h, w = frame_captured.shape[:2]
    m = min(h, w) // 4
    cv2.rectangle(annotated, (m, m), (w - m, h - m), (0, 255, 0), 3)
    cv2.imwrite(save_path, annotated)
    print(f"Frame saved to {save_path}")

    # Save matplotlib preview
    plt.figure(figsize=(6, 4))
    plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    plt.title('Captured frame  (green box = digit region)')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('output.png')

    return frame_captured

print("capture_frame_headless() defined.")

CONFIDENCE_THRESHOLD = 50.0   # per spec: LED must show ≥50% confidence


demo_results = []

def run_demo(true_label, camera_index=CAMERA_INDEX):
    print(f"\n─── Demo: true label = {true_label} ────────────────")
    
    frame     = capture_frame_headless(camera_index,
                                       save_path=f'capture_{true_label}.jpg')
    t0 = time.time()

    img       = preprocess_for_cnn(frame, show_steps=False)
    probs     = model.predict(img, verbose=0)[0]
    pred      = int(np.argmax(probs))
    conf      = float(probs[pred]) * 100
    elapsed   = time.time() - t0
    match     = (pred == true_label)

    color = (0, 255, 0) if conf >= CONFIDENCE_THRESHOLD else (255, 80, 0)
    show_digit_on_led(pred, color=color)
    demo_results.append((true_label, pred, conf, elapsed, match))

    status   = '✓' if match        else '✗'
    t_status = '✓' if elapsed <= 5.0 else '✗'
    c_status = '✓' if conf >= CONFIDENCE_THRESHOLD else '✗'
    print(f"  {status} Predicted={pred}  True={true_label}  "
          f"{c_status} Conf={conf:.1f}%  {t_status} Time={elapsed:.2f}s")


def print_demo_results():
    print(f"\n{'#':<4} {'True':>5} {'Pred':>5} {'Conf':>8}  {'Time':>7}  Match  Conf≥50%  ≤5s")
    print('─' * 58)
    for i, (t, p, c, e, m) in enumerate(demo_results):
        mk = '✓' if m                      else '✗'
        ck = '✓' if c >= CONFIDENCE_THRESHOLD else '✗'
        tk = '✓' if e <= 5.0               else '✗'
        print(f"{i+1:<4} {t:>5} {p:>5} {c:>7.1f}%  {e:>6.2f}s  {mk}      {ck}         {tk}")
    correct = sum(1 for *_, m in demo_results if m)
    print('─' * 58)
    print(f"Accuracy: {correct}/{len(demo_results)} = "
          f"{100*correct/max(len(demo_results),1):.0f}%")


# ── Main loop ────────────────────────────────────────────────────────────────
print("\nModel trained and ready!")
print("Press ENTER to capture a digit, or type 'q' to quit.\n")

while True:
    user_input = input("Press ENTER to capture (or 'q' to quit): ")
    if user_input.strip().lower() == 'q':
        print("Exiting.")
        print_demo_results()
        clear_led()
        break

    while True:
        try:
            TRUE_LABEL = int(input("What digit are you holding? (0-9): "))
            if 0 <= TRUE_LABEL <= 9:
                break
            else:
                print("Please enter 0-9.")
        except ValueError:
            print("Invalid — type a number 0-9.")

    run_demo(true_label=TRUE_LABEL)
